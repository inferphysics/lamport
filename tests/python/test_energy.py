"""Energy per token (#232): power figures in machine files, and requests/s per kW and joules
per output token for ``pd``, ``pd --decode-machine`` and ``plan``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from lamport import disagg, energy, machine
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
A100X8 = ROOT / "machines" / "a100x8-nvlink.yaml"
L40S = ROOT / "machines" / "l40sx8-pcie.yaml"  # no power figures
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
CODE = ROOT / "workloads" / "azure-code-2023.yaml"
POWER = {"device_idle_w": 100.0, "device_max_w": 700.0, "host_w": 4000.0,
         "source": {"ref": "test", "confidence": "assumed"}}  # fmt: skip


def _layout(kind: str, rate: float, pools: dict[str, tuple[int, int, float]]) -> disagg.Layout:
    """``pools``: role -> (instances, devices each, rate each)."""
    return disagg.Layout(
        kind, rate, sum(n * d for n, d, _ in pools.values()),
        {k: n for k, (n, _, _) in pools.items()},
        {k: disagg.Pool(d, {}, r) for k, (_, d, r) in pools.items()},
    )  # fmt: skip


def test_prefill_draws_by_load_decode_at_full_rate() -> None:
    """Prefill instances draw idle + (full - idle) x load; decode instances full rate; unused
    devices idle; the host always."""
    lay = _layout("disaggregated", 30.0, {"prefill": (2, 1, 20.0), "decode": (1, 2, 40.0)})
    loads = energy.role_loads(lay)
    assert loads == [("prefill", 2, 1, 0.75), ("decode", 1, 2, 0.75)]
    w = energy.machine_watts(POWER, 8, loads)
    assert w == pytest.approx(4000 + 2 * (100 + 600 * 0.75) + 2 * 700 + 4 * 100)
    colo = _layout("colocated", 10.0, {"colocated": (2, 4, 10.0)})
    assert energy.machine_watts(POWER, 8, energy.role_loads(colo)) == pytest.approx(4000 + 8 * 700)
    with pytest.raises(ValueError, match="uses 16 devices"):
        energy.machine_watts(POWER, 8, [("decode", 4, 4, 1.0)])
    f = energy.figures(w, 30.0, 200.0, ["vendor_doc", "assumed"])
    assert f["requests_per_s_per_kw"] == pytest.approx(30.0 / (w / 1e3))
    assert f["joules_per_output_token"] == pytest.approx(w / (30.0 * 200.0))
    assert f["power_confidence"] == "assumed"


def _with_power(tmp_path: Path, block: str) -> Path:
    src = H100X8.read_text(encoding="utf-8")
    head = src[: src.index("\npower:")]
    p = tmp_path / H100X8.name
    p.write_text(head + "\n" + block, encoding="utf-8")
    return p


def test_power_is_validated(tmp_path: Path) -> None:
    src = "source: {ref: test, confidence: assumed}"
    bad = {
        "power:\n  device_idle_w: 800\n  device_max_w: 700\n  " + src: "must not exceed",
        "power:\n  device_idle_w: -1\n  device_max_w: 700\n  " + src: ">= 0",
        "power:\n  device_idle_w: 0\n  device_max_w: 0\n  " + src: "> 0",
    }  # fmt: skip
    for block, msg in bad.items():
        r = machine.check(_with_power(tmp_path, block))
        assert any(i.severity == "error" and i.at.startswith("power.") and msg in i.message
                   for i in r.issues), block  # fmt: skip
    with pytest.raises(ValueError, match="source"):
        machine.load(_with_power(tmp_path, "power:\n  device_idle_w: 0\n  device_max_w: 700\n"))
    assert not [i for i in machine.check(H100X8).issues if i.at.startswith("power")]
    # Assumed power figures don't weaken the performance figures' confidence.
    base = ROOT / "machines" / "t4-fp16-1.yaml"
    weakest = machine.check(base).weakest_confidence
    assert weakest not in (None, "assumed")
    t4 = tmp_path / base.name
    t4.write_text(base.read_text(encoding="utf-8").rstrip()
                  + "\npower:\n  device_idle_w: 10\n  device_max_w: 70\n  " + src + "\n",
                  encoding="utf-8")  # fmt: skip
    r = machine.check(t4)
    assert r.machine.data["power"]["device_max_w"] == 70
    assert r.weakest_confidence == weakest


@pytest.fixture(scope="module")
def sized() -> tuple[disagg.Sizer, dict[str, Any]]:
    s = disagg.Sizer(LLAMA8, H100X8, CODE, ttft_target_s=0.5, tpot_target_s=0.03)
    return s, s.run()


def test_pd_reports_energy(sized: tuple[disagg.Sizer, dict[str, Any]]) -> None:
    s, r = sized
    pw = s.m["power"]
    for kind in ("colocated", "disaggregated"):
        lay, e = s.best[kind], r["energy"][kind]
        assert lay is not None
        want = energy.machine_watts(pw, s.n, energy.role_loads(lay))
        assert e["watts"] == pytest.approx(want)
        assert pw["host_w"] + s.n * pw["device_idle_w"] <= e["watts"]
        assert e["watts"] <= pw["host_w"] + s.n * pw["device_max_w"]
        assert e["joules_per_output_token"] * lay.requests_per_s * s.len.output_mean == (
            pytest.approx(e["watts"]))  # fmt: skip
    assert "req/s per kW" in disagg.report(r)


def test_no_power_no_energy() -> None:
    s = disagg.Sizer(LLAMA8, L40S, CODE, ttft_target_s=0.5, tpot_target_s=0.03)
    r = s.run()
    assert r["energy"] is None
    assert "per kW" not in disagg.report(r)


def test_paired_energy_sums_both_machines() -> None:
    hs = disagg.HeteroSizer(LLAMA8, H100X8, A100X8, CODE, link=(10e-6, 50e9),
                            ttft_target_s=0.5, tpot_target_s=0.03)  # fmt: skip
    r = hs.run()
    best = hs.best_paired
    assert best is not None and r["energy"] is not None
    pp, pd = hs.prefill.m["power"], hs.decode.m["power"]
    want = energy.machine_watts(pp, 8, energy.role_loads(best, {"prefill"})) + energy.machine_watts(
        pd, 8, energy.role_loads(best, {"decode"})
    )
    assert r["energy"]["paired"]["watts"] == pytest.approx(want)
    sep = r["energy"]["separate"]
    alone = [hs.prefill_alone, hs.decode]
    w = 0.0
    for s in alone:
        lay = max((x for x in s.best.values() if x is not None), key=lambda x: x.requests_per_s)
        w += energy.machine_watts(s.m["power"], s.n, energy.role_loads(lay))
    assert sep["watts"] == pytest.approx(w)
    assert sep["requests_per_s_per_kw"] == pytest.approx(
        r["separate"]["requests_per_s"] / (w / 1e3))  # fmt: skip
    text = disagg.hetero_report(r)
    assert "paired (both machines):" in text and "separate (both machines):" in text


def test_plan_prints_energy(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["plan", "--model", str(LLAMA8), "--concurrency", "64", "--context", "4096",
            "-o", str(tmp_path / "p.json")]  # fmt: skip
    assert main([*args, "--machine", str(H100X8)]) == 0
    out = capsys.readouterr().out
    line = next(x for x in out.splitlines() if x.startswith("energy:"))
    ir = json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))
    sp = ir["split"]
    e = energy.plan_energy(machine.load(H100X8).data, sp["tp"] * sp["dp"] * sp["pp"],
                           ir["prediction"]["throughput_tok_s"])  # fmt: skip
    assert e is not None and f"{e['joules_per_output_token']:.3f} J" in line
    assert main([*args, "--machine", str(L40S)]) == 0
    assert "energy:" not in capsys.readouterr().out
