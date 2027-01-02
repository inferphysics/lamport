"""``lamport pd --decode-machine --tail``: P99 acceptance for paired layouts. Each candidate is
certified by replicated simulation with every instance on its own machine's cost model, and the
verdict compares the certified paired rate with the two machines' certified rates alone."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from lamport import disagg, tail
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
SN40L8 = ROOT / "machines" / "sn40l-8.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
WORKLOAD = ROOT / "workloads" / "azure-code-2023.yaml"
LINK = (10e-6, 50e9)
SMALL = {"replications": 2, "requests": 60, "iterations": 2, "candidates": 1}


def _hs() -> disagg.HeteroSizer:
    return disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, WORKLOAD, link=LINK,
                              ttft_target_s=0.5, tpot_target_s=0.03)  # fmt: skip


@pytest.fixture(scope="module")
def planned() -> tuple[disagg.HeteroSizer, dict[str, Any]]:
    hs = _hs()
    return hs, tail.HeteroTailPlanner(hs, **SMALL).run()


def test_paired_instances_run_on_their_own_machines(
    planned: tuple[disagg.HeteroSizer, dict[str, Any]],
) -> None:
    hs, _ = planned
    lay = hs.paired(2, 2)
    assert lay is not None
    insts, xfer = disagg.paired_instances(hs, lay)
    p_step, d_step = hs.step_times()
    assert p_step is not d_step
    assert [i.kind for i in insts].count("prefill") == lay.instances["prefill"]
    assert [i.kind for i in insts].count("decode") == lay.instances["decode"]
    assert all(i.step_time is (p_step if i.kind == "prefill" else d_step) for i in insts)
    assert xfer(4096) == pytest.approx(hs.prefill.transfer_s(4096, 2, 2))
    # The tail planner simulates these instances, not the prefill machine's alone.
    planner = tail.HeteroTailPlanner(hs, **SMALL)
    got, _ = planner._instances(lay)
    assert [i.step_time for i in got] == [i.step_time for i in insts]


def test_paired_candidates_are_certified(
    planned: tuple[disagg.HeteroSizer, dict[str, Any]],
) -> None:
    _, r = planned
    assert r["schema"] == "pd-hetero-tail-v1"
    assert r["candidates"] and r["paired"] is not None
    for c in r["candidates"]:
        assert set(c["layout"]["instances"]) == {"prefill", "decode"}
        if c["check"] is not None:
            assert c["check"]["accepted"]
            assert c["check"]["rate"] == c["certified_requests_per_s"]
            assert c["check"]["ttft_ucb_s"] <= 0.5 and c["check"]["tpot_ucb_s"] <= 0.03
    assert r["paired"]["certified_requests_per_s"] == max(
        c["certified_requests_per_s"] for c in r["candidates"])  # fmt: skip


def test_verdict_compares_certified_rates(
    planned: tuple[disagg.HeteroSizer, dict[str, Any]],
) -> None:
    _, r = planned
    sep = r["separate"]
    assert set(sep["by_machine"]) == {"prefill_machine", "decode_machine"}
    assert sep["requests_per_s"] == pytest.approx(
        sum(v["certified_requests_per_s"] for v in sep["by_machine"].values()))  # fmt: skip
    paired = r["paired"]["certified_requests_per_s"]
    assert r["ratio"] == pytest.approx(paired / sep["requests_per_s"])
    assert r["verdict"] == disagg._hetero_verdict(sep["requests_per_s"], paired)
    assert r["method"]["simulations"] > 0
    text = tail.hetero_report(r)
    assert "paired" in text and "prefill machine alone" in text and "verdict:" in text


def test_paired_simulation_still_checks_the_analytic_rate(
    planned: tuple[disagg.HeteroSizer, dict[str, Any]],
) -> None:
    hs, _ = planned
    lay = hs.paired(2, 2)
    assert lay is not None
    sim = disagg.simulate_paired(hs, lay, requests=100, iterations=2)
    assert sim["analytic_requests_per_s"] == pytest.approx(lay.requests_per_s)
    assert sim["simulated_requests_per_s"] >= 0.0


def test_cli(
    planned: tuple[disagg.HeteroSizer, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI wiring: the planner gets the tail options and the paired sizer, and its result
    is reported and written. The planner itself is tested above (its run is minutes long)."""
    seen: dict[str, Any] = {}

    class Stub(tail.HeteroTailPlanner):
        def run(self) -> dict[str, Any]:
            seen.update(self.kw, decode=Path(self.hs.decode.machine_path).name)
            return dict(planned[1])

    monkeypatch.setattr(tail, "HeteroTailPlanner", Stub)
    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", str(WORKLOAD),
            "--ttft-target-ms", "500", "--tpot-target-ms", "30",
            "--decode-machine", str(SN40L8), "--link-bytes-per-s", "50GB/s"]  # fmt: skip
    small = ["--tail", "--replications", "2", "--requests", "60", "--iterations", "2",
             "--candidates", "1"]  # fmt: skip
    out = tmp_path / "pd.json"
    assert main([*base, *small, "-o", str(out)]) == 0
    assert seen["decode"] == SN40L8.name
    assert {k: seen[k] for k in SMALL} == SMALL
    text = capsys.readouterr().out
    assert "P99 targets" in text and "decode machine alone" in text and "verdict:" in text
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == "pd-hetero-tail-v1"
    for extra in (["--simulate", "200"], ["--deployment", str(tmp_path / "d.json")],
                  ["--target-rps", "10"]):  # fmt: skip
        assert main([*base, *small, *extra]) == 2
        assert "--tail" in capsys.readouterr().err


def test_paired_tail_prefix_cache_uses_trial_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    """#494: HeteroTailPlanner passes the trial rate into paired_instances so higher trial
    rates see fewer prefix hits."""
    from types import SimpleNamespace  # noqa: PLC0415

    from lamport import simulate as sim  # noqa: PLC0415

    mooncake = ROOT / "workloads" / "mooncake-conversation.yaml"
    hs = disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, mooncake, link=LINK,
                            ttft_target_s=1.0, tpot_target_s=0.05)  # fmt: skip
    lay = hs.paired(2, 2)
    assert lay is not None
    planner = tail.HeteroTailPlanner(hs, **SMALL)
    prompt = round(hs.prefill.len.prompt_mean)
    seen: dict[float, int] = {}

    def fake_sim(step_time, insts, reqs, **kw):  # type: ignore[no-untyped-def]
        fns = [i.prefix for i in insts if i.prefix is not None]
        assert fns
        seen[current_rate] = fns[0](prompt)
        for r in reqs:
            r.first_token = r.arrival + 0.01
            r.finish = r.arrival + 0.05
        return SimpleNamespace(stable=True, rejected=0)

    monkeypatch.setattr(sim, "simulate", fake_sim)
    r_an, r_hi = lay.requests_per_s, 4.0 * lay.requests_per_s
    for current_rate in (r_an, r_hi):
        planner.check(lay, current_rate)
    assert seen[r_hi] < seen[r_an], seen
