"""``lamport pd --decode-machine``: prefill instances on one machine file, decode instances on
another, the KV crossing an explicit link. The verdict compares pairing the two machines with
running each separately on the same devices."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import disagg, simulate
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
SN40L8 = ROOT / "machines" / "sn40l-8.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
WORKLOAD = ROOT / "workloads" / "azure-code-2023.yaml"
LINK = (10e-6, 50e9)


@pytest.fixture(scope="module")
def paired() -> dict[str, object]:
    hs = disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, WORKLOAD, link=LINK,
                            ttft_target_s=0.3, tpot_target_s=0.02)  # fmt: skip
    return hs.run()


def test_paired_layout_is_consistent(paired: dict[str, object]) -> None:
    r: dict[str, object] = paired
    lay = r["paired"]
    assert isinstance(lay, dict)
    pre, dec = lay["pools"]["prefill"], lay["pools"]["decode"]
    n_p, n_d = lay["instances"]["prefill"], lay["instances"]["decode"]
    # Each pool stays on its own machine.
    assert n_p * pre["devices"] <= 8 and n_d * dec["devices"] <= 8
    assert lay["devices_used"] == n_p * pre["devices"] + n_d * dec["devices"]
    assert lay["requests_per_s"] == pytest.approx(min(n_p * pre["rate"], n_d * dec["rate"]))
    # Neither pool keeps an instance it doesn't need.
    assert (n_p - 1) * pre["rate"] < lay["requests_per_s"]
    assert (n_d - 1) * dec["rate"] < lay["requests_per_s"]
    assert pre["ttft_s"] <= 0.3 + 1e-9 and dec["tpot_s"] <= 0.02


def test_verdict_compares_with_each_machine_alone(paired: dict[str, object]) -> None:
    r: dict[str, object] = paired
    sep = r["separate"]
    assert isinstance(sep, dict)
    by = sep["by_machine"]
    assert sep["requests_per_s"] == pytest.approx(
        by["prefill_machine"]["requests_per_s"] + by["decode_machine"]["requests_per_s"]
    )
    ratio = r["ratio"]
    assert isinstance(ratio, float)
    want = "pair the machines" if ratio > 1 + disagg.TIE_BAND else "run each separately"
    assert r["verdict"] == want
    assert r["schema"] == "pd-hetero-v1"
    assert r["calibrated"] == {"prefill": False, "decode": False}


def test_cross_machine_transfer_charges_the_link() -> None:
    s = disagg.Sizer(LLAMA8, H100X8, WORKLOAD, ttft_target_s=0.3, link=LINK)
    t = s.transfer_s(1000, 2, 4)
    assert t == pytest.approx(LINK[0] + (1000 * s.kv_bytes_per_token + s.state_bytes) / (2 * 50e9))
    # Within one machine: the slowest link spanning it, no latency (unchanged behaviour).
    same = disagg.Sizer(LLAMA8, H100X8, WORKLOAD, ttft_target_s=0.3)
    nvlink = min(float(v["bytes_per_s"]) for v in same.m["topology"] if v["devices"] > 1)
    assert same.transfer_s(1000, 2, 4) == pytest.approx(
        (1000 * same.kv_bytes_per_token + same.state_bytes) / (2 * nvlink)
    )


def test_a_slower_link_never_raises_the_paired_rate() -> None:
    def rate(bw: float) -> float:
        hs = disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, WORKLOAD, link=(10e-6, bw),
                                ttft_target_s=0.3, tpot_target_s=0.02)  # fmt: skip
        lay = hs.paired(2, 2)
        return 0.0 if lay is None else lay.requests_per_s

    assert rate(1e9) <= rate(50e9)


def test_simulator_runs_each_instance_on_its_own_cost_model() -> None:
    seen: list[str] = []

    def make(tag: str, t: float) -> simulate.StepTime:
        def step(plan: str, state: str) -> float:
            seen.append(tag)
            return t

        return step

    insts = [
        simulate.Instance("prefill", "{}", 1, 4096, step_time=make("prefill", 0.01)),
        simulate.Instance("decode", "{}", 4, 0, step_time=make("decode", 0.002)),
    ]
    reqs = [simulate.Req(0.1 * i, 100, 8) for i in range(5)]
    simulate.simulate(make("run", 1.0), insts, reqs)
    assert "run" not in seen and {"prefill", "decode"} <= set(seen)


def test_paired_simulation_checks_the_analytic_rate() -> None:
    hs = disagg.HeteroSizer(LLAMA8, H100X8, SN40L8, WORKLOAD, link=LINK,
                            ttft_target_s=0.3, tpot_target_s=0.02)  # fmt: skip
    lay = hs.paired(2, 2)
    assert lay is not None
    sim = disagg.simulate_paired(hs, lay, requests=200, iterations=3)
    assert sim["analytic_requests_per_s"] == pytest.approx(lay.requests_per_s)
    assert sim["simulated_requests_per_s"] >= 0.0


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100X8), "--workload", str(WORKLOAD),
            "--ttft-target-ms", "300", "--tpot-target-ms", "20"]  # fmt: skip
    out = tmp_path / "pd.json"
    assert main([*base, "--decode-machine", str(SN40L8), "--link-bytes-per-s", "50GB/s",
                 "-o", str(out)]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "decode machine: sn40l-8" in text and "verdict:" in text and "binds" in text
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == "pd-hetero-v1"
    # Refusals, each with a reason.
    assert main([*base, "--decode-machine", str(SN40L8)]) == 2
    assert "--link-bytes-per-s" in capsys.readouterr().err
    assert main([*base, "--link-bytes-per-s", "50GB/s"]) == 2
    assert "needs --decode-machine" in capsys.readouterr().err
    assert main([*base, "--decode-machine", str(SN40L8), "--link-bytes-per-s", "50GB/s",
                 "--engine", "vllm"]) == 2  # fmt: skip
    assert "--engine" in capsys.readouterr().err
    assert main([*base, "--decode-machine", str(SN40L8), "--link-bytes-per-s", "50GB/s",
                 "--tail", "--simulate", "200"]) == 2  # fmt: skip
    assert "--tail" in capsys.readouterr().err
