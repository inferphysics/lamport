"""Multi-model residency: placement, switch rate, switch time and the commands that use them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import cli, residency

SN40L = "machines/sn40l-8.yaml"
H100 = "machines/h100x8-nvlink.yaml"
SMALL = "models/llama-3.1-8b"
MID = "models/llama-3.1-70b"
BIG = "models/llama-3.1-405b"
WORKLOAD = "workloads/azure-conv-2023.yaml"


def test_parse_mix_normalises() -> None:
    assert residency.parse_mix(["a=3", "b=1"]) == [("a", 0.75), ("b", 0.25)]


@pytest.mark.parametrize("bad", ["a", "=1", "a=0", "a=-1", "a=x", "a=nan"])
def test_parse_mix_rejects(bad: str) -> None:
    with pytest.raises(ValueError):
        residency.parse_mix([bad])


def test_parse_mix_rejects_repeated_model() -> None:
    with pytest.raises(ValueError, match="twice"):
        residency.parse_mix(["a=1", "a=1"])


def test_switch_probability() -> None:
    assert residency.switch_probability([1.0]) == 0.0
    assert residency.switch_probability([0.5, 0.5]) == pytest.approx(0.5)


def test_focus_tail_mean_and_p99() -> None:
    mean, p99 = residency.focus_tail(0.7, 0.1)
    assert mean == pytest.approx(0.03)
    assert p99 == 0.1  # 30% of its requests follow another model
    assert residency.focus_tail(0.995, 0.1)[1] == 0.0  # under 1%: not in the P99
    assert residency.focus_tail(1.0, 0.1) == (0.0, 0.0)


def test_single_model_never_switches() -> None:
    r = residency.place([(SMALL, 1.0)], SN40L, focus=SMALL)
    assert r.switch_rate == 0.0
    assert (r.mean_switch_s, r.focus_mean_s, r.focus_p99_s) == (0.0, 0.0, 0.0)


def test_sn40l_keeps_only_the_active_model_in_hbm() -> None:
    """The machine file says HBM holds the active model only, so every model sits in DDR and a
    switch loads it, even when both would fit in HBM together."""
    r = residency.place([(SMALL, 0.7), (MID, 0.3)], SN40L)
    assert r.policy == "active_only"
    assert {e.tier for e in r.entries} == {"ddr"}
    assert all(e.switch_s > 0 for e in r.entries)
    big = max(r.entries, key=lambda e: e.weight_bytes_per_device)
    small = min(r.entries, key=lambda e: e.weight_bytes_per_device)
    assert big.switch_s > small.switch_s  # more bytes to load


def test_switch_time_is_load_plus_reconfig() -> None:
    free = residency.place([(SMALL, 0.5), (MID, 0.5)], SN40L)
    slow = residency.place([(SMALL, 0.5), (MID, 0.5)], SN40L, reconfig_s=0.010)
    for a, b in zip(free.entries, slow.entries, strict=True):
        assert b.switch_s - a.switch_s == pytest.approx(0.010)
    assert "assumed" in slow.reconfig_note
    assert "missing" in free.reconfig_note


def test_model_too_big_for_hot_tier_does_not_run() -> None:
    r = residency.place([(SMALL, 0.5), (BIG, 0.5)], SN40L)
    big = r.entry(BIG)
    assert big is not None and not big.fits and "hbm" in big.reason
    assert r.switch_rate == 0.0  # only one model runs
    assert any("does not run" in n for n in r.notes)


def test_focus_model_that_does_not_run_is_an_error() -> None:
    with pytest.raises(ValueError, match="does not run"):
        residency.place([(SMALL, 0.5), (BIG, 0.5)], SN40L, focus=BIG)
    with pytest.raises(ValueError, match="one of the --mix"):
        residency.place([(SMALL, 1.0)], SN40L, focus=BIG)


def test_shared_tiers_on_a_gpu_machine() -> None:
    r = residency.place([(SMALL, 0.7), (MID, 0.3)], H100)
    assert r.policy == "shared"
    assert all(e.fits for e in r.entries)
    assert all(e.tier == "hbm" for e in r.entries)  # both stay resident
    assert r.mean_switch_s == 0.0


def test_json_has_verdicts_and_focus() -> None:
    r = residency.place([(SMALL, 0.7), (MID, 0.3)], SN40L, reconfig_s=0.01, focus=SMALL)
    doc = r.to_json()
    assert doc["policy"] == "active_only"
    assert doc["focus_p99_ttft_added_s"] >= doc["focus_mean_ttft_added_s"] > 0
    assert all("runs_on_machine" in m for m in doc["models"])


def test_pd_mix_charges_tail_more_than_mean(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = [
        "pd", "--model", SMALL, "--machine", SN40L, "--workload", WORKLOAD,
        "--ttft-target-ms", "2000", "--tpot-target-ms", "50",
        "--mix", f"{SMALL}=0.7", "--mix", f"{MID}=0.3", "--reconfig-ms", "10",
    ]  # fmt: skip
    out = tmp_path / "pd.json"
    assert cli.main([*args, "-o", str(out)]) == 0
    doc = json.loads(out.read_text())
    res = doc["residency"]["machine"]
    assert res["focus_model"].endswith("llama-3.1-8b")
    assert res["focus_p99_ttft_added_s"] > res["focus_mean_ttft_added_s"] > 0
    assert doc["targets"]["ttft_s"] == pytest.approx(2.0 - res["focus_mean_ttft_added_s"])
    assert "assumed" in capsys.readouterr().out


def test_pd_mix_requires_model_in_the_mix(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main([
        "pd", "--model", SMALL, "--machine", SN40L, "--workload", WORKLOAD,
        "--ttft-target-ms", "2000", "--mix", f"{MID}=1",
    ])  # fmt: skip
    assert code == 2
    assert "must be one of the --mix models" in capsys.readouterr().err


def test_plan_mix_writes_a_sidecar_and_keeps_the_plan_valid(tmp_path: Path) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    plan = tmp_path / "plan.json"
    code = cli.main([
        "plan", "--model", SMALL, "--machine", SN40L, "--concurrency", "8", "--context", "2048",
        "--mix", f"{SMALL}=0.7", "--mix", f"{MID}=0.3", "--reconfig-ms", "10", "-o", str(plan),
    ])  # fmt: skip
    assert code == 0
    side = json.loads((tmp_path / "plan.residency.json").read_text())
    assert side["ttft_with_switch_s"]["p99"] >= side["ttft_with_switch_s"]["mean"]
    schema = json.loads(Path("schemas/plan-v1.json").read_text())
    jsonschema.validate(json.loads(plan.read_text()), schema)


def test_reconfig_override_only_applies_to_dataflow_machines() -> None:
    r = residency.place([(SMALL, 0.7), (MID, 0.3)], H100, reconfig_s=0.010)
    assert r.mean_switch_s == 0.0
    assert "not applicable" in r.reconfig_note
