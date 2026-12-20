"""Several models on one machine: placement rule, whole-mix sizing and the commands."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest
from lamport import cli, disagg, machine, residency

SN40L = "machines/sn40l-8.yaml"
H100 = "machines/h100x8-nvlink.yaml"
SMALL = "models/llama-3.1-8b"
MID = "models/llama-3.1-70b"
BIG = "models/llama-3.1-405b"
WORKLOAD = "workloads/azure-conv-2023.yaml"


def test_parse_mix_normalises() -> None:
    assert residency.parse_mix([f"{SMALL}=3", f"{MID}=1"]) == [(SMALL, 0.75), (MID, 0.25)]


@pytest.mark.parametrize("bad", ["a", "=1", "a=0", "a=-1", "a=x", "a=nan", "a=inf"])
def test_parse_mix_rejects(bad: str) -> None:
    with pytest.raises(ValueError):
        residency.parse_mix([bad])


def test_parse_mix_rejects_repeated_model() -> None:
    with pytest.raises(ValueError, match="twice"):
        residency.parse_mix([f"{SMALL}=1", f"{SMALL}=1"])


def test_machine_without_a_residency_rule_is_refused() -> None:
    with pytest.raises(ValueError, match=r"no device\.multi_model"):
        residency.multi_model(H100)


def test_sn40l_rule_comes_from_the_machine_file() -> None:
    mm = residency.multi_model(SN40L)
    assert (mm["hot_tier"], mm["store_tier"]) == ("hbm", "ddr")
    assert "2405.07518" in mm["source"]


def test_hot_copy_bars_weights_and_kv_from_the_store_tier() -> None:
    with residency.hot_machine(SN40L) as hot:
        doc = machine.load(hot).data
    ddr = next(t for t in doc["device"]["tiers"] if t["name"] == "ddr")
    assert ddr["uses"] == ["scratch"]
    # the original is untouched
    orig = next(t for t in machine.load(SN40L).data["device"]["tiers"] if t["name"] == "ddr")
    assert "weights" in orig["uses"]


@pytest.fixture(scope="module")
def sized() -> residency.MixResult:
    return residency.size_mix(
        [(SMALL, 0.7), (MID, 0.3)], SN40L, WORKLOAD, ttft_target_s=2.0, tpot_target_s=0.05,
        reconfig_s=0.010, focus=SMALL,
    )  # fmt: skip


def test_the_mix_is_sized_as_a_whole(sized: residency.MixResult) -> None:
    """The machine's time is shared: the mix sustains far less than the small model alone."""
    small = next(m for m in sized.models if m.model == SMALL)
    assert sized.requests_per_s < 0.2 * small.alone_rate
    assert sum(m.rho for m in sized.models if m.runs) == pytest.approx(sized.rho)
    assert 0.0 < sized.rho < 1.0
    # each model needs its share of the total rate over what its pools sustain *after* paying
    # the wait for the server, which is below what it sustains with the machine to itself
    for m in sized.models:
        assert m.sustained_rate < m.alone_rate
        assert m.rho == pytest.approx(m.share * sized.requests_per_s / m.sustained_rate, rel=0.01)


def test_targets_are_reported_as_given_and_met(sized: residency.MixResult) -> None:
    assert sized.targets["ttft_s"] == 2.0
    assert sized.targets["tpot_s"] == 0.05
    assert all(m.meets_targets for m in sized.models if m.runs)
    assert all(m.ttft_s is not None and m.ttft_s <= 2.0 + 1e-6 for m in sized.models if m.runs)


def test_switching_costs_come_out_of_the_models_ttft(sized: residency.MixResult) -> None:
    assert sized.switch_s == pytest.approx(sum(m.switch_in_s for m in sized.models if m.runs))
    assert all(m.server_wait_s > 0 for m in sized.models if m.runs)
    # the 70B copies more weights, so switching to it takes longer
    small = next(m for m in sized.models if m.model == SMALL)
    mid = next(m for m in sized.models if m.model == MID)
    assert mid.switch_in_s > small.switch_in_s > 0.010


def test_footprints_come_from_the_plans_not_an_even_split(sized: residency.MixResult) -> None:
    """70B in bf16 is ~141 GB; on 4 devices it is not 141/8 per device."""
    mid = next(m for m in sized.models if m.model == MID)
    even = 70.55e9 * 2 / 8
    assert mid.weight_bytes_per_device != pytest.approx(even, rel=0.05)
    assert mid.weight_bytes_per_device < 57.6e9  # fits the hot tier


def test_a_model_that_does_not_fit_is_reported_with_the_reason() -> None:
    r = residency.size_mix(
        [(SMALL, 0.5), (BIG, 0.5)], SN40L, WORKLOAD, ttft_target_s=2.0, tpot_target_s=0.05,
    )  # fmt: skip
    big = next(m for m in r.models if m.model == BIG)
    assert not big.runs and "hbm" in big.reason
    assert any("does not run" in n for n in r.notes)
    small = next(m for m in r.models if m.model == SMALL)
    assert small.share == pytest.approx(1.0)  # the machine only sees the shares that run
    assert small.requested_share == 0.5
    assert r.requests_per_s == pytest.approx(small.alone_rate)


def test_the_sized_model_not_running_is_an_error() -> None:
    with pytest.raises(ValueError, match="does not run"):
        residency.size_mix([(SMALL, 0.5), (BIG, 0.5)], SN40L, WORKLOAD, ttft_target_s=2.0,
                           tpot_target_s=0.05, focus=BIG)  # fmt: skip
    with pytest.raises(ValueError, match="one of the --mix"):
        residency.size_mix([(SMALL, 1.0)], SN40L, WORKLOAD, ttft_target_s=2.0,
                           tpot_target_s=0.05, focus=BIG)  # fmt: skip


def test_without_reconfig_it_is_costed_as_free_and_says_so() -> None:
    r = residency.size_mix([(SMALL, 0.7), (MID, 0.3)], SN40L, WORKLOAD, ttft_target_s=2.0,
                           tpot_target_s=0.05)  # fmt: skip
    assert "missing" in r.reconfig_note
    assert r.switch_s > 0  # the weights still have to be copied


def test_json_carries_the_verdicts(sized: residency.MixResult) -> None:
    doc = sized.to_json()
    assert doc["schema"] == "mix-sizing-v1"
    assert {m["model"] for m in doc["models"]} == {SMALL, MID}
    assert all("runs" in m and "reason" in m for m in doc["models"])


def test_sizer_keeps_the_target_apart_from_the_charge() -> None:
    sz = disagg.Sizer(SMALL, SN40L, WORKLOAD, ttft_target_s=2.0, tpot_target_s=0.05)
    base = disagg.report(sz.run())
    assert "targets: TTFT 2000 ms" in base and "less" not in base
    sz.ttft_charge = 0.4
    assert sz.ttft == 2.0 and sz.ttft_budget == pytest.approx(1.6)
    out = sz.run()
    assert out["targets"]["ttft_s"] == 2.0 and out["targets"]["ttft_charge_s"] == 0.4
    assert "less 400 ms" in disagg.report(out)


def _pd(*extra: str) -> list[str]:
    return ["pd", "--model", SMALL, "--machine", SN40L, "--workload", WORKLOAD,
            "--ttft-target-ms", "2000", "--tpot-target-ms", "50", *extra]  # fmt: skip


def test_pd_mix_writes_the_sizing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "mix.json"
    code = cli.main(_pd("--mix", f"{SMALL}=0.7", "--mix", f"{MID}=0.3", "--reconfig-ms", "10",
                        "-o", str(out)))  # fmt: skip
    assert code == 0
    doc = json.loads(out.read_text())
    assert doc["schema"] == "mix-sizing-v1" and doc["requests_per_s"] > 0
    text = capsys.readouterr().out
    assert "targets (as given): TTFT 2000 ms" in text and "assumed" in text


@pytest.mark.parametrize(
    "flag",
    [
        ["--tail"],
        ["--simulate", "100"],
        ["--engine", "vllm"],
        ["--deployment", "d.json"],
        ["--target-rps", "5"],
        ["--decode-machine", H100, "--link-bytes-per-s", "50GB/s"],
    ],
)
def test_pd_mix_refuses_what_it_cannot_honour(
    flag: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(_pd("--mix", f"{SMALL}=1", *flag)) == 2
    assert "--mix does not combine with" in capsys.readouterr().err


def test_pd_mix_needs_the_model_in_the_mix(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(_pd("--mix", f"{MID}=1")) == 2
    assert "must be one of the --mix models" in capsys.readouterr().err


def test_pd_mix_refuses_a_machine_without_the_rule(capsys: pytest.CaptureFixture[str]) -> None:
    code = cli.main(["pd", "--model", SMALL, "--machine", H100, "--workload", WORKLOAD,
                     "--ttft-target-ms", "2000", "--mix", f"{SMALL}=1"])  # fmt: skip
    assert code == 2
    assert "no device.multi_model" in capsys.readouterr().err


def test_plan_mix_reports_each_model_and_leaves_the_plan_valid(tmp_path: Path) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    plan = tmp_path / "plan.json"
    code = cli.main([
        "plan", "--model", SMALL, "--machine", SN40L, "--concurrency", "8", "--context", "2048",
        "--mix", f"{SMALL}=0.7", "--mix", f"{MID}=0.3", "--reconfig-ms", "10", "-o", str(plan),
    ])  # fmt: skip
    assert code == 0
    side = json.loads((tmp_path / "plan.mix.json").read_text())
    rows = {r["model"]: r for r in side["models"]}
    assert rows[MID]["switch_in_s"] > rows[SMALL]["switch_in_s"] > 0.010
    assert all(r["ttft_cold_s"] > r["ttft_unloaded_s"] for r in rows.values())
    schema = json.loads(Path("schemas/plan-v1.json").read_text())
    jsonschema.validate(json.loads(plan.read_text()), schema)


def _leftovers() -> set[str]:
    return {p.name for p in Path(tempfile.gettempdir()).glob("lamport-hot-*")}


def test_no_hot_copy_is_left_behind() -> None:
    before = _leftovers()
    residency.size_mix([(SMALL, 1.0)], SN40L, WORKLOAD, ttft_target_s=2.0, tpot_target_s=0.05)
    residency.plan_mix([(SMALL, 1.0)], SN40L, {"concurrency": 8, "context": 2048, "mode": "hal"})
    with pytest.raises(ValueError, match=r"does not run"):
        residency.size_mix(
            [(SMALL, 0.5), (BIG, 0.5)], SN40L, WORKLOAD, ttft_target_s=2.0, tpot_target_s=0.05,
            focus=BIG,
        )  # fmt: skip
    assert _leftovers() <= before


def test_output_names_the_machine_given_not_the_hot_copy(tmp_path: Path) -> None:
    res = residency.size_mix(
        [(SMALL, 1.0)], SN40L, WORKLOAD, ttft_target_s=2.0, tpot_target_s=0.05
    )  # fmt: skip
    assert res.machine_path == SN40L
    assert res.machine_sha256 == machine.load(SN40L).sha256
    assert "lamport-hot" not in json.dumps(res.to_json())
    plan = tmp_path / "plan.json"
    code = cli.main([
        "plan", "--model", SMALL, "--machine", SN40L, "--concurrency", "8", "--context", "2048",
        "--mix", f"{SMALL}=1", "-o", str(plan),
    ])  # fmt: skip
    assert code == 0
    side = json.loads((tmp_path / "plan.mix.json").read_text())
    assert side["machine"] == {"path": SN40L, "sha256": machine.load(SN40L).sha256}
    assert "lamport-hot" not in json.dumps(side)


def test_pd_json_always_has_a_ttft_charge(tmp_path: Path) -> None:
    out = tmp_path / "pd.json"
    assert cli.main(_pd("-o", str(out))) == 0
    assert json.loads(out.read_text())["targets"]["ttft_charge_s"] == 0
