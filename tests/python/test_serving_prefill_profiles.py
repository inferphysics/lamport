"""Source isolation and fallback behaviour of the optional InferenceX replay."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from lamport import _core, public

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments/public_calibration/serving.py"
SPEC = importlib.util.spec_from_file_location("serving", SCRIPT)
assert SPEC and SPEC.loader
serving = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(serving)
INDEX = json.loads((ROOT / "calibrations/public/index.json").read_text(encoding="utf-8"))


def _point(run: int, attempt: int = 1) -> public.Point:
    return public.Point(
        id=f"r{run}-{attempt}",
        source=public.Source(
            f"https://github.com/example/project/actions/runs/{run}/attempts/{attempt}",
            "open-benchmark",
            "2026-01-01",
            "raw-file",
        ),
        engine="vllm",
        model="llama-3.1-70b",
        machine="h100x8-nvlink",
        tp=4,
        metric="ttft",
        statistic="median",
        value=0.1,
        concurrency=4,
        isl=922,
        osl=7373,
        weight_format="fp8",
    )


def test_no_target_run_can_train_even_on_another_attempt() -> None:
    target = replace(_point(1), metric="tpot", concurrency=32, osl=922)
    clean = _point(2)
    sample = [
        _point(1, 2),
        clean,
        replace(clean, concurrency=32),
        replace(clean, metric="tpot"),
        replace(clean, statistic="mean"),
        replace(clean, engine="sglang"),
        replace(clean, source=replace(clean.source, url="")),
    ]
    groups = serving.profile_groups(sample, [target])
    assert groups == {serving.profile_key(target): [clean]}


def test_profile_uses_replay_configuration_and_pools_tp() -> None:
    p = _point(2)
    assert serving.profile_key(p) == serving.profile_key(replace(p, tp=8, isl=7373))
    for other in (
        replace(p, machine="b200x8-nvlink"),
        replace(p, model="gpt-oss-120b"),
        replace(p, weight_format="nvfp4"),
        replace(p, kv_format="fp8"),
        replace(p, expert_format="mxfp4"),
        replace(p, engine_version="another-image"),
        replace(p, expert_parallel=True),
    ):
        assert serving.profile_key(p) != serving.profile_key(other)


@pytest.mark.parametrize("identified", [False, True])
def test_only_prefill_is_changed_and_only_if_identified(tmp_path: Path, identified: bool) -> None:
    samples = [_point(2), replace(_point(3), tp=8)]
    target = replace(_point(1), metric="tpot", concurrency=32, osl=922)
    estimate = public.Estimate("prefill", 0.3, 0.2, 0.4, 0.75, identified)
    original = ROOT / "calibrations/public/h100x8-nvlink.vllm.calib.yaml"
    before = original.read_bytes()
    with patch.object(public, "fit_points") as fit:
        fit.return_value.estimates = (estimate,)
        profiles = serving.fit_profiles(samples, [target], INDEX, tmp_path)
    assert fit.call_args.args[2] == samples
    assert fit.call_args.args[3] == ("prefill",)
    assert (
        fit.call_args.kwargs["fixed"]["t0"]
        == INDEX["h100x8-nvlink.vllm"]["ttft"]["serving_overhead_s"]
    )
    assert original.read_bytes() == before
    if not identified:
        assert not profiles
        assert not list(tmp_path.iterdir())
        return
    path = profiles[serving.profile_key(target)]
    assert path.parent == tmp_path
    got = json.loads(_core.load_calibration(str(path))[0])
    base = json.loads(_core.load_calibration(str(original))[0])
    assert got["efficiency"].pop("prefill")["value"] == 0.3
    for field in ("data_sha256", "environment"):
        assert got.pop(field) != base.pop(field)
    assert got == base


@pytest.mark.parametrize("machine", ("b200x8-nvlink", "mi355x8-xgmi"))
def test_native_fp4_calibration_keeps_shipped_layer(tmp_path: Path, machine: str) -> None:
    samples = [
        replace(_point(2), machine=machine, concurrency=4),
        replace(_point(3), machine=machine, concurrency=4),
    ]
    target = replace(_point(1), machine=machine, tp=8, metric="tpot", concurrency=32, osl=922)
    estimate = public.Estimate("prefill", 0.3, 0.2, 0.4, 0.75, True)
    original = ROOT / f"calibrations/public/{machine}.vllm.calib.yaml"
    before = original.read_bytes()
    base = json.loads(_core.load_calibration(str(original))[0])
    assert base.get("c0_s") is None
    with patch.object(public, "fit_points") as fit:
        fit.return_value.estimates = (estimate,)
        profiles = serving.fit_profiles(samples, [target], INDEX, tmp_path)
    fixed = fit.call_args.kwargs["fixed"]
    assert fixed["layer"] == base["overhead_layer_s"]["value"]
    assert "c0" not in fixed
    assert original.read_bytes() == before
    path = profiles[serving.profile_key(target)]
    got = json.loads(_core.load_calibration(str(path))[0])
    assert got["efficiency"].pop("prefill")["value"] == 0.3
    base["efficiency"].pop("prefill", None)
    for field in ("data_sha256", "environment"):
        assert got.pop(field) != base.pop(field)
    assert got == base


def test_no_matching_sources_keep_the_shipped_calibration(tmp_path: Path) -> None:
    with patch.object(public, "fit_points") as fit:
        assert not serving.fit_profiles([_point(2)], [_point(1)], INDEX, tmp_path)
    fit.assert_not_called()


def test_unrecognised_target_cannot_silently_overlap() -> None:
    run = _point(1)
    other = replace(run, source=replace(run.source, url="https://example.org/no-run-id"))
    with pytest.raises(ValueError, match="run URLs"):
        serving.profile_groups([run], [other])


def test_only_the_calibrated_replay_uses_a_matching_profile(tmp_path: Path) -> None:
    samples = [_point(1), replace(_point(2), engine_version="different")]
    targets = [replace(p, metric="tpot", concurrency=32, osl=922) for p in samples]
    values = {}
    for p in targets:
        values[p.id + "-ttft"] = replace(p, metric="ttft")
        values[p.id + "-tput"] = replace(p, metric="throughput")
    profile = tmp_path / "isolated.yaml"
    override = {serving.profile_key(targets[0]): profile}
    fake = {"ttft": 0.2, "tpot": 0.01, "tput_per_gpu": 20.0}
    with (
        patch.object(serving, "RESULTS", tmp_path),
        patch.object(serving, "replay", return_value=fake) as run,
    ):
        assert serving.report(targets, values, INDEX, 0, override) == 0
    shipped = ROOT / "calibrations/public/h100x8-nvlink.vllm.calib.yaml"
    assert [call.args[1] for call in run.call_args_list] == [profile, None, shipped, None]
    result = json.loads((tmp_path / "serving.json").read_text())
    assert len(result["rows"]) == 2
    assert result["prefill_profiles"] == 1
    assert result["skipped"] == {}
