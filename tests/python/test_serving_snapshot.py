"""Old downloads, profile invalidation and the boundary between fit and replay."""

from __future__ import annotations

import copy
import importlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

import pytest
from lamport import public

EXPERIMENT = Path(__file__).resolve().parents[2] / "experiments/public_calibration"
DEVICE = "b200x8-nvlink"
KEY = DEVICE + ".vllm"


@pytest.fixture(scope="module")
def data() -> ModuleType:
    with patch.object(sys, "path", [str(EXPERIMENT), *sys.path]):
        return importlib.import_module("serving_data")


def sample() -> public.Point:
    return public.Point(
        id="probe",
        source=public.Source(
            "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/18924448230/attempts/2",
            "open-benchmark",
            "2025-10-29",
            "raw-file",
        ),
        machine=DEVICE,
        model="llama-3.1-70b",
        tp=2,
        engine="vllm",
        weight_format="nvfp4",
        kv_format="bf16",
        statistic="mean",
        metric="tpot",
        value=0.005,
        concurrency=4,
        isl=922,
        osl=922,
    )


def test_normalization_only_restores_documented_kv(data: ModuleType) -> None:
    p = sample()
    amd = replace(p, machine="mi355x8-xgmi", weight_format="mxfp4")
    expert = replace(
        p,
        model="gpt-oss-120b",
        weight_format="bf16",
        expert_format="mxfp4",
        source=replace(p.source, url=p.source.url.replace("18924448230", "22411520603")),
        engine_version="vllm/vllm-openai:v0.15.1",
    )
    original = [
        p,
        amd,
        expert,
        replace(p, weight_format="fp8"),
        replace(p, metric="ttft", statistic="median", concurrency=256, id="other", value=99.0),
    ]
    expected = [replace(point, kv_format="fp8") for point in original]
    assert data.normalize_formats(original) == expected == data.normalize_formats(expected)
    assert all(point.kv_format == "bf16" for point in original)
    other = [
        replace(p, source=replace(p.source, url=p.source.url[:-1] + "1")),
        replace(p, source=replace(p.source, kind="third-party")),
        replace(p, source=replace(p.source, evidence="snippet")),
        replace(p, engine="sglang"),
        replace(p, engine_version="unknown"),
        replace(p, model="other"),
        replace(p, machine="h100x8-nvlink"),
        replace(p, weight_format="bf16"),
        replace(p, expert_format="mxfp4"),
        replace(amd, weight_format="nvfp4"),
        replace(expert, machine=amd.machine),
        replace(expert, engine_version="vllm/vllm-openai:v0.99.0"),
        replace(expert, expert_format=None),
    ]
    assert data.normalize_formats(other) == other


def frozen(data: ModuleType, rows: list[public.Point]) -> tuple[dict[str, Any], dict[str, Any]]:
    plain = {KEY: {"points": 2, "ttft": {"serving_overhead_s": 0.02}}}
    profile = {"training_sha256": public.corpus_sha256(rows), "shared": {"t0": 0.01}}
    return plain, data.assemble(copy.deepcopy(plain), [(DEVICE, profile)])


def test_keep_profile_only_for_the_same_training_split(data: ModuleType) -> None:
    p = sample()
    t = replace(p, metric="ttft", statistic="median", id="prompt")
    plain, old = frozen(data, [p, t])
    before = copy.deepcopy(old)
    excluded = [
        replace(t, concurrency=32),
        replace(p, metric="throughput"),
        replace(p, source=replace(p.source, date="2026-12-13")),
    ]
    assert data.retain_profiles(copy.deepcopy(plain), old, [t, p, *excluded]) == before
    for points in (
        [],
        [p],
        [p, replace(t, value=0.3)],
        [t, replace(p, tp=4)],
        [p, replace(t, source=replace(t.source, url="other"))],
    ):
        assert data.retain_profiles(copy.deepcopy(plain), old, points) == plain
    assert data.retain_profiles(copy.deepcopy(plain), {}, [p, t]) == plain
    assert old == before


@pytest.mark.parametrize("change", ["point", "overhead", "missing_digest", "broken_t0"])
def test_inconsistent_profiles_do_not_survive(data: ModuleType, change: str) -> None:
    p = sample()
    plain, old = frozen(data, [p])
    if change == "point":
        plain[KEY]["points"] += 1
    elif change == "overhead":
        plain[KEY]["ttft"]["serving_overhead_s"] *= 2
    elif change == "missing_digest":
        old[KEY]["serving_profile"].pop("training_sha256")
    else:
        old[KEY]["ttft"]["serving_overhead_s"] = 0.5
    assert data.retain_profiles(copy.deepcopy(plain), old, [p]) == plain


def test_partial_fit_drops_the_other_device_profile(data: ModuleType, tmp_path: Path) -> None:
    p = sample()
    plain, old = frozen(data, [p])
    another = "h100x8-nvlink"
    key = another + ".vllm"
    old[key] = copy.deepcopy(old[KEY])
    index = tmp_path / "calibrations/public/index.json"
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps(old), encoding="utf-8")
    out = tmp_path / "new.json"
    with patch.object(sys, "path", [str(EXPERIMENT), *sys.path]):
        fit = importlib.import_module("fit_serving")
    with (
        patch.object(fit.serving, "ROOT", tmp_path),
        patch.object(fit.public, "load_corpus", return_value=[p]),
        patch.object(sys, "argv", ["fit_serving.py", "--output", str(out)]),
    ):
        fit.main()
    assert json.loads(index.read_bytes()) == old
    assert json.loads(out.read_bytes()) == plain | {key: plain[KEY]}


def test_planner_keeps_the_point_fit_host_delay(data: ModuleType) -> None:
    plain, old = frozen(data, [sample()])
    assert public.point_overhead_s(plain[KEY]) == public.point_overhead_s(old[KEY]) == 0.02
    assert old[KEY]["ttft"]["serving_overhead_s"] == 0.01
    for entry in (plain[KEY], old[KEY]):
        entry["held_out_run"] = 0.05
        entry["ttft"].update(prefill_shipped=True, held_out_run=0.07)
        text = public.Resolved(Path("unused"), DEVICE, "vllm", entry).describe()
        assert "about 20 ms" in text


@pytest.mark.parametrize("existing_index", [True, False])
def test_vllm_only_isolated_refit(data: ModuleType, tmp_path: Path, existing_index: bool) -> None:
    with patch.object(sys, "path", [str(EXPERIMENT), *sys.path]):
        ev = importlib.import_module("evaluate")
    public_dir = tmp_path / "calibrations/public"
    public_dir.mkdir(parents=True)
    path = public_dir / "index.json"
    keep = {"other.sglang": {"points": 11}}
    if existing_index:
        path.write_text(json.dumps(keep | {"lost.vllm": {"points": 1}}), encoding="utf-8")
    results = tmp_path / "results"
    results.mkdir()
    summary = results / "summary_sglang.json"
    summary.write_bytes(b"[]\n")
    sglang = public_dir / "other.sglang.calib.yaml"
    sglang.write_bytes(b"keep\n")
    original = sample()
    exclude = [
        replace(original, engine="sglang"),
        replace(original, metric="throughput"),
        replace(original, metric="ttft", statistic="median", concurrency=32),
        replace(original, source=replace(original.source, date="2026-12-13")),
    ]
    row = {
        "machine": DEVICE,
        "engine": "vllm",
        "points": 1,
        "sources": 1,
        "leave_one_source_out": {"median_abs": 0.1},
        "leave_one_model_out": {},
        "uncalibrated": {"median_abs": 0.2},
        "external": {},
        "ttft": {},
    }
    with (
        patch.object(ev, "ROOT", tmp_path),
        patch.object(ev, "RESULTS", results),
        patch.object(ev, "MACHINES", (DEVICE,)),
        patch.object(public, "load_corpus", side_effect=[[original, *exclude], [], []]) as load,
        patch.object(ev, "evaluate", return_value=row) as fit,
        patch.object(ev, "_print_tables"),
    ):
        assert ev.main(vllm_only=True) == 0
    assert [c.args[0].name for c in load.call_args_list] == [
        "inferencemax.yaml",
        "nim.yaml",
        "amd.yaml",
    ]
    fit.assert_called_once_with(DEVICE, data.normalize_formats([original]), [], "vllm")
    entries = json.loads(path.read_bytes())
    assert entries.pop(KEY)["points"] == 1
    assert entries == (keep if existing_index else {})
    assert json.loads((results / "summary.json").read_bytes()) == [row]
    assert summary.read_bytes() == b"[]\n"
    assert sglang.read_bytes() == b"keep\n"


@pytest.mark.parametrize(
    "attempt",
    ["18924448230/attempts/2", "18924487526/attempts/3", "18924543242/attempts/2"],
)
@pytest.mark.parametrize(
    ("machine", "weight"),
    [(DEVICE, "nvfp4"), (DEVICE, "fp8"), ("mi355x8-xgmi", "mxfp4")],
)
def test_verified_llama_cache(data: ModuleType, attempt: str, machine: str, weight: str) -> None:
    base = sample()
    url = base.source.url.rsplit("/runs/", 1)[0] + "/runs/" + attempt
    p = replace(base, machine=machine, weight_format=weight, source=replace(base.source, url=url))
    other = [
        replace(p, source=replace(p.source, url=url + "0")),
        replace(p, engine_version="unknown"),
        replace(p, machine="h100x8-nvlink"),
        replace(p, engine="trtllm"),
        replace(p, expert_format="mxfp4"),
    ]
    assert data.normalize_formats([p, *other]) == [replace(p, kv_format="fp8"), *other]


@pytest.mark.parametrize(
    ("attempt", "image"),
    [
        ("22411520603/attempts/2", "vllm/vllm-openai:v0.15.1"),
        ("26696226421/attempts/1", "vllm/vllm-openai:v0.22.0"),
    ],
)
def test_gpt_oss_snapshot_equivalence(data: ModuleType, attempt: str, image: str) -> None:
    base = sample()
    url = base.source.url.rsplit("/runs/", 1)[0] + "/runs/" + attempt
    old = replace(
        base,
        source=replace(base.source, url=url),
        model="gpt-oss-120b",
        weight_format="bf16",
        expert_format="mxfp4",
        engine_version=image,
    )
    current = replace(old, kv_format="fp8")
    assert data.normalize_formats([old, current]) == [current, current]
    other = [
        replace(old, engine_version="unknown"),
        replace(old, source=replace(old.source, url=url + "0")),
        replace(old, machine="mi355x8-xgmi"),
        replace(old, engine="trtllm"),
        replace(old, expert_format=None),
    ]
    assert data.normalize_formats(other) == other
