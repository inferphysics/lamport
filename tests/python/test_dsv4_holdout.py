"""Synthetic local fixtures for the external DeepSeek-V4-Pro check."""

from __future__ import annotations

import hashlib
import json
import runpy
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from lamport import public

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "experiments" / "public_calibration" / "dsv4_holdout.py"
module = runpy.run_path(str(SCRIPT))
select = module["select"]
check_split = module["check_split"]
launches = module["LAUNCHES"]


def _fixture(job: Any) -> tuple[Any, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for isl in (1024, 8192):
        for c in job.concurrency:
            rows.append(
                {
                    "id": f"{len(rows):03d}",
                    "run_url": job.run,
                    "hardware": job.hardware,
                    "image": job.image,
                    "date": job.date,
                    "precision": job.label,
                    "model": "dsv4",
                    "framework": "sglang" if job.engine == "sglang" else "trt",
                    "benchmark_type": "single_turn",
                    "spec_method": "none",
                    "offload_mode": "off",
                    "disagg": False,
                    "is_multinode": False,
                    "decode_dp_attention": False,
                    "num_decode_gpu": job.tp,
                    "physical_chips": job.tp,
                    "decode_tp": job.tp,
                    "decode_ep": 1,
                    "isl": isl,
                    "osl": 1024,
                    "conc": c,
                    "metrics": {"mean_tpot": 0.02},
                }
            )
    cells = [[r["id"], r["isl"], r["conc"], 0.02] for r in rows]
    digest = hashlib.sha256(json.dumps(cells, separators=(",", ":")).encode()).hexdigest()
    return job._replace(digest=digest), rows


@pytest.mark.parametrize("launch", launches)
def test_round_trip(launch: Any, tmp_path: Path) -> None:
    job, rows = _fixture(launch)
    unrelated = [
        {**rows[0], k: v}
        for k, v in (
            ("spec_method", "mtp"),
            ("image", "other"),
            ("decode_dp_attention", True),
            ("decode_ep", 8),
            ("decode_pp", 2),
            ("framework", "vllm"),
            ("offload_mode", "cpu"),
        )
    ]
    points = select(list(reversed(rows)) + unrelated, job)
    path = tmp_path / "validation.yaml"
    path.write_text(json.dumps({"points": points}), encoding="utf-8")
    measured = public.load_corpus(path)
    assert len(measured) == 12
    assert {(p.isl, p.osl) for p in measured} == {(922, 922), (7373, 922)}
    assert {p.concurrency for p in measured} == set(job.concurrency)
    for p in measured:
        assert p.source.url == job.run and p.source.evidence == "raw-file"
        assert p.machine == job.machine and p.tp == job.tp and p.model == "deepseek-v4-pro"
        assert p.engine == job.engine and p.engine_version == job.image
        assert (p.metric, p.statistic, p.value) == ("tpot", "mean", 0.02)
        assert (p.weight_format, p.expert_format, p.kv_format) == ("fp8", "mxfp4", "fp8")
        assert not p.expert_parallel and not p.single_batch
        assert f"reproduce?id={p.id.removeprefix('imax-')}" in p.notes
    cap = {
        "mi355x": "max_running_requests=32",
        "h200": "max_running_requests=96",
        "b200": "max_batch_size=32",
    }
    assert cap[job.hardware] in measured[-1].notes


def test_grid_and_snapshot_drift() -> None:
    job, rows = _fixture(launches[0])
    for bad in (rows[:-1], rows + rows[:1], [*rows[:-1], rows[0]]):
        with pytest.raises(ValueError, match="grid"):
            select(bad, job)
    rows[0]["id"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        select(rows, job)
    rows[0]["id"] = "000"
    for value in (0, -1, float("nan"), float("inf"), None):
        rows[0]["metrics"]["mean_tpot"] = value
        with pytest.raises(ValueError, match="invalid mean TPOT"):
            select(rows, job)
    rows[0]["metrics"]["mean_tpot"] = 0.021
    with pytest.raises(ValueError, match="changed"):
        select(rows, job)


def test_separate_model_measurements_and_whole_workflows(tmp_path: Path) -> None:
    job, rows = _fixture(launches[0])
    path = tmp_path / "validation.yaml"
    path.write_text(json.dumps({"points": select(rows, job)}), encoding="utf-8")
    p = public.load_corpus(path)[0]
    other = replace(p, model="deepseek-v3", source=replace(p.source, url="https://example.org/1"))
    check_split([other], set())
    retry = replace(p.source, url=job.run.split("/attempts/")[0] + "/attempts/9")
    for overlap in (replace(other, model=p.model), replace(other, source=retry)):
        with pytest.raises(ValueError, match="overlap"):
            check_split([overlap], set())
    with pytest.raises(ValueError, match="overlap"):
        check_split([other], {p.id})
