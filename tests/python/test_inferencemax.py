"""Synthetic InferenceX rows. No network or downloaded result data required."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import patch

import pytest
from lamport import public

ROOT = Path(__file__).resolve().parents[2]
MACHINE = "mi355x8-xgmi"
QWEN = "Qwen3.5-397B-A17B"
R1 = "DeepSeek-R1-0528"


def _module(name: str) -> ModuleType:
    path = ROOT / "experiments" / "public_calibration" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetcher = _module("fetch_inferencemax")
evaluate = _module("evaluate")


def _row(**changes: Any) -> dict[str, Any]:
    return {
        "id": "1", "model": "qwen3.5", "hardware": "mi355x", "framework": "sglang",
        "precision": "bf16", "spec_method": "none", "offload_mode": "off",
        "disagg": False, "is_multinode": False, "benchmark_type": "single_turn",
        "decode_dp_attention": False, "decode_tp": 8, "decode_ep": 1, "num_decode_gpu": 8,
        "image": "synthetic", "date": "2026-05-19", "isl": 1024, "osl": 1024, "conc": 4,
        "run_url": fetcher.RUN + "26046398694/attempts/1",
        "metrics": {"mean_tpot": 0.1, "median_ttft": 0.2, "output_tput_per_gpu": 10},
        **changes,
    }  # fmt: skip


def test_same_run_different_workloads_share_holdout(tmp_path: Path) -> None:
    rows = [_row(), _row(id="2", isl=8192)]
    points = fetcher.select(QWEN, rows)
    corpus = tmp_path / "points.yaml"
    corpus.write_text(json.dumps({"points": points}), encoding="utf-8")
    loaded = public.load_corpus(corpus)
    assert len(loaded) == 6
    assert {p.source.url for p in loaded} == {rows[0]["run_url"]}
    assert {p.metric for p in loaded} == {"ttft", "tpot", "throughput"}
    assert {p.isl for p in loaded} == {922, 7373}
    assert {p.model for p in loaded} == {"qwen3.5-397b-a17b"}
    assert {(p.weight_format, p.kv_format) for p in loaded} == {("bf16", "bf16")}
    for point in loaded:
        assert point.notes.endswith("/reproduce?id=" + point.id.split("-")[1])
    # A stale or incomplete download must not overwrite a multi-model calibration.
    with patch.object(public, "write_calibration") as write:
        with pytest.raises(ValueError, match="two SGLang models"):
            evaluate.evaluate(MACHINE, loaded, [], "sglang")
        write.assert_not_called()


def test_stale_download_stops_before_the_first_refit(tmp_path: Path) -> None:
    # A pre-update MI355X snapshot has DeepSeek only. No other machine file should be touched.
    row = _row(model="dsr1", precision="fp8", run_url=fetcher.RUN + "26486957776/attempts/1")
    corpus = tmp_path / "stale.yaml"
    corpus.write_text(json.dumps({"points": fetcher.select(R1, [row])}), encoding="utf-8")
    loaded = public.load_corpus(corpus)
    assert len(loaded) == 3
    with (
        patch.object(public, "load_corpus", return_value=loaded),
        patch.object(evaluate, "SGLANG_SHIPPED", {MACHINE}),
        patch.object(evaluate, "evaluate") as refit,
    ):
        with pytest.raises(ValueError, match=r"mi355x8-xgmi.*fetch_inferencemax\.py"):
            evaluate.main()
        refit.assert_not_called()


def test_fp8_checkpoint_does_not_imply_fp8_kv() -> None:
    qwen = _row(precision="fp8", run_url=fetcher.RUN + "22208540106/attempts/2")
    r1 = _row(model="dsr1", precision="fp8", run_url=fetcher.RUN + "26486957776/attempts/1")
    for name, row, kv in (
        (QWEN, qwen, "bf16"),
        (R1, r1, "fp8"),
        (R1, dict(r1, framework="vllm"), "bf16"),
    ):
        pts = fetcher.select(name, [row])
        assert len(pts) == 3
        assert {(p["weight_format"], p["kv_format"]) for p in pts} == {("fp8", kv)}


@pytest.mark.parametrize(
    "change",
    [
        {"run_url": "https://example.org/other"},
        {"precision": "fp4"},
        {"precision": "fp8"},
        {"hardware": "mi300x"},
        {"framework": "vllm"},
        {"decode_ep": 8},
        {"decode_dp_attention": True},
        {"spec_method": "mtp"},
        {"disagg": True},
        {"num_decode_gpu": 4},
    ],
)
def test_qwen_requires_verified_launch(change: dict[str, Any]) -> None:
    assert fetcher.select(QWEN, [_row(**change)]) == []


@pytest.mark.parametrize("name", list(fetcher.MODELS))
def test_default_fetch_uses_the_shared_snapshot(name: str) -> None:
    with patch("urllib.request.urlopen") as request:
        request.return_value.__enter__.return_value.read.return_value = b"[]"
        assert fetcher.fetch(name) == []
        assert request.call_args.args[0].full_url == fetcher.API + name + "&date=2026-12-17"


@pytest.mark.parametrize(
    ("name", "model", "run", "weights", "kv"),
    [
        (QWEN, "qwen3.5", "25984518223/attempts/1", "bf16", "bf16"),
        (QWEN, "qwen3.5", "39261842343/attempts/1", "fp8", "bf16"),
        (R1, "dsr1", "41761449318/attempts/2", "fp8", "fp8"),
    ],
)
def test_mi325x_launch_formats(name: str, model: str, run: str, weights: str, kv: str) -> None:
    row = _row(hardware="mi325x", model=model, precision=weights, run_url=fetcher.RUN + run)
    points = fetcher.select(name, [row, dict(row, id="2", isl=8192)])
    assert len(points) == 6
    assert {p["machine"] for p in points} == {"mi325x8-xgmi"}
    assert {p["source"]["url"] for p in points} == {row["run_url"]}
    assert {(p["weight_format"], p["kv_format"]) for p in points} == {(weights, kv)}
    assert all(p["notes"].endswith("/reproduce?id=" + p["id"].split("-")[1]) for p in points)
    # A run belongs to one machine and a specific topology.
    for change in ({"hardware": "mi355x"}, {"decode_ep": 8}, {"decode_dp_attention": True}):
        assert fetcher.select(name, [dict(row, **change)]) == []


def test_mi325x_r1_requires_evidence_for_kv_format() -> None:
    row = _row(hardware="mi325x", model="dsr1", precision="fp8")
    assert fetcher.select(R1, [row]) == []  # MI355X launch
    row["run_url"] = fetcher.RUN + "39261842343/attempts/1"  # MI325X Qwen FP8
    assert fetcher.select(R1, [row]) == []
    row["run_url"] = "https://example.org/new"
    assert fetcher.select(R1, [row]) == []
    vllm = fetcher.select(R1, [dict(row, framework="vllm")])
    assert len(vllm) == 3
    assert {p["kv_format"] for p in vllm} == {"bf16"}


@pytest.mark.parametrize(
    ("name", "model", "run", "image", "precision", "tp"),
    [
        (QWEN, "qwen3.5", "28719974515/attempts/1", "v0.5.14-cu130", "bf16", 8),
        (QWEN, "qwen3.5", "28719983892/attempts/1", "v0.5.14-cu130", "fp8", 4),
        (R1, "dsr1", "23552373331/attempts/2", "v0.5.9-cu130", "fp8", 8),
    ],
)
def test_b200_cache_from_sglang_launch(
    name: str, model: str, run: str, image: str, precision: str, tp: int
) -> None:
    row = _row(
        hardware="b200",
        model=model,
        precision=precision,
        run_url=fetcher.RUN + run,
        image="lmsysorg/sglang:" + image,
        decode_tp=tp,
        num_decode_gpu=tp,
    )
    points = fetcher.select(name, [row, dict(row, id="2", conc=16)])
    assert len(points) == 6
    # Same launch stays one holdout, even though each measurement has its own log.
    assert {p["source"]["url"] for p in points} == {row["run_url"]}
    assert {p["kv_format"] for p in points} == {precision}
    assert {p["weight_format"] for p in points} == {precision}
    assert all(p["notes"].endswith("/reproduce?id=" + p["id"].split("-")[1]) for p in points)

    # Do not transfer cache evidence between images, attempts, or topologies.
    for changed in (
        dict(row, image="lmsysorg/sglang:future"),
        dict(row, run_url=row["run_url"] + "0"),
        dict(row, precision="fp4"),
        dict(row, decode_ep=tp),
        dict(row, num_decode_gpu=2, decode_tp=2),
    ):
        assert fetcher.select(name, [changed]) == []


def test_b200_r1_cache_correction_is_sglang_only() -> None:
    row = _row(hardware="b200", model="dsr1", precision="fp8", framework="trt")
    points = fetcher.select(R1, [row])
    assert len(points) == 3
    assert {p["kv_format"] for p in points} == {"bf16"}
