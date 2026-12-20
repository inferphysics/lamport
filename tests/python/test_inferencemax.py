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
    ("model", "record", "attempt", "image", "precision"),
    [
        ("Llama-3.3-70B-Instruct-FP8", "llama70b", "18924448230/attempts/2", None, "fp4"),
        ("Llama-3.3-70B-Instruct-FP8", "llama70b", "18924487526/attempts/3", "", "fp8"),
        ("Llama-3.3-70B-Instruct-FP8", "llama70b", "18924543242/attempts/2", "", "fp4"),
        ("gpt-oss-120b", "gptoss120b", "22411520603/attempts/2", "vllm/vllm-openai:v0.15.1", "fp4"),
        ("gpt-oss-120b", "gptoss120b", "26696226421/attempts/1", "vllm/vllm-openai:v0.22.0", "fp4"),
    ],
)
def test_b200_vllm_kv_matches_verified_launch(
    model: str, record: str, attempt: str, image: str | None, precision: str
) -> None:
    row = _row(
        model=record,
        hardware="b200",
        framework="vllm",
        precision=precision,
        image=image,
        run_url=fetcher.RUN + attempt,
    )
    result = fetcher.select(model, [row])
    assert len(result) == 3
    assert {p["kv_format"] for p in result} == {"fp8"}
    assert {p["source"]["url"] for p in result} == {row["run_url"]}
    assert {p["value"] for p in result} == {0.1, 0.2, 80}
    for change in (
        {"image": "unknown"},
        {"run_url": row["run_url"] + "0"},
        {"framework": "trt"},
        {"hardware": "h100"},
    ):
        control = fetcher.select(model, [row | change])
        assert len(control) == 3
        assert {p["kv_format"] for p in control} == {"bf16"}
        for field in ("id", "metric", "value", "weight_format"):
            assert [p[field] for p in result] == [p[field] for p in control]


@pytest.mark.parametrize(
    "attempt", ["18924448230/attempts/2", "18924487526/attempts/3", "18924543242/attempts/2"]
)
def test_mi355x_llama_mxfp4_uses_launcher_kv(attempt: str) -> None:
    row = _row(
        model="llama70b",
        hardware="mi355x",
        framework="vllm",
        precision="fp4",
        image="",
        run_url=fetcher.RUN + attempt,
    )
    name = "Llama-3.3-70B-Instruct-FP8"
    result = fetcher.select(name, [row])
    assert len(result) == 3
    assert {(p["weight_format"], p["kv_format"]) for p in result} == {("mxfp4", "fp8")}
    for edit in ({"run_url": row["run_url"] + "0"}, {"image": "unknown"}, {"framework": "trt"}):
        control = fetcher.select(name, [row | edit])
        assert len(control) == 3
        assert {p["kv_format"] for p in control} == {"bf16"}


def test_b200_gptoss_cache_override_does_not_apply_to_mi355x() -> None:
    row = _row(
        model="gptoss120b",
        hardware="mi355x",
        framework="vllm",
        precision="fp4",
        run_url=fetcher.RUN + "26696226421/attempts/1",
        image="vllm/vllm-openai:v0.22.0",
    )
    result = fetcher.select("gpt-oss-120b", [row])
    assert len(result) == 3
    assert {p["kv_format"] for p in result} == {"bf16"}
