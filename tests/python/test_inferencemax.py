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


def test_h100_stale_download_stops_even_with_two_committed_models() -> None:
    # The committed sources support two models by themselves. The old snapshot is
    # missing both Qwen3.5 sweeps and would silently report a different experiment.
    committed = public.load_corpus(evaluate.CORPUS / "sglang.yaml")
    with (
        patch.object(public, "load_corpus", side_effect=[[], committed, []]),
        patch.object(evaluate, "SGLANG_SHIPPED", set()),
        patch.object(evaluate, "TRTLLM_SHIPPED", set()),
        patch.object(evaluate, "evaluate") as refit,
    ):
        with pytest.raises(ValueError, match=r"H100 SGLang.*fetch_inferencemax\.py"):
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


def _h100(**changes: Any) -> dict[str, Any]:
    return (
        _row(
            hardware="h100",
            precision="fp8",
            run_url=fetcher.RUN + "28719988201/attempts/1",
            image="lmsysorg/sglang:v0.5.14-cu130",
            conc=16,
            decode_ep=8,
            num_decode_gpu=64,
        )
        | changes
    )


def test_h100_ep_shares_tp_ranks_and_the_run_fold(tmp_path: Path) -> None:
    short = _h100()
    long = _h100(id="3", run_url=fetcher.RUN + "34776525730/attempts/1", isl=8192)
    rows = [short, _h100(id="2", conc=8, decode_ep=1, num_decode_gpu=8), long]
    points = fetcher.select(QWEN, rows)
    assert len(points) == 9
    assert all(p["notes"].endswith("kv_cache_dtype=fp8_e4m3") for p in points)
    assert short["num_decode_gpu"] == 64
    path = tmp_path / "points.yaml"
    path.write_text(json.dumps({"points": points}), encoding="utf-8")
    pts = public.load_corpus(path)
    assert {(p.tp, p.weight_format, p.kv_format) for p in pts} == {(8, "fp8", "fp8")}
    assert {p.value for p in pts if p.metric == "throughput"} == {80}
    assert {(p.source.url, p.expert_parallel, p.isl) for p in pts} == {
        (short["run_url"], True, 922),
        (short["run_url"], False, 922),
        (long["run_url"], True, 7373),
    }
    assert fetcher.select(QWEN, [_h100(num_decode_gpu=8)]) == fetcher.select(QWEN, [short])


@pytest.mark.parametrize(
    "change",
    [
        {"run_url": "https://example.org/different"},
        {"image": "another-image"},
        {"isl": 8192},
        {"osl": 512},
        {"decode_tp": 4},
        {"decode_ep": 4},
        {"decode_ep": 1, "conc": 8},
        {"conc": 8},
        {"num_decode_gpu": 16},
        {"decode_pp": 2},
        {"decode_pcp_size": 2},
        {"decode_dp_attention": True},
        {"is_multinode": True},
        {"offload_mode": "cpu"},
        {"spec_method": "mtp"},
    ],
)
def test_h100_ep_does_not_relax_other_filters(change: dict[str, Any]) -> None:
    assert fetcher.select(QWEN, [_h100(**change)]) == []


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


@pytest.mark.parametrize("run", ["22411520603/attempts/2", "26696226421/attempts/1"])
def test_b200_vllm_gpt_oss_logged_fp8_kv(run: str) -> None:
    row = _row(
        model="gptoss120b",
        hardware="b200",
        framework="vllm",
        precision="fp4",
        decode_tp=1,
        decode_ep=1,
        num_decode_gpu=1,
        run_url=fetcher.RUN + run,
    )
    points = fetcher.select("gpt-oss-120b", [row])
    assert len(points) == 3
    assert {
        (p["machine"], p["weight_format"], p["expert_format"], p["kv_format"]) for p in points
    } == {("b200x8-nvlink", "bf16", "mxfp4", "fp8")}


def test_b200_vllm_gpt_oss_kv_requires_launch_evidence() -> None:
    row = _row(
        model="gptoss120b",
        hardware="b200",
        framework="vllm",
        precision="fp4",
        decode_tp=1,
        decode_ep=1,
        num_decode_gpu=1,
        run_url=fetcher.RUN + "26696226421/attempts/1",
    )
    for change in (
        {"run_url": "https://example.org/new"},
        {"hardware": "h200"},
        {"framework": "sglang"},
        {"hardware": "mi325x"},
    ):
        points = fetcher.select("gpt-oss-120b", [dict(row, **change)])
        assert len(points) == 3
        assert {p["kv_format"] for p in points} == {"bf16"}


@pytest.mark.parametrize(
    ("name", "model", "hardware", "precision", "run", "weights", "experts", "kv"),
    [
        ("Llama-3.3-70B-Instruct-FP8", "llama70b", "b200", "fp8",
         "18924448230/attempts/2", "fp8", "", "fp8"),
        ("Llama-3.3-70B-Instruct-FP8", "llama70b", "b200", "fp4",
         "18924448230/attempts/2", "nvfp4", "", "fp8"),
        ("gpt-oss-120b", "gptoss120b", "b200", "fp4",
         "26016885799/attempts/1", "bf16", "mxfp4", "fp8"),
        ("gpt-oss-120b", "gptoss120b", "h200", "fp4",
         "26016892349/attempts/3", "bf16", "mxfp4", "bf16"),
    ],
)  # fmt: skip
def test_trtllm_verified_launch_formats(
    name: str,
    model: str,
    hardware: str,
    precision: str,
    run: str,
    weights: str,
    experts: str,
    kv: str,
) -> None:
    row = _row(
        framework="trt",
        model=model,
        hardware=hardware,
        precision=precision,
        run_url=fetcher.RUN + run,
    )
    points = fetcher.select(name, [row])
    assert len(points) == 3
    assert {p["engine"] for p in points} == {"trtllm"}
    assert {(p["weight_format"], p.get("expert_format", ""), p["kv_format"]) for p in points} == {
        (weights, experts, kv)
    }
    assert all(p["notes"].endswith("/reproduce?id=1") for p in points)
    assert fetcher.select(name, [dict(row, run_url="https://example.org/new")]) == []


def test_trtllm_requires_two_models(tmp_path: Path) -> None:
    row = _row(
        framework="trt",
        model="llama70b",
        hardware="b200",
        precision="fp8",
        run_url=fetcher.RUN + "18924448230/attempts/2",
    )
    corpus = tmp_path / "trtllm.yaml"
    corpus.write_text(
        json.dumps({"points": fetcher.select("Llama-3.3-70B-Instruct-FP8", [row])}),
        encoding="utf-8",
    )
    loaded = public.load_corpus(corpus)
    with patch.object(public, "write_calibration") as write:
        with pytest.raises(ValueError, match="two TensorRT-LLM models"):
            evaluate.evaluate("b200x8-nvlink", loaded, [], "trtllm")
        write.assert_not_called()


@pytest.mark.parametrize(
    ("hardware", "machine", "run", "weights", "kv", "kv_cache_dtype"),
    [
        ("b200", "b200x8-nvlink", "22212686855/attempts/1", "bf16", "bf16", "auto"),
        ("b200", "b200x8-nvlink", "28719974515/attempts/1", "bf16", "bf16", "auto"),
        ("b200", "b200x8-nvlink", "28719983892/attempts/1", "fp8", "fp8", "fp8_e4m3"),
        ("b200", "b200x8-nvlink", "35317697106/attempts/1", "fp8", "fp8", "fp8_e4m3"),
        ("mi300x", "mi300x8-xgmi", "22563547257/attempts/1", "bf16", "bf16", "auto"),
        ("mi300x", "mi300x8-xgmi", "22589203044/attempts/1", "fp8", "bf16", "auto"),
        ("mi300x", "mi300x8-xgmi", "25984517560/attempts/4", "fp8", "bf16", "auto"),
        ("mi300x", "mi300x8-xgmi", "26008642156/attempts/1", "bf16", "bf16", "auto"),
    ],
)
def test_b200_and_mi300x_qwen_launches_record_provenance(
    hardware: str, machine: str, run: str, weights: str, kv: str, kv_cache_dtype: str
) -> None:
    row = _row(hardware=hardware, model="qwen3.5", precision=weights,
               run_url=fetcher.RUN + run, image="lmsysorg/sglang:test",
               date="2026-09-18")  # fmt: skip
    points = fetcher.select(QWEN, [row, dict(row, id="2", isl=8192)])
    assert len(points) == 6
    assert {p["machine"] for p in points} == {machine}
    assert {p["source"]["url"] for p in points} == {row["run_url"]}
    assert {p["engine_version"] for p in points} == {"lmsysorg/sglang:test"}
    assert {p["tp"] for p in points} == {8}
    assert {(p["weight_format"], p["kv_format"]) for p in points} == {(weights, kv)}
    for point in points:
        assert point["notes"].endswith(
            f"/reproduce?id={point['id'].split('-')[1]}; kv_cache_dtype={kv_cache_dtype}"
        )


def test_b200_mi300x_qwen_needs_verified_launch_and_precision() -> None:
    row = _row(hardware="b200", model="qwen3.5", precision="fp8",
               run_url=fetcher.RUN + "35317697106/attempts/1")  # fmt: skip
    assert len(fetcher.select(QWEN, [row])) == 3
    assert fetcher.select(QWEN, [dict(row, precision="bf16")]) == []
    assert fetcher.select(QWEN, [dict(row, run_url=fetcher.RUN + "35317727048/attempts/1")]) == []
    assert fetcher.select(QWEN, [dict(row, spec_method="mtp")]) == []
    assert fetcher.select(QWEN, [dict(row, decode_ep=4, num_decode_gpu=16)]) == []


def test_b200_mi300x_non_qwen_sglang_keeps_generic_selection() -> None:
    row = _row(hardware="b200", model="dsr1", precision="fp8",
               run_url=fetcher.RUN + "99999999999/attempts/1")  # fmt: skip
    points = fetcher.select(R1, [row])
    assert len(points) == 3
    assert {(p["weight_format"], p["kv_format"]) for p in points} == {("fp8", "bf16")}
    assert all("kv_cache_dtype" not in p["notes"] for p in points)
    qwen = _row(hardware="b200", model="qwen3.5", precision="bf16",
                run_url=fetcher.RUN + "22212686855/attempts/1")  # fmt: skip
    assert len(fetcher.select(QWEN, [qwen])) == 3


@pytest.mark.parametrize(
    ("run", "weights", "experts", "kv", "kv_cache_dtype"),
    [
        ("29333759620/attempts/1", "mxfp4", None, "bf16", "auto"),
        ("36507377618/attempts/1", "fp8", "mxfp4", "fp8", "fp8_e4m3"),
    ],
)
def test_mi355x_mxfp4_qwen_launches_record_physical_formats(
    tmp_path: Path,
    run: str,
    weights: str,
    experts: str | None,
    kv: str,
    kv_cache_dtype: str,
) -> None:
    row = _row(precision="fp4", decode_tp=4, num_decode_gpu=4,
               run_url=fetcher.RUN + run, image="lmsysorg/sglang-rocm:test",
               date="2026-09-29")  # fmt: skip
    rows = [row, dict(row, id="2", decode_tp=2, num_decode_gpu=2)]
    points = fetcher.select(QWEN, rows)
    assert len(points) == 6
    assert {p["machine"] for p in points} == {MACHINE}
    assert {p["source"]["url"] for p in points} == {row["run_url"]}
    assert {p["tp"] for p in points} == {2, 4}
    assert {(p["weight_format"], p.get("expert_format"), p["kv_format"]) for p in points} == {
        (weights, experts, kv)
    }
    for point in points:
        assert point["notes"].endswith(
            f"/reproduce?id={point['id'].split('-')[1]}; kv_cache_dtype={kv_cache_dtype}"
        )
    corpus = tmp_path / "points.yaml"
    corpus.write_text(json.dumps({"points": points}), encoding="utf-8")
    assert len(public.load_corpus(corpus)) == 6


def test_mi355x_fp4_qwen_needs_verified_launch_and_precision() -> None:
    row = _row(precision="fp4", decode_tp=4, num_decode_gpu=4,
               run_url=fetcher.RUN + "29333759620/attempts/1")  # fmt: skip
    assert len(fetcher.select(QWEN, [row])) == 3
    assert fetcher.select(QWEN, [dict(row, run_url=fetcher.RUN + "99999999999/attempts/1")]) == []
    assert fetcher.select(QWEN, [dict(row, precision="fp8")]) == []
    assert fetcher.select(QWEN, [dict(row, spec_method="mtp")]) == []
    assert fetcher.select(QWEN, [dict(row, decode_ep=4, num_decode_gpu=16)]) == []
