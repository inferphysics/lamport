"""Tests for native-precision MoE Zipf default expert popularity in public calibration."""

from __future__ import annotations

import itertools
from dataclasses import replace
from pathlib import Path

import pytest
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
SRC = public.Source("https://example.org/run", "open-benchmark", "2026-12-17", "raw-file")


def _pt(**kw: object) -> public.Point:
    base = public.Point(
        id="p0",
        source=SRC,
        engine="vllm",
        engine_version="vllm/vllm-openai:v0.22.0",
        model="gpt-oss-120b",
        machine="b200x8-nvlink",
        tp=4,
        metric="tpot",
        statistic="mean",
        value=0.01,
        concurrency=16,
        isl=922,
        osl=922,
        weight_format="bf16",
        kv_format="bf16",
        expert_format="mxfp4",
    )
    return replace(base, **kw)  # type: ignore[arg-type]


def test_default_expert_popularity_properties() -> None:
    assert public.default_expert_popularity(ROOT, "llama-3.1-70b") is None
    assert public.default_expert_popularity(ROOT, "llama-3.1-8b") is None
    for model, (e_want, k_want) in [
        ("gpt-oss-120b", (128, 4)),
        ("deepseek-v3", (256, 8)),
        ("qwen3.5-397b-a17b", (512, 10)),
        ("gemma-4-26b-a4b", (128, 8)),
    ]:
        pop = public.default_expert_popularity(ROOT, model)
        assert pop is not None
        assert len(pop) == e_want
        assert sum(pop) == pytest.approx(k_want, rel=1e-9)
        assert all(0.0 < p <= 1.0 for p in pop)
        assert all(a >= b for a, b in itertools.pairwise(pop))


def test_zipf_scoped_to_native_expert_compute() -> None:
    for native_m in ("b200x8-nvlink", "mi355x8-xgmi"):
        base = machine.load(ROOT / "machines" / f"{native_m}.yaml").data
        assert public._has_native_expert_compute(base, _pt(machine=native_m, expert_format="mxfp4"))
        assert public._has_native_expert_compute(
            base, _pt(machine=native_m, weight_format="fp8", expert_format=None)
        )
    for sw_deq_m in ("h100x8-nvlink", "h200x8-nvlink", "mi300x8-xgmi", "mi325x8-xgmi"):
        base = machine.load(ROOT / "machines" / f"{sw_deq_m}.yaml").data
        assert not public._has_native_expert_compute(
            base, _pt(machine=sw_deq_m, expert_format="mxfp4")
        )
        # Native FP8 MoE (e.g. DeepSeek-V3 on Hopper/CDNA3) still has native hardware compute.
        assert public._has_native_expert_compute(
            base, _pt(machine=sw_deq_m, weight_format="fp8", expert_format=None)
        )
