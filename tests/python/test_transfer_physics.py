"""Tests for MoE Zipf default routing, tiled Plan.software_dequant_tile_m, and decode_params."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from lamport import _core, public
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
SRC = public.Source("https://example.org/run", "open-benchmark", "2026-12-17", "raw-file")


def _pt(**kw: object) -> public.Point:
    base = public.Point(
        id="p0",
        source=SRC,
        engine="vllm",
        engine_version="vllm/vllm-openai-rocm:v0.22.0",
        model="gpt-oss-120b",
        machine="mi300x8-xgmi",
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


def _step_both(
    model_name: str,
    machine_name: str,
    plan: Plan,
    state_dict: dict[str, object],
) -> tuple[float, float]:
    cfg_path = ROOT / "models" / model_name / "config.json"
    mach_path = ROOT / "machines" / f"{machine_name}.yaml"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cm_ref = CostModel(layers.from_config(model_name, cfg), ref_machine.load(mach_path))
    s = dict(state_dict)
    pop = s.pop("expert_popularity", None)
    st_ref = State(
        contexts=np.array(s.pop("contexts")),
        expert_popularity=np.array(pop) if pop is not None else None,
        **s,  # type: ignore[arg-type]
    )
    r_ref = cm_ref.step(plan, st_ref).cycle
    r_rust = json.loads(
        _core.step(
            str(cfg_path), str(mach_path), plan.to_json(), json.dumps(state_dict), "{}", False
        )
    )["cycle"]
    return float(r_rust), float(r_ref)


@pytest.mark.parametrize(
    ("machine_name", "tp", "dp", "ep", "factor", "tile_m", "prefill"),
    [
        ("h100x8-nvlink", 4, 1, False, 0.48, 64, 0),
        ("h200x8-nvlink", 2, 1, False, 0.48, 64, 4096),
        ("mi300x8-xgmi", 4, 1, False, 0.38, 128, 0),
        ("mi325x8-xgmi", 2, 4, True, 0.38, 128, 1024),
        ("mi300x8-xgmi", 4, 1, False, 0.38, None, 2048),
        ("b200x8-nvlink", 4, 1, False, 0.48, 64, 0),
        ("mi355x8-xgmi", 4, 1, False, 0.38, 128, 4096),
    ],
)
def test_software_dequant_tile_rust_reference_parity(
    machine_name: str,
    tp: int,
    dp: int,
    ep: bool,
    factor: float,
    tile_m: int | None,
    prefill: int,
) -> None:
    pop = public.default_expert_popularity(ROOT, "gpt-oss-120b")
    assert pop is not None
    plan = Plan(
        tp=tp,
        dp=dp,
        expert_parallel=ep,
        weight_format="bf16",
        expert_format="mxfp4",
        kv_format="bf16",
        software_dequant=factor,
        software_dequant_tile_m=tile_m,
    )
    state: dict[str, object] = {
        "contexts": [1500.0] * 16,
        "prefill_tokens": prefill,
        "prefill_context": 0,
        "expert_popularity": list(pop),
    }
    rust_t, ref_t = _step_both("gpt-oss-120b", machine_name, plan, state)
    assert rust_t == pytest.approx(ref_t, rel=1e-9)


def test_software_dequant_tile_noop_on_native_fp4_and_slows_non_native_decode() -> None:
    pop = list(public.default_expert_popularity(ROOT, "gpt-oss-120b") or ())
    state: dict[str, object] = {"contexts": [1500.0] * 32, "expert_popularity": pop}
    base_plan = Plan(tp=4, weight_format="bf16", expert_format="mxfp4", kv_format="bf16")
    deq_plan = replace(base_plan, software_dequant=0.38, software_dequant_tile_m=128)
    for native in ("b200x8-nvlink", "mi355x8-xgmi"):
        t0, _ = _step_both("gpt-oss-120b", native, base_plan, state)
        t1, _ = _step_both("gpt-oss-120b", native, deq_plan, state)
        assert t1 == pytest.approx(t0, rel=1e-12)
    t0, _ = _step_both("gpt-oss-120b", "mi300x8-xgmi", base_plan, state)
    t1, _ = _step_both("gpt-oss-120b", "mi300x8-xgmi", deq_plan, state)
    assert t1 > t0


def test_software_dequant_tile_m_rejects_invalid_values() -> None:
    for bad in (0, -1, 70000):
        with pytest.raises(ValueError, match="software_dequant_tile_m"):
            Plan(software_dequant=0.48, software_dequant_tile_m=bad)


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


def test_decode_params_and_versioned_tile_m() -> None:
    assert public.decode_params([_pt(tp=2), _pt(tp=4)]) == ("bw", "hop", "c0")
    assert public.decode_params([_pt(tp=1), _pt(tp=4)]) == ("bw", "hop", "layer")
    assert public._software_dequant_tile_m(_pt(machine="mi300x8-xgmi")) == 128
    assert (
        public._software_dequant_tile_m(
            _pt(machine="h200x8-nvlink", engine_version="vllm/vllm-openai:v0.22.0")
        )
        == 64
    )
    assert public._software_dequant_tile_m(_pt(machine="mi355x8-xgmi")) is None
    assert (
        public._software_dequant_tile_m(
            _pt(machine="h200x8-nvlink", engine_version="vllm/vllm-openai:v0.32.0")
        )
        is None
    )
    assert public._software_dequant_tile_m(_pt(engine="sglang")) is None
