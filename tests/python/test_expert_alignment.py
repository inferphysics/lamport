"""Physical routed matrix shapes are shared by step, capacity and placement."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from lamport import _core, public
from lamport.reference import layers, machine
from lamport.reference.costmodel import CostModel, Plan, State
from lamport.reference.placement import layer_terms

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/gpt-oss-120b/config.json"
DEVICE = ROOT / "machines/mi325x8-xgmi.yaml"
IMAGE = "vllm/vllm-openai-rocm:"
POINT = public.Point(
    id="any",
    source=public.Source("https://example.org/run", "open-benchmark", "2026-01-01", "raw-file"),
    engine="vllm",
    model="arbitrary",
    machine="mi325x8-xgmi",
    engine_version=IMAGE + "v0.22.0",
    expert_format="mxfp4",
    tp=8,
    metric="tpot",
    statistic="median",
    value=1.0,
    concurrency=1,
    isl=512,
    osl=32,
)


def reference() -> CostModel:
    cfg = json.loads(MODEL.read_text(encoding="utf8"))
    return CostModel(layers.from_config("gpt-oss-120b", cfg), machine.load(DEVICE))


@pytest.mark.parametrize("minor", range(17, 24))
@pytest.mark.parametrize("gpu", ["mi300x8-xgmi", "mi325x8-xgmi"])
def test_known_layout(minor: int, gpu: str) -> None:
    p = replace(POINT, engine_version=IMAGE + f"v0.{minor}.0", machine=gpu)
    assert json.loads(public._plan(p, "hbm"))["expert_alignment"] == (128 if minor < 19 else 256)


@pytest.mark.parametrize(
    "p",
    [
        replace(POINT, expert_format=None),
        replace(POINT, expert_format="fp8", weight_format="mxfp4"),
        replace(POINT, engine_version=""),
        replace(POINT, engine_version=IMAGE + "v0.22.1"),
        replace(POINT, engine_version=IMAGE + "v0.24.0"),
        replace(POINT, engine_version="unreviewed:v0.22.0"),
        replace(POINT, engine="sglang"),
        replace(POINT, machine="mi355x8-xgmi"),
        replace(POINT, machine="b200x8-nvlink"),
    ],
)
def test_other_paths_keep_logical_shapes(p: public.Point) -> None:
    assert "expert_alignment" not in json.loads(public._plan(p, "hbm"))
    assert "expert_alignment" not in json.loads(Plan().to_json())


@pytest.mark.parametrize(
    ("a", "tp", "ep", "hp", "local"),
    [
        (128, 1, False, 2944, 2944),
        (128, 2, False, 2944, 1536),
        (128, 4, False, 2944, 768),
        (128, 8, False, 2944, 384),
        (256, 1, False, 3072, 3072),
        (256, 2, False, 3072, 1536),
        (256, 4, False, 3072, 768),
        (256, 8, False, 3072, 512),
        (128, 8, True, 2944, 2944),
        (256, 8, True, 3072, 3072),
    ],
)
def test_physical_shapes(a: int, tp: int, ep: bool, hp: int, local: int) -> None:
    ref = reference()
    native = _core.CostModel(str(MODEL), str(DEVICE))
    layer = ref.model.layers[0]
    plan = Plan(tp=tp, expert_parallel=ep, expert_format="mxfp4", expert_alignment=a)
    state = State(contexts=np.full(8, 1024.0))
    logical = replace(plan, expert_alignment=None)
    assert layer.moe is not None
    before = layer.moe.params_per_expert
    assert before == 3 * 2880**2 + 3 * 2880
    # Golden local dimensions follow the allocator, not the cost implementation.
    expected = 3 * hp * local * (1 if ep else tp) + 3 * 2880
    assert ref._expert_elements(layer, plan) == expected
    assert ref._expert_elements(layer, logical) == before
    raw = layer_terms(ref, layer, logical, state)
    used = layer_terms(ref, layer, plan, state)
    for field in ("read", "stored"):
        x, y = getattr(raw, field), getattr(used, field)
        assert y["expert"] == pytest.approx(x["expert"] * expected / before)
        assert (x["weights"], x["kv"]) == (y["weights"], y["kv"])
    assert used.t_comp > raw.t_comp
    assert used.t_const == raw.t_const
    step = ref.step(plan, state)
    result = json.loads(native.step(plan.to_json(), state.to_json()))
    assert step.feasible and result["feasible"]
    assert result["capacity_used"] == pytest.approx(step.capacity_used)
    assert result["tpot"] == pytest.approx(step.tpot, rel=1e-8)
    for py, rs in zip(step.layers, result["layers"], strict=True):
        assert rs["t_read"] == pytest.approx(py.t_read, rel=1e-8)
        assert rs["t_comp"] == pytest.approx(py.t_comp, rel=1e-8)
        assert rs["t_sync"] == pytest.approx(py.t_sync, rel=1e-8)


@pytest.mark.parametrize("bad", [0, -1, 65536, True, 1.25])
def test_invalid_alignment(bad: int) -> None:
    with pytest.raises(ValueError, match="expert_alignment"):
        Plan(expert_alignment=bad)
    native = _core.CostModel(str(MODEL), str(DEVICE))
    with pytest.raises(ValueError):
        native.step(json.dumps({"expert_alignment": bad}), State(contexts=np.zeros(1)).to_json())


def test_dense_unchanged() -> None:
    native = _core.CostModel(str(ROOT / "models/llama-3.1-8b/config.json"), str(DEVICE))
    state = State(contexts=np.full(4, 128.0)).to_json()
    plain = json.loads(native.step(Plan().to_json(), state))
    aligned = json.loads(native.step(Plan(expert_alignment=256).to_json(), state))
    assert aligned == plain
