"""SM90 Marlin TP layout and grouped GEMM work."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core, public
from lamport.reference import layers, machine
from lamport.reference.costmodel import CostModel, Plan, State
from lamport.reference.placement import layer_terms

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/gpt-oss-120b/config.json"
DEVICE = ROOT / "machines/h200x8-nvlink.yaml"
POINT = public.Point(
    id="example",
    source=public.Source("https://example.org/run", "open-benchmark", "", "raw-file"),
    engine="vllm",
    engine_version="vllm/vllm-openai:v0.18.0",
    machine=DEVICE.stem,
    model="gpt-oss-120b",
    expert_format="mxfp4",
    tp=2,
    metric="tpot",
    statistic="mean",
    value=1.0,
    concurrency=1,
    isl=512,
    osl=32,
)


def reference(draft: Path | None = None) -> CostModel:
    cfg = json.loads(MODEL.read_text())
    model = layers.from_config("gpt-oss-120b", cfg)
    if draft is not None:
        model = replace(
            model, draft=layers.from_config(draft.parent.name, json.loads(draft.read_text()))
        )
    return CostModel(model, machine.load(DEVICE))


@pytest.mark.parametrize("gpu,minor", [("h100", 18), ("h100", 21), ("h200", 18), ("h200", 22)])
def test_dispatch(gpu: str, minor: int) -> None:
    p = replace(POINT, machine=f"{gpu}x8-nvlink", engine_version=f"vllm/vllm-openai:v0.{minor}.0")
    plan = json.loads(public._plan(p, "hbm"))
    assert plan["marlin_moe"] is True
    assert ("phase_routing" in plan) == (gpu == "h100")
    assert plan["software_dequant"] == 0.48
    assert "expert_alignment" not in plan


@pytest.mark.parametrize(
    "change",
    [
        {"engine": "sglang"},
        {"model": "another-moe"},
        {"engine_version": ""},
        {"engine_version": "vllm/vllm-openai:v0.22.1"},
        {"machine": "h100x8-nvlink", "engine_version": "vllm/vllm-openai:v0.22.0"},
        {"machine": "h100x8-pcie"},
        {"engine_version": "vllm/vllm-openai:v0.21.0"},
        {"machine": "b200x8-nvlink"},
        {"machine": "mi355x8-xgmi"},
        {"expert_parallel": True},
        {"expert_format": None},
        {"weight_format": "fp8"},
        {"dp": 2},
        {"pp": 2},
    ],
)
def test_unverified_path(change: dict[str, Any]) -> None:
    plan = json.loads(public._plan(replace(POINT, **change), "hbm"))
    assert "marlin_moe" not in plan
    assert "phase_routing" not in plan
    assert "marlin_moe" not in json.loads(Plan().to_json())


@pytest.mark.parametrize(
    "change",
    [{"expert_parallel": True}, {"expert_alignment": 128}, {"marlin_moe": 1}, {"marlin_moe": None}],
)
def test_invalid_marlin_plan(change: dict[str, Any]) -> None:
    args: dict[str, Any] = {"marlin_moe": True, **change}
    with pytest.raises(ValueError):
        Plan(**args)
    with pytest.raises(ValueError):
        _core.CostModel(str(MODEL), str(DEVICE)).step(
            json.dumps(args), State(contexts=np.zeros(1)).to_json()
        )


@pytest.mark.parametrize("tp,local", [(1, 2944), (2, 1536), (4, 768), (8, 384)])
def test_marlin_layout(tp: int, local: int) -> None:
    cm = reference()
    layer = cm.model.layers[0]
    logical = Plan(tp=tp, expert_format="mxfp4", software_dequant=0.48)
    plan = replace(logical, marlin_moe=True)
    want = 3 * 3072 * local * tp + 3 * 2880
    assert cm._expert_elements(layer, plan) == want
    state = State(contexts=np.full(4, 128.0))
    plain = layer_terms(cm, layer, logical, state)
    tiled = layer_terms(cm, layer, plan, state)
    for field in ("stored", "read"):
        a, b = getattr(plain, field), getattr(tiled, field)
        assert b["expert"] == pytest.approx(a["expert"] * want / (3 * 2880**2 + 3 * 2880))
        assert a["weights"] == b["weights"] and a["kv"] == b["kv"]
    assert tiled.t_comp > plain.t_comp and tiled.t_const == plain.t_const
    assert_parity(cm, plan, state)


def assert_parity(cm: CostModel, plan: Plan, state: State, *, draft: Path | None = None) -> None:
    ref = cm.step(plan, state)
    native = _core.CostModel(
        str(MODEL), str(DEVICE), draft_config_path=str(draft) if draft is not None else None
    )
    got = json.loads(native.step(plan.to_json(), state.to_json()))
    assert got["feasible"] and ref.feasible
    if state.spec_k:
        assert ref.t_draft > 0
        assert got["t_draft"] == pytest.approx(ref.t_draft, rel=1e-9)
    assert got["capacity_used"] == pytest.approx(ref.capacity_used, rel=1e-9)
    assert got["cycle"] == pytest.approx(ref.cycle, rel=1e-9)
    for a, b in zip(got["layers"], ref.layers, strict=True):
        for field in ("t_comp", "t_read", "t_sync"):
            assert a[field] == pytest.approx(getattr(b, field), rel=1e-9, abs=1e-15)


@pytest.mark.parametrize(
    "n,block",
    [
        (1, 8),
        (230, 8),
        (231, 16),
        (460, 16),
        (461, 32),
        (921, 32),
        (922, 48),
        (1382, 48),
        (1383, 64),
        (8192, 64),
    ],
)
def test_marlin_padding(n: int, block: int) -> None:
    cm = reference()
    # Direct binomial summation for one of 128 experts, top-4 without replacement.
    mass = (31 / 32) ** n
    want = 0.0
    for x in range(1, n + 1):
        mass *= (n - x + 1) / (31 * x)
        want += 128 * mass * ((-x) % block)
    state = State(contexts=np.array([128.0]), prefill_tokens=n - 1)
    got = cm._marlin_padding(cm.model.layers[0], state, n)
    assert got == pytest.approx(want, rel=1e-9)
    assert_parity(
        cm, Plan(tp=4, expert_format="mxfp4", software_dequant=0.48, marlin_moe=True), state
    )


def test_skew_and_invalid_routes() -> None:
    cm = reference()
    p = np.zeros(128)
    p[:5] = [1.0, 1.0, 1.0, 0.75, 0.25]
    state = State(contexts=np.zeros(2), expert_popularity=p)
    plan = Plan(tp=2, expert_format="mxfp4", marlin_moe=True)
    # Three certain experts each waste six rows. The remaining two waste nine in expectation.
    assert cm._marlin_padding(cm.model.layers[0], state, 2) == pytest.approx(27.0)
    assert_parity(cm, plan, state)
    bad = p.copy()
    bad[:2] = [1.5, 0.5]
    state = replace(state, expert_popularity=bad)
    with pytest.raises(ValueError, match="expert_popularity"):
        cm.step(plan, state)
    with pytest.raises(ValueError, match="expert_popularity"):
        _core.CostModel(str(MODEL), str(DEVICE)).step(plan.to_json(), state.to_json())
