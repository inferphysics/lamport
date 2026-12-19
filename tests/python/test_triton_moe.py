"""TP Triton W4A16 row tiling relative to the independent gfx942 benchmark."""

from __future__ import annotations

import json
import math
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
DEVICE = ROOT / "machines/mi325x8-xgmi.yaml"
PLAN = Plan(
    tp=4, expert_format="mxfp4", expert_alignment=128, software_dequant=0.38, triton_moe=True
)


def models() -> tuple[CostModel, _core.CostModel]:
    cfg = json.loads(MODEL.read_text())
    cm = CostModel(layers.from_config(MODEL.parent.name, cfg), machine.load(DEVICE))
    return cm, _core.CostModel(str(MODEL), str(DEVICE))


@pytest.mark.parametrize("gpu,version", [("mi300", 17), ("mi325", 17), ("mi325", 22)])
def test_public_dispatch(gpu: str, version: int) -> None:
    p = public.Point(
        id="p",
        source=public.Source("https://example.org/run", "open-benchmark", "", "raw-file"),
        engine="vllm",
        engine_version=f"vllm/vllm-openai-rocm:v0.{version}.0",
        machine=f"{gpu}x8-xgmi",
        model=MODEL.parent.name,
        expert_format="mxfp4",
        tp=4,
        metric="tpot",
        statistic="mean",
        value=1.0,
        concurrency=4,
        isl=922,
        osl=922,
    )
    doc = json.loads(public._plan(p, "hbm"))
    assert doc["triton_moe"] and doc["expert_alignment"] == (128 if version == 17 else 256)
    assert doc["software_dequant"] == 0.38
    for q in (
        replace(p, engine="sglang"),
        replace(p, engine_version=""),
        replace(p, expert_parallel=True),
        replace(p, dp=2),
        replace(p, pp=2),
        replace(p, tp=3),
        replace(p, machine="mi355x8-xgmi"),
        replace(p, expert_format=None),
        replace(p, model="llama-3.1-70b"),
        replace(p, weight_format="fp8"),
        replace(p, engine_version="vllm/vllm-openai-rocm:v0.19.0"),
    ):
        assert "triton_moe" not in json.loads(public._plan(q, "hbm"))
    assert "triton_moe" not in json.loads(Plan().to_json())


@pytest.mark.parametrize(
    "change",
    [
        {"expert_parallel": True},
        {"expert_alignment": None},
        {"expert_alignment": 64},
        {"software_dequant": None},
        {"act_format": "fp8"},
        {"weight_format": "fp8"},
        {"expert_format": None},
        {"marlin_moe": True},
        {"compute_format": "bf16"},
        {"triton_moe": 1},
        {"triton_moe": None},
    ],
)
def test_invalid_plan(change: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        replace(PLAN, **change)
    _, native = models()
    with pytest.raises(ValueError):
        native.step(
            json.dumps(json.loads(PLAN.to_json()) | change), State(contexts=np.zeros(1)).to_json()
        )


def rows(n: int, denominator: int, block: int) -> float:
    """Direct binomial sum for one expert, independent of both implementations."""
    mass = (1 - 1 / denominator) ** n
    total = 0.0
    for x in range(1, n + 1):
        mass *= (n - x + 1) / (x * (denominator - 1))
        total += mass * ((x + block - 1) // block) * block
    return total


@pytest.mark.parametrize(
    "align,n,block",
    [
        (128, 1, 16),
        (128, 543, 16),
        (128, 544, 32),
        (128, 1055, 32),
        (128, 1056, 64),
        (128, 2079, 64),
        (128, 2080, 128),
        (128, 8192, 128),
        (256, 1, 32),
        (256, 1055, 32),
        (256, 1056, 64),
        (256, 8192, 64),
        (256, 16383, 64),
        (256, 16384, None),
    ],
)
def test_rows_and_parity(align: int, n: int, block: int | None) -> None:
    cm, native = models()
    plan = replace(PLAN, expert_alignment=align)
    state = State(contexts=np.array([128.0]), prefill_tokens=n - 1)
    source = rows(8192, 64, 128) / 128
    want = 0.0 if block is None else 128 * rows(n, 32, block) / source - 4 * n
    layer = cm.model.layers[0]
    assert cm._triton_row_delta(layer, state, n, plan) == pytest.approx(want, rel=1e-9, abs=1e-9)
    terms = layer_terms(cm, layer, plan, state)
    plain = layer_terms(cm, layer, replace(plan, triton_moe=False), state)
    assert terms.stored == plain.stored and terms.read == plain.read
    assert terms.t_const == plain.t_const
    assert (terms.t_comp > plain.t_comp) == (want > 0)
    ref = cm.step(plan, state)
    got = json.loads(native.step(plan.to_json(), state.to_json()))
    assert got["feasible"] and ref.feasible
    assert got["capacity_used"] == pytest.approx(ref.capacity_used, rel=1e-9)
    assert got["cycle"] == pytest.approx(ref.cycle, rel=1e-9)
    for a, b in zip(got["layers"], ref.layers, strict=True):
        for key in ("t_comp", "t_sync", "t_read"):
            assert a[key] == pytest.approx(getattr(b, key), rel=1e-9, abs=1e-15)


def test_nonuniform_and_cap() -> None:
    cm, native = models()
    p = np.zeros(128)
    p[:4] = 1.0
    state = State(contexts=np.zeros(16), expert_popularity=p)
    plan = replace(PLAN, software_dequant=1.0)
    assert cm._triton_row_delta(cm.model.layers[0], state, 16, plan) == pytest.approx(0.0)
    assert cm.step(plan, state).cycle == pytest.approx(
        native.step_time(plan.to_json(), state.to_json())
    )
    p[:2] = [1.5, 0.5]
    with pytest.raises(ValueError, match="expert_popularity"):
        cm.step(plan, state)
    with pytest.raises(ValueError, match="expert_popularity"):
        native.step(plan.to_json(), state.to_json())


@pytest.mark.parametrize("device", ["mi355x8-xgmi", "b200x8-nvlink"])
def test_reject_native_fp4(device: str) -> None:
    path = ROOT / "machines" / f"{device}.yaml"
    cfg = json.loads(MODEL.read_text())
    cm = CostModel(layers.from_config(MODEL.parent.name, cfg), machine.load(path))
    native = _core.CostModel(str(MODEL), str(path))
    state = State(contexts=np.ones(4))
    with pytest.raises(ValueError, match="non-native"):
        cm.step(PLAN, state)
    with pytest.raises(ValueError, match="non-native"):
        native.step(PLAN.to_json(), state.to_json())


@pytest.mark.parametrize("align", [128, 256])
def test_skew_and_rate_cap(align: int) -> None:
    cm, native = models()
    p = np.zeros(128)
    p[:8] = [1.0, 0.875, 0.75, 0.625, 0.375, 0.25, 0.125, 0.0]
    state = State(contexts=np.ones(7), prefill_tokens=1055 - 7, expert_popularity=p)
    # Exact integer weights for p = k / 8. Both releases use 32-row tiles here.
    n = state.prefill_tokens + len(state.contexts)
    executed = (
        sum(
            math.comb(n, x) * k**x * (8 - k) ** (n - x) * ((x + 31) // 32) * 32
            for k in (8, 7, 6, 5, 3, 2, 1, 0)
            for x in range(1, n + 1)
        )
        / 8**n
    )
    for rate in (0.38, 0.9, 1.0):
        plan = replace(PLAN, expert_alignment=align, software_dequant=rate)
        expected = executed / min(rows(8192, 64, 128) / 128, 1 / rate) - 4 * 1055
        assert cm._triton_row_delta(cm.model.layers[0], state, 1055, plan) == pytest.approx(
            expected, rel=1e-9, abs=1e-9
        )
        got = json.loads(native.step(plan.to_json(), state.to_json()))
        ref = cm.step(plan, state)
        for a, b in zip(got["layers"], ref.layers, strict=True):
            assert a["t_comp"] == pytest.approx(b.t_comp, rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("n", [16383, 16384, 16385])
def test_invalid_probability_even_when_falling_back(n: int) -> None:
    cm, native = models()
    p = np.zeros(128)
    p[:4] = [1.5, 0.5, 1.0, 1.0]  # correct sum, invalid marginal
    state = State(contexts=np.ones(1), prefill_tokens=n - 1, expert_popularity=p)
    with pytest.raises(ValueError, match="expert_popularity"):
        cm.step(PLAN, state)
    with pytest.raises(ValueError, match="expert_popularity"):
        native.step_time(PLAN.to_json(), state.to_json())
