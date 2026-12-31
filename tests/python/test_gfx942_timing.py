"""Small-grid timing and eligibility for the CDNA3 packed-expert path."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from lamport import _core, public
from lamport.reference import layers, machine
from lamport.reference.costmodel import Calib, CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "models/gpt-oss-120b/config.json"
DEVICE = ROOT / "machines/mi325x8-xgmi.yaml"
IMAGE = "vllm/vllm-openai-rocm:"
PLAN = Plan(tp=2, expert_format="mxfp4", software_dequant=0.38, gfx942_mxfp4_timing=True)


def test_public_triton_profile() -> None:
    p = public.Point(
        id="synthetic",
        source=public.Source("https://example.org", "open-benchmark", "2026-01-01", "raw-file"),
        engine="vllm",
        machine="mi325x8-xgmi",
        engine_version=IMAGE + "v0.22.0",
        model="unseen",
        weight_format="bf16",
        expert_format="mxfp4",
        tp=2,
        metric="tpot",
        statistic="mean",
        value=1.0,
        concurrency=4,
        isl=128,
        osl=16,
    )
    for eligible in (p, replace(p, machine="mi300x8-xgmi")):
        assert json.loads(public._plan(eligible, "hbm"))["gfx942_mxfp4_timing"] is True
    for other in (
        replace(p, engine_version=IMAGE + "v0.17.0"),
        replace(p, engine_version=IMAGE + "v0.22.1"),
        replace(p, engine_version="other:v0.22.0"),
        replace(p, engine="sglang"),
        replace(p, machine="mi355x8-xgmi"),
        replace(p, expert_parallel=True),
        replace(p, weight_format="fp8"),
        replace(p, expert_format=None),
    ):
        assert "gfx942_mxfp4_timing" not in json.loads(public._plan(other, "hbm"))
    assert "gfx942_mxfp4_timing" not in json.loads(Plan().to_json())


def reference() -> CostModel:
    cfg = json.loads(CFG.read_text(encoding="utf8"))
    return CostModel(layers.from_config("gpt-oss-120b", cfg), machine.load(DEVICE))


@pytest.mark.parametrize("tokens", [1, 8, 32, 128])
@pytest.mark.parametrize(
    "tp,h,i", [(1, 3072, 3072), (2, 3072, 1536), (4, 3072, 768), (8, 3072, 512)]
)
def test_grid_bound_and_parity(tokens: int, tp: int, h: int, i: int) -> None:
    ref = reference()
    native = _core.CostModel(str(CFG), str(DEVICE))
    state = State(contexts=np.full(tokens, 256.0))
    plan = replace(PLAN, tp=tp, expert_alignment=256)
    base = ref.step(replace(plan, gfx942_mxfp4_timing=False), state)
    timed = ref.step(plan, state)
    result = json.loads(native.step(plan.to_json(), state.to_json()))
    assert base.feasible and timed.feasible and result["feasible"]
    assert base.capacity_used == timed.capacity_used
    assert result["tpot"] == pytest.approx(timed.tpot, rel=1e-9)
    # Four distinct choices per token among 128 experts.
    share = 1 - (124 / 128) ** tokens
    latency = (115.1 + 61.6) * (h + i) / (2880 + 1440)
    tile_time = (449.9 + 251.2) * share * h * i / (2880 * 1440)
    for old, new, rs in zip(base.layers, timed.layers, result["layers"], strict=True):
        want = max(old.t_comp, latency * 1e-6, tile_time * 1e-6)
        assert new.t_read == old.t_read
        assert new.t_comp == pytest.approx(want, rel=1e-9)
        assert rs["t_comp"] == pytest.approx(want, rel=1e-9)


def test_no_extra_charge_for_an_unrelated_path() -> None:
    ref = reference()
    native = _core.CostModel(str(CFG), str(DEVICE))
    state = State(contexts=np.array([256.0]))
    for plan in (
        replace(PLAN, expert_parallel=True),
        replace(PLAN, expert_format="bf16"),
        replace(PLAN, compute_format="bf16"),
        replace(PLAN, act_format="fp16"),
        replace(PLAN, weight_format="fp16"),
    ):
        plain = replace(plan, gfx942_mxfp4_timing=False)
        expected = ref.step(plain, state).tpot
        assert ref.step(plan, state).tpot == expected
        rs = json.loads(native.step(plan.to_json(), state.to_json()))
        assert rs["tpot"] == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(("batch", "prefill"), [(0, 1024), (1, 1), (3, 1024), (32, 128)])
def test_same_decode_bound_with_replacement_prompts(batch: int, prefill: int) -> None:
    ref = reference()
    state = State(contexts=np.full(batch, 512.0), prefill_tokens=prefill)
    plain = ref.step(replace(PLAN, gfx942_mxfp4_timing=False), state)
    timed = ref.step(PLAN, state)
    native = _core.CostModel(str(CFG), str(DEVICE))
    rust = json.loads(native.step(PLAN.to_json(), state.to_json()))
    bound = max(176.7, 701.1 * (1 - (124 / 128) ** batch)) * 1e-6 if batch else 0.0
    for old, new, rs in zip(plain.layers, timed.layers, rust["layers"], strict=True):
        assert new.t_comp == pytest.approx(max(old.t_comp, bound), rel=1e-9)
        assert rs["t_comp"] == pytest.approx(new.t_comp, rel=1e-9)


def test_correlated_routes_use_fewer_experts() -> None:
    base = machine.load(DEVICE)
    ref = CostModel(reference().model, base, Calib(rho=0.5))
    native = _core.CostModel.from_machine_json(str(CFG), json.dumps(base), '{"rho":0.5}')
    # 64 equiprobable experts, each has a 4/64 chance per independent draw.
    p = np.zeros(128)
    p[:64] = 4 / 64
    state = State(contexts=np.full(48, 256.0), expert_popularity=p)
    expected = 701.1e-6 * (64 / 128) * (1 - (1 - 4 / 64) ** 24)
    assert ref._gfx942_mxfp4_time(ref.model.layers[0], PLAN, state, 48) == pytest.approx(expected)
    py = ref.step(PLAN, state)
    rs = json.loads(native.step(PLAN.to_json(), state.to_json()))
    assert py.layers[0].t_comp == pytest.approx(expected, rel=1e-9)
    assert rs["layers"][0]["t_comp"] == pytest.approx(expected, rel=1e-9)


def test_skew_reuses_tiles_and_dispatch_override_wins() -> None:
    ref = reference()
    # The same four experts see every decode. Increasing the batch cannot touch others.
    p = np.zeros(128)
    p[:4] = 1.0
    state = State(contexts=np.full(64, 256.0), expert_popularity=p)
    assert ref._gfx942_mxfp4_time(ref.model.layers[0], PLAN, state, 64) == pytest.approx(176.7e-6)
    base = machine.load(DEVICE)
    for overrides in ({}, {"expert_active_s": 1e-6}, {"expert_slot_s": 1e-6}):
        calib = Calib(
            expert_active_s=overrides.get("expert_active_s", 0.0),
            expert_slot_s=overrides.get("expert_slot_s", 0.0),
        )
        calibrated = CostModel(ref.model, base, calib)
        native = _core.CostModel.from_machine_json(
            str(CFG), json.dumps(base), json.dumps(overrides)
        )
        py = calibrated.step(PLAN, state)
        rs = json.loads(native.step(PLAN.to_json(), state.to_json()))
        assert rs["cycle"] == pytest.approx(py.cycle, rel=1e-9)
        if overrides:
            plain = replace(PLAN, gfx942_mxfp4_timing=False)
            assert calibrated.step(plain, state).cycle == py.cycle
