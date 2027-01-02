"""The native block-FP4 fallback changes dense prompt time inside the layer roofline."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from lamport import _core, machine, public
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import Calib, CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "models/llama-3.1-8b/config.json"
B200 = ROOT / "machines/b200x8-nvlink.yaml"
PROFILE = '{"prefill_profile":"vllm"}'


@pytest.mark.parametrize(
    ("target", "fmt"), [(B200, "nvfp4"), (ROOT / "machines/mi355x8-xgmi.yaml", "mxfp4")]
)
@pytest.mark.parametrize("decodes", [0, 2])
def test_native_prefill_cost_and_parity(target: Path, fmt: str, decodes: int) -> None:
    cm = _core.CostModel(str(CFG), str(target), PROFILE)
    plan = Plan(tp=2, weight_format=fmt, lora={"rank": 16, "adapters": 2} if decodes else None)
    state = State(contexts=np.array([1024.0] * decodes), prefill_tokens=4096, prefill_context=64)
    actual = json.loads(cm.step(plan.to_json(), state.to_json()))
    # The same numeric peak with an explicit compute format bypasses the fallback.
    fixed = json.loads(cm.step(replace(plan, compute_format="fp4").to_json(), state.to_json()))
    compute = machine.load(target).data["device"]["compute"]
    # Per rank: Q and O, K and V, and the three gated FFN matrices.
    # Decode tokens, adapters and the 64 already cached positions add no extra time.
    params = 4096 * (2 * 4096 + 2 * 1024 + 3 * 14336) / 2
    extra = 2 * 4096 * params / compute["peak_flops_per_s"]["fp4"] * (1 / 0.50 - 1 / 0.75)
    assert actual["layers"][0]["t_comp"] - fixed["layers"][0]["t_comp"] == pytest.approx(extra)
    assert actual["tpot"] - fixed["tpot"] == pytest.approx(32 * extra)
    assert actual["capacity_used"] == fixed["capacity_used"]
    assert cm.step_time(plan.to_json(), state.to_json()) == actual["tpot"]
    model = layers.from_config(CFG.parent.name, json.loads(CFG.read_text()))
    ref = CostModel(model, ref_machine.load(target), Calib(prefill_profile="vllm"))
    expected = ref.step(plan, state)
    assert actual["tpot"] == pytest.approx(expected.tpot, rel=1e-9)
    assert actual["layers"][0]["t_comp"] == pytest.approx(expected.layers[0].t_comp, rel=1e-9)


def test_named_native_peak_excludes_routed_experts() -> None:
    # Synthetic all-MXFP4 plan. The actual GPT-OSS checkpoint uses FP4 only for its experts.
    cfg = ROOT / "models/gpt-oss-20b/config.json"
    data = machine.load(B200).data
    peaks = data["device"]["compute"]["peak_flops_per_s"]
    peaks["mxfp4"] = peaks.pop("fp4")
    cm = _core.CostModel.from_machine_json(
        str(cfg), json.dumps(data), '{"prefill_profile":"vllm_marlin"}'
    )
    plan = Plan(weight_format="mxfp4")
    state = '{"contexts":[],"prefill_tokens":2048,"source_engine":"vllm"}'
    actual = json.loads(cm.step(plan.to_json(), state))
    fixed = json.loads(cm.step(replace(plan, compute_format="mxfp4").to_json(), state))
    # QKV and output projections with bias, plus router. No top-4 expert term.
    params = (2880 + 1) * (4096 + 2 * 512) + (4096 + 1) * 2880 + 2880 * 32
    extra = 2 * 2048 * params / peaks["mxfp4"] * (1 / 0.50 - 1 / 0.75)
    assert actual["layers"][0]["t_comp"] - fixed["layers"][0]["t_comp"] == pytest.approx(extra)


def test_override_and_read_bound() -> None:
    cm = _core.CostModel(str(CFG), str(B200), PROFILE)
    plan = '{"weight_format":"nvfp4"}'
    explicit = '{"weight_format":"nvfp4","compute_format":"fp4"}'
    # A tiny chunk stays read-bound. Charging extra time outside max(read, compute) fails this.
    short = '{"contexts":[],"prefill_tokens":1}'
    assert cm.step_time(plan, short) == cm.step_time(explicit, short)
    for state in (
        '{"contexts":[64]}',
        '{"contexts":[],"prefill_tokens":4096,"source_engine":"sglang"}',
    ):
        assert cm.step(plan, state) == cm.step(explicit, state)
    slow = machine.load(B200).data
    slow["device"]["compute"]["efficiency"]["prefill"] = 0.25
    limited = _core.CostModel.from_machine_json(str(CFG), json.dumps(slow), PROFILE)
    long = '{"contexts":[],"prefill_tokens":4096}'
    assert limited.step(plan, long) == limited.step(explicit, long)
    bare = _core.CostModel(str(CFG), str(B200))
    assert bare.step(plan, long) == bare.step(explicit, long)


def test_fitted_prefill_takes_precedence(tmp_path: Path) -> None:
    data = json.loads(_core.load_calibration(str(public.resolve("public:vllm", B200.stem).path))[0])
    data["efficiency"]["prefill"] = dict(value=0.75, lo=0.70, hi=0.80, n=10)
    fitted = tmp_path / "fitted.yaml"
    public.write_calibration(data, fitted)
    cm = _core.CostModel(str(CFG), str(B200), "{}", str(fitted))
    state = '{"contexts":[1024],"prefill_tokens":4096}'
    plan = '{"weight_format":"nvfp4"}'
    assert cm.step(plan, state) == cm.step(
        '{"weight_format":"nvfp4","compute_format":"fp4"}', state
    )


@pytest.mark.parametrize(
    ("model", "target", "plan"),
    [
        (
            CFG,
            ROOT / "machines/h100x8-nvlink.yaml",
            Plan(weight_format="mxfp4", software_dequant=0.48),
        ),
        (ROOT / "models/gpt-oss-20b/config.json", B200, Plan(expert_format="mxfp4")),
        (CFG, B200, Plan(weight_format="nvfp4", act_format="fp16")),
        (CFG, B200, Plan(weight_format="fp4")),
        (CFG, B200, Plan(weight_format="fp8")),
    ],
)
def test_other_paths_have_no_dense_surcharge(model: Path, target: Path, plan: Plan) -> None:
    profiled = _core.CostModel(str(model), str(target), PROFILE)
    bare = _core.CostModel(str(model), str(target))
    state = '{"contexts":[],"prefill_tokens":4096}'
    a, b = (json.loads(cm.step(plan.to_json(), state))["layers"] for cm in (profiled, bare))
    assert [x["t_comp"] for x in a] == [x["t_comp"] for x in b]

    # With a decoder present the only difference must be its attention time.
    # All these plans use the activation peak, capped by software dequant on H100.
    mixed = '{"contexts":[1024],"prefill_tokens":4096}'
    a, b = (json.loads(cm.step(plan.to_json(), mixed))["layers"] for cm in (profiled, bare))
    delta = [x["t_comp"] - y["t_comp"] for x, y in zip(a, b, strict=True)]
    compute = machine.load(target).data["device"]["compute"]
    rate = compute["peak_flops_per_s"][plan.act_format] * compute["efficiency"]["attention"]
    rate *= plan.software_dequant or 1.0
    if model == CFG:
        expected = [32 * (128 - 1) * 4 * 128 * 1023 / rate] * 32
    else:
        # GPT-OSS alternates 128-token windows and full attention.
        expected = [64 * (192 - 1) * 4 * 64 * n / rate for n in [127, 1023] * 12]
    assert delta == pytest.approx(expected, rel=1e-10, abs=1e-15)
