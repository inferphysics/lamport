"""The extra TP cost of admitting prompt rows to the same BF16 collective."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from lamport import _core, disagg, machine, public, simulate
from lamport.reference import layers, placement
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import Calib, CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "models/llama-3.1-8b/config.json"
H100 = ROOT / "machines/h100x8-nvlink.yaml"
B200 = ROOT / "machines/b200x8-nvlink.yaml"
PROFILE = '{"prefill_profile":"vllm"}'


@pytest.mark.parametrize(
    ("target", "fabric", "tp", "us", "gb_s"),
    [
        (H100, "nvlink4", 2, 41.2, 300),
        (H100, "nvlink4", 4, 48.6, 224),
        (H100, "nvlink4", 8, 46.1, 240),
        (B200, "nvlink5", 2, 38.8, 550),
        (B200, "nvlink5", 4, 36.4, 392),
        (B200, "nvlink5", 8, 31.4, 357),
    ],
)
@pytest.mark.parametrize(
    ("decode", "prompt"), [(0, 1024), (32, 128), (64, 961), (1024, 1), (2, 4096)]
)
def test_increment_and_parity(
    target: Path, fabric: str, tp: int, us: float, gb_s: int, decode: int, prompt: int
) -> None:
    cm = _core.CostModel(str(CFG), str(target), PROFILE)
    plan = Plan(tp=tp, weight_format="fp8", prefill_allreduce=fabric)
    state = State(contexts=np.full(decode, 64.0), prefill_tokens=prompt, prefill_context=63)
    result = json.loads(cm.step(plan.to_json(), state.to_json()))
    row = result["layers"][0]
    base = json.loads(cm.step(replace(plan, prefill_allreduce=None).to_json(), state.to_json()))
    if decode:
        payload = replace(state, prefill_tokens=0, prefill_context=0).to_json()
        original = json.loads(cm.step(plan.to_json(), payload))["layers"][0]["t_sync"]
    else:
        # One startup per reduction even without any decodes.
        original = 2 * 2e-6

    # 4096 channels in BF16, so 1024 rows reach 8 MiB. Already cached positions
    # do not communicate again. Both output projections reduce over TP.
    first = min(prompt, max(0, 1024 - decode))
    extra = first / 1024 * us * 1e-6 + (prompt - first) * 8192 / (gb_s * 1e9)
    assert row["t_sync"] == pytest.approx(original + 2 * extra, rel=1e-10)
    for key in ("t_comp", "t_read"):
        assert row[key] == base["layers"][0][key]
    assert result["capacity_used"] == base["capacity_used"]
    assert cm.step_time(plan.to_json(), state.to_json()) == result["tpot"]

    model = layers.from_config(CFG.parent.name, json.loads(CFG.read_text()))
    ref = CostModel(model, ref_machine.load(target), Calib(prefill_profile="vllm"))
    expected = ref.step(plan, state)
    assert result["tpot"] == pytest.approx(expected.tpot, rel=1e-9)
    assert row["t_sync"] == pytest.approx(expected.layers[0].t_sync, rel=1e-9)
    terms = placement.layer_terms(ref, model.layers[0], plan, state)
    legacy = placement.layer_terms(
        ref, model.layers[0], replace(plan, prefill_allreduce=None), state
    )
    assert terms.t_const - legacy.t_const == pytest.approx(
        row["t_sync"] - base["layers"][0]["t_sync"], abs=1e-15
    )


def test_unsupported_and_fitted_cases_keep_the_original_collective() -> None:
    cm = _core.CostModel(str(CFG), str(H100), PROFILE)
    bare = _core.CostModel(str(CFG), str(H100))
    h200 = ROOT / "machines/h200x8-nvlink.yaml"
    fitted = _core.CostModel(
        str(CFG), str(h200), "{}", str(public.resolve("public:vllm", h200.stem).path)
    )
    plan = Plan(tp=4, prefill_allreduce="nvlink4")
    chunk = '{"contexts":[64],"prefill_tokens":2048}'
    for model, config, st in (
        (bare, plan, chunk),
        (fitted, plan, chunk),
        (cm, plan, '{"contexts":[512,1024]}'),
        (cm, plan, '{"contexts":[],"prefill_tokens":2048,"source_engine":"sglang"}'),
        (cm, replace(plan, tp=1), chunk),
        (cm, replace(plan, act_format="fp16"), chunk),
    ):
        legacy = replace(config, prefill_allreduce=None)
        assert model.step(config.to_json(), st) == model.step(legacy.to_json(), st)
    with pytest.raises(ValueError, match="prefill_allreduce"):
        Plan(prefill_allreduce="unknown")
    with pytest.raises(ValueError, match="unknown"):
        cm.step('{"prefill_allreduce":"unknown"}', chunk)


def test_explicit_slower_link_is_respected() -> None:
    hw = machine.load(H100).data
    hw["topology"][0]["bytes_per_s"] = 1e11
    cm = _core.CostModel.from_machine_json(str(CFG), json.dumps(hw), PROFILE)
    plan = Plan(tp=2, prefill_allreduce="nvlink4")
    st = '{"contexts":[],"prefill_tokens":2048}'
    legacy = replace(plan, prefill_allreduce=None)
    # The explicit 100 GB/s is below both measured segment rates.
    a, b = (json.loads(cm.step(p.to_json(), st)) for p in (plan, legacy))
    assert a["layers"][0]["t_sync"] == pytest.approx(b["layers"][0]["t_sync"])


def test_expert_parallel_keeps_dispatch_and_combine() -> None:
    cfg = ROOT / "models/gpt-oss-20b/config.json"
    cm = _core.CostModel(str(cfg), str(H100), PROFILE)
    plan = Plan(tp=2, expert_parallel=True, prefill_allreduce="nvlink4")
    state = '{"contexts":[],"prefill_tokens":256}'
    a, b = (
        json.loads(cm.step(p.to_json(), state))["layers"][0]
        for p in (plan, replace(plan, prefill_allreduce=None))
    )
    # Only the attention reduction. The FFN uses all-to-all with EP.
    size = 256 * 2880 * 2
    expected = size / (8 * 1024**2) * 41.2e-6 - size / 450e9
    assert a["t_sync"] - b["t_sync"] == pytest.approx(expected, abs=1e-15)


def test_speculation_only_extends_the_local_decode_payload() -> None:
    cfg = ROOT / "models/deepseek-v3/config.json"
    cm = _core.CostModel(str(cfg), str(B200), PROFILE)
    plan = Plan(tp=4, dp=2, weight_format="fp8", prefill_allreduce="nvlink5")
    # Five decodes across two replicas. The first sees three decodes plus their
    # drafts. The last prompt row crosses the 8 MiB boundary on this rank.
    state = State(
        contexts=np.array([5.0, 30.0, 7.0, 60.0, 42.0]),
        spec_k=1,
        acceptance=(0.75,),
        prefill_tokens=580,
    )
    row = json.loads(cm.step(plan.to_json(), state.to_json()))["layers"][0]
    dec = replace(state, prefill_tokens=0)
    old = json.loads(cm.step(plan.to_json(), dec.to_json()))["layers"][0]
    small = 8 * 1024**2 - 6 * 7168 * 2
    large = 580 * 7168 * 2 - small
    delta = small / (8 * 1024**2) * 36.4e-6 + large / 392e9
    assert row["t_sync"] - old["t_sync"] == pytest.approx(2 * delta, abs=1e-15)
    model = layers.from_config(cfg.parent.name, json.loads(cfg.read_text()))
    ref = CostModel(model, ref_machine.load(B200), Calib(prefill_profile="vllm"))
    assert ref.step(plan, state).layers[0].t_sync == pytest.approx(row["t_sync"], rel=1e-9)


def test_chunked_prefill_charges_each_uncached_row_once() -> None:
    cm = _core.CostModel(str(CFG), str(H100), PROFILE)
    plan = Plan(tp=2, prefill_allreduce="nvlink4")
    step = simulate.cached(cm.step_time)
    times = []
    for p in (plan, replace(plan, prefill_allreduce=None)):
        pj = p.to_json()
        t, steps = disagg.prefill_time(cm, json.loads(pj), 1792, 512, cached=1024)
        assert steps == 2
        inst = simulate.Instance("colocated", pj, 1, 512, prefix=lambda _: 1024)
        req = simulate.Req(0.0, 1792, 1)
        simulate.simulate(step, [inst], [req])
        assert req.cached == 1024
        assert req.first_token == pytest.approx(t, rel=1e-9)
        times.append(t)
    # 32 layers, two reductions per layer. Both chunks fit in the first segment.
    delta = 768 / 1024 * 41.2e-6 - 768 * 8192 / 450e9
    assert times[0] - times[1] == pytest.approx(32 * 2 * delta, abs=1e-12)
