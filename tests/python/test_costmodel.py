"""Reference cost model v3: properties (cost-model.md §13) and Monte-Carlo checks of † formulas."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import (
    CostModel,
    Plan,
    State,
    expected_max_normal,
    fill_fastest_first,
    touched_probability,
)

ROOT = Path(__file__).resolve().parents[2]
RNG = np.random.default_rng(20261205)


def model(name: str) -> layers.ModelLayers:
    cfg = json.loads((ROOT / "models" / name / "config.json").read_text(encoding="utf-8"))
    return layers.from_config(name, cfg)


def machine(name: str) -> dict[str, Any]:
    return ref_machine.load(ROOT / "machines" / f"{name}.yaml")


def ctx(b: int, c: float) -> State:
    return State(contexts=np.full(b, c))


# ---- formulas -----------------------------------------------------------------------------


def test_tokens_per_step_uses_per_position_acceptance() -> None:
    s = State(contexts=np.ones(1), spec_k=3, acceptance=(0.8, 0.5, 0.5))
    assert s.tokens_per_step() == pytest.approx(1 + 0.8 + 0.4 + 0.2)
    with pytest.raises(ValueError, match="acceptance"):
        State(contexts=np.ones(1), spec_k=2, acceptance=(0.5,)).tokens_per_step()


def _systematic_topk(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Madow systematic sampling: k distinct experts with inclusion probabilities exactly p."""
    cum = np.concatenate([[0.0], np.cumsum(p)])
    u = rng.random() + np.arange(round(p.sum()))
    return np.searchsorted(cum, u, side="right") - 1


@pytest.mark.parametrize("skew", [0.0, 1.2])
def test_touched_probability_matches_monte_carlo(skew: float) -> None:
    e, k, tokens, trials = 64, 8, 12, 4000
    w = 1.0 / np.arange(1, e + 1) ** skew
    p = k * w / w.sum()
    p = np.minimum(p, 1.0)
    p *= k / p.sum()
    hits = np.zeros(e)
    for _ in range(trials):
        touched = np.zeros(e, dtype=bool)
        for _ in range(tokens):
            touched[_systematic_topk(p, RNG)] = True
        hits += touched
    mc = hits / trials
    formula = touched_probability(p, tokens, rho=1.0)
    assert np.max(np.abs(mc - formula)) < 0.035


def test_expected_max_normal_matches_monte_carlo() -> None:
    mu = np.array([1.0, 1.2, 0.9, 1.1])
    var = np.array([0.04, 0.09, 0.01, 0.05])
    draws = np.maximum(RNG.normal(mu, np.sqrt(var), size=(200_000, 4)), 0).max(axis=1)
    assert expected_max_normal(mu, var) == pytest.approx(draws.mean(), rel=5e-3)
    assert expected_max_normal(np.array([2.0]), np.array([0.0])) == 2.0


def test_slowest_ep_device_bytes_match_monte_carlo() -> None:
    """E[max_d touched bytes_d] (normal approximation) vs sampled routing."""
    e, k, tokens, ep, trials = 128, 8, 64, 8, 3000
    w = 1.0 / np.arange(1, e + 1) ** 0.8
    p = k * w / w.sum()
    groups = np.array_split(np.arange(e), ep)
    pt = touched_probability(p, tokens, 1.0)
    mu = np.array([pt[g].sum() for g in groups])
    var = np.array([(pt[g] * (1 - pt[g])).sum() for g in groups])
    approx = expected_max_normal(mu, var)
    sampled = []
    for _ in range(trials):
        touched = np.zeros(e, dtype=bool)
        for _ in range(tokens):
            touched[_systematic_topk(p, RNG)] = True
        sampled.append(max(touched[g].sum() for g in groups))
    assert approx == pytest.approx(np.mean(sampled), rel=0.05)


# ---- step properties ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def llama8() -> layers.ModelLayers:
    return model("llama-3.1-8b")


def test_single_stage_reduces_to_stage_plus_cpu(llama8: layers.ModelLayers) -> None:
    r = CostModel(llama8, machine("h100-host")).step(Plan(), ctx(8, 4096))
    assert r.cycle == pytest.approx(r.stage_times[0] + r.t_cpu)
    assert r.tpot == r.cycle
    assert r.feasible


def test_batch1_decode_is_hbm_bound_near_weight_read_time(llama8: layers.ModelLayers) -> None:
    r = CostModel(llama8, machine("h100-host")).step(Plan(), ctx(1, 1024))
    weight_read = 2 * 8.03e9 / 3.35e12
    assert weight_read < r.tpot < 1.25 * weight_read
    assert all(lc.bottleneck == "read:hbm" for lc in r.layers)


@pytest.mark.parametrize("mach", ["h100-host", "corsair-1card", "sn40l-8"])
def test_monotone_in_batch_context_and_slow_bytes(llama8: layers.ModelLayers, mach: str) -> None:
    m = machine(mach)
    cm = CostModel(llama8, m)
    tiers = [t["name"] for t in m["device"]["tiers"]]
    tp = 8 if m["device_count"] >= 8 else 1
    plan = Plan(tp=tp, default_placement={tiers[0]: 0.5, tiers[1]: 0.5})
    base = cm.step(plan, ctx(4, 2048)).tpot
    assert cm.step(plan, ctx(8, 2048)).tpot >= base
    assert cm.step(plan, ctx(4, 8192)).tpot >= base
    slower = dataclasses.replace(plan, default_placement={tiers[0]: 0.3, tiers[1]: 0.7})
    assert cm.step(slower, ctx(4, 2048)).tpot >= base


def test_non_increasing_in_bandwidth(llama8: layers.ModelLayers) -> None:
    m = machine("h100-host")
    fast = copy.deepcopy(m)
    for p in fast["device"]["paths"]:
        p["read_bytes_per_s"] *= 2
    plan = Plan(default_placement={"hbm": 0.8, "host": 0.2})
    assert (
        CostModel(llama8, fast).step(plan, ctx(4, 4096)).tpot
        <= CostModel(llama8, m).step(plan, ctx(4, 4096)).tpot
    )


def test_pipeline_throughput_non_decreasing_in_groups() -> None:
    m70 = model("llama-3.1-70b")
    cm = CostModel(m70, machine("h100x8-nvlink"))
    prev = 0.0
    for g in (1, 2, 4):
        r = cm.step(Plan(tp=2, pp=4, groups_in_flight=g), ctx(8, 2048))
        assert r.throughput >= prev * (1 - 1e-12)
        prev = r.throughput


def test_in_memory_compute_resident_weights_have_no_read_cost(llama8: layers.ModelLayers) -> None:
    cm = CostModel(llama8, machine("corsair-2card-bridged"))
    plan = Plan(tp=16, weight_format="mxint4", compute_format="mxint4", kv_format="fp8",
                default_placement={"sram": 1.0}, placement={"kv": {"lpddr": 1.0}})  # fmt: skip
    r = cm.step(plan, ctx(1, 128))
    # 8 KV heads over TP=16: each device holds one KV head (1/8 of the cache).
    kv_time = 128 * 2 * 8 * 128 * 1.0 / 8 / 50e9  # per-device KV bytes at LPDDR speed, per layer
    for lc in r.layers:
        assert lc.t_read == pytest.approx(kv_time + 120e-9)  # KV read + LPDDR latency only
    assert not r.feasible  # 4.3 GB of weights do not fit in 16 x 237.5 MB of usable SRAM


def test_cold_expert_tiering_is_hal_only() -> None:
    q = model("qwen3-30b-a3b")
    m = machine("h100-host")
    tiers = ["hbm"] * 96 + ["host"] * 32
    plan = Plan(expert_tiers=tiers)
    cm = CostModel(q, m)
    engine = cm.step(plan, ctx(4, 1024))
    hal = cm.step(plan, ctx(4, 1024), hal=True)
    assert not engine.realisable_engine and hal.realisable_engine
    assert any(lc.t_cold > 0 for lc in hal.layers)


def test_fill_fastest_first_spills_in_order() -> None:
    d = model("deepseek-v3")
    m = machine("h100x8-nvlink")
    st = ctx(1, 4096)
    plan = fill_fastest_first(d, m, Plan(tp=8, weight_format="fp8", kv_format="fp8"), st)
    assert plan.default_placement is not None
    assert set(plan.default_placement) == {"hbm", "host"}
    assert plan.default_placement["hbm"] > plan.default_placement["host"]
    r = CostModel(d, m).step(plan, st)
    assert r.feasible
    assert any(
        lc.bottleneck.startswith("read:pcie") or lc.bottleneck.startswith("node:")
        for lc in r.layers
    )


def test_sliding_window_caps_kv_and_attention() -> None:
    """Mistral-7B-v0.1 (4096-token window on every layer): beyond the window, TPOT and KV stop
    growing with context; without the window they keep growing."""
    from lamport.reference.bounds import kv_bytes_per_request  # noqa: PLC0415

    cfg = json.loads(
        (ROOT / "models" / "mistral-7b-v0.1" / "config.json").read_text(encoding="utf-8")
    )
    win = layers.from_config("m", cfg)
    full = layers.from_config("m", {k: v for k, v in cfg.items() if k != "sliding_window"})
    assert {la.window for la in win.layers} == {4096}
    assert {la.window for la in full.layers} == {None}
    m = machine("h100-host")
    t = [CostModel(x, m).step(Plan(), ctx(8, c)).tpot for x in (win, full) for c in (4096, 32768)]
    assert t[0] == pytest.approx(t[1])  # windowed: same TPOT at 4k and 32k
    assert t[2] == pytest.approx(t[0]) and t[3] > 1.2 * t[2]  # full attention keeps growing
    assert kv_bytes_per_request(win, 32768, "bf16") == kv_bytes_per_request(win, 4096, "bf16")
    assert kv_bytes_per_request(full, 32768, "bf16") == 8 * kv_bytes_per_request(full, 4096, "bf16")


def test_expert_format_reproduces_gpt_oss_checkpoint_bytes() -> None:
    """gpt-oss-20b with MXFP4 experts and BF16 elsewhere: the weights one device holds match the
    checkpoint's total_size (13,761,264,768 B); the only gap is the experts' biases, which the
    model stores in BF16 and the plan costs at the expert format (< 0.1%)."""
    cfg = json.loads((ROOT / "models" / "gpt-oss-20b" / "config.json").read_text(encoding="utf-8"))
    model = layers.from_config("gpt-oss-20b", cfg)
    cm = CostModel(model, machine("h100-host"))
    plan = Plan(expert_format="mxfp4", default_placement={"hbm": 1.0})
    w = sum(sum(cm._layer_weight_bytes(la, plan).values()) for la in model.layers)
    w += 2 * model.vocab * model.hidden * 2 + model.hidden * 2  # embedding, LM head, final norm
    assert w == pytest.approx(13_761_264_768, rel=1e-3)
    bf16 = sum(sum(cm._layer_weight_bytes(la, Plan()).values()) for la in model.layers)
    assert bf16 > 2.8 * w  # all-BF16 layers alone: ~2.9x the whole MXFP4 checkpoint


def test_sparse_attention_reads_top_k_at_long_context() -> None:
    """DeepSeek-V3.2 vs V3 on 16 SN40L sockets: the indexer costs a little at short context,
    and reading only the top-2048 tokens' latent KV wins as context grows."""
    from lamport.reference.costmodel import fill_fastest_first  # noqa: PLC0415

    mc = machine("sn40l-16")
    tpot = {}
    for name in ("deepseek-v3", "deepseek-v3.2"):
        cfg = json.loads((ROOT / "models" / name / "config.json").read_text(encoding="utf-8"))
        m = layers.from_config(name, cfg)
        for c in (1024, 65536):
            st = ctx(32, c)
            r = CostModel(m, mc).step(fill_fastest_first(m, mc, Plan(tp=16), st), st)
            assert r.feasible
            tpot[(name, c)] = r.tpot
    assert 1.0 < tpot[("deepseek-v3.2", 1024)] / tpot[("deepseek-v3", 1024)] < 1.2
    assert tpot[("deepseek-v3.2", 65536)] / tpot[("deepseek-v3", 65536)] < 0.5


def test_chunked_attention_reads_the_current_chunk() -> None:
    """Llama 4 Scout (8,192-token chunks on 36 of 48 layers) on 8 H100s: inside the first chunk
    chunking changes nothing; past it, chunked layers read only the current chunk (the step is
    a sawtooth over context) and store at most one chunk per request, so TPOT and KV grow 4x
    slower than with full attention: only the 12 global layers keep growing."""
    from lamport.reference.bounds import kv_bytes_per_request  # noqa: PLC0415
    from lamport.reference.costmodel import fill_fastest_first  # noqa: PLC0415

    cfg = json.loads((ROOT / "models" / "llama-4-scout" / "config.json").read_text("utf-8"))
    text = {k: v for k, v in cfg["text_config"].items() if k != "attention_chunk_size"}
    chunked = layers.from_config("scout", cfg)
    full = layers.from_config("scout-full", {**cfg, "text_config": text})
    assert sum(la.chunk == 8192 for la in chunked.layers) == 36
    assert all(la.chunk is None for la in full.layers)
    mc = machine("h100x8-nvlink")

    def tpot(m: layers.ModelLayers, c: float) -> float:
        st = ctx(8, c)  # full attention's KV still fits in HBM at 69k
        r = CostModel(m, mc).step(fill_fastest_first(m, mc, Plan(tp=8), st), st)
        assert r.feasible
        return r.tpot

    assert tpot(chunked, 4096) == pytest.approx(tpot(full, 4096))
    assert tpot(chunked, 8192) < tpot(chunked, 8191)  # a new chunk starts empty
    # Between two contexts at the same point of a chunk, only the 12 global layers grow.
    lo, hi = 8192 + 4096, 8192 * 8 + 4096
    growth = (tpot(chunked, hi) - tpot(chunked, lo)) / (tpot(full, hi) - tpot(full, lo))
    assert growth == pytest.approx(12 / 48, abs=0.02)
    assert tpot(full, hi) > 1.3 * tpot(chunked, hi)
    kv = {c: kv_bytes_per_request(chunked, c, "bf16") for c in (8192, 65536)}
    per_layer_token = kv_bytes_per_request(full, 1, "bf16") / 48
    assert kv[65536] == pytest.approx(kv[8192] + 12 * per_layer_token * (65536 - 8192))


def test_recurrent_state_scales_with_batch_not_context() -> None:
    """Qwen3-Next: its 36 Gated DeltaNet layers keep a fixed state per request (32 v-heads x
    128 x 128 SSM state, plus the 3-step convolution state over 8,192 channels), so their memory
    grows with the batch but not with context; the 12 full-attention layers' KV grows with
    both. The state is read and written every step, and its format is a plan variable."""
    from lamport.reference.costmodel import fill_fastest_first  # noqa: PLC0415
    from lamport.reference.layers import stored_bytes  # noqa: PLC0415

    cfg = json.loads((ROOT / "models" / "qwen3-next-80b-a3b" / "config.json").read_text("utf-8"))
    m = layers.from_config("qwen3-next", cfg)
    gdn = [la for la in m.layers if la.ssm_state]
    full = [la for la in m.layers if la.kv_elements_per_token]
    assert (len(gdn), len(full), len(m.mtp_layers)) == (36, 12, 1)
    assert (gdn[0].ssm_state, gdn[0].conv_state) == (32 * 128 * 128, 8192 * 3)

    def stored(layer: layers.Layer, b: int, c: float, sb: float = 2.0) -> float:
        st = ctx(b, c)
        return stored_bytes(layer, [st.contexts], st, 2.0, sb)

    per_request = 32 * 128 * 128 * 2 + 8192 * 3 * 2
    assert stored(gdn[0], 8, 1000) == stored(gdn[0], 8, 32000) == 8 * per_request
    assert stored(gdn[0], 16, 1000) == 2 * stored(gdn[0], 8, 1000)
    assert stored(gdn[0], 8, 1000, sb=4.0) == 8 * (32 * 128 * 128 * 4 + 8192 * 3 * 2)
    assert stored(full[0], 8, 32000) == 32 * stored(full[0], 8, 1000)

    mc = machine("h100x8-nvlink")

    def tpot(b: int, c: float, state_format: str | None = None) -> float:
        st = ctx(b, c)
        plan = fill_fastest_first(m, mc, Plan(tp=8, state_format=state_format), st)
        r = CostModel(m, mc).step(plan, st)
        assert r.feasible
        return r.tpot

    assert tpot(64, 1000, "fp32") > tpot(64, 1000)  # twice the SSM-state bytes per step
    # Context only grows the 12 attention layers: 32x the context costs far less than 32x.
    assert tpot(64, 32000) < 3 * tpot(64, 1000)


def test_scaled_fp4_resolves_to_fp4_compute_peak() -> None:
    """nvfp4 / mxfp4 storage formats execute on native fp4 tensor cores on B200 and MI355X,
    and fall back to bf16 on GPUs without fp4 (H100)."""
    m70 = model("llama-3.1-70b")
    st = State(contexts=np.array([1.0]), prefill_tokens=4096)
    b200 = machine("b200x8-nvlink")
    cm_b = CostModel(m70, b200)
    r_fp8 = cm_b.step(Plan(tp=2, weight_format="fp8", kv_format="bf16"), st)
    r_fp4 = cm_b.step(Plan(tp=2, weight_format="nvfp4", kv_format="bf16"), st)
    assert r_fp4.cycle < 0.7 * r_fp8.cycle  # native FP4 is faster than FP8, not 4x slower BF16
    assert cm_b._compute_format(Plan(weight_format="nvfp4")) == "fp4"
    assert cm_b._compute_format(Plan(weight_format="mxfp4")) == "fp4"
    cm_h = CostModel(m70, machine("h100x8-nvlink"))
    assert cm_h._compute_format(Plan(weight_format="nvfp4")) == "bf16"


def test_attention_compute_uses_act_format_peak() -> None:
    """FlashAttention multiplies BF16 activations with K/V rather than running at FP4 GEMM peak:
    long-context prefill attention time on B200 nvfp4 matches bf16 attention peak."""
    m70 = model("llama-3.1-70b")
    cm = CostModel(m70, machine("b200x8-nvlink"))
    st_short = State(contexts=np.array([1.0]), prefill_tokens=1024, prefill_context=0)
    st_long = State(contexts=np.array([1.0]), prefill_tokens=1024, prefill_context=16384)
    p_fp4 = Plan(tp=2, weight_format="nvfp4", act_format="bf16", kv_format="bf16")
    p_bf16 = Plan(tp=2, weight_format="bf16", act_format="bf16", kv_format="bf16")
    # Adding 16k prefill_context changes only attention FLOPs (same GEMM tokens), so the delta in
    # t_comp must be identical between nvfp4 and bf16 plans.
    d_fp4 = cm.step(p_fp4, st_long).layers[0].t_comp - cm.step(p_fp4, st_short).layers[0].t_comp
    d_bf16 = cm.step(p_bf16, st_long).layers[0].t_comp - cm.step(p_bf16, st_short).layers[0].t_comp
    assert d_fp4 == pytest.approx(d_bf16, rel=1e-9)


def test_moe_tile_quantization_lifts_prefill_and_is_monotone() -> None:
    """Grouped-GEMM tile-height padding raises small-tokens-per-expert MoE prefill compute above
    unpadded FLOPs and stays monotonically non-decreasing in prefill tokens."""
    m = model("gpt-oss-120b")
    cm = CostModel(m, machine("b200x8-nvlink"))
    plan = Plan(tp=1, weight_format="bf16", expert_format="mxfp4", kv_format="bf16")
    prev = 0.0
    for n in (64, 256, 922, 4096, 7373):
        tc = cm.step(plan, State(contexts=np.array([1.0]), prefill_tokens=n)).layers[0].t_comp
        assert tc >= prev
        prev = tc
    # At 922 tokens across 128 experts (top-4 -> 28.8 tok/expert), BLOCK_M=64 pads each expert to
    # 64 rows (> 2x unpadded expert FLOPs).
    layer = m.layers[0]
    assert layer.moe is not None
    raw_exp_flops = 2.0 * 923.0 * layer.moe.top_k * layer.moe.params_per_expert
    raw_t = raw_exp_flops / (cm.mv.peak("bf16") * float(cm.mv.compute["efficiency"]["prefill"]))
    actual_t = cm.step(plan, State(contexts=np.array([1.0]), prefill_tokens=922)).layers[0].t_comp
    assert actual_t > 1.8 * raw_t


def test_subbyte_dequant_applies_only_without_native_4bit_compute() -> None:
    """MXFP4 experts incur 2x software dequantization compute overhead on Hopper/CDNA3 (no native
    fp4 compute peak) and none on Blackwell/CDNA4 (native fp4 listed); pure decode remains
    memory-bound."""
    m = model("gpt-oss-120b")
    st_pf = State(contexts=np.array([1.0]), prefill_tokens=7373)
    p_mxfp4 = Plan(tp=2, weight_format="bf16", expert_format="mxfp4", kv_format="bf16")
    p_bf16 = Plan(tp=2, weight_format="bf16", kv_format="bf16")
    cm_h = CostModel(m, machine("h100x8-nvlink"))
    cm_b = CostModel(m, machine("b200x8-nvlink"))
    # On H100 (no native fp4): MXFP4 experts take > 1.5x BF16 compute time during prefill.
    assert (
        cm_h.step(p_mxfp4, st_pf).layers[0].t_comp > 1.5 * cm_h.step(p_bf16, st_pf).layers[0].t_comp
    )
    # On B200 (native fp4): no software dequantization penalty.
    assert cm_b.step(p_mxfp4, st_pf).layers[0].t_comp == pytest.approx(
        cm_b.step(p_bf16, st_pf).layers[0].t_comp, rel=1e-9
    )
    # On H100 pure decode (batch 16), HBM reads still dominate dequantized expert compute.
    r_dec = cm_h.step(p_mxfp4, ctx(16, 1024))
    assert r_dec.layers[0].t_read > r_dec.layers[0].t_comp
