"""Independent model of vLLM's and SGLang's tensor-parallel refusals, for the legality tables.

Engine profiles, rollout steps R0.5 and R4 (``docs/design/engine-profiles.md`` §10.1). Each rule
was read from the engine's source at the pinned commit (``VLLM_COMMIT``, ``SGLANG_COMMIT``);
none comes from Lamport's inventory or its profiles. The facts are read straight from each
model's Hugging Face config, so this is a second implementation that Lamport's split search is
tested against, not a copy of it.

    python tools/legality_oracle.py            # rewrite tests/fixtures/legality/*.json
    python tools/legality_oracle.py --check    # fail if a committed table is out of date

The domain is the splits Lamport's search enumerates with the default space: ``tp·dp·pp = n``
for every device count ``n`` up to ``MAX_DEVICES``, ``pp`` at most the layer count, and an
expert-parallel variant for MoE models when ``tp·dp > 1``. Without expert parallelism the ``dp``
ranks are independent engine replicas, so each engine runs ``tp x pp``; with it, one engine runs
``dp`` DP ranks (``engine.rs``, the launch mapping).

Each rule has a class:

- ``unit``: a dimension the TP group must split into whole units. These rules are engine-neutral,
  and both the Rust search and the Python reference must apply them.
- ``engine``: specific to vLLM. Only the Rust search with ``engines = [vllm]`` applies them.
- ``known_open``: vLLM refuses, but Lamport doesn't check yet; the tests tolerate Lamport
  admitting these. None since rollout step R2b (the vLLM profile drives the search).

The table lists, per model, the refused splits ``"tp,dp,pp,ep"`` grouped by the rule ids that
refuse them (``"q_heads+vocab"``); every other split in the domain is legal.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "legality" / "vllm-0.34.0.json"
VLLM_VERSION = "0.34.0"
VLLM_COMMIT = "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca"
SGLANG_FIXTURE = ROOT / "tests" / "fixtures" / "legality" / "sglang-1.0.0.json"
SGLANG_VERSION = "1.0.0"
SGLANG_COMMIT = "168f85b3a1d85935da845cef2dd7fdd777329db1"
MAX_DEVICES = 64

# id -> (class, source at VLLM_COMMIT)
RULES: dict[str, tuple[str, str]] = {
    "q_heads": (
        "unit",
        "vllm/config/model.py verify_with_parallel_config: total_num_attention_heads % tp",
    ),
    "kv_heads": (
        "unit",
        "layers/linear.py QKVParallelLinear: divide(tp, kv) or divide(kv, tp)",
    ),
    "dense_mlp": (
        "unit",
        "layers/linear.py Merged/ColumnParallelLinear: divide(output_size, tp)",
    ),
    "moe_intermediate": (
        "unit",
        "layers/fused_moe/config.py: intermediate_size % moe_tp",
    ),
    "gdn_v_heads": (
        "unit",
        "layers/mamba/gdn/qwen_gdn_linear_attn.py: divide(num_v_heads, tp)",
    ),
    "gdn_k_heads": (
        "unit",
        "qwen_gdn_linear_attn.py floor-divides num_k_heads by tp (unchecked; refused by Lamport)",
    ),
    "kda_heads": (
        "unit",
        "layers/mamba/gdn/kimi_gdn_linear_attn.py: assert num_heads % tp_size == 0",
    ),
    "mamba_heads": (
        "unit",
        "layers/mamba/mamba_mixer2.py: num_heads % tp == 0",
    ),
    "mamba_groups": (
        "unit",
        "mamba_mixer2.py: n_groups % tp == 0 or n_groups == 1",
    ),
    "o_groups": (
        "unit",
        "models/deepseek_v4/common/grouped_wo_a.py: divide(n_groups, tp_size)",
    ),
    "vocab": (
        "engine",
        "layers/vocab_parallel_embedding.py: divide(pad_vocab_size(vocab, 64), tp)",
    ),
    "gpt_oss_world": (
        "engine",
        "models/gpt_oss.py: intermediate_size % world_size (tp*pp, *dp in one engine)",
    ),
    "tp_gt_experts": (
        "engine",
        "models/qwen2_moe.py, qwen3_moe.py, qwen3_next.py, ernie45_moe.py: tp_size > experts "
        "refused",
    ),
    "vision_heads": (
        "engine",
        "siglip.py, qwen2_5_vl.py, mllama4.py: divide(num_heads, tp) in the vision tower",
    ),
    "vision_mlp": (
        "engine",
        "vision MLP via linear.py ColumnParallelLinear: divide(intermediate_size, tp)",
    ),
    "fp8_block": (
        "engine",
        "layers/quantization/utils/fp8_utils.py: per-TP shard % block size",
    ),
}


def _nemotron_moe(tc: dict[str, Any]) -> tuple[list[int], list[int], int, int]:
    """Nemotron-H: the dense MLP, or for Nemotron 3 "E" layers the routed and shared experts."""
    if not tc.get("n_routed_experts"):
        return [tc["intermediate_size"]], [], 0, 0
    shared = tc["moe_shared_expert_intermediate_size"] * tc.get("n_shared_experts", 0)
    return [], [shared] if shared else [], tc["moe_intermediate_size"], tc["n_routed_experts"]


def _ffn_facts(tc: dict[str, Any]) -> tuple[list[int], list[int], int, int]:  # noqa: PLR0912
    """Dense MLPs, shared experts, MoE intermediate width, and routed expert count."""
    mt = tc["model_type"]
    dense: list[int] = []
    shared: list[int] = []
    moe_inter, experts = 0, 0
    if mt == "nemotron_h":
        return _nemotron_moe(tc)
    if mt == "qwen":
        # Each QWenMLP branch uses half the combined width in the HF config.
        return [tc["intermediate_size"] // 2], [], 0, 0
    if mt == "kimi_linear":
        experts, moe_inter = tc["num_experts"], tc["moe_intermediate_size"]
        if tc.get("first_k_dense_replace", 0) > 0:
            dense = [tc["intermediate_size"]]
        n_shared = tc.get("num_shared_experts") or 0
        if n_shared:
            shared = [moe_inter * n_shared]
    elif tc.get("n_routed_experts"):
        experts, moe_inter = tc["n_routed_experts"], tc["moe_intermediate_size"]
        if tc.get("first_k_dense_replace", 0) > 0:
            dense = [tc["intermediate_size"]]
        if tc.get("n_shared_experts"):
            shared = [moe_inter * tc["n_shared_experts"]]
    elif mt.startswith("llama4"):
        experts, moe_inter = tc["num_local_experts"], tc["intermediate_size"]
        shared = [tc["intermediate_size"]]
        if tc.get("interleave_moe_layer_step", 1) > 1:
            dense = [tc["intermediate_size_mlp"]]
    elif mt in ("gpt_oss", "minimax_m2"):
        experts, moe_inter = tc["num_local_experts"], tc["intermediate_size"]
    elif mt == "ernie4_5_moe":
        experts, moe_inter = tc["moe_num_experts"], tc["moe_intermediate_size"]
        if tc.get("moe_layer_start_index", 1) > 0:
            dense = [tc["intermediate_size"]]
        if tc.get("moe_num_shared_experts"):
            shared = [moe_inter * tc["moe_num_shared_experts"]]
    elif tc.get("num_experts"):
        experts, moe_inter = tc["num_experts"], tc["moe_intermediate_size"]
        if tc.get("shared_expert_intermediate_size"):
            shared = [tc["shared_expert_intermediate_size"]]
        if mt.startswith("gemma4") and tc.get("enable_moe_block"):
            dense = [tc["intermediate_size"]]
    else:
        dense = [tc["intermediate_size"]]
    return dense, shared, moe_inter, experts


def _text_config(c: dict[str, Any]) -> dict[str, Any]:
    """Resolve dense MHA widths directly from each family's configuration."""
    t: dict[str, Any] = c.get("text_config", c)
    if t["model_type"] == "opt":
        return dict(t, intermediate_size=t["ffn_dim"])
    if t["model_type"] not in ("bloom", "gptj", "gpt2"):
        return t
    gpt = t["model_type"] in ("gptj", "gpt2")
    hidden = t.get("n_embd" if gpt else "n_embed") or t["hidden_size"]
    inner = t.get("n_inner") if gpt else None
    return dict(
        t,
        num_hidden_layers=t.get("n_layer") or t["num_hidden_layers"],
        num_attention_heads=t.get("n_head") or t["num_attention_heads"],
        intermediate_size=inner or 4 * hidden,
    )


def facts(c: dict[str, Any]) -> dict[str, Any]:
    """The quantities vLLM's rules test, from one HF config."""
    tc = _text_config(c)
    mt = tc["model_type"]
    f: dict[str, Any] = {"mt": mt, "layers": tc["num_hidden_layers"], "vocab": tc["vocab_size"]}
    f["q"] = tc["num_attention_heads"]
    f["o_groups"] = tc.get("o_groups", 0)
    mla = "kv_lora_rank" in tc or mt == "deepseek_v4"
    kv = [tc.get("num_key_value_heads") or tc["num_attention_heads"]]
    if tc.get("num_global_key_value_heads"):
        kv.append(tc["num_global_key_value_heads"])
    f["kv"] = [] if mla else kv
    dense, shared, moe_inter, experts = _ffn_facts(tc)
    f.update(dense=dense + shared, moe_inter=moe_inter, experts=experts)
    f["gdn"] = None
    if tc.get("linear_num_value_heads"):
        f["gdn"] = (tc["linear_num_key_heads"], tc["linear_num_value_heads"])
    f["kda"] = None
    if mt == "kimi_linear":
        la = tc.get("linear_attn_config") or {}
        f["kda"] = la["num_heads"]
    f["mamba"] = (tc["mamba_num_heads"], tc["n_groups"]) if mt == "nemotron_h" else None
    vc = c.get("vision_config")
    # vLLM TP-shards SigLIP (Gemma 3), the Qwen3 ViT (Qwen3.5) and Llama 4's ViT by default;
    # Gemma 4's tower is HF AutoModel and replicated.
    f["vision"] = None
    if vc and not mt.startswith("gemma4"):
        f["vision"] = (vc.get("num_attention_heads") or vc["num_heads"], vc["intermediate_size"])
    q = c.get("quantization_config") or {}
    f["fp8"] = None
    if q.get("quant_method") == "fp8" and q.get("weight_block_size"):
        b = q["weight_block_size"][0]
        if mt == "deepseek_v4":
            ol = tc["o_lora_rank"]
            # DeepseekV4MLP pads the block-FP8 shared experts to whole blocks per TP rank
            # (vllm/models/deepseek_v4/nvidia/model.py DeepseekV4MLP.__init__ and load_weights).
            rows = [f["o_groups"] * ol]  # wo_b input
            cols = [f["q"] * tc["head_dim"], f["o_groups"] * ol]  # wq_b and wo_a outputs
        elif mt == "minimax_m2":
            # GQA: o_proj is the only row-parallel input. The fused qkv_proj splits into whole
            # heads (head_dim 128, one block each), so its shapes hold whenever the head rules do.
            rows, cols = [f["q"] * tc["head_dim"]], []
        else:
            v, nope = tc["v_head_dim"], tc["qk_nope_head_dim"]
            qk = nope + tc["qk_rope_head_dim"]
            rows = [f["q"] * v, *f["dense"]]  # row-parallel inputs: o_proj, dense and shared down
            cols = [f["q"] * qk, f["q"] * (v + nope)]  # q_b_proj, kv_b_proj
        f["fp8"] = (b, rows + cols)
    return f


def _kv_ok(kv: int, tp: int) -> bool:
    return kv % tp == 0 if tp < kv else tp % kv == 0


def _layer_refusals(f: dict[str, Any], tp: int, ep: bool) -> list[str]:
    """Attention, feed-forward and recurrent-state rules: whole units per TP rank."""
    r: list[str] = []
    if f["q"] % tp:
        r.append("q_heads")
    if f["o_groups"] % tp:
        r.append("o_groups")
    if any(not _kv_ok(k, tp) for k in f["kv"]):
        r.append("kv_heads")
    if any(d % tp for d in f["dense"]):
        r.append("dense_mlp")
    if f["experts"] and f["mt"] != "gpt_oss" and f["moe_inter"] % (1 if ep else tp):
        r.append("moe_intermediate")
    if f["gdn"]:
        k, v = f["gdn"]
        r += ["gdn_v_heads"] * bool(v % tp) + ["gdn_k_heads"] * bool(k % tp)
    if f.get("kda") is not None:
        r += ["kda_heads"] * bool(f["kda"] % tp)
    if f["mamba"]:
        heads, groups = f["mamba"]
        r += ["mamba_heads"] * bool(heads % tp) + ["mamba_groups"] * bool(
            groups != 1 and groups % tp
        )
    return r


def _engine_refusals(f: dict[str, Any], tp: int, dp: int, pp: int, ep: bool) -> list[str]:
    """vLLM-specific rules, and the ones Lamport leaves open until R2."""
    r: list[str] = []
    full_tp_cap = ("qwen2_moe", "qwen3_moe", "qwen3_next", "minimax_m2", "ernie4_5_moe")
    if f["experts"] and f["mt"] in full_tp_cap and tp > f["experts"]:
        r.append("tp_gt_experts")
    if f["mt"] == "gpt_oss" and f["moe_inter"] % (tp * pp * (dp if ep else 1)):
        r.append("gpt_oss_world")
    if f["vision"]:
        heads, inter = f["vision"]
        if heads % tp:
            r.append("vision_heads")
        elif inter % tp:
            r.append("vision_mlp")
    if (-(-f["vocab"] // 64) * 64) % tp:
        r.append("vocab")
    if f["fp8"] and tp > 1:
        b, dims = f["fp8"]
        if any((d // tp) % b for d in dims):
            r.append("fp8_block")
    return r


def refusals(f: dict[str, Any], tp: int, dp: int, pp: int, ep: bool) -> list[str]:
    """Rule ids vLLM refuses this split for; empty if it runs."""
    return _layer_refusals(f, tp, ep) + _engine_refusals(f, tp, dp, pp, ep)


# SGLang 1.0.0. Paths are under python/sglang/srt/ at SGLANG_COMMIT. Every rule is class
# ``engine``: the table is compared with planning for SGLang only.
SGLANG_RULES: dict[str, tuple[str, str]] = {
    "q_heads": ("engine", "models/llama.py LlamaAttention: total_num_heads % attn_tp_size"),
    "kv_heads": ("engine", "layers/linear.py QKVParallelLinear: divide(kv, tp) or divide(tp, kv)"),
    "dense_mlp": (
        "engine",
        "layers/linear.py MergedColumnParallelLinear: output_size % tp, dense and shared MLPs "
        "on the full TP group",
    ),
    "moe_intermediate": (
        "engine",
        "layers/moe/fused_moe_triton/layer.py FusedMoE: intermediate_size % moe_tp_size",
    ),
    "moe_experts": (
        "engine",
        "layers/moe/fused_moe_triton/layer.py FusedMoE: routed experts % moe_ep_size",
    ),
    "tp_gt_experts": (
        "engine",
        "models/qwen3_moe.py (moe_tp), qwen2_moe.py, deepseek_v2.py, glm4_moe.py and "
        "glm4_moe_lite.py (tp): tp > experts",
    ),
    "gdn_v_heads": ("engine", "models/qwen3_next.py in_proj_ba: divide(num_v_heads, attn_tp)"),
    "gdn_k_heads": (
        "engine",
        "models/qwen3_next.py: num_k_heads // attn_tp_size (unchecked; refused by Lamport)",
    ),
    "kda_heads": (
        "engine",
        "models/kimi_linear.py _get_kda_local_num_heads: num_heads % tp_size == 0",
    ),
    "mamba_heads": ("engine", "layers/attention/mamba/mamba.py: num_heads % tp == 0"),
    "mamba_groups": ("engine", "mamba.py: n_groups % tp == 0 or n_groups == 1"),
    "o_groups": (
        "engine",
        "models/deepseek_v4.py: n_local_groups = n_groups // attn_tp_size "
        "(wo_a view needs whole groups)",
    ),
    "vision_heads": ("engine", "layers/attention/vision.py VisionAttention: divide(heads, tp)"),
    "vision_mlp": ("engine", "siglip.py, mllama4.py, qwen3_vl.py, gemma4_vision.py: MLP % tp"),
    "fp8_block": (
        "engine",
        "layers/quantization/fp8.py validate_block_quant_shapes: shards and merged parts % block",
    ),
}


def sglang_facts(c: dict[str, Any]) -> dict[str, Any]:
    """The quantities SGLang's rules test, from one HF config."""
    tc = _text_config(c)
    mt = tc["model_type"]
    f: dict[str, Any] = {"mt": mt, "arch": (c.get("architectures") or [""])[0]}
    f["layers"] = tc["num_hidden_layers"]
    f["q"] = tc["num_attention_heads"]
    f["o_groups"] = tc.get("o_groups", 0)
    mla = "kv_lora_rank" in tc or mt == "deepseek_v4"
    kv = [tc.get("num_key_value_heads") or tc["num_attention_heads"]]
    if tc.get("num_global_key_value_heads"):
        kv.append(tc["num_global_key_value_heads"])
    f["kv"] = [] if mla else kv
    dense, shared, moe_inter, experts = _ffn_facts(tc)
    f.update(dense=dense, shared=shared, experts=experts, moe_inter=moe_inter)
    f["gdn"] = None
    if tc.get("linear_num_value_heads"):
        f["gdn"] = (tc["linear_num_key_heads"], tc["linear_num_value_heads"])
    f["kda"] = None
    if mt == "kimi_linear":
        la = tc.get("linear_attn_config") or {}
        f["kda"] = la["num_heads"]
    f["mamba"] = (tc["mamba_num_heads"], tc["n_groups"]) if mt == "nemotron_h" else None
    vc = c.get("vision_config")
    f["vision"] = None
    if vc and vc.get("intermediate_size"):
        f["vision"] = (vc.get("num_attention_heads") or vc["num_heads"], vc["intermediate_size"])
    q = c.get("quantization_config") or {}
    f["fp8"] = None
    if q.get("quant_method") == "fp8" and q.get("weight_block_size"):
        bn, bk = q["weight_block_size"]
        if mt == "deepseek_v4":
            ol = tc["o_lora_rank"]
            attn_rows = [f["o_groups"] * ol]  # wo_b input
            attn_cols = [f["q"] * tc["head_dim"], f["o_groups"] * ol]  # wq_b and wo_a outputs
        elif mt == "minimax_m2":  # GQA: the fused qkv_proj's parts are whole 128-wide heads
            attn_rows, attn_cols = [f["q"] * tc["head_dim"]], []
        else:
            v, nope = tc["v_head_dim"], tc["qk_nope_head_dim"]
            qk = nope + tc["qk_rope_head_dim"]
            attn_rows = [f["q"] * v]  # o_proj input
            attn_cols = [f["q"] * qk, f["q"] * (v + nope)]  # q_b_proj, kv_b_proj
        f["fp8"] = {
            "bn": bn,
            "bk": bk,
            "attn_rows": attn_rows,
            "attn_cols": attn_cols,
            "ffn": dense + shared,  # gate_up parts and down_proj inputs
        }
    return f


def _sglang_groups(f: dict[str, Any], tp: int, dp: int, ep: bool) -> dict[str, int]:
    """Group sizes in one SGLang engine. With EP: --tp-size tp*dp --attn-dp-size dp."""
    world = tp * dp if ep else tp
    g = {"attn": tp, "full": world, "moe_tp": 1 if ep else world, "moe_ep": world if ep else 1}
    g["shared"] = world
    g["vision_heads"], g["vision_mlp"] = tp, world
    if f["mt"].startswith("gemma4"):
        # gemma4_causal.py and gemma4_vision.py shard over get_parallel().tp_size.
        g["attn"] = g["vision_heads"] = world
    if f["mt"] == "qwen3_next":
        g["shared"] = g["moe_tp"]  # shared expert fused into the MoE on CUDA (qwen2_moe.py)
    if f["mt"].startswith("qwen3_5"):
        g["vision_mlp"] = tp  # qwen3_vl.py: vision MLP on attention TP
    return g


def _fp8_refusal(f: dict[str, Any], g: dict[str, int]) -> bool:
    b = f["fp8"]
    if not b:
        return False

    def sharded(dim: int, n: int, block: int) -> bool:
        return n > 1 and (dim % n != 0 or (dim // n) % block != 0)

    a, w = g["attn"], g["full"]
    bad = any(sharded(d, a, b["bk"]) for d in b["attn_rows"])
    bad |= any(sharded(d, a, b["bn"]) for d in b["attn_cols"])
    bad |= any(sharded(d, w, b["bk"]) for d in b["ffn"])  # down_proj inputs
    # Merged gate_up: every part per partition, even unsharded.
    bad |= any(d % w != 0 or (d // w) % b["bn"] != 0 for d in b["ffn"])
    return bad


def _fp8_moe_misaligned(f: dict[str, Any], g: dict[str, int]) -> bool:
    """A block-FP8 expert shard SGLang can't load: not whole blocks (fp8.py
    create_fp8_moe_weight_) and not refinable to scale blocks of at least 32
    (_tp_refined_moe_block_sizes; MiniMax-M2's 1536 / TP 8 = 192 refines to 64).

    Assumes the Triton runner, SGLang's default on NVIDIA without expert parallelism; Lamport
    passes no --moe-runner-backend. A forced deep_gemm refines only where DEEPGEMM_SCALE_UE8M0
    (SM100, SM120/121), so on H100 it would refuse these splits."""
    b, n = f["fp8"], g["moe_tp"]
    if not b or not f["experts"]:
        return False
    shard = f["moe_inter"] // n
    split = shard % b["bn"] != 0 or (n > 1 and shard % b["bk"] != 0)
    return split and (f["moe_inter"] % b["bn"] != 0 or math.gcd(b["bk"], shard) < 32)


_FULL_TP_EXPERT_CAP = (
    "qwen2_moe",
    "qwen3_next",
    "qwen3_5_moe_text",
    "deepseek_v3",
    "deepseek_v32",
    "deepseek_v4",
    "kimi_k2",
    "glm4_moe",
    "glm4_moe_lite",
    "minimax_m2",
)


def _sglang_moe_refusals(f: dict[str, Any], g: dict[str, int]) -> list[str]:
    if not f["experts"]:
        return []
    r = ["moe_intermediate"] * bool(f["moe_inter"] % g["moe_tp"])
    r += ["moe_experts"] * bool(f["experts"] % g["moe_ep"])
    # qwen3_moe.py checks moe_tp; qwen2_moe.py (Qwen2 MoE, Qwen3-Next, Qwen3.5 MoE), deepseek_v2.py
    # (DeepSeek-V3/V3.2, Kimi-K2), glm4_moe.py and glm4_moe_lite.py (GLM-4 MoE) check the full
    # TP size.
    if (f["mt"] == "qwen3_moe" and g["moe_tp"] > f["experts"]) or (
        f["mt"] in _FULL_TP_EXPERT_CAP and g["full"] > f["experts"]
    ):
        r.append("tp_gt_experts")
    return r


def _sglang_state_refusals(f: dict[str, Any], a: int) -> list[str]:
    """Gated DeltaNet and Mamba-2 heads over attention TP."""
    r: list[str] = []
    if f["gdn"]:
        k, v = f["gdn"]
        r += ["gdn_v_heads"] * bool(v % a) + ["gdn_k_heads"] * bool(k % a)
    if f.get("kda") is not None:
        r += ["kda_heads"] * bool(f["kda"] % a)
    if f["mamba"]:
        heads, groups = f["mamba"]
        r += ["mamba_heads"] * bool(heads % a) + ["mamba_groups"] * bool(groups != 1 and groups % a)
    return r


def sglang_refusals(f: dict[str, Any], tp: int, dp: int, pp: int, ep: bool) -> list[str]:
    """Rule ids SGLang refuses this split for; empty if it runs."""
    del pp  # no SGLang rule swept here reads it (nnodes is 1 without a machine)
    g = _sglang_groups(f, tp, dp, ep)
    a = g["attn"]
    r: list[str] = []
    if f["q"] % a:
        r.append("q_heads")
    if f["o_groups"] % a:
        r.append("o_groups")
    if any(not _kv_ok(k, a) for k in f["kv"]):
        r.append("kv_heads")
    if any(d % g["full"] for d in f["dense"]) or any(s % g["shared"] for s in f["shared"]):
        r.append("dense_mlp")
    r += _sglang_moe_refusals(f, g) + _sglang_state_refusals(f, a)
    if f["vision"]:
        heads, inter = f["vision"]
        if heads % g["vision_heads"]:
            r.append("vision_heads")
        elif inter % g["vision_mlp"]:
            r.append("vision_mlp")
    fp8 = _fp8_refusal(f, g)
    if fp8:
        r.append("fp8_block")
    # Not encoded in the profile because it never decides a verdict: check that here.
    if _fp8_moe_misaligned(f, g) and not r:
        raise AssertionError(f"block-FP8 MoE alone decides {f['arch']} tp{tp} dp{dp} ep{ep}")
    return r


def domain(f: dict[str, Any], n: int) -> list[tuple[int, int, int, bool]]:
    """Splits of ``n`` devices in Lamport's default search space."""
    out = []
    for tp in (d for d in range(1, n + 1) if n % d == 0):
        rest = n // tp
        for dp in (d for d in range(1, rest + 1) if rest % d == 0):
            pp = rest // dp
            if pp > f["layers"]:
                continue
            for ep in (False, True) if f["experts"] and tp * dp > 1 else (False,):
                out.append((tp, dp, pp, ep))
    return out


def key(tp: int, dp: int, pp: int, ep: bool) -> str:
    return f"{tp},{dp},{pp},{int(ep)}"


ENGINES: dict[str, dict[str, Any]] = {
    "vllm": {"fixture": FIXTURE, "version": VLLM_VERSION, "commit": VLLM_COMMIT, "rules": RULES},
    "sglang": {
        "fixture": SGLANG_FIXTURE,
        "version": SGLANG_VERSION,
        "commit": SGLANG_COMMIT,
        "rules": SGLANG_RULES,
    },
}


def build(root: Path = ROOT, engine: str = "vllm") -> dict[str, Any]:
    e = ENGINES[engine]
    read, refuse = (facts, refusals) if engine == "vllm" else (sglang_facts, sglang_refusals)
    models: dict[str, Any] = {}
    for cfg in sorted((root / "models").glob("*/config.json")):
        f = read(json.loads(cfg.read_text(encoding="utf-8")))
        refused = {}
        for n in range(1, MAX_DEVICES + 1):
            for s in domain(f, n):
                if r := refuse(f, *s):
                    refused[key(*s)] = r
        by_reason: dict[str, list[str]] = {}
        for k, r in refused.items():
            by_reason.setdefault("+".join(r), []).append(k)
        models[cfg.parent.name] = dict(sorted(by_reason.items()))
    return {
        "schema": "legality-fixture-v1",
        "engine": engine,
        "version": e["version"],
        "commit": e["commit"],
        "max_devices": MAX_DEVICES,
        "domain": "tp*dp*pp = n for n in 1..max_devices, pp <= layers, ep for MoE when tp*dp > 1",
        "rules": {k: {"class": c, "source": s} for k, (c, s) in e["rules"].items()},
        "models": models,
    }


def render(doc: dict[str, Any]) -> str:
    """One line per (model, reasons) group, so a change shows as a readable diff."""
    head = {k: v for k, v in doc.items() if k != "models"}
    lines = json.dumps(head, indent=1)[:-2] + ',\n "models": {\n'
    models = []
    for name, groups in doc["models"].items():
        body = ",\n".join(f"   {json.dumps(r)}: {json.dumps(keys)}" for r, keys in groups.items())
        models.append(f"  {json.dumps(name)}: {{\n{body}\n  }}")
    return lines + ",\n".join(models) + "\n }\n}\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if a committed table is out of date")
    a = ap.parse_args()
    stale = 0
    for engine, e in ENGINES.items():
        fixture: Path = e["fixture"]
        text = render(build(engine=engine))
        rel = fixture.relative_to(ROOT)
        if a.check:
            if not fixture.exists() or fixture.read_text(encoding="utf-8") != text:
                print(f"{rel} is out of date: run python tools/legality_oracle.py")
                stale = 1
            else:
                print(f"{rel} is up to date")
            continue
        fixture.parent.mkdir(parents=True, exist_ok=True)
        fixture.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {rel}")
    return stale


if __name__ == "__main__":
    sys.exit(main())
