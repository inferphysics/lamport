"""Reference model-spec arithmetic, written directly from the HF config (independent of Rust).

Returns per-class parameter counts, active matmul parameters per token and KV elements per token.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

MODEL_TYPE_ALIASES = {
    "kimi_k2": "deepseek_v3",
    "llama4_text": "llama4",
    "gemma4_unified_text": "gemma4_text",
}
"""Model types that reuse another architecture unchanged (Kimi-K2 is DeepseekV3ForCausalLM;
``llama4_text`` is the language model of ``llama4``; Gemma 4 12B's unified text model is
``gemma4_text``'s)."""


GEMMA = ("gemma2", "gemma3_text", "gemma4_text")
"""Gemma: sandwich norms (four hidden-size norms per layer) and tied embeddings by default."""

QWEN3_HYBRID = ("qwen3_next", "qwen3_5_text", "qwen3_5_moe_text")
"""Gated DeltaNet + gated full-attention hybrid architectures (Qwen3-Next and Qwen3.5)."""

GPT_NEOX = "gpt_neox"

KIMI_LINEAR = "kimi_linear"
"""Kimi Linear: a 3:1 hybrid of KDA linear attention and NoPE MLA full attention."""

TIED_BY_DEFAULT = ("bloom", "qwen2", "qwen3", "smollm3", *GEMMA)

NEMOTRON_H = "nemotron_h"
"""Mamba-2 / GQA / relu² MLP hybrid: one mixer per layer behind one norm, as
``hybrid_override_pattern`` spells it (``M`` Mamba-2, ``*`` attention, ``-`` MLP)."""


def _bloom_config(c: dict[str, Any]) -> dict[str, Any]:
    """Resolve old BLOOM spellings without changing the source or any other family."""
    if c.get("architectures") is not None and c["architectures"] != ["BloomForCausalLM"]:
        raise ValueError("architectures: expected BloomForCausalLM")

    def dim(key: str, alias: str | None = None) -> int:
        short = c.get(alias) if alias else None
        value = c.get(key) if c.get(key) is not None else short
        if type(value) is not int or not 0 < value < 2**32:
            raise ValueError(f"{key}: expected a positive u32")
        if short is not None and (type(short) is not int or short != value):
            raise ValueError(f"{alias} disagrees with {key}")
        return value

    out = dict(
        c,
        hidden_size=dim("hidden_size", "n_embed"),
        num_attention_heads=dim("num_attention_heads", "n_head"),
        num_hidden_layers=dim("num_hidden_layers", "n_layer"),
        vocab_size=dim("vocab_size"),
    )
    h, heads = out["hidden_size"], out["num_attention_heads"]
    if h % heads or 4 * h >= 2**32:
        raise ValueError("invalid BLOOM head or MLP width")
    for key in (
        "text_config",
        "vision_config",
        "layer_types",
        "sliding_window",
        "quantization_config",
        "num_experts",
        "num_local_experts",
        "n_routed_experts",
        "mtp_num_hidden_layers",
        "num_nextn_predict_layers",
    ):
        if c.get(key) is not None:
            raise ValueError(f"{key}: unsupported for the BLOOM decoder")
    dimensions = {
        "num_key_value_heads": heads,
        "head_dim": h // heads,
        "intermediate_size": 4 * h,
        "n_inner": 4 * h,
    }
    for key, size in dimensions.items():
        if c.get(key) is not None and (type(c[key]) is not int or c[key] != size):
            raise ValueError(f"{key}: expected {size} for BLOOM")
    biases = ("attention_bias", "mlp_bias", "qkv_bias")
    for key in (*biases, "use_qk_norm", "use_sliding_window"):
        expected = key in biases
        if c.get(key) is not None and c[key] is not expected:
            raise ValueError(f"{key}: expected {expected} for BLOOM")
    tied = c.get("tie_word_embeddings")
    if tied is not None and type(tied) is not bool:
        raise ValueError("tie_word_embeddings must be a boolean")
    return dict(
        out,
        intermediate_size=4 * h,
        mlp_bias=True,
        attention_bias=True,
        tie_word_embeddings=True if tied is None else tied,
    )


def _qwen_config(c: dict[str, Any]) -> dict[str, Any]:
    """Original text-only QWenLMHeadModel with full multi-head attention."""
    if c.get("architectures") is not None and c["architectures"] != ["QWenLMHeadModel"]:
        raise ValueError("architectures: expected QWenLMHeadModel")
    nested = ("visual", "audio", "vision_config", "audio_config", "text_config")
    experts = ("n_routed_experts", "num_local_experts", "num_experts", "num_experts_per_tok")
    variants = ("quantization_config", "layer_types", "sliding_window", "moe_intermediate_size")
    mtp = ("num_nextn_predict_layers", "mtp_num_hidden_layers")
    for key in (*nested, *experts, *variants, *mtp):
        if c.get(key) is not None:
            raise ValueError(f"{key}: unsupported for the original Qwen text decoder")
    on = ("no_bias", "qkv_bias")
    off = ("mlp_bias", "attention_bias", "tie_word_embeddings", "use_qk_norm")
    for key in (*on, *off, "use_sliding_window", "use_cache_quantization", "attn_output_gate"):
        expected = key in on
        if c.get(key) is not None and c[key] is not expected:
            raise ValueError(f"{key}: expected {expected} for the original Qwen text decoder")
    dimensions = ("hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads")
    for key in (*dimensions, "kv_channels", "intermediate_size"):
        value = c.get(key)
        if type(value) is not int or not 0 < value < 2**32:
            raise ValueError(f"{key} must be a positive u32")
    heads, width = c["num_attention_heads"], c["kv_channels"]
    if heads * width != c["hidden_size"]:
        raise ValueError("num_attention_heads * kv_channels must equal hidden_size")
    for key, size in (("num_key_value_heads", heads), ("head_dim", width)):
        value = c.get(key)
        if value is not None and (type(value) is not int or value != size):
            raise ValueError(f"{key}: expected {size} for Qwen multi-head attention")
    if c["intermediate_size"] % 2:
        raise ValueError("intermediate_size must be even for Qwen's two MLP projections")
    return dict(c, head_dim=width, num_key_value_heads=heads, tie_word_embeddings=False)


def dense_intermediate(c: dict[str, Any], mt: str) -> int:
    """One MLP branch. Original QWenMLP splits the configured width between w1 and w2."""
    width: int = c["intermediate_size_mlp"] if mt == "llama4" else c["intermediate_size"]
    return width // 2 if mt == "qwen" else width


def _neox_rotary_dim(c: dict[str, Any], d: int) -> int:
    """Transformers 5 uses nested rope_parameters, older configs set rotary_pct."""
    rope = c.get("rope_parameters")
    if rope is not None and not isinstance(rope, dict):
        raise ValueError("rope_parameters must be an object")
    pct = (rope or {}).get("partial_rotary_factor")
    if pct is None:
        pct = c["rotary_pct"] if c.get("rotary_pct") is not None else 0.25
    if type(pct) not in (int, float) or not 0 <= pct <= 1 or int(d * pct) % 2:
        raise ValueError("rotary_pct must give an even width within the head")
    return int(d * pct)


def _neox_dense_only(c: dict[str, Any]) -> None:
    for field in (
        "sliding_window",
        "mtp_num_hidden_layers",
        "num_nextn_predict_layers",
        "num_experts",
        "n_routed_experts",
        "num_local_experts",
    ):
        if c.get(field) is not None and (type(c[field]) is not int or c[field] != 0):
            raise ValueError(f"{field} is unsupported for GPT-NeoX")
    for flag in ("use_qk_norm", "use_sliding_window"):
        if c.get(flag) is not None and c[flag] is not False:
            raise ValueError(f"{flag} is unsupported for GPT-NeoX")


def _neox_config(c: dict[str, Any]) -> dict[str, Any]:
    """Resolve GPTNeoXForCausalLM defaults, keeping the checkpoint dictionary unchanged."""
    if c.get("architectures") not in (None, ["GPTNeoXForCausalLM"]):
        raise ValueError("architectures: expected GPTNeoXForCausalLM")
    required = (
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "intermediate_size",
        "vocab_size",
    )
    for field in (*required, "num_key_value_heads", "head_dim"):
        value = c.get(field)
        if (field in required or value is not None) and (
            type(value) is not int or not 0 < value < 2**32
        ):
            raise ValueError(f"{field} must be a positive u32")
    flags = (
        "attention_bias",
        "mlp_bias",
        "qkv_bias",
        "use_parallel_residual",
        "tie_word_embeddings",
    )
    for field in flags:
        if c.get(field) is not None and not isinstance(c[field], bool):
            raise ValueError(f"{field} must be boolean")
    nh = c["num_attention_heads"]
    d, remainder = divmod(c["hidden_size"], nh)
    if remainder or c.get("head_dim") not in (None, d):
        raise ValueError("head_dim must be hidden_size / num_attention_heads")
    if c.get("num_key_value_heads") not in (None, nh):
        raise ValueError("num_key_value_heads must equal num_attention_heads")
    bias = c.get("attention_bias") is not False
    if c.get("qkv_bias") not in (None, bias):
        raise ValueError("qkv_bias conflicts with attention_bias")
    if c.get("mlp_bias") is False:
        raise ValueError("mlp_bias: GPT-NeoX has two biased projections")
    kinds = c.get("layer_types")
    if kinds is not None and (
        not isinstance(kinds, list)
        or len(kinds) != c["num_hidden_layers"]
        or any(t != "full_attention" for t in kinds)
    ):
        raise ValueError("layer_types must describe full attention at every layer")
    _neox_dense_only(c)
    return {
        **c,
        "attention_bias": bias,
        "mlp_bias": True,
        "rotary_dim": _neox_rotary_dim(c, d),
        "use_parallel_residual": c.get("use_parallel_residual") is not False,
    }


def text_config(c: dict[str, Any]) -> dict[str, Any]:
    """Extract the language config and normalise family-specific dimensions."""
    if c.get("model_type") == "bloom":
        return _bloom_config(c)
    if c.get("model_type") == GPT_NEOX:
        return _neox_config(c)
    if c.get("model_type") == "qwen":
        return _qwen_config(c)
    if c.get("model_type") == "qwen2_moe":
        # Both the inventory and the summary must include the gated shared path.
        width = c.get("shared_expert_intermediate_size")
        if type(width) is not int or not 0 < width < 2**32:
            raise ValueError("shared_expert_intermediate_size must be a positive u32")
        if c.get("qkv_bias") is not None and not isinstance(c["qkv_bias"], bool):
            raise ValueError("qkv_bias must be a boolean")
    inner = {
        "llama4": "llama4",
        "gemma3": "gemma3_text",
        "gemma4": "gemma4_text",
        "gemma4_unified": "gemma4_text",
        "qwen3_5": "qwen3_5_text",
        "qwen3_5_moe": "qwen3_5_moe_text",
    }.get(c.get("model_type", ""))
    if inner is None:
        return c
    t = dict(c["text_config"])
    t["model_type"] = inner
    if "tie_word_embeddings" in c:
        t.setdefault("tie_word_embeddings", c["tie_word_embeddings"])
    elif inner == "llama4":
        t.setdefault("tie_word_embeddings", False)
    return t


def vision(c: dict[str, Any]) -> tuple[int, int, float] | None:
    """Gemma 3's SigLIP vision tower and projector, tensor by tensor from the checkpoint layout:
    ``(matmul elements, other elements, FLOPs per image)``; ``None`` without a vision tower."""
    if c.get("model_type") != "gemma3":
        return None
    v, h = c["vision_config"], c["text_config"]["hidden_size"]
    d, inter, n = v["hidden_size"], v["intermediate_size"], v["num_hidden_layers"]
    p, ch = v["patch_size"], v.get("num_channels", 3)
    patches = (v["image_size"] // p) ** 2
    layer_mm = {"q_proj": d * d, "k_proj": d * d, "v_proj": d * d, "out_proj": d * d,
                "fc1": d * inter, "fc2": inter * d}  # fmt: skip
    layer_vec = {"layer_norm1": 2 * d, "layer_norm2": 2 * d,
                 "q_proj.bias": d, "k_proj.bias": d, "v_proj.bias": d, "out_proj.bias": d,
                 "fc1.bias": inter, "fc2.bias": d}  # fmt: skip
    other = {"patch_embedding": d * ch * p * p + d, "position_embedding": patches * d,
             "post_layernorm": 2 * d, "mm_input_projection_weight": d * h,
             "mm_soft_emb_norm": d}  # fmt: skip
    matmul = n * sum(layer_mm.values())
    rest = n * sum(layer_vec.values()) + sum(other.values())
    # Conv over every patch; per layer the matmuls over every patch and full attention
    # (scores and weighted sum, 2*T*T*d each); then the projection of the pooled tokens.
    flops = (2 * patches * d * ch * p * p
             + n * (2 * patches * sum(layer_mm.values()) + 4 * patches * patches * d)
             + 2 * c["mm_tokens_per_image"] * d * h)  # fmt: skip
    return matmul, rest, float(flops)


_GEMMA4_REFUSED = ("hidden_size_per_layer_input", "num_kv_shared_layers", "use_double_wide_mlp")


def layer_config(c: dict[str, Any], mt: str, i: int) -> dict[str, Any]:
    """Decoder layer ``i``'s attention config. Gemma 4's full-attention layers use
    ``global_head_dim`` and, with ``attention_k_eq_v`` (default on), ``num_global_key_value_heads``
    (HF's ``Gemma4TextConfig.per_layer_config``). The checkpoint then has no value projection;
    vLLM loads the key weights into both halves of its fused QKV and caches K and V, so the layer
    is costed as ordinary GQA. Options no supported checkpoint uses are refused."""
    if mt != "gemma4_text":
        return c
    for key in _GEMMA4_REFUSED:
        if c.get(key):
            raise ValueError(f"{key}: not modelled (no supported Gemma 4 checkpoint uses it)")
    types = c.get("layer_types")
    if types is None or len(types) != c["num_hidden_layers"]:
        raise ValueError("layer_types: Gemma 4 lists each layer's attention")
    if types[i] != "full_attention":
        return c
    out = dict(c, head_dim=c.get("global_head_dim") or 512)
    if c.get("attention_k_eq_v", True) and c.get("num_global_key_value_heads"):
        out["num_key_value_heads"] = c["num_global_key_value_heads"]
    return out


def is_linear(c: dict[str, Any], mt: str, i: int) -> bool:
    """Linear-attention decoder layer ``i``: Gated DeltaNet (Qwen3-Next/3.5) or KDA
    (Kimi Linear)."""
    if mt == KIMI_LINEAR:
        cfg = c.get("linear_attn_config") or {}
        kda = cfg.get("kda_layers")
        full = cfg.get("full_attn_layers")
        if kda is None or full is None:
            raise ValueError("linear_attn_config: missing kda_layers or full_attn_layers")
        n = c["num_hidden_layers"]
        k, f = set(kda), set(full)
        if k & f:
            raise ValueError("linear_attn_config: a layer is listed as both KDA and full attention")
        if k | f != set(range(1, n + 1)):
            raise ValueError(
                f"linear_attn_config: kda_layers and full_attn_layers must partition 1..{n}"
            )
        return (i + 1) in k
    if mt not in QWEN3_HYBRID:
        return False
    if c.get("layer_types") is not None:
        return bool(c["layer_types"][i] == "linear_attention")
    return bool((i + 1) % c["full_attention_interval"] != 0)


def gdn_state(c: dict[str, Any]) -> tuple[int, int]:
    """Gated DeltaNet state per request per layer, elements: (SSM state, convolution state)."""
    conv = 2 * c["linear_num_key_heads"] * c["linear_key_head_dim"] + (
        c["linear_num_value_heads"] * c["linear_value_head_dim"]
    )
    ssm = c["linear_num_value_heads"] * c["linear_key_head_dim"] * c["linear_value_head_dim"]
    return ssm, conv * (c["linear_conv_kernel_dim"] - 1)


def kda_state(c: dict[str, Any]) -> tuple[int, int]:
    """Kimi Delta Attention state per request per layer, elements: (SSM, convolution)."""
    cfg = c["linear_attn_config"]
    heads, d = cfg["num_heads"], cfg["head_dim"]
    conv = 3 * heads * d
    ssm = heads * d * d
    return ssm, conv * (cfg["short_conv_kernel_size"] - 1)


def nemotron_h_pattern(c: dict[str, Any]) -> str:
    """Nemotron-H layer kinds, one character per layer; unmodelled options are refused."""
    pattern = c.get("hybrid_override_pattern")
    if pattern is None:
        raise ValueError("hybrid_override_pattern: missing")
    if len(pattern) != c["num_hidden_layers"]:
        raise ValueError(
            f"hybrid_override_pattern: {len(pattern)} characters for "
            f"{c['num_hidden_layers']} layers"
        )
    bad = sorted(set(pattern) - set("M*-E"))
    if bad:
        raise ValueError(f"hybrid_override_pattern: {bad} not supported (M, *, -, E only)")
    if "E" in pattern:  # MoE layers (Nemotron 3 Nano): one routing group, unbiased experts
        for key in ("n_group", "topk_group"):
            if c.get(key, 1) != 1:
                raise ValueError(f"{key}: grouped expert routing is not modelled (only 1)")
        if c.get("mlp_bias"):
            raise ValueError("mlp_bias: biased MoE experts are not modelled")
        if c["num_experts_per_tok"] > c["n_routed_experts"]:
            raise ValueError("num_experts_per_tok: more than n_routed_experts")
    if c.get("mamba_proj_bias"):
        raise ValueError("mamba_proj_bias: biased Mamba projections are not modelled")
    if c.get("use_bias"):
        raise ValueError("use_bias: biased projections are not modelled")
    act = c.get("mlp_hidden_act", "relu2")
    if act != "relu2":
        raise ValueError(f"mlp_hidden_act: {act!r} not supported (only relu2)")
    if c["mamba_num_heads"] % c["n_groups"]:
        raise ValueError("n_groups: mamba heads are not a multiple of the groups")
    return str(pattern)


def _mamba2_conv_channels(c: dict[str, Any]) -> int:
    """Mamba-2 depthwise-conv channels: x (heads * head_dim) plus B and C (groups * state)."""
    return int(c["mamba_num_heads"] * c["mamba_head_dim"] + 2 * c["n_groups"] * c["ssm_state_size"])


def mamba2_state(c: dict[str, Any]) -> tuple[int, int]:
    """Mamba-2 state per request per layer, elements: (SSM state, convolution state)."""
    ssm = c["mamba_num_heads"] * c["mamba_head_dim"] * c["ssm_state_size"]
    return ssm, _mamba2_conv_channels(c) * (c["conv_kernel"] - 1)


def _mamba2(c: dict[str, Any]) -> tuple[Counter[str], int, int]:
    """Mamba-2 mixer: in_proj (z, x, B, C, dt), conv1d, A_log, D, dt_bias, gated norm, out_proj."""
    h = c["hidden_size"]
    nh = c["mamba_num_heads"]
    inner = nh * c["mamba_head_dim"]
    gn = c["n_groups"] * c["ssm_state_size"]
    conv = _mamba2_conv_channels(c)
    p: Counter[str] = Counter()
    p["attn_qkv"] += h * (2 * inner + 2 * gn + nh)
    p["norm"] += conv * c["conv_kernel"] + (conv if c.get("use_conv_bias", True) else 0)
    p["norm"] += 3 * nh + inner
    p["attn_out"] += inner * h
    return p, 0, p["attn_qkv"] + p["attn_out"]


V4 = "deepseek_v4"
"""DeepSeek-V4: MLA over 512-wide entries with sliding window + compressed KV cache (CSA: ratio
4, overlapping, indexed; HCA: ratio 128, read in full), grouped low-rank output projection, MoE
with a shared expert on every layer, noaux_tc routing, hash-routed first layers."""


def v4_compressed(c: dict[str, Any], i: int) -> tuple[int, bool, int, int] | None:
    """Layer ``i``'s compressed cache (CSA / HCA) as ``(ratio, overlap, width, index_width)``; None
    for a window-only layer (ratio 0). ``i`` indexes decoder layers then MTP layers."""
    ratio = c["compress_ratios"][i]
    if not ratio:
        return None
    indexed = ratio == 4
    return ratio, indexed, c["head_dim"], (c["index_head_dim"] if indexed else 0)


def v4_indexer(c: dict[str, Any]) -> bool:
    return 4 in c["compress_ratios"]


def v4_extras(c: dict[str, Any]) -> tuple[int, int]:
    """DeepSeek-V4 elements outside the counted matrices: ``(main model + head, MTP)``: mHC
    hyper-connection vectors (two mixing layers per block, one head per block/head)."""
    layers, mtp, h = c["num_hidden_layers"], c.get("num_nextn_predict_layers", 0), c["hidden_size"]
    hc = c.get("hc_mult", 0)
    if not hc:
        return 0, 0
    mix, hcd = (2 + hc) * hc, hc * h
    block = 2 * mix * hcd + 2 * mix + 6
    head = hc * hcd + hc + 1
    return layers * block + head, mtp * (block + head)


def gqa_bias(c: dict[str, Any], mt: str) -> tuple[bool, bool]:
    """QKV and output biases, respectively. Qwen2-MoE has only a QKV switch."""
    if mt == "qwen":
        # QWenAttention always biases c_attn. Only c_proj follows no_bias.
        return True, False
    if mt == "qwen2_moe":
        return c.get("qkv_bias") is not False, False
    bias = bool(c.get("attention_bias", False))
    return mt == "qwen2" or bias, bias and mt not in ("qwen2", "glm4_moe")


def _attention(  # noqa: PLR0915
    c: dict[str, Any], mt: str, linear: bool = False
) -> tuple[Counter[str], int, int]:
    """(params per layer by class, KV elements per token, attention matmul params) for one layer."""
    h = c["hidden_size"]
    p: Counter[str] = Counter()
    if linear and mt == KIMI_LINEAR:
        cfg = c["linear_attn_config"]
        nh, d, k = cfg["num_heads"], cfg["head_dim"], cfg["short_conv_kernel_size"]
        proj = nh * d
        # q, k, v; the low-rank decay gate (f_a, f_b) and output gate (g_a, g_b); beta.
        p["attn_qkv"] += h * (3 * proj + 2 * d + nh) + 2 * d * proj
        # q/k/v short convolutions, A_log (per head), dt_bias (per channel), output norm.
        p["norm"] += 3 * proj * k + nh + proj + d
        p["attn_out"] += proj * h
        return p, 0, p["attn_qkv"] + p["attn_out"]
    if linear:  # Gated DeltaNet: in_proj_qkvz, in_proj_ba, conv1d, A_log, dt_bias, norm, out_proj
        kh, vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
        kd, vd = c["linear_key_head_dim"], c["linear_value_head_dim"]
        p["attn_qkv"] += h * (2 * kh * kd + 2 * vh * vd) + h * 2 * vh
        p["norm"] += (2 * kh * kd + vh * vd) * c["linear_conv_kernel_dim"] + 2 * vh + vd
        p["attn_out"] += vh * vd * h
        return p, 0, p["attn_qkv"] + p["attn_out"]
    if mt.startswith("deepseek") or mt in ("glm4_moe_lite", KIMI_LINEAR):
        nh = c["num_attention_heads"]
        nope, rope, v = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        kvl = c["kv_lora_rank"]
        if c.get("q_lora_rank"):
            r = c["q_lora_rank"]
            p["attn_qkv"] += h * r + r * nh * (nope + rope)
            p["norm"] += r
        else:
            p["attn_qkv"] += h * nh * (nope + rope)
        p["attn_qkv"] += h * (kvl + rope) + kvl * nh * (nope + v)
        p["norm"] += kvl
        p["attn_out"] += nh * v * h
        kv = kvl + rope
        if c["model_type"] == "deepseek_v32":  # DSA indexer: wq_b, wk, weights_proj; k_norm
            ih, idim = c["index_n_heads"], c["index_head_dim"]
            p["attn_qkv"] += c["q_lora_rank"] * ih * idim + h * idim + h * ih
            p["norm"] += 2 * idim
            kv += idim
    else:
        nh = c["num_attention_heads"]
        nkv = c.get("num_key_value_heads") or nh
        d = c.get("head_dim") or h // nh
        gated = mt in QWEN3_HYBRID and c.get("attn_output_gate", True)
        gq = 2 * nh if gated else nh  # gated attention: the query projection carries a gate
        p["attn_qkv"] += h * (gq + 2 * nkv) * d
        p["attn_out"] += nh * d * h
        qkv_bias, out_bias = gqa_bias(c, mt)
        if qkv_bias:
            p["attn_qkv"] += (nh + 2 * nkv) * d
        if out_bias:
            p["attn_out"] += h
        if mt in ("qwen3", "qwen3_moe", "gemma3_text", "gemma4_text", *QWEN3_HYBRID) or (
            mt == "glm4_moe" and c.get("use_qk_norm", False)
        ):
            p["norm"] += 2 * d
        if mt == "olmo2":
            p["norm"] += (nh + nkv) * d
        if mt == "gpt_oss":
            p["norm"] += nh  # attention sinks, one logit per head
        kv = 2 * nkv * d  # Llama 4's QK norm is a weightless L2 norm
    mm = p["attn_qkv"] + p["attn_out"]
    return p, kv, mm


def _is_moe(c: dict[str, Any], mt: str, i: int) -> bool:  # noqa: PLR0911
    if mt in ("mixtral", "gpt_oss", "gemma4_text"):  # Gemma 4: per checkpoint, every layer
        return mt != "gemma4_text" or bool(c.get("enable_moe_block"))
    if mt == "llama4":
        if c.get("moe_layers") is not None:
            return i in c["moe_layers"]
        return (i + 1) % (c.get("interleave_moe_layer_step") or 1) == 0
    if mt in ("qwen2_moe", "qwen3_moe", "qwen3_next", "qwen3_5_moe_text"):
        step = c.get("decoder_sparse_step") or 1
        return i not in (c.get("mlp_only_layers") or []) and (i + 1) % step == 0
    if mt == KIMI_LINEAR:
        first_dense = c.get("first_k_dense_replace") or 0
        return i >= first_dense and i % (c.get("moe_layer_freq") or 1) == 0
    if mt.startswith("deepseek") or mt in ("glm4_moe", "glm4_moe_lite"):
        first_dense = c.get("first_k_dense_replace") or 0
        return i >= first_dense and i % (c.get("moe_layer_freq") or 1) == 0
    return False


def _ffn(c: dict[str, Any], mt: str, moe: bool) -> tuple[Counter[str], int]:
    """(params per layer by class, active matmul params per token) for one layer."""
    h = c["hidden_size"]
    p: Counter[str] = Counter()
    if not moe:
        i = dense_intermediate(c, mt)
        mats = 2 if mt in (NEMOTRON_H, "bloom", GPT_NEOX) else 3  # relu² and GELU have no gate
        p["mlp"] += mats * h * i
        if c.get("mlp_bias"):
            p["mlp"] += (mats - 1) * i + h
        return p, p["mlp"]
    if mt == KIMI_LINEAR:
        e, ie = c["num_experts"], c["moe_intermediate_size"]
        shared = (c.get("num_shared_experts") or 0) * ie
    elif mt in ("mixtral", "gpt_oss"):
        e, ie, shared = c["num_local_experts"], c["intermediate_size"], 0
    elif mt == "llama4":  # one shared expert, as wide as a routed one
        e, ie = c["num_local_experts"], c["intermediate_size"]
        shared = ie
    elif mt in ("qwen2_moe", "qwen3_moe", "qwen3_next", "qwen3_5_moe_text"):
        e, ie = c["num_experts"], c["moe_intermediate_size"]
        shared = c.get("shared_expert_intermediate_size") or 0
    elif mt == "gemma4_text":  # the dense MLP runs on every token beside the experts
        e, ie, shared = c["num_experts"], c["moe_intermediate_size"], c["intermediate_size"]
    elif mt == NEMOTRON_H:  # shared experts have their own width
        e, ie = c["n_routed_experts"], c["moe_intermediate_size"]
        n_shared = c.get("n_shared_experts") or 0
        shared = n_shared * c["moe_shared_expert_intermediate_size"] if n_shared else 0
    else:
        e, ie = c["n_routed_experts"], c["moe_intermediate_size"]
        shared = (c.get("n_shared_experts") or 0) * ie
    if mt == KIMI_LINEAR:
        k = c["num_experts_per_token"]
    else:
        k = c["top_k_experts"] if mt == "gemma4_text" else c["num_experts_per_tok"]
    if mt == "gemma4_text":  # router input and per-expert scales, three branch norms
        p["norm"] += 4 * h + e
    shared_gate = h if mt in ("qwen2_moe", "qwen3_next", "qwen3_5_moe_text") and shared else 0
    expert_bias = (2 * ie + h) if mt == "gpt_oss" else 0  # gate/up and down biases
    mats = 2 if mt == NEMOTRON_H else 3  # Nemotron-H relu² experts: up and down only
    p["expert"] += e * (mats * h * ie + expert_bias)
    p["shared_expert"] += mats * h * shared
    # Nemotron-H keeps its router bias as a buffer, not a parameter: not counted.
    router_bias = mt != NEMOTRON_H and (
        c.get("topk_method") == "noaux_tc"
        or mt in ("gpt_oss", "glm4_moe", "glm4_moe_lite")
        or mt == KIMI_LINEAR
    )
    p["router"] += h * e + (e if router_bias else 0) + shared_gate
    active = k * (mats * h * ie + expert_bias) + mats * h * shared + h * e + shared_gate
    return p, active


def mtp_layers(c: dict[str, Any], mt: str) -> int:
    """MTP layers: ``mtp_num_hidden_layers`` (Qwen3.5) or ``num_nextn_predict_layers``; Qwen3-Next
    ships one without the field (vLLM's default)."""
    n = c.get("mtp_num_hidden_layers")
    if n is None:
        n = c.get("num_nextn_predict_layers")
    return int(n) if n is not None else (1 if mt == "qwen3_next" else 0)


def _v4_summary(c: dict[str, Any], total: Counter[str], active0: int) -> dict[str, Any]:
    """DeepSeek-V4 summary: what `ModelSpec::summary` counts, layer by layer from the config
    (per-layer ``compress_ratios``: 4 = CSA with overlapping KV and indexer compressors, 128 = HCA
    with a plain KV compressor, 0 = window only; the MTP layer takes the entries after the
    decoder layers)."""
    h, v, n = c["hidden_size"], c["vocab_size"], c["num_hidden_layers"]
    nh, hd = c["num_attention_heads"], c["head_dim"]
    ql, kvl = c.get("q_lora_rank") or 0, hd
    og, ol = c["o_groups"], c["o_lora_rank"]
    e, ie = c["n_routed_experts"], c["moe_intermediate_size"]
    shared = c.get("n_shared_experts", 0) * ie
    k = c["num_experts_per_tok"]
    n_hash = c.get("num_hash_layers", 0)
    indexed = 4 in c["compress_ratios"]
    ih, idim = c.get("index_n_heads", 0), c.get("index_head_dim", 0)
    mhc_main, mhc_mtp = v4_extras(c)
    active, kv = active0, 0

    def attn(ratio: int) -> tuple[Counter[str], int, int]:
        p: Counter[str] = Counter()
        if ratio:
            is_csa = ratio == 4 and indexed
            coff = 1 + int(is_csa)
            p["attn_qkv"] += 2 * h * coff * kvl
            p["norm"] += ratio * coff * kvl + kvl
            if is_csa:
                p["attn_qkv"] += ql * ih * idim + h * ih + 2 * h * coff * idim
                p["norm"] += ratio * coff * idim + idim
        p["attn_qkv"] += h * ql + ql * nh * hd + h * kvl
        p["norm"] += ql + kvl + nh
        p["attn_out"] += nh * hd * ol + og * ol * h
        if ratio:
            entry = kvl + (idim if ratio == 4 and indexed else 0)
            kv_e = entry // ratio
        else:
            kv_e = kvl
        return p, kv_e, p["attn_qkv"] + p["attn_out"]

    def ffn(layer_idx: int) -> tuple[Counter[str], int]:
        p: Counter[str] = Counter()
        p["expert"] += e * 3 * h * ie
        p["shared_expert"] += 3 * h * shared
        if layer_idx < n_hash:
            p.update({"router": p["router"] + h * e, "hash_table": p["hash_table"] + v * k})
        else:
            p["router"] += h * e + e
        return p, k * 3 * h * ie + 3 * h * shared + h * e

    for i in range(n):
        cr = v4_compressed(c, i)
        ap, kvl_e, amm = attn(cr[0] if cr else 0)
        fp, fa = ffn(i)
        total += ap + fp + Counter({"norm": 2 * h})
        active += amm + fa
        kv += kvl_e
    mtp = 0
    for j in range(c.get("num_nextn_predict_layers", 0)):
        ratio_m = c["compress_ratios"][n + j]
        ap, _, _ = attn(ratio_m)
        fp, _ = ffn(n + j)
        mtp += sum(ap.values()) + sum(fp.values()) + 5 * h + 2 * h * h
    return {
        "total_params": sum(total.values()) + mhc_main,
        "mtp_params": mtp + mhc_mtp,
        "params_by_class": {k_: val for k_, val in total.items() if val},
        "active_matmul_params": active,
        "kv_elements_per_token": kv,
        "ssm_state_elements": 0,
        "conv_state_elements": 0,
        "layers": n,
        "vision_params": 0,
    }


def summary(c: dict[str, Any]) -> dict[str, Any]:
    """Parameter and KV summary in the same shape as the Rust ``Summary``."""
    raw, c = c, text_config(c)
    mt = MODEL_TYPE_ALIASES.get(c["model_type"], c["model_type"])
    h, v, n = c["hidden_size"], c["vocab_size"], c["num_hidden_layers"]
    tied = c.get("tie_word_embeddings", mt in TIED_BY_DEFAULT)
    # BLOOM has two affine outer norms. NeoX has just the final affine norm.
    outer = {"bloom": 4, GPT_NEOX: 2}.get(mt, 1)
    total: Counter[str] = Counter({"embedding": v * h, "norm": outer * h})
    if not tied:
        total["lm_head"] += v * h
    active, kv, ssm, conv = v * h, 0, 0, 0
    if mt == V4:
        return _v4_summary(c, total, active)
    pattern = nemotron_h_pattern(c) if mt == NEMOTRON_H else None
    for i in range(n):
        if pattern is not None:  # one mixer (or MLP) per layer, one norm
            kind = pattern[i]
            if kind == "M":
                lp, lkv, la = _mamba2(c)
                s, cv = mamba2_state(c)
                ssm, conv = ssm + s, conv + cv
            elif kind == "*":
                lp, lkv, la = _attention(c, mt)
            else:
                lp, la = _ffn(c, mt, kind == "E")
                lkv = 0
            total += lp + Counter({"norm": h})
            active += la
            kv += lkv
            continue
        linear = is_linear(c, mt, i)
        ap, kvl, amm = _attention(layer_config(c, mt, i), mt, linear)
        fp, fa = _ffn(c, mt, _is_moe(c, mt, i))
        # Four vectors in Gemma, or two scale/bias pairs in BLOOM and NeoX.
        total += ap + fp + Counter({"norm": (4 if mt in (*GEMMA, "bloom", GPT_NEOX) else 2) * h})
        active += amm + fa
        kv += kvl
        if linear:
            s, cv = kda_state(c) if mt == KIMI_LINEAR else gdn_state(c)
            ssm, conv = ssm + s, conv + cv
    mtp = 0
    mtp_moe = mt != "qwen3_5_text"
    for _ in range(mtp_layers(c, mt)):
        ap, _, _ = _attention(c, mt)
        fp, _ = _ffn(c, mt, mtp_moe)
        mtp += sum(ap.values()) + sum(fp.values()) + 5 * h + 2 * h * h
    v = vision(raw)
    return {
        "total_params": sum(total.values()),
        "mtp_params": mtp,
        "params_by_class": {k: val for k, val in total.items() if val},
        "active_matmul_params": active,
        "kv_elements_per_token": kv,
        "ssm_state_elements": ssm,
        "conv_state_elements": conv,
        "layers": n,
        "vision_params": 0 if v is None else v[0] + v[1],
    }
