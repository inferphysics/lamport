"""Reference model-spec arithmetic, written directly from the HF config (independent of Rust).

Returns per-class parameter counts, active matmul parameters per token and KV elements per token.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

MODEL_TYPE_ALIASES = {"kimi_k2": "deepseek_v3", "llama4_text": "llama4"}
"""Model types that reuse another architecture unchanged (Kimi-K2 is DeepseekV3ForCausalLM;
``llama4_text`` is the language model of ``llama4``)."""


def text_config(c: dict[str, Any]) -> dict[str, Any]:
    """The language model's config: Llama 4's ``text_config`` (multimodal checkpoints; the
    vision encoder is not modelled), else the config itself."""
    if c.get("model_type") != "llama4":
        return c
    t = dict(c["text_config"])
    t["model_type"] = "llama4"
    t.setdefault("tie_word_embeddings", c.get("tie_word_embeddings", False))
    return t


def _attention(c: dict[str, Any], mt: str) -> tuple[Counter[str], int, int]:
    """(params per layer by class, KV elements per token, attention matmul params) for one layer."""
    h = c["hidden_size"]
    p: Counter[str] = Counter()
    if mt.startswith("deepseek"):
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
        p["attn_qkv"] += h * (nh + 2 * nkv) * d
        p["attn_out"] += nh * d * h
        bias = c.get("attention_bias", False)
        if mt == "qwen2" or bias:
            p["attn_qkv"] += (nh + 2 * nkv) * d
        if bias and mt != "qwen2":
            p["attn_out"] += h
        if mt in ("qwen3", "qwen3_moe"):
            p["norm"] += 2 * d
        if mt == "gpt_oss":
            p["norm"] += nh  # attention sinks, one logit per head
        kv = 2 * nkv * d  # Llama 4's QK norm is a weightless L2 norm
    mm = p["attn_qkv"] + p["attn_out"]
    return p, kv, mm


def _is_moe(c: dict[str, Any], mt: str, i: int) -> bool:
    if mt in ("mixtral", "gpt_oss"):
        return True
    if mt == "llama4":
        if c.get("moe_layers") is not None:
            return i in c["moe_layers"]
        return (i + 1) % (c.get("interleave_moe_layer_step") or 1) == 0
    if mt == "qwen3_moe":
        step = c.get("decoder_sparse_step") or 1
        return i not in (c.get("mlp_only_layers") or []) and (i + 1) % step == 0
    if mt.startswith("deepseek"):
        first_dense = c.get("first_k_dense_replace") or 0
        return i >= first_dense and i % (c.get("moe_layer_freq") or 1) == 0
    return False


def _ffn(c: dict[str, Any], mt: str, moe: bool) -> tuple[Counter[str], int]:
    """(params per layer by class, active matmul params per token) for one layer."""
    h = c["hidden_size"]
    p: Counter[str] = Counter()
    if not moe:
        i = c["intermediate_size_mlp"] if mt == "llama4" else c["intermediate_size"]
        p["mlp"] += 3 * h * i
        if c.get("mlp_bias"):
            p["mlp"] += 2 * i + h
        return p, p["mlp"]
    if mt in ("mixtral", "gpt_oss"):
        e, ie, shared = c["num_local_experts"], c["intermediate_size"], 0
    elif mt == "llama4":  # one shared expert, as wide as a routed one
        e, ie = c["num_local_experts"], c["intermediate_size"]
        shared = ie
    elif mt == "qwen3_moe":
        e, ie = c["num_experts"], c["moe_intermediate_size"]
        shared = c.get("shared_expert_intermediate_size") or 0
    else:
        e, ie = c["n_routed_experts"], c["moe_intermediate_size"]
        shared = (c.get("n_shared_experts") or 0) * ie
    k = c["num_experts_per_tok"]
    expert_bias = (2 * ie + h) if mt == "gpt_oss" else 0  # gate/up and down biases
    p["expert"] += e * (3 * h * ie + expert_bias)
    p["shared_expert"] += 3 * h * shared
    router_bias = c.get("topk_method") == "noaux_tc" or mt == "gpt_oss"
    p["router"] += h * e + (e if router_bias else 0)
    active = k * (3 * h * ie + expert_bias) + 3 * h * shared + h * e
    return p, active


def summary(c: dict[str, Any]) -> dict[str, Any]:
    """Parameter and KV summary in the same shape as the Rust ``Summary``."""
    c = text_config(c)
    mt = MODEL_TYPE_ALIASES.get(c["model_type"], c["model_type"])
    h, v, n = c["hidden_size"], c["vocab_size"], c["num_hidden_layers"]
    tied = c.get("tie_word_embeddings", mt in ("qwen2", "qwen3"))
    total: Counter[str] = Counter({"embedding": v * h, "norm": h})
    if not tied:
        total["lm_head"] += v * h
    active, kv = v * h, 0
    for i in range(n):
        ap, kvl, amm = _attention(c, mt)
        fp, fa = _ffn(c, mt, _is_moe(c, mt, i))
        total += ap + fp + Counter({"norm": 2 * h})
        active += amm + fa
        kv += kvl
    mtp = 0
    for _ in range(c.get("num_nextn_predict_layers") or 0):
        ap, _, _ = _attention(c, mt)
        fp, _ = _ffn(c, mt, True)
        mtp += sum(ap.values()) + sum(fp.values()) + 5 * h + 2 * h * h
    return {
        "total_params": sum(total.values()),
        "mtp_params": mtp,
        "params_by_class": {k: val for k, val in total.items() if val},
        "active_matmul_params": active,
        "kv_elements_per_token": kv,
        "layers": n,
    }
