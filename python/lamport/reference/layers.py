"""Per-layer tensor inventory with sharding rules (reference; independent of the Rust core).

Each decoder layer is a list of :class:`Tensor` entries. ``shard`` says how the tensor is split
across a tensor-parallel group of size ``tp``:

- ``"heads"``: split by query heads (``params / tp``);
- ``"kv_heads"``: split by KV heads, replicated once ``tp`` exceeds the KV-head count
  (``params * ceil(kv_heads / tp) / kv_heads``);
- ``"intermediate"``: split by MLP intermediate (``params / tp``);
- ``"replicate"``: every device holds a full copy (norms, routers, MLA down-projections);
- ``"expert"``: one routed expert; split across EP ranks as whole experts, or by intermediate
  under TP when expert parallelism is off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from lamport.reference.model import MODEL_TYPE_ALIASES, _is_moe

Shard = Literal["heads", "kv_heads", "intermediate", "replicate", "expert"]


@dataclass(frozen=True)
class Tensor:
    """A weight tensor (or a group with the same class and sharding) of one layer."""

    cls: str
    params: int
    shard: Shard
    count: int = 1  # number of identical tensors (routed experts)


@dataclass(frozen=True)
class Moe:
    """MoE structure of a layer."""

    experts: int
    top_k: int
    params_per_expert: int
    shared_params: int


@dataclass(frozen=True)
class Layer:
    """One decoder layer."""

    index: int
    tensors: tuple[Tensor, ...]
    kv_elements_per_token: int
    kv_heads: int  # KV heads for TP sharding of the cache (0 = latent cache, not head-sharded)
    attn_flops_decode: int  # per query token per context token
    attn_flops_prefill: int
    moe: Moe | None
    mtp: bool = False


@dataclass(frozen=True)
class ModelLayers:
    """A model as a list of layers plus embedding and LM head."""

    name: str
    hidden: int
    vocab: int
    tied: bool
    layers: tuple[Layer, ...]  # decoder layers, in order
    mtp_layers: tuple[Layer, ...]


def _attention(c: dict[str, Any], mt: str) -> tuple[list[Tensor], int, int, int, int]:
    h = c["hidden_size"]
    nh = c["num_attention_heads"]
    if mt.startswith("deepseek"):
        nope, rope, v = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        kvl = c["kv_lora_rank"]
        t: list[Tensor] = []
        if c.get("q_lora_rank"):
            r = c["q_lora_rank"]
            t += [Tensor("attn_qkv", h * r, "replicate"), Tensor("norm", r, "replicate")]
            t.append(Tensor("attn_qkv", r * nh * (nope + rope), "heads"))
        else:
            t.append(Tensor("attn_qkv", h * nh * (nope + rope), "heads"))
        t += [
            Tensor("attn_qkv", h * (kvl + rope), "replicate"),
            Tensor("norm", kvl, "replicate"),
            Tensor("attn_qkv", kvl * nh * (nope + v), "heads"),
            Tensor("attn_out", nh * v * h, "heads"),
        ]
        dec = 2 * nh * (2 * kvl + rope)
        pre = 2 * nh * (nope + rope + v)
        return t, kvl + rope, 0, dec, pre
    nkv = c.get("num_key_value_heads") or nh
    d = c.get("head_dim") or h // nh
    bias = c.get("attention_bias", False)
    qkv_bias = mt == "qwen2" or bias
    t = [
        Tensor("attn_qkv", h * nh * d + (nh * d if qkv_bias else 0), "heads"),
        Tensor("attn_qkv", h * 2 * nkv * d + (2 * nkv * d if qkv_bias else 0), "kv_heads"),
        Tensor("attn_out", nh * d * h, "heads"),
    ]
    if bias and mt != "qwen2":
        t.append(Tensor("attn_out", h, "replicate"))
    if mt in ("qwen3", "qwen3_moe"):
        t.append(Tensor("norm", 2 * d, "replicate"))
    return t, 2 * nkv * d, nkv, 4 * nh * d, 4 * nh * d


def _ffn(c: dict[str, Any], mt: str, moe: bool) -> tuple[list[Tensor], Moe | None]:
    h = c["hidden_size"]
    if not moe:
        i = c["intermediate_size"]
        p = 3 * h * i + ((2 * i + h) if c.get("mlp_bias") else 0)
        return [Tensor("mlp", p, "intermediate")], None
    if mt == "mixtral":
        e, ie, shared = c["num_local_experts"], c["intermediate_size"], 0
    elif mt == "qwen3_moe":
        e, ie = c["num_experts"], c["moe_intermediate_size"]
        shared = c.get("shared_expert_intermediate_size") or 0
    else:
        e, ie = c["n_routed_experts"], c["moe_intermediate_size"]
        shared = (c.get("n_shared_experts") or 0) * ie
    per = 3 * h * ie
    t = [Tensor("expert", per, "expert", count=e), Tensor("router", h * e, "replicate")]
    if c.get("topk_method") == "noaux_tc":
        # Per-expert score bias: a vector, not a matmul (counted with norms for compute).
        t.append(Tensor("norm", e, "replicate"))
    if shared:
        t.append(Tensor("shared_expert", 3 * h * shared, "intermediate"))
    return t, Moe(e, c["num_experts_per_tok"], per, 3 * h * shared)


def _layer(c: dict[str, Any], mt: str, i: int, moe: bool, mtp: bool) -> Layer:
    h = c["hidden_size"]
    at, kv, kvh, dec, pre = _attention(c, mt)
    ft, m = _ffn(c, mt, moe)
    extra = [Tensor("norm", 2 * h, "replicate")]
    if mtp:
        extra += [Tensor("norm", 3 * h, "replicate"), Tensor("mtp_proj", 2 * h * h, "replicate")]
    return Layer(i, tuple(at + ft + extra), kv, kvh, dec, pre, m, mtp)


def from_config(name: str, c: dict[str, Any]) -> ModelLayers:
    """Build the layer inventory from a HF config dict."""
    mt = MODEL_TYPE_ALIASES.get(c["model_type"], c["model_type"])
    n = c["num_hidden_layers"]
    layers = tuple(_layer(c, mt, i, _is_moe(c, mt, i), False) for i in range(n))
    mtp = tuple(
        _layer(c, mt, n + j, True, True) for j in range(c.get("num_nextn_predict_layers") or 0)
    )
    return ModelLayers(
        name=name,
        hidden=c["hidden_size"],
        vocab=c["vocab_size"],
        tied=c.get("tie_word_embeddings", mt in ("qwen2", "qwen3")),
        layers=layers,
        mtp_layers=mtp,
    )


def shard_factor(t: Tensor, layer: Layer, tp: int) -> float:
    """Fraction of a (non-expert) tensor one device of a TP group holds."""
    if t.shard in ("heads", "intermediate"):
        return 1.0 / tp
    if t.shard == "kv_heads":
        return math.ceil(layer.kv_heads / tp) / layer.kv_heads
    return 1.0
