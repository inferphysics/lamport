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
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from lamport.reference.model import MODEL_TYPE_ALIASES, _is_moe, text_config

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
    window: int | None = None  # sliding attention window, tokens (None = full attention)
    topk: int | None = None  # sparse attention: tokens each query attends to (DSA top-k)
    index_kv: int = 0  # indexer key elements per token (read in full; in kv_elements_per_token)
    index_flops: int = 0  # indexer scoring FLOPs per query token per cached token
    chunk: int | None = None  # chunked attention (Llama 4), tokens; never with window/topk


def eff_tokens(layer: Layer, ctx: Any) -> float:
    """Total tokens ``layer`` stores for requests at contexts ``ctx``: window-capped; a chunked
    layer holds each request's peak, one full chunk."""
    c = np.asarray(ctx, dtype=float)
    for cap in (layer.window, layer.chunk):
        if cap is not None:
            c = np.minimum(c, float(cap))
    return float(np.sum(c))


def read_tokens(layer: Layer, ctx: Any) -> float:
    """Tokens whose main KV ``layer`` reads and attends to: window- and top-k-capped; for
    chunked attention the ``c mod chunk`` tokens of the current chunk."""
    c = np.asarray(ctx, dtype=float)
    if layer.chunk is not None:
        return float(np.sum(np.mod(c, float(layer.chunk))))
    for cap in (layer.window, layer.topk):
        if cap is not None:
            c = np.minimum(c, float(cap))
    return float(np.sum(c))


def kv_read_elements(layer: Layer, ctx: Any) -> float:
    """KV elements ``layer`` reads for requests at ``ctx``: the main KV of the attended
    tokens plus the indexer keys of every token."""
    main = layer.kv_elements_per_token - layer.index_kv
    return read_tokens(layer, ctx) * main + float(np.sum(ctx)) * layer.index_kv


def stored_tokens(layer: Layer, ranks: Sequence[Any], state: Any) -> float:
    """KV tokens ``layer`` stores on the busiest DP rank: its requests' (windowed) contexts
    plus the prefill in progress."""
    prefill = eff_tokens(layer, [state.prefill_context + state.prefill_tokens])
    return max(eff_tokens(layer, r) for r in ranks) + prefill


def prefill_pairs(layer: Layer, n: float, c0: float) -> float:
    """Query-key pairs of a prefill chunk of ``n`` tokens after ``c0`` cached ones: the integral
    of ``min(c0 + x, w)`` over ``x`` in ``[0, n]`` (of ``(c0 + x) mod chunk`` when chunked)."""
    if layer.chunk is not None:
        k = float(layer.chunk)

        def f(t: float) -> float:
            return math.floor(t / k) * k * k / 2.0 + (t % k) ** 2 / 2.0

        return f(c0 + n) - f(c0)
    caps = [x for x in (layer.window, layer.topk) if x is not None]
    if not caps or c0 + n <= min(caps):
        return n * c0 + n * n / 2.0
    w = float(min(caps))
    if c0 >= w:
        return n * w
    a = w - c0
    return a * c0 + a * a / 2.0 + (n - a) * w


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
        ix = _indexer(c)
        if ix is not None:
            ih, idim, _ = ix
            mm = c["q_lora_rank"] * ih * idim + h * idim + h * ih  # wq_b, wk, weights_proj
            t = [Tensor("attn_qkv", mm, "replicate"), Tensor("norm", 2 * idim, "replicate"), *t]
            return t, kvl + rope + idim, 0, dec, pre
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
    if mt in ("qwen3", "qwen3_moe"):  # Llama 4's QK norm has no weights
        t.append(Tensor("norm", 2 * d, "replicate"))
    if mt == "gpt_oss":
        t.insert(0, Tensor("norm", nh, "replicate"))  # attention sinks
    return t, 2 * nkv * d, nkv, 4 * nh * d, 4 * nh * d


def _ffn(c: dict[str, Any], mt: str, moe: bool) -> tuple[list[Tensor], Moe | None]:
    h = c["hidden_size"]
    if not moe:
        i = c["intermediate_size_mlp"] if mt == "llama4" else c["intermediate_size"]
        p = 3 * h * i + ((2 * i + h) if c.get("mlp_bias") else 0)
        return [Tensor("mlp", p, "intermediate")], None
    if mt in ("mixtral", "gpt_oss"):
        e, ie, shared = c["num_local_experts"], c["intermediate_size"], 0
    elif mt == "llama4":
        e, ie = c["num_local_experts"], c["intermediate_size"]
        shared = ie
    elif mt == "qwen3_moe":
        e, ie = c["num_experts"], c["moe_intermediate_size"]
        shared = c.get("shared_expert_intermediate_size") or 0
    else:
        e, ie = c["n_routed_experts"], c["moe_intermediate_size"]
        shared = (c.get("n_shared_experts") or 0) * ie
    per = 3 * h * ie + ((2 * ie + h) if mt == "gpt_oss" else 0)
    t = [Tensor("expert", per, "expert", count=e), Tensor("router", h * e, "replicate")]
    if c.get("topk_method") == "noaux_tc" or mt == "gpt_oss":
        # Per-expert score bias: a vector, not a matmul (counted with norms for compute).
        t.append(Tensor("norm", e, "replicate"))
    if shared:
        t.append(Tensor("shared_expert", 3 * h * shared, "intermediate"))
    return t, Moe(e, c["num_experts_per_tok"], per, 3 * h * shared)


def spans(c: dict[str, Any], mt: str) -> list[tuple[int | None, int | None]]:
    """Each decoder layer's (sliding window, chunk), by the rule HF's own model code applies:
    ``layer_types`` when present; else Mistral/Mixtral window every layer by ``sliding_window``,
    Qwen2/Qwen3 window layers ``>= max_window_layers`` only with ``use_sliding_window``, and
    Llama 4 chunks its RoPE layers by ``attention_chunk_size`` when that is set."""
    n = c["num_hidden_layers"]
    types = c.get("layer_types")
    if types is not None:
        if len(types) != n:
            raise ValueError(f"layer_types: {len(types)} entries for {n} layers")
        out: list[tuple[int | None, int | None]] = []
        for t in types:
            if t == "full_attention":
                out.append((None, None))
            elif t == "sliding_attention":
                out.append((int(c["sliding_window"]), None))
            elif t == "chunked_attention":
                out.append((None, int(c["attention_chunk_size"])))
            else:
                raise ValueError(f"unsupported layer type {t!r}")
        return out
    if mt in ("mistral", "mixtral"):
        w = c.get("sliding_window") or None
        return [(w, None)] * n
    if mt in ("qwen2", "qwen3", "qwen3_moe") and c.get("use_sliding_window"):
        first = c.get("max_window_layers") or 0
        return [(int(c["sliding_window"]) if i >= first else None, None) for i in range(n)]
    if mt == "llama4" and c.get("attention_chunk_size"):
        every = c.get("no_rope_layer_interval") or 4
        rope = c.get("no_rope_layers") or [int((i + 1) % every != 0) for i in range(n)]
        if len(rope) != n:
            raise ValueError(f"no_rope_layers: {len(rope)} entries for {n} layers")
        return [(None, int(c["attention_chunk_size"]) if r else None) for r in rope]
    return [(None, None)] * n


def _indexer(c: dict[str, Any]) -> tuple[int, int, int] | None:
    """DeepSeek Sparse Attention's indexer: (heads, head dim, top-k), if the model has one."""
    if c["model_type"] != "deepseek_v32":
        return None
    return c["index_n_heads"], c["index_head_dim"], c["index_topk"]


def _layer(
    c: dict[str, Any],
    mt: str,
    i: int,
    moe: bool,
    mtp: bool,
    *,
    window: int | None = None,
    chunk: int | None = None,
) -> Layer:
    h = c["hidden_size"]
    at, kv, kvh, dec, pre = _attention(c, mt)
    ft, m = _ffn(c, mt, moe)
    extra = [Tensor("norm", 2 * h, "replicate")]
    if mtp:
        extra += [Tensor("norm", 3 * h, "replicate"), Tensor("mtp_proj", 2 * h * h, "replicate")]
    ix = _indexer(c)
    if ix is None:
        return Layer(i, tuple(at + ft + extra), kv, kvh, dec, pre, m, mtp, window, chunk=chunk)
    ih, idim, topk = ix
    return Layer(i, tuple(at + ft + extra), kv, kvh, dec, pre, m, mtp, window,
                 topk=topk, index_kv=idim, index_flops=2 * ih * (idim + 1))  # fmt: skip


def from_config(name: str, c: dict[str, Any]) -> ModelLayers:
    """Build the layer inventory from a HF config dict."""
    c = text_config(c)
    mt = MODEL_TYPE_ALIASES.get(c["model_type"], c["model_type"])
    n = c["num_hidden_layers"]
    sp = spans(c, mt)
    layers = tuple(
        _layer(c, mt, i, _is_moe(c, mt, i), False, window=sp[i][0], chunk=sp[i][1])
        for i in range(n)
    )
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
