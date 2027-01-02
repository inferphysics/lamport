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

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from lamport.reference.model import (
    ERNIE,
    GEMMA,
    KIMI_LINEAR,
    MODEL_TYPE_ALIASES,
    NEMOTRON_H,
    QWEN3_HYBRID,
    TIED_BY_DEFAULT,
    V4,
    _is_moe,
    dense_intermediate,
    gdn_state,
    gqa_bias,
    is_linear,
    kda_state,
    layer_config,
    mamba2_state,
    mtp_layers,
    nemotron_h_pattern,
    outer_norm_vectors,
    position_rows,
    text_config,
    v4_compressed,
    v4_indexer,
    vision,
)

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
    intermediate: int
    hash_routed: bool = False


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
    ssm_state: int = 0  # recurrent SSM state per request, elements (Gated DeltaNet, Mamba-2)
    conv_state: int = 0  # short-convolution state per request, elements (costed in BF16)
    state_flops: int = 0  # recurrent FLOPs per token
    # LoRA targets: (in, out, sharding) per targeted linear; sharding "col" (B's output rows
    # split by TP), "kv" (output split by KV heads), "row" (A's input split), "rep" (neither).
    lora: tuple[tuple[int, int, str], ...] = ()
    # DeepSeek-V4 compressed cache (CSA / HCA): ratio tokens pooled into one cache entry above
    # the window, overlapping windows (CSA), the entry width (head_dim) and the indexer key
    # width (index_head_dim on indexer layers, else 0). None = per-token cache.
    compressed: tuple[int, bool, int, int] | None = None
    # Each normalization normally reads and writes both the hidden and residual streams.
    norm_streams: int = 8
    dense_width: int = 0  # one activation branch, separate from the routed expert widths


def _compressed_entries(layer: Layer, c: Any) -> Any:
    """Compressed entries stored at context ``c``: one per full ``ratio`` tokens from token 0."""
    c = np.asarray(c, dtype=float)
    if layer.compressed is None:
        return np.zeros_like(c)
    ratio = float(layer.compressed[0])
    return np.floor(np.maximum(c, 0.0) / ratio)


def _compressed_read_entries(layer: Layer, c: Any) -> Any:
    """Compressed entries a query at context ``c`` attends to: top-``topk`` on CSA, all on HCA."""
    entries = _compressed_entries(layer, c)
    if layer.compressed is None or layer.topk is None:
        return entries
    return np.minimum(entries, float(layer.topk))


def _index_read_tokens(layer: Layer, c: Any) -> Any:
    """Indexer keys a query at context ``c`` scores, in cache entries: every cached token for
    DeepSeek-V3.2; every compressed entry for DeepSeek-V4 CSA; none for V4 HCA/window-only."""
    c = np.asarray(c, dtype=float)
    if layer.compressed is not None:
        return _compressed_entries(layer, c) if layer.topk is not None else np.zeros_like(c)
    return c


def _main_stored_entries(layer: Layer, c: Any) -> Any:
    c = np.asarray(c, dtype=float)
    capped = c
    for cap in (layer.window, layer.chunk):
        if cap is not None:
            capped = np.minimum(capped, float(cap))
    return capped + _compressed_entries(layer, c)


def eff_tokens(layer: Layer, ctx: Any) -> float:
    """Main cache entries ``layer`` stores for requests at contexts ``ctx``: window-capped tokens
    plus the compressed entries of DeepSeek-V4."""
    return float(np.sum(_main_stored_entries(layer, np.asarray(ctx, dtype=float))))


def read_tokens(layer: Layer, ctx: Any) -> float:
    """Main cache entries ``layer`` reads and attends to: window- and top-k-capped; for chunked
    attention the ``c mod chunk`` tokens of the current chunk; with a compressed cache (DeepSeek-
    V4) the window in full plus the compressed entries it attends to."""
    c = np.asarray(ctx, dtype=float)
    if layer.chunk is not None:
        return float(np.sum(np.mod(c, float(layer.chunk))))
    if layer.compressed is not None:
        w = np.minimum(c, float(layer.window or 0)) if layer.window is not None else c
        return float(np.sum(w + _compressed_read_entries(layer, c)))
    for cap in (layer.window, layer.topk):
        if cap is not None:
            c = np.minimum(c, float(cap))
    return float(np.sum(c))


def stored_kv_elements(layer: Layer, c: Any) -> Any:
    """KV elements one request stores in ``layer`` at context ``c``: main cache entries times the
    main entry width, plus the indexer's compressed keys on CSA layers."""
    c = np.asarray(c, dtype=float)
    if layer.compressed is not None:
        main = layer.kv_elements_per_token - layer.index_kv
        return (
            _main_stored_entries(layer, c) * main + _compressed_entries(layer, c) * layer.index_kv
        )
    return _main_stored_entries(layer, c) * layer.kv_elements_per_token


def index_prefill_queries(layer: Layer, n: float, c0: float) -> float:
    """Indexer entries a prefill chunk of ``n`` tokens after ``c0`` cached ones scores: the
    integral of the compressed entries over the chunk on a V4 CSA layer; every query scores the
    tokens before it on DeepSeek-V3.2; 0 on layers without an indexer."""
    if layer.compressed is not None:
        if layer.topk is None:
            return 0.0
        r = float(layer.compressed[0])

        def f(t: float) -> float:
            if t <= 0.0:
                return 0.0
            m = math.floor(t / r)
            return r * m * (m - 1.0) / 2.0 + m * (t - m * r)

        return f(c0 + n) - f(c0)
    return n * c0 + n * n / 2.0


def state_bytes(layer: Layer, ssm_bytes: float) -> float:
    """Recurrent-state bytes one request holds in ``layer``: the SSM state at ``ssm_bytes`` per
    element, the convolution state in BF16."""
    return layer.ssm_state * ssm_bytes + layer.conv_state * 2.0


def kv_read_elements(layer: Layer, ctx: Any) -> float:
    """KV elements ``layer`` reads for requests at ``ctx``: the main KV of the attended entries
    plus the indexer keys (of every token on DeepSeek-V3.2; of every compressed entry on
    DeepSeek-V4's CSA layers)."""
    main = layer.kv_elements_per_token - layer.index_kv
    if layer.compressed is not None:
        return (
            read_tokens(layer, ctx) * main
            + float(np.sum(_index_read_tokens(layer, np.asarray(ctx, dtype=float))))
            * layer.index_kv
        )
    return read_tokens(layer, ctx) * main + float(np.sum(ctx)) * layer.index_kv


def kv_read_bytes(
    layer: Layer, ctx: Any, prefill_context: float | None, kvb: float, sb: float
) -> float:
    """KV and state bytes ``layer`` reads in a step (before the TP share) for requests at
    ``ctx`` and, if given, the prefill chunk's cached context: the KV read, plus each request's
    state read and written back."""
    elems = kv_read_elements(layer, ctx)
    n = len(ctx)
    if prefill_context is not None:
        elems += kv_read_elements(layer, [prefill_context])
        n += 1
    return elems * kvb + 2.0 * n * state_bytes(layer, sb)


def stored_bytes(layer: Layer, ranks: Sequence[Any], state: Any, kvb: float, sb: float) -> float:
    """KV and state bytes ``layer`` keeps on the busiest DP rank (before the TP share): its
    requests' (windowed/compressed) KV and one state each, plus the prefill in progress."""
    st = state_bytes(layer, sb)
    busiest = max(
        float(np.sum(stored_kv_elements(layer, np.asarray(r, dtype=float)))) * kvb + len(r) * st
        for r in ranks
    )
    prefill_ctx = state.prefill_context + state.prefill_tokens
    prefill = float(np.sum(stored_kv_elements(layer, np.array([prefill_ctx], dtype=float)))) * kvb
    return busiest + (st if state.prefill_tokens > 0 else 0.0) + prefill


def prefill_pairs(layer: Layer, n: float, c0: float) -> float:
    """Query-key pairs of a prefill chunk of ``n`` tokens after ``c0`` cached ones: the integral
    of the attended entries over ``x`` in ``[0, n]`` (chunked layers use ``(c0+x) mod chunk``;
    compressed layers add the window and compressed-entry reads)."""
    if layer.chunk is not None:
        k = float(layer.chunk)

        def f(t: float) -> float:
            return math.floor(t / k) * k * k / 2.0 + (t % k) ** 2 / 2.0

        return f(c0 + n) - f(c0)
    if layer.compressed is not None:
        w = float(layer.window or 0)

        def int_min(t: float) -> float:
            return t * t / 2.0 if t <= w else w * w / 2.0 + (t - w) * w

        r = float(layer.compressed[0])

        def int_floor(t: float) -> float:
            if t <= 0.0:
                return 0.0
            m = math.floor(t / r)
            return r * m * (m - 1.0) / 2.0 + m * (t - m * r)

        def int_comp(t: float) -> float:
            if layer.topk is None:
                return int_floor(t)
            cap = float(layer.topk) * r
            return int_floor(t) if t <= cap else int_floor(cap) + float(layer.topk) * (t - cap)

        return (int_min(c0 + n) - int_min(c0)) + (int_comp(c0 + n) - int_comp(c0))
    caps = [x for x in (layer.window, layer.topk) if x is not None]
    if not caps or c0 + n <= min(caps):
        return n * c0 + n * n / 2.0
    w = float(min(caps))
    if c0 >= w:
        return n * w
    a = w - c0
    return a * c0 + a * a / 2.0 + (n - a) * w


# (what, count, replicable, without_ep): a dimension TP must split into whole units. Replicable
# (KV heads) also admits a TP that is a multiple of the count; without_ep (a routed expert's
# intermediate) applies only when experts are not expert-parallel.
TpUnit = tuple[str, int, bool, bool]


def tp_admits(u: TpUnit, tp: int, expert_parallel: bool) -> bool:
    """Whether a TP group of ``tp`` splits ``u`` into whole units."""
    _, n, replicable, without_ep = u
    if n == 0 or tp <= 1 or (expert_parallel and without_ep):
        return True
    return n % tp == 0 or (replicable and tp % n == 0)


def tp_units(  # noqa: PLR0912
    c: dict[str, Any], mt: str, i: int, *, moe: bool, mtp: bool, linear: bool
) -> list[TpUnit]:
    """Layer ``i``'s whole-unit dimensions: attention heads by variant, then the feed-forward
    intermediates (what vLLM's layer constructors ``divide()`` by TP)."""
    a = layer_config(c, mt, i) if not mtp else c
    out: list[TpUnit] = []
    if mt == NEMOTRON_H:
        # vLLM MambaMixer2: num_heads % tp == 0; n_groups % tp == 0 unless n_groups == 1 (then
        # the single group is replicated per shard). Only "-" and "E" layers have an MLP.
        kind = nemotron_h_pattern(c)[i]
        if kind == "M":
            g = c["n_groups"]
            out += [("Mamba-2 heads", c["mamba_num_heads"], False, False),
                    ("Mamba-2 groups", g, g == 1, False)]  # fmt: skip
        elif kind == "*":
            nh = c["num_attention_heads"]
            out += [("query heads", nh, False, False),
                    ("KV heads", c.get("num_key_value_heads") or nh, True, False)]  # fmt: skip
        elif kind == "E":
            _, m = _ffn(c, mt, True)
            assert m is not None
            out += [
                ("expert intermediate", m.intermediate, False, True),
                ("shared-expert intermediate", m.shared_params // (2 * c["hidden_size"]),
                 False, False),
            ]  # fmt: skip
        else:
            out.append(("MLP intermediate", c["intermediate_size"], False, False))
        return out
    if linear:
        if mt == KIMI_LINEAR:
            nh = a["linear_attn_config"]["num_heads"]
            out += [
                ("linear-attention key heads", nh, False, False),
                ("linear-attention value heads", nh, False, False),
            ]
        else:
            out += [
                ("linear-attention key heads", a["linear_num_key_heads"], False, False),
                ("linear-attention value heads", a["linear_num_value_heads"], False, False),
            ]
    elif mt == V4:
        # DeepSeek-V4: query heads (wq_b; vLLM attention.py asserts n_heads % tp == 0) and output
        # groups (wo_a; vLLM grouped_wo_a.py divides n_groups by tp, and the inference code and
        # SGLang view wo_a by n_groups // tp). The compressors are replicated.
        out.append(("query heads", a["num_attention_heads"], False, False))
        out.append(("output groups", a["o_groups"], False, False))
    elif mt.startswith("deepseek") or mt in ("glm4_moe_lite", KIMI_LINEAR):
        out.append(("query heads", a["num_attention_heads"], False, False))
    else:
        nh = a["num_attention_heads"]
        out += [
            ("query heads", nh, False, False),
            ("KV heads", a.get("num_key_value_heads") or nh, True, False),
        ]
    _, m = _ffn(c, mt, moe, i)
    if m is None:
        i_mlp = dense_intermediate(c, mt)
        out.append(("MLP intermediate", i_mlp, False, False))
    else:
        out += [
            ("expert intermediate", m.intermediate, False, True),
            ("shared-expert intermediate", m.shared_params // (3 * c["hidden_size"]), False, False),
        ]
    return out  # fmt: skip


@dataclass(frozen=True)
class ModelLayers:
    """A model as a list of layers plus embedding and LM head."""

    name: str
    hidden: int
    vocab: int
    tied: bool
    layers: tuple[Layer, ...]  # decoder layers, in order
    mtp_layers: tuple[Layer, ...]
    vision: tuple[int, int, float] | None = None  # (matmul, other elements, FLOPs per image)
    # Whole-unit TP dimensions over every layer group, sorted and unique (``tp_units``).
    tp_units: tuple[TpUnit, ...] = ()
    # A separate draft model for speculative decoding (``cost-model.md`` s5); without it the
    # drafter is ``mtp_layers``.
    draft: ModelLayers | None = None
    embedding_norm: bool = False
    lm_head_bias: bool = False
    outer_norm_vectors: int = 1
    word_dim: int | None = None

    @property
    def word_width(self) -> int:
        """Width of a token vector before the optional input projection."""
        return self.hidden if self.word_dim is None else self.word_dim

    @property
    def head_width(self) -> int:
        """Elements per output row, including any bias."""
        return self.word_width + int(self.lm_head_bias)

    @property
    def vocab_params(self) -> int:
        """Combined head and embedding storage, respecting tied matrices."""
        return self.vocab * (self.head_width + (0 if self.tied else self.word_width))


def _attention(
    c: dict[str, Any], mt: str, linear: bool = False
) -> tuple[list[Tensor], int, int, int, int]:
    h = c["hidden_size"]
    nh = c["num_attention_heads"]
    if linear and mt == KIMI_LINEAR:  # KDA: q/k/v/b/f/g by heads; low-rank a_proj replicated
        cfg = c["linear_attn_config"]
        heads, d, k = cfg["num_heads"], cfg["head_dim"], cfg["short_conv_kernel_size"]
        proj = heads * d
        kda = [
            Tensor("attn_qkv", h * 3 * proj, "heads"),
            Tensor("attn_qkv", 2 * h * d, "replicate"),
            Tensor("attn_qkv", 2 * d * proj, "heads"),
            Tensor("attn_qkv", h * heads, "heads"),
            Tensor("norm", 3 * proj * k + heads + proj, "heads"),
            Tensor("norm", d, "replicate"),
            Tensor("attn_out", proj * h, "heads"),
        ]
        return kda, 0, heads, 0, 0
    if linear:  # Gated DeltaNet: per-head tensors split across TP; the state shards by v-heads
        kh, vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
        kd, vd = c["linear_key_head_dim"], c["linear_value_head_dim"]
        conv = (2 * kh * kd + vh * vd) * c["linear_conv_kernel_dim"]
        gdn = [
            Tensor("attn_qkv", h * (2 * kh * kd + 2 * vh * vd) + h * 2 * vh, "heads"),
            Tensor("norm", conv + 2 * vh, "heads"),
            Tensor("norm", vd, "replicate"),
            Tensor("attn_out", vh * vd * h, "heads"),
        ]
        return gdn, 0, vh, 0, 0
    if mt == V4:
        return _v4_attention(c, linear)
    if mt.startswith("deepseek") or mt in ("glm4_moe_lite", KIMI_LINEAR):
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
    qkv_bias, out_bias = gqa_bias(c, mt)
    gated = mt in QWEN3_HYBRID and c.get("attn_output_gate", True)
    gq = 2 * nh if gated else nh  # gated attention: the query projection doubles
    t = [
        Tensor("attn_qkv", h * gq * d + (nh * d if qkv_bias else 0), "heads"),
        Tensor("attn_qkv", h * 2 * nkv * d + (2 * nkv * d if qkv_bias else 0), "kv_heads"),
        Tensor("attn_out", nh * d * h, "heads"),
    ]
    if out_bias:
        t.append(Tensor("attn_out", h, "replicate"))
    if mt in ("qwen3", "qwen3_moe", "gemma3_text", "gemma4_text", *QWEN3_HYBRID) or (
        mt == "glm4_moe" and c.get("use_qk_norm", False)
    ):  # not Llama 4
        t.append(Tensor("norm", 2 * d, "replicate"))
    if mt in ("olmo2", "minimax_m2"):
        t.append(Tensor("norm", nh * d, "heads"))
        t.append(Tensor("norm", nkv * d, "kv_heads"))
    if mt == "gpt_oss":
        t.insert(0, Tensor("norm", nh, "replicate"))  # attention sinks
    return t, 2 * nkv * d, nkv, 4 * nh * d, 4 * nh * d


def _v4_attention(c: dict[str, Any], ratio: int) -> tuple[list[Tensor], int, int, int, int]:
    """DeepSeek-V4 attention (``ratio`` = the layer's ``compress_ratio``; 0 = window only):
    query down/up projections, a head_dim-wide key/value from hidden, an output sink per head,
    grouped low-rank output (wo_a column-parallel over heads, wo_b row-parallel), and when
    ``ratio`` > 0 the KV compressor (replicated) and, on ratio-4 layers, the lightning indexer
    with its own key compressor (replicated). ``kv_elements_per_token`` is the width of one
    cache entry (head_dim) plus the indexer key (index_head_dim)."""
    h, nh = c["hidden_size"], c["num_attention_heads"]
    hd, rope = c["head_dim"], c["qk_rope_head_dim"]
    ql = c.get("q_lora_rank") or 0
    og, ol = c["o_groups"], c["o_lora_rank"]
    t: list[Tensor] = [
        Tensor("attn_qkv", h * ql, "replicate"),
        Tensor("norm", ql, "replicate"),
        Tensor("attn_qkv", ql * nh * hd, "heads"),
        Tensor("attn_qkv", h * hd, "replicate"),  # wkv: one head_dim-wide entry
        Tensor("norm", hd + nh, "replicate"),  # kv_norm, attention sinks
        Tensor("attn_out", nh * hd * ol, "heads"),  # wo_a, head-major
        Tensor("attn_out", og * ol * h, "heads"),  # wo_b, row-parallel
    ]
    kv_elems = hd
    if ratio:
        coff = 1 + int(ratio == 4)
        t += [
            Tensor("attn_qkv", 2 * h * coff * hd, "replicate"),
            Tensor("norm", ratio * coff * hd + hd, "replicate"),
        ]
        if ratio == 4 and 4 in c["compress_ratios"]:
            ih, idim = c["index_n_heads"], c["index_head_dim"]
            t += [
                Tensor("attn_qkv", ql * ih * idim + h * ih + 2 * h * coff * idim, "replicate"),
                Tensor("norm", ratio * coff * idim + idim, "replicate"),
            ]
            kv_elems += idim
    # Attention runs over head_dim-wide entries (rope on the last rope dims), like MLA over its
    # latent: decode absorbed 2·nh·(2·head_dim + rope), prefill 2·nh·(head_dim + head_dim).
    dec = 2 * nh * (2 * hd + rope)
    pre = 2 * nh * (hd + hd)
    return t, kv_elems, 0, dec, pre


def _mamba2(c: dict[str, Any]) -> tuple[list[Tensor], int, int]:
    """Mamba-2 weights, sharded as Gated DeltaNet: projections, convolution, per-head vectors
    and the gated norm split by heads; B and C (projection and convolution) split by groups,
    replicated when there is one group (vLLM's MambaMixer2 replicates the lone group).
    Returns (tensors, heads, recurrent FLOPs per token)."""
    h = c["hidden_size"]
    nh = c["mamba_num_heads"]
    inner = nh * c["mamba_head_dim"]
    gn = c["n_groups"] * c["ssm_state_size"]
    conv_ch = inner + 2 * gn
    k = c["conv_kernel"]
    kb = k + (1 if c.get("use_conv_bias", True) else 0)
    bc: Shard = "replicate" if c["n_groups"] == 1 else "heads"
    t = [
        Tensor("attn_qkv", h * (2 * inner + nh), "heads"),  # z, x, dt
        Tensor("attn_qkv", h * 2 * gn, bc),  # B, C
        Tensor("norm", inner * kb + 3 * nh + inner, "heads"),
        Tensor("norm", 2 * gn * kb, bc),  # convolution over B, C
        Tensor("attn_out", inner * h, "heads"),
    ]
    ssm, _ = mamba2_state(c)
    # Per state element: decay, the dt·B·x update and the C read-out; plus the convolution.
    return t, nh, 5 * ssm + 2 * conv_ch * k


def _ffn(  # noqa: PLR0912
    c: dict[str, Any], mt: str, moe: bool, layer: int = 0
) -> tuple[list[Tensor], Moe | None]:
    h = c["hidden_size"]
    if not moe:
        i = dense_intermediate(c, mt)
        mats = 2 if mt in (NEMOTRON_H, "bloom", "gptj", "gpt2", "opt") else 3
        p = mats * h * i + (((mats - 1) * i + h) if c.get("mlp_bias") else 0)
        return [Tensor("mlp", p, "intermediate")], None
    if mt == KIMI_LINEAR:
        e, ie = c["num_experts"], c["moe_intermediate_size"]
        shared = (c.get("num_shared_experts") or 0) * ie
    elif mt in ("mixtral", "gpt_oss", "minimax_m2"):
        e, ie, shared = c["num_local_experts"], c["intermediate_size"], 0
    elif mt == "llama4":
        e, ie = c["num_local_experts"], c["intermediate_size"]
        shared = ie
    elif mt in ("qwen2_moe", "qwen3_moe", "qwen3_next", "qwen3_5_moe_text"):
        e, ie = c["num_experts"], c["moe_intermediate_size"]
        shared = c.get("shared_expert_intermediate_size") or 0
    elif mt == "gemma4_text":  # the dense MLP runs on every token beside the experts
        e, ie, shared = c["num_experts"], c["moe_intermediate_size"], c["intermediate_size"]
    elif mt == ERNIE:
        e, ie = c["moe_num_experts"], c["moe_intermediate_size"]
        shared = c["moe_num_shared_experts"] * ie
    elif mt == NEMOTRON_H:  # shared experts have their own width
        e, ie = c["n_routed_experts"], c["moe_intermediate_size"]
        n_shared = c.get("n_shared_experts") or 0
        shared = n_shared * c["moe_shared_expert_intermediate_size"] if n_shared else 0
    else:
        e, ie = c["n_routed_experts"], c["moe_intermediate_size"]
        shared = (c.get("n_shared_experts") or 0) * ie
    mats = 2 if mt == NEMOTRON_H else 3  # Nemotron-H relu² experts: up and down only
    per = mats * h * ie + ((2 * ie + h) if mt == "gpt_oss" else 0)
    t = [Tensor("expert", per, "expert", count=e), Tensor("router", h * e, "replicate")]
    # Nemotron-H's router bias is a buffer, not a parameter: left out, as in the Rust adapter.
    hash_routed = mt == V4 and layer < c.get("num_hash_layers", 0)
    if hash_routed:
        # DeepSeek-V4 hash layers route by the stored tid2eid table and have no router bias.
        t.append(Tensor("hash_table", c["vocab_size"] * c["num_experts_per_tok"], "replicate"))
    elif mt != NEMOTRON_H and (
        c.get("topk_method") == "noaux_tc"
        or mt in ("gpt_oss", "minimax_m2", "glm4_moe", "glm4_moe_lite", ERNIE, KIMI_LINEAR)
    ):
        # Per-expert score bias: a vector, not a matmul (counted with norms for compute).
        t.append(Tensor("norm", e, "replicate"))
    if mt in ("qwen2_moe", "qwen3_next", "qwen3_5_moe_text") and shared:
        t.append(Tensor("router", h, "replicate"))  # the shared expert's sigmoid gate
    if mt == "gemma4_text":  # router input and per-expert scales, three branch norms: vectors
        t.append(Tensor("norm", 4 * h + e, "replicate"))
    if shared:
        t.append(Tensor("shared_expert", mats * h * shared, "intermediate"))
    if mt == KIMI_LINEAR:
        k = c["num_experts_per_token"]
    elif mt == ERNIE:
        k = c["moe_k"]
    else:
        k = c["top_k_experts"] if mt == "gemma4_text" else c["num_experts_per_tok"]
    return t, Moe(e, k, per, mats * h * shared, ie, hash_routed)


def _typed_spans(
    c: dict[str, Any], mt: str, types: list[str]
) -> list[tuple[int | None, int | None]]:
    """Spans from ``layer_types``."""
    n = c["num_hidden_layers"]
    if len(types) != n:
        raise ValueError(f"layer_types: {len(types)} entries for {n} layers")
    out: list[tuple[int | None, int | None]] = []
    for t in types:
        if t == "full_attention" or (t == "linear_attention" and mt in QWEN3_HYBRID):
            out.append((None, None))
        elif t == "sliding_attention":
            out.append((int(c["sliding_window"]), None))
        elif t == "chunked_attention":
            out.append((None, int(c["attention_chunk_size"])))
        else:
            raise ValueError(f"unsupported layer type {t!r}")
    return out


def _uses_rope(c: dict[str, Any]) -> list[bool]:
    """A one in no_rope_layers means that rotary embeddings are applied."""
    n = c["num_hidden_layers"]
    flags = c.get("no_rope_layers")
    if flags is None:
        interval = c.get("no_rope_layer_interval")
        period = 4 if interval is None else max(1, interval)
        return [(i + 1) % period != 0 for i in range(n)]
    if len(flags) != n:
        raise ValueError(f"no_rope_layers: {len(flags)} entries for {n} layers")
    return [bool(flag) for flag in flags]


def _windowed(c: dict[str, Any], mt: str) -> list[bool]:
    """Which layers are windowed by ``sliding_window`` when the config has no ``layer_types``."""
    n = c["num_hidden_layers"]
    if mt in ("mistral", "mixtral", "phi3"):
        return [bool(c.get("sliding_window"))] * n
    if mt in ("qwen2", "qwen3", "qwen3_moe") and c.get("use_sliding_window"):
        first = c.get("max_window_layers") or 0
        return [i >= first for i in range(n)]
    if mt == "smollm3" and c.get("use_sliding_window") and c.get("sliding_window") is not None:
        # Transformers windows only the layers without rotary embeddings (flag zero).
        return [not rope for rope in _uses_rope(c)]
    if mt == "gemma2":
        return [i % 2 == 0 for i in range(n)]
    if mt == "gemma3_text":
        every = c.get("sliding_window_pattern") or 6
        return [(i + 1) % every != 0 for i in range(n)]
    return [False] * n


def spans(c: dict[str, Any], mt: str) -> list[tuple[int | None, int | None]]:
    """Each decoder layer's (sliding window, chunk), by the rule HF's own model code applies:
    ``layer_types`` when present; else Mistral/Mixtral/Phi-3 window every layer by
    ``sliding_window``,
    Qwen2/Qwen3 window layers ``>= max_window_layers`` only with ``use_sliding_window``, Gemma 2
    windows the even layers and Gemma 3 all but every ``sliding_window_pattern``-th, and Llama 4
    chunks its RoPE layers by ``attention_chunk_size`` when that is set. SmolLM3 windows its
    NoPE layers only when sliding-window attention is enabled."""
    types = c.get("layer_types")
    if types is not None:
        return _typed_spans(c, mt, types)
    if mt == "qwen2_moe" and c.get("use_sliding_window"):
        raise ValueError("layer_types required for sliding-window Qwen2-MoE")
    if mt == "llama4" and c.get("attention_chunk_size"):
        return [(None, int(c["attention_chunk_size"]) if r else None) for r in _uses_rope(c)]
    return [(int(c["sliding_window"]) if w else None, None) for w in _windowed(c, mt)]


def _indexer(c: dict[str, Any]) -> tuple[int, int, int] | None:
    """DeepSeek Sparse Attention's indexer: (heads, head dim, top-k), if the model has one."""
    if c["model_type"] != "deepseek_v32":
        return None
    return c["index_n_heads"], c["index_head_dim"], c["index_topk"]


def _nemotron_h_layer(c: dict[str, Any], i: int, kind: str) -> Layer:
    """Nemotron-H layer ``i``: one mixer behind one norm, ``M`` Mamba-2 (no KV, a per-request
    state sharded by heads), ``*`` GQA attention, ``-`` a non-gated MLP, ``E`` a MoE of
    non-gated experts."""
    norm = Tensor("norm", c["hidden_size"], "replicate")
    if kind == "M":
        t, heads, flops = _mamba2(c)
        ssm, conv = mamba2_state(c)
        return Layer(i, (*t, norm), 0, heads, 0, 0, None,
                     ssm_state=ssm, conv_state=conv, state_flops=flops)  # fmt: skip
    if kind == "*":
        at, kv, kvh, dec, pre = _attention(c, NEMOTRON_H)
        return Layer(i, (*at, norm), kv, kvh, dec, pre, None)
    ft, m = _ffn(c, NEMOTRON_H, kind == "E")
    return Layer(i, (*ft, norm), 0, 0, 0, 0, m)


def _layer(
    c: dict[str, Any],
    mt: str,
    i: int,
    moe: bool,
    mtp: bool,
    *,
    window: int | None = None,
    chunk: int | None = None,
    linear: bool = False,
) -> Layer:
    h = c["hidden_size"]
    if mt == V4:
        return _v4_layer(c, i, mtp, window=window)
    at, kv, kvh, dec, pre = _attention(layer_config(c, mt, i) if not mtp else c, mt, linear)
    ft, m = _ffn(c, mt, moe, i)
    extra = [Tensor("norm", (4 if mt in (*GEMMA, "bloom", "gpt2", "opt") else 2) * h, "replicate")]
    if i == 0 and mt in ("gpt2", "opt"):
        extra.append(Tensor("position_embedding", position_rows(c) * h, "replicate"))
    if mt == "opt":
        word = c["word_embed_proj_dim"]
        if word != h:
            # Both projections are present even in a one-layer decoder.
            for boundary in (0, c["num_hidden_layers"] - 1):
                if i == boundary:
                    extra.append(Tensor("embedding_proj", h * word, "replicate"))
    if mtp:
        head_norms = 2 if mt == ERNIE else 3  # enorm, hnorm, and the shared head's final norm
        extra += [Tensor("norm", head_norms * h, "replicate"),
                  Tensor("mtp_proj", 2 * h * h, "replicate")]  # fmt: skip
    ix = _indexer(c)
    if ix is None:
        if not linear:
            return Layer(i, tuple(at + ft + extra), kv, kvh, dec, pre, m, mtp, window, chunk=chunk)
        if mt == KIMI_LINEAR:
            ssm, conv = kda_state(c)
            cfg = c["linear_attn_config"]
            channels = 3 * cfg["num_heads"] * cfg["head_dim"]
            kernel = cfg["short_conv_kernel_size"]
        else:
            ssm, conv = gdn_state(c)
            channels = 2 * c["linear_num_key_heads"] * c["linear_key_head_dim"] + (
                c["linear_num_value_heads"] * c["linear_value_head_dim"]
            )
            kernel = c["linear_conv_kernel_dim"]
        # Per state element: decay, delta-rule read-out and rank-1 update, output read-out.
        flops = 7 * ssm + 2 * channels * kernel
        return Layer(i, tuple(at + ft + extra), kv, kvh, dec, pre, m, mtp, window, chunk=chunk,
                     ssm_state=ssm, conv_state=conv, state_flops=flops)  # fmt: skip
    ih, idim, topk = ix
    return Layer(i, tuple(at + ft + extra), kv, kvh, dec, pre, m, mtp, window,
                 topk=topk, index_kv=idim, index_flops=2 * ih * (idim + 1))  # fmt: skip


def _v4_layer(c: dict[str, Any], i: int, mtp: bool, *, window: int | None = None) -> Layer:
    """A DeepSeek-V4 layer: the decoder layer ``i`` (or an MTP layer, index >= layers, when ``mtp``;
    ``compress_ratios`` has one entry per decoder and MTP layer: the MTP layer's last entry, 0 in
    the shipped checkpoints, is read the same way)."""
    h = c["hidden_size"]
    if window is None:
        window = c.get("sliding_window")
    comp = v4_compressed(c, i)
    ratio = comp[0] if comp else 0
    at, kv, kvh, dec, pre = _v4_attention(c, ratio)
    ft, m = _ffn(c, V4, True, i)
    extra = [Tensor("norm", 2 * h, "replicate")]
    if mtp:
        extra += [Tensor("norm", 3 * h, "replicate"), Tensor("mtp_proj", 2 * h * h, "replicate")]
    indexer = ratio == 4 and v4_indexer(c)
    if comp is None:
        return Layer(i, tuple(at + ft + extra), kv, kvh, dec, pre, m, mtp, window)
    return Layer(
        i, tuple(at + ft + extra), kv, kvh, dec, pre, m, mtp, window,
        topk=(c["index_topk"] if indexer else None),
        index_kv=(comp[3] if indexer else 0),
        index_flops=(2 * c["index_n_heads"] * (c["index_head_dim"] + 1) if indexer else 0),
        compressed=comp,
    )  # fmt: skip


def lora_targets(
    c: dict[str, Any], mt: str, linear: bool, moe: bool, mlp: bool, *, attention: bool = True
) -> tuple[tuple[int, int, str], ...]:
    """The linears one decoder layer's LoRA adapters target: attention projections, plus the
    MLP of models without MoE layers (``mlp``); none on linear-attention (and Mamba-2) layers.
    For Nemotron-H, ``attention`` says whether the layer is attention or MLP."""
    if linear:
        return ()
    h = c["hidden_size"]
    nh = c["num_attention_heads"]
    out: list[tuple[int, int, str]] = []
    if mt == NEMOTRON_H:  # attention layers: no MLP; MLP layers: no attention (up, down)
        if attention:
            nkv = c.get("num_key_value_heads") or nh
            d = c.get("head_dim") or h // nh
            return ((h, nh * d, "col"), (h, nkv * d, "kv"), (h, nkv * d, "kv"), (nh * d, h, "row"))
        i = c["intermediate_size"]
        return ((h, i, "col"), (i, h, "row")) if mlp else ()
    if mt == V4:
        ql = c.get("q_lora_rank") or 0
        hd = c["head_dim"]
        out += [(h, ql, "rep"), (ql, nh * hd, "col"), (h, hd, "rep")]
        out += [(nh * hd // c["o_groups"], c["o_groups"] * c["o_lora_rank"], "col"),
                (c["o_groups"] * c["o_lora_rank"], h, "row")]  # fmt: skip
    elif mt.startswith("deepseek") or mt in ("glm4_moe_lite", KIMI_LINEAR):
        nope, rope, v = c["qk_nope_head_dim"], c["qk_rope_head_dim"], c["v_head_dim"]
        kvl = c["kv_lora_rank"]
        if c.get("q_lora_rank"):
            r = c["q_lora_rank"]
            out += [(h, r, "rep"), (r, nh * (nope + rope), "col")]
        else:
            out.append((h, nh * (nope + rope), "col"))
        out += [(h, kvl + rope, "rep"), (kvl, nh * (nope + v), "col"), (nh * v, h, "row")]
    else:
        nkv = c.get("num_key_value_heads") or nh
        d = c.get("head_dim") or h // nh
        gated = mt in QWEN3_HYBRID and c.get("attn_output_gate", True)
        gq = 2 * nh if gated else nh
        out += [(h, gq * d, "col"), (h, nkv * d, "kv"), (h, nkv * d, "kv"), (nh * d, h, "row")]
    if mlp and not moe:
        i = dense_intermediate(c, mt)
        if mt not in ("bloom", "gptj", "gpt2", "opt"):
            out.append((h, i, "col"))  # gate
        out += [(h, i, "col"), (i, h, "row")]
    return tuple(out)


def from_config(name: str, c: dict[str, Any]) -> ModelLayers:
    """Build the layer inventory from a HF config dict."""
    v = vision(c)
    c = text_config(c)
    mt = MODEL_TYPE_ALIASES.get(c["model_type"], c["model_type"])
    n = c["num_hidden_layers"]
    sp = spans(c, mt)
    mlp = not any(_is_moe(c, mt, i) for i in range(n))
    if mt == NEMOTRON_H:
        pattern = nemotron_h_pattern(c)
        mlp = "E" not in pattern
        layers = tuple(
            dataclasses.replace(
                _nemotron_h_layer(c, i, k),
                norm_streams=4 - 2 * (i == 0),
                dense_width=dense_intermediate(c, mt) if k == "-" else 0,
                lora=lora_targets(c, mt, k == "M", k == "E", mlp, attention=k == "*"),
            )
            for i, k in enumerate(pattern)
        )
        nh_units = {
            u
            for i in range(n)
            for u in tp_units(c, mt, i, moe=False, mtp=False, linear=False)
            if u[1] > 0
        }
        return ModelLayers(
            name=name,
            hidden=c["hidden_size"],
            vocab=c["vocab_size"],
            tied=c.get("tie_word_embeddings", False),
            layers=layers,
            mtp_layers=(),
            vision=v,
            tp_units=tuple(sorted(nh_units)),
        )
    layers = tuple(
        dataclasses.replace(
            _layer(c, mt, i, _is_moe(c, mt, i), False, window=sp[i][0], chunk=sp[i][1],
                   linear=is_linear(c, mt, i)),
            norm_streams=(16 if mt in GEMMA else 4 if mt == "gptj" else 8) - 2 * (i == 0),
            dense_width=0 if _is_moe(c, mt, i) else dense_intermediate(c, mt),
            lora=lora_targets(layer_config(c, mt, i), mt, is_linear(c, mt, i), _is_moe(c, mt, i),
                              mlp),
        )
        for i in range(n)
    )  # fmt: skip
    mtp_moe = mt not in ("qwen3_5_text", ERNIE)
    mtp = tuple(_layer(c, mt, n + j, mtp_moe, True) for j in range(mtp_layers(c, mt)))
    units = {
        u
        for i in range(n)
        for u in tp_units(c, mt, i, moe=_is_moe(c, mt, i), mtp=False, linear=is_linear(c, mt, i))
    }
    units |= {u for j in range(mtp_layers(c, mt))
              for u in tp_units(c, mt, n + j, moe=mtp_moe, mtp=True, linear=False)}  # fmt: skip
    return ModelLayers(
        name=name,
        hidden=c["hidden_size"],
        vocab=c["vocab_size"],
        tied=c.get("tie_word_embeddings", mt in TIED_BY_DEFAULT),
        embedding_norm=mt == "bloom",
        lm_head_bias=mt == "gptj",
        outer_norm_vectors=outer_norm_vectors(c, mt),
        word_dim=c["word_embed_proj_dim"] if mt == "opt" else None,
        layers=layers,
        mtp_layers=mtp,
        vision=v,
        tp_units=tuple(sorted(u for u in units if u[1] > 0)),
    )


def shard_factor(t: Tensor, layer: Layer, tp: int) -> float:
    """Fraction of a (non-expert) tensor one device of a TP group holds."""
    if t.shard in ("heads", "intermediate"):
        return 1.0 / tp
    if t.shard == "kv_heads":
        return math.ceil(layer.kv_heads / tp) / layer.kv_heads
    return 1.0
