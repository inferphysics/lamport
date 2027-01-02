"""Lower bounds (``cost-model.md`` §10) and streaming bounds (§8), reference implementation.

Every bound is stated at a defined state and returned with that state, so a report can say what
it bounds. MoE bounds use the *expected* touched-expert bytes and are bounds on the expectation.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from lamport.reference.costmodel import (
    CostModel,
    FloatArray,
    MachineView,
    Plan,
    State,
    fmt_bytes,
    touched_probability,
)
from lamport.reference.layers import ModelLayers


@dataclass(frozen=True)
class Formats:
    """Number formats a bound is conditioned on."""

    weight: str = "bf16"
    kv: str = "bf16"
    compute: str = "bf16"
    state: str = "bf16"  # recurrent SSM state (linear attention)


@dataclass(frozen=True)
class ModelTotals:
    """Format-independent totals of a model, in elements and FLOPs."""

    weight_params: int  # every parameter, stored once
    dense_read_params: int  # params read every step regardless of routing (incl. LM head)
    kv_elements_per_token: int  # summed over layers, stored once (no replication)
    active_matmul_params: int  # per token (routed experts at top_k)
    attn_flops_per_ctx_token: int  # decode, summed over layers
    moe_layers: tuple[tuple[int, int, int], ...]  # (experts, top_k, params per expert)
    capped: tuple[tuple[int, int, int, int, float, float, float], ...] = ()
    # Per layer with a sliding window, sparse top-k or chunk: (kv elements, indexer kv elements,
    # attention FLOPs, indexer FLOPs, window, top-k, chunk) with math.inf for "none". The totals
    # above count these layers at full context; the indexer FLOPs are not in them.
    ssm_state: int = 0  # recurrent state per request, elements, summed over layers
    conv_state: int = 0  # convolution state per request (BF16)
    state_flops: int = 0  # recurrent FLOPs per token, summed over layers

    def state_bytes(self, ssm_bytes: float) -> float:
        """Recurrent-state bytes one request holds (stored once; read and written each step)."""
        return self.ssm_state * ssm_bytes + self.conv_state * 2.0

    def kv_elements(self, context: float) -> float:
        """KV elements one request stores at ``context`` tokens (windows and chunks cap
        storage)."""
        return context * self.kv_elements_per_token - sum(
            kv * max(0.0, context - min(w, ch)) for kv, _, _, _, w, _, ch in self.capped
        )

    def kv_read(self, context: float) -> float:
        """KV elements read per step for one request: windows, the sparse top-k and chunks cap
        the main KV; the indexer's keys are read for every token."""
        return context * self.kv_elements_per_token - sum(
            (kv - ix) * (context - _attended(context, w, k, ch))
            for kv, ix, _, _, w, k, ch in self.capped
        )

    def attn_flops(self, context: float) -> float:
        """Decode attention FLOPs per query token at ``context``, indexer scoring included."""
        return context * self.attn_flops_per_ctx_token - sum(
            a * (context - _attended(context, w, k, ch)) - f * context
            for _, _, a, f, w, k, ch in self.capped
        )


def _inf(x: int | None) -> float:
    return math.inf if x is None else float(x)


def _attended(context: float, window: float, topk: float, chunk: float) -> float:
    """Tokens a capped layer attends to at ``context``."""
    if chunk != math.inf:
        return context % chunk
    return min(context, window, topk)


def totals(model: ModelLayers) -> ModelTotals:
    """Totals over the main model (MTP layers excluded). O(layers)."""
    outer = model.hidden * model.outer_norm_vectors
    head = model.vocab * model.head_width
    weights = model.vocab_params + outer
    dense = head + outer  # LM head is read every step; the embedding is a lookup
    kv = active = attn = ssm = conv = sflops = 0
    moe: list[tuple[int, int, int]] = []
    capped: list[tuple[int, int, int, int, float, float, float]] = []
    for layer in model.layers:
        if layer.window is not None or layer.topk is not None or layer.chunk is not None:
            capped.append((
                layer.kv_elements_per_token, layer.index_kv, layer.attn_flops_decode,
                layer.index_flops, _inf(layer.window), _inf(layer.topk), _inf(layer.chunk),
            ))  # fmt: skip
        for t in layer.tensors:
            n = t.params * t.count
            weights += n
            if t.shard != "expert" and t.cls != "position_embedding":
                dense += n
                if t.cls != "norm":
                    active += n
        kv += layer.kv_elements_per_token
        attn += layer.attn_flops_decode
        ssm, conv = ssm + layer.ssm_state, conv + layer.conv_state
        sflops += layer.state_flops
        if layer.moe is not None:
            m = layer.moe
            active += m.top_k * m.params_per_expert
            moe.append((m.experts, m.top_k, m.params_per_expert))
    return ModelTotals(weights, dense, kv, active + head, attn, tuple(moe), tuple(capped),
                       ssm, conv, sflops)  # fmt: skip


def _touched_expert_params(t: ModelTotals, tokens: float, rho: float) -> float:
    total = 0.0
    for experts, top_k, per in t.moe_layers:
        p = np.full(experts, top_k / experts)
        total += float(np.sum(touched_probability(p, tokens, rho))) * per
    return total


@dataclass(frozen=True)
class ThroughputBound:
    """Upper bound on decode throughput at the largest batch capacity allows (§10)."""

    b_max: int
    context: float
    tokens_per_s: float  # upper bound
    limited_by: str  # "bandwidth" or "compute"


def throughput_bound(
    model: ModelLayers,
    machine: Mapping[str, Any],
    context: float,
    *,
    fmts: Formats = Formats(),
    tokens_per_step: float = 1.0,
    rho: float = 1.0,
) -> ThroughputBound:
    """Throughput bound at ``B_max``, weights counted once, all devices and paths in parallel."""
    mv = MachineView(machine)
    t = totals(model)
    n = int(machine["device_count"])
    wb, kvb = fmt_bytes(fmts.weight), fmt_bytes(fmts.kv)
    cap = n * sum(float(x["capacity_bytes"]) for x in mv.tiers.values())
    weight_bytes = t.weight_params * wb
    st = t.state_bytes(fmt_bytes(fmts.state))
    kv_req = t.kv_elements(context) * kvb + st
    b_max = math.floor((cap - weight_bytes) / kv_req) if kv_req > 0 else 0
    if b_max < 1:
        return ThroughputBound(0, context, 0.0, "capacity")
    tokens = b_max * tokens_per_step
    read = (t.dense_read_params + _touched_expert_params(t, tokens, rho)) * wb
    if mv.cost_kind == "in_memory_compute":
        read = max(0.0, read - n * float(mv.tiers[mv.tier_order[0]]["capacity_bytes"]))
    read += b_max * (t.kv_read(context) * kvb + 2.0 * st)
    bw = n * sum(float(p["read_bytes_per_s"]) for p in mv.paths.values())
    flops = 2.0 * tokens * t.active_matmul_params + b_max * (t.attn_flops(context) + t.state_flops)
    t_read, t_comp = read / bw, flops / (n * mv.peak(fmts.compute))
    step = max(t_read, t_comp)
    return ThroughputBound(
        b_max,
        context,
        b_max * tokens_per_step / step,
        "bandwidth" if t_read >= t_comp else "compute",
    )


@dataclass(frozen=True)
class LatencyBound:
    """Lower bound on time per output token at a fixed concurrency (§10)."""

    concurrency: int
    context: float
    bandwidth_floor: float
    devices: int  # device count achieving the bound
    seconds_per_token: float


def latency_bound(
    model: ModelLayers,
    machine: Mapping[str, Any],
    concurrency: int,
    context: float,
    *,
    fmts: Formats = Formats(),
    bandwidth_floor: float = 0.0,
    tokens_per_step: float = 1.0,
    rho: float = 1.0,
) -> LatencyBound:
    """Minimum over device counts whose tiers above ``bandwidth_floor`` hold weights and KV."""
    mv = MachineView(machine)
    t = totals(model)
    wb, kvb = fmt_bytes(fmts.weight), fmt_bytes(fmts.kv)
    tiers = [x for x in mv.tier_order if mv.tier_bw(x) >= bandwidth_floor]
    cap_dev = sum(float(mv.tiers[x]["capacity_bytes"]) for x in tiers)
    paths = {mv.tiers[x]["path"] for x in tiers}
    bw_dev = sum(float(mv.paths[p]["read_bytes_per_s"]) for p in paths)
    st = t.state_bytes(fmt_bytes(fmts.state))
    kv = concurrency * (t.kv_elements(context) * kvb + st)
    kv_read = concurrency * (t.kv_read(context) * kvb + 2.0 * st)
    tokens = concurrency * tokens_per_step
    read_w = (t.dense_read_params + _touched_expert_params(t, tokens, rho)) * wb
    flops = 2.0 * tokens * t.active_matmul_params + concurrency * (
        t.attn_flops(context) + t.state_flops
    )
    alpha = min(
        (float(lvl["hop_ns"]) * 1e-9 for lvl in machine["topology"] if lvl["devices"] > 1),
        default=0.0,
    )
    best, best_n = math.inf, 0
    for n in range(1, int(machine["device_count"]) + 1):
        if n * cap_dev < t.weight_params * wb + kv:
            continue
        read = read_w
        if mv.cost_kind == "in_memory_compute" and mv.tier_order[0] in tiers:
            read = max(0.0, read - n * float(mv.tiers[mv.tier_order[0]]["capacity_bytes"]))
        step = max((read + kv_read) / (n * bw_dev), flops / (n * mv.peak(fmts.compute)))
        step += alpha if n > 1 else 0.0
        if step < best:
            best, best_n = step, n
    return LatencyBound(concurrency, context, bandwidth_floor, best_n, best / tokens_per_step)


@dataclass(frozen=True)
class StreamingBound:
    """Bytes a slow path can stream per decode step at a TPOT target (§8)."""

    path: str
    overlap_bytes: float  # used for pruning
    serial_bytes: float  # pessimistic


def streaming_bounds(
    cm: CostModel, plan: Plan, state: State, tpot_target: float, hal: bool = False
) -> list[StreamingBound]:
    """``X_max`` per path other than the first tier's, for ``plan``'s split and ``state``.

    ``t_fill`` is the first layer's time; ``t_fast_reads`` and ``t_comp`` come from the same split
    with everything in the first tier (capacity ignored), which is what streaming must hide behind.
    """
    mv = cm.mv
    first = mv.tier_order[0]
    fast = dataclasses.replace(
        plan, placement={}, layer_placement={}, default_placement={first: 1.0}, expert_tiers=None
    )
    r = cm.step(fast, state, hal)
    t_fill = r.layers[0].t_layer if r.layers else 0.0
    out = []
    for pid, path in mv.paths.items():
        if pid == mv.tiers[first]["path"]:
            continue
        bw = float(path["read_bytes_per_s"])
        overlap = bw * max(0.0, tpot_target - r.t_cpu - t_fill)
        serial = bw * max(0.0, tpot_target - r.tpot)
        out.append(StreamingBound(pid, overlap, serial))
    return out


def kv_bytes_per_request(model: ModelLayers, context: float, kv_format: str) -> float:
    """KV bytes of one request at ``context`` tokens, stored once."""
    return totals(model).kv_elements(context) * fmt_bytes(kv_format)


__all__ = [
    "FloatArray", "Formats", "LatencyBound", "StreamingBound", "ThroughputBound",
    "kv_bytes_per_request", "latency_bound", "streaming_bounds", "throughput_bound", "totals",
]  # fmt: skip
