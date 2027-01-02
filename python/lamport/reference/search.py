"""Split search (reference): enumerate splits, bound, prune, place (``architecture.md`` §4.3).

Candidates are ordered by a cheap lower bound on their TPOT and placed with the exact MILP
(:mod:`lamport.reference.placement`). A candidate is skipped once its bound reaches the incumbent,
so the search returns the same optimum as full enumeration (trust check D tests this) while
placing far fewer candidates.

The bound for a split is, per layer, ``max(t_comp, bytes / sum of path bandwidths) + sync +
overhead`` (bytes split perfectly across all parallel paths, capacity ignored; resident weights on
in-memory-compute machines cost nothing), plus the LM head, the pipeline hops and host time.
It never exceeds the cost model's TPOT for any placement of that split.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator
from dataclasses import dataclass

from lamport.reference.costmodel import CostModel, Plan, State, fmt_bytes
from lamport.reference.layers import tp_admits
from lamport.reference.placement import Mode, PlacementResult, layer_terms, relaxed_time, solve


@dataclass(frozen=True)
class SplitSpace:
    """The declared split space (recorded in the plan's provenance)."""

    devices: int
    max_pp: int | None = None
    allow_dp: bool = True  # attention DP (MoE) or independent replicas (dense); decision 0012
    allow_ep: bool = True  # expert parallel (MoE models)
    groups: tuple[int, ...] = (1,)  # in-flight groups to consider when pp > 1


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def candidates(cm: CostModel, base: Plan, space: SplitSpace, batch: int) -> Iterator[Plan]:
    """Splits whose TP splits every whole-unit dimension evenly (``ModelLayers.tp_units``:
    query heads, KV heads or a whole number of their copies, linear-attention heads, MLP and
    expert intermediates), tp*dp*pp = devices, pp <= layers, G | batch and G <= pp."""
    model = cm.model
    moe = any(layer.moe is not None for layer in model.layers)
    n_layers = len(model.layers)
    for tp in _divisors(space.devices):
        dense_ok = all(tp_admits(u, tp, False) for u in model.tp_units)
        ep_ok = moe and all(tp_admits(u, tp, True) for u in model.tp_units)
        if not dense_ok and not ep_ok:
            continue
        rest = space.devices // tp
        for dp in _divisors(rest) if space.allow_dp else [1]:
            pp = rest // dp
            if pp > n_layers or (space.max_pp and pp > space.max_pp):
                continue
            can_ep = moe and space.allow_ep and tp * dp > 1 and ep_ok
            eps = (False,) * dense_ok + (True,) * can_ep
            for ep in eps:
                for g in space.groups if pp > 1 else (1,):
                    if g > pp or batch % g:
                        continue
                    yield dataclasses.replace(
                        base, tp=tp, dp=dp, pp=pp, expert_parallel=ep, groups_in_flight=g,
                        placement={}, default_placement=None, layer_placement={},
                        expert_tiers=None,
                    )  # fmt: skip


def group_state(state: State, plan: Plan) -> State:
    """The state of one in-flight group when ``state`` holds all concurrent requests."""
    g = plan.groups_in_flight
    if g == 1:
        return state
    return dataclasses.replace(state, contexts=state.contexts[::g])


def serving_tpot(
    cm: CostModel, plan: Plan, state: State, prompt: int, output: float, *, images: float = 0.0,
    hal: bool = False, chunk: int = 2048,
) -> float:  # fmt: skip
    """Time per output token of a placed plan with prompt reading counted (``cost-model.md`` §12):
    each of a server's requests finishes once per ``output`` tokens and is replaced by a new
    ``prompt``-token one, whose chunks lengthen the steps of everything on that server. Dense DP
    replicas are separate servers; an MoE model's DP ranks step together, so they are one."""
    group = group_state(state, plan)
    alone = cm.step(plan, group, hal=hal)
    starts = range(0, prompt, chunk)
    mixed = [
        cm.step(plan, dataclasses.replace(
            group, prefill_tokens=min(chunk, prompt - at), prefill_context=at,
            prefill_images=0.0 if at else images), hal=hal).cycle
        for at in starts
    ]  # fmt: skip
    read = sum(max(c - alone.cycle, 0.0) for c in mixed)
    moe = any(layer.moe is not None for layer in cm.model.layers)
    per_server = group.batch if moe else math.ceil(group.batch / plan.dp)
    return alone.tpot + per_server * read / output


def split_bound(cm: CostModel, plan: Plan, state: State) -> float:
    """Lower bound on TPOT for any placement of ``plan``'s split. O(distinct layers)."""
    mv = cm.mv
    bw_all = sum(float(p["read_bytes_per_s"]) for p in mv.paths.values())
    st = cm.padded(group_state(state, plan))
    stages = plan.stages(len(cm.model.layers))
    cache: dict[object, float] = {}
    stage_times = []
    i = 0
    for n in stages:
        total = 0.0
        for layer in cm.model.layers[i : i + n]:
            key = cm._layer_key(layer, st)
            if key not in cache:
                lt = layer_terms(cm, layer, plan, st)
                read = lt.read["kv"] + (
                    0.0 if cm._weights_bound() else lt.read["weights"] + lt.read["expert"]
                )
                cache[key] = max(lt.t_comp, read / bw_all) + lt.t_const
            total += cache[key]
        stage_times.append(total)
        i += n
    tokens, _ = cm._tokens(st, plan)
    head_flops = 2.0 * max(tokens) * cm.model.vocab * cm.model.head_width / plan.tp
    peak = cm._dense_peak(plan) * float(mv.compute["efficiency"]["decode"])
    head_bytes = 0.0 if cm._weights_bound() else (
        cm.model.vocab * cm.model.head_width * fmt_bytes(plan.weight_format) / plan.tp
    )  # fmt: skip
    input_norm, output_norm = cm._outer_norms(plan, st)
    stage_times[0] += input_norm
    stage_times[-1] += max(head_flops / peak, head_bytes / bw_all) + output_norm
    t_cpu = cm.calib.c0_s + cm.calib.c1_s * st.batch
    hop = 0.0
    if plan.pp > 1:
        alpha, beta = mv.level_for(2 * plan.tp * plan.dp)
        hop = alpha + max(tokens) * cm.model.hidden * fmt_bytes(plan.act_format) / beta
    g = plan.groups_in_flight
    loop = sum(stage_times) + plan.pp * hop + t_cpu if plan.pp > 1 else sum(stage_times) + t_cpu
    return max(g * max(stage_times), g * t_cpu, loop) / st.tokens_per_step()


def lp_bound(cm: CostModel, plan: Plan, state: State, mode: Mode = "hal") -> float | None:
    """Tighter lower bound on TPOT: the LP relaxation of placement (capacity included), combined
    with the pipeline formula using ``max_stage >= sum / pp``. ``None`` if nothing fits."""
    st = group_state(state, plan)
    total = relaxed_time(cm, plan, st, mode)
    if total is None:
        return None
    t_cpu = cm.calib.c0_s + cm.calib.c1_s * st.batch
    hop = 0.0
    if plan.pp > 1:
        alpha, beta = cm.mv.level_for(2 * plan.tp * plan.dp)
        tokens, _ = cm._tokens(st, plan)
        hop = alpha + max(tokens) * cm.model.hidden * fmt_bytes(plan.act_format) / beta
    g = plan.groups_in_flight
    loop = total + plan.pp * hop + t_cpu if plan.pp > 1 else total + t_cpu
    return max(g * total / plan.pp, g * t_cpu, loop) / st.tokens_per_step()


@dataclass
class SearchResult:
    """Best plan, plus search statistics."""

    best: PlacementResult | None
    candidates: int
    placed: int
    pruned: int


def search(
    cm: CostModel,
    base: Plan,
    state: State,
    space: SplitSpace,
    *,
    mode: Mode = "hal",
    prune: bool = True,
) -> SearchResult:
    """Minimise TPOT over the split space with optimal placement for each split.

    ``state`` holds all concurrent requests; a plan with ``G`` groups in flight serves them as
    ``G`` groups of ``B / G``.
    """
    cands = list(candidates(cm, base, space, state.batch))
    scored = sorted(((split_bound(cm, p, state), i, p) for i, p in enumerate(cands)))
    best: PlacementResult | None = None
    placed = pruned = 0
    for bound, _, plan in scored:
        if prune and best is not None and bound >= best.step.tpot * (1 - 1e-9):
            pruned += 1
            continue
        if prune and best is not None:
            lp = lp_bound(cm, plan, state, mode)
            if lp is None or lp >= best.step.tpot * (1 - 1e-9):
                pruned += 1
                continue
        try:
            r = solve(cm, plan, group_state(state, plan), mode)
        except ValueError:
            continue
        placed += 1
        if r is not None and r.step.feasible and (best is None or r.step.tpot < best.step.tpot):
            best = r
    return SearchResult(best, len(cands), placed, pruned)


__all__ = [
    "SearchResult", "SplitSpace", "candidates", "group_state", "lp_bound", "search", "split_bound",
]  # fmt: skip
