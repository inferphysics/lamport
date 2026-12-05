"""Contenders for Q1/Q2 (``docs/headroom-test.md`` §5): B1, B2, B3 and L-static.

Each returns ``(plan, StepResult)`` for one cell, or ``None`` if it has no feasible plan. Every
baseline gets its best settings within its own rules (fairness rule: generous to baselines).
"""

from __future__ import annotations

import dataclasses
import itertools
from typing import Any

from lamport.reference.costmodel import CostModel, Plan, State, StepResult, fill_fastest_first
from lamport.reference.placement import layer_terms
from lamport.reference.search import SplitSpace, candidates, group_state, search

Outcome = tuple[Plan, StepResult] | None


def family(machine: dict[str, Any]) -> str:
    name = str(machine["name"])
    return name.split("-", maxsplit=1)[0]


def _best(cm: CostModel, plans: list[Plan], state: State) -> Outcome:
    best: Outcome = None
    for plan in plans:
        st = group_state(state, plan)
        try:
            r = cm.step(plan, st)
        except ValueError:
            continue
        if r.feasible and (best is None or r.tpot < best[1].tpot):
            best = (plan, r)
    return best


def _fill_layers_in_order(cm: CostModel, plan: Plan, state: State, kv_fast: bool) -> Plan:
    """Whole layers' weights into the fastest tier in layer order until each stage's fast tier
    is full, the rest into the next weight tier; KV into what is left of the fast tier (if
    ``kv_fast``), then the next KV tier that is not host-side."""
    mv = cm.mv
    tiers = mv.tier_order
    fast, slow = tiers[0], tiers[1]
    reserve = cm.calib.reserve_fraction
    cap = float(mv.tiers[fast]["capacity_bytes"]) * (1 - reserve.get(mv.tiers[fast]["kind"], 0.0))
    st = group_state(state, plan)
    layers = list(cm.model.layers)
    lp: dict[int, dict[str, dict[str, float]]] = {}
    i = 0
    head = cm.model.vocab * cm.model.hidden * 2.0 / plan.tp  # conservative head reservation
    for s, n in enumerate(plan.stages(len(layers))):
        free = cap - (head if s in (0, plan.pp - 1) else 0.0)
        stage_layers = layers[i : i + n]
        terms = [layer_terms(cm, layer, plan, st) for layer in stage_layers]
        for layer, lt in zip(stage_layers, terms, strict=True):
            w = lt.stored["weights"] + lt.stored["expert"]
            tier = fast if w <= free else slow
            if tier == fast:
                free -= w
            classes = {t.cls for t in layer.tensors}
            lp[layer.index] = {c: {tier: 1.0} for c in classes | {"expert"}}
        kv_total = sum(lt.stored["kv"] for lt in terms)
        kv_tiers = [t for t in tiers[1:] if mv.tiers[t]["kind"] not in {"host", "nvme"}] or [slow]
        f = min(1.0, max(free, 0.0) / kv_total) if (kv_fast and kv_total > 0) else 0.0
        kv = (
            {fast: f, kv_tiers[0]: 1.0 - f}
            if 0 < f < 1
            else ({fast: 1.0} if f >= 1 else {kv_tiers[0]: 1.0})
        )
        for layer in stage_layers:
            lp[layer.index]["kv"] = kv
        i += n
    return dataclasses.replace(
        plan, layer_placement=lp, placement={"lm_head": {fast: 1.0}, "embedding": {slow: 1.0}},
        default_placement={fast: 1.0},
    )  # fmt: skip


def b1_plans(
    cm: CostModel, base: Plan, state: State, groups: tuple[int, ...] = (1, 2, 4, 8)
) -> list[Plan]:
    """Vendor fixed rules, with their sources in the machine files' ``vendor_rules``."""
    m = cm.mv.m
    n = int(m["device_count"])
    fam = family(m)
    gs = [g for g in groups if state.batch % g == 0]
    if fam == "corsair":  # TP inside a card (8 chiplets), PP across cards; SRAM first, then LPDDR
        tp, pp = min(8, n), max(1, n // 8)
        plans = [dataclasses.replace(base, tp=tp, pp=pp, groups_in_flight=g)
                 for g in gs if g <= pp]  # fmt: skip
        return [_fill_layers_in_order(cm, p, state, kv_fast=True) for p in plans]
    if fam == "sn40l":  # TP over the chips; weights and KV in HBM (spill weights to DDR)
        plan = dataclasses.replace(base, tp=n, pp=1)
        return [
            dataclasses.replace(
                plan, default_placement={"hbm": 1.0}, placement={"kv": {"hbm": 1.0}}
            ),
            dataclasses.replace(
                plan, default_placement={"hbm": 0.5, "ddr": 0.5}, placement={"kv": {"hbm": 1.0}}
            ),
        ]
    return []  # no published rules: B1 is not defined (fractile-like)


def b1(cm: CostModel, base: Plan, state: State) -> Outcome:
    return _best(cm, b1_plans(cm, base, state), state)


def b2(cm: CostModel, base: Plan, state: State) -> Outcome:
    """Even split: every split in the space with tiers filled fastest-first (uniform per layer)."""
    n = int(cm.mv.m["device_count"])
    plans = []
    for plan in candidates(cm, base, SplitSpace(n, groups=(1, 2, 4, 8)), state.batch):
        try:
            plans.append(fill_fastest_first(cm.model, cm.mv.m, plan, group_state(state, plan),
                                            cm.calib))  # fmt: skip
        except ValueError:
            continue
    return _best(cm, plans, state)


def b3(cm: CostModel, base: Plan, state: State, groups: tuple[int, ...] = (1, 2, 4, 8)) -> Outcome:
    """B1's split + a 10%-step sweep of weight and KV budgets in the fast tier (what a vendor can
    find alone). Uses B2's best split where B1 is not defined."""
    splits = b1_plans(cm, base, state, groups)
    if not splits:
        r = b2(cm, base, state)
        splits = [r[0]] if r else []
    tiers = cm.mv.tier_order
    fast, slow = tiers[0], tiers[1]
    kv_slow = next((t for t in tiers[1:] if cm.mv.tiers[t]["kind"] not in {"host", "nvme"}), slow)
    plans = []
    for split, (w, k) in itertools.product(splits, itertools.product(range(11), range(11))):
        wf = {fast: w / 10, slow: 1 - w / 10} if 0 < w < 10 else {fast if w else slow: 1.0}
        kf = {fast: k / 10, kv_slow: 1 - k / 10} if 0 < k < 10 else {fast if k else kv_slow: 1.0}
        plans.append(dataclasses.replace(
            split, layer_placement={}, default_placement=wf,
            placement={"kv": kf, "lm_head": {fast: 1.0}, "embedding": {slow: 1.0}},
        ))  # fmt: skip
    # B3 includes B1's own placement: sweeping budgets can only add options on the same split.
    return _best(cm, plans + b1_plans(cm, base, state, groups), state)


def l_static(cm: CostModel, base: Plan, state: State) -> Outcome:
    n = int(cm.mv.m["device_count"])
    r = search(cm, base, state, SplitSpace(n, groups=(1, 2, 4, 8)), mode="hal")
    return (r.best.plan, r.best.step) if r.best else None


CONTENDERS = {"B1": b1, "B2": b2, "B3": b3, "L-static": l_static}
