"""Placement solver (reference): tier fractions per layer for one split (``architecture.md`` Â§4.3).

For a fixed split and state, choose for every layer ``l`` the fraction of its dense weights,
routed experts and KV held in each tier ``t``, minimising the decode step

    sum_l z_l + head + constants,   z_l >= t_comp_l,
    z_l >= sum_{t on path p} bytes_{l,t} / bw_t + lat_p * u_{l,p}     for every path p,
    z_l >= sharers * sum_{t via node n} bytes_{l,t} / bw_n             for every shared node n,
    per stage and tier: stored bytes <= usable capacity,

with ``u_{l,p}`` binary (the path is used by layer l). This is the cost model's Â§3 layer time with
placement as the variable, so it is exact for the model, not an approximation: the expected
slowest-device expert bytes and the compute time do not depend on placement. It is a MILP solved
with HiGHS; it is exact up to the solver's MIP gap (1e-6 relative).

Modes:
- ``"hal"``: fractions are continuous (HAL L1+ realises them exactly).
- ``"engine"``: each layer's weights sit wholly in one tier (engines offload whole layers or named
  parameters), and active KV may not live in host-side tiers unless the machine can decode from
  host (``capabilities.decode_from_host``).

Size: O(L * (C * T + P)) variables for L layers, C = 3 classes, T tiers and P paths.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp  # type: ignore[import-untyped]
from scipy.sparse import lil_matrix  # type: ignore[import-untyped]

from lamport.reference.costmodel import (
    CostModel,
    FloatArray,
    Plan,
    RankLoad,
    State,
    StepResult,
    device_expert_moments,
    expected_max_normal,
    fmt_bytes,
)
from lamport.reference.layers import Layer, kv_read_bytes, stored_bytes

Mode = Literal["hal", "engine"]
CLASSES = ("weights", "expert", "kv")
HOST_KINDS = {"host", "nvme", "remote_store"}
US = 1e6  # solve in microseconds for conditioning


@dataclass(frozen=True)
class LayerTerms:
    """Placement-independent terms of one layer on the busiest device."""

    read: dict[str, float]  # bytes read per step, per class
    stored: dict[str, float]  # bytes stored per device, per class
    t_comp: float
    t_const: float  # sync + per-layer overhead


@dataclass
class PlacementResult:
    """Solver output: the placed plan, its cost-model evaluation and the solver's objective.

    ``objective_s`` is one group's loop time without host time; with one group in flight it
    equals ``step.cycle - step.t_cpu``.
    """

    plan: Plan
    step: StepResult
    objective_s: float
    status: str


def layer_terms(cm: CostModel, layer: Layer, plan: Plan, state: State) -> LayerTerms:
    """Bytes and times of one layer that do not depend on placement."""
    ctx, t_dev, t_ep = cm._slow_rank(plan, state)
    first = cm.mv.tier_order[0]
    probe = dataclasses.replace(
        plan, placement={}, default_placement={first: 1.0}, layer_placement={}, expert_tiers=None
    )
    dense = sum(sum(by.values()) for by in cm._dense_bytes(layer, probe).values())
    # The position lookup is replicated and stored with the first layer.
    positions = fmt_bytes(plan.weight_format) * sum(
        t.params * t.count for t in layer.tensors if t.cls == "position_embedding"
    )
    share = cm._kv_share(layer, plan)
    kvb = fmt_bytes(plan.kv_format)
    prefill = t_dev > len(ctx) * (1 + state.spec_k)
    sb = fmt_bytes(plan.states_format)
    pre = float(state.prefill_context) if prefill else None
    kv_read = kv_read_bytes(layer, ctx, pre, kvb, sb) * share
    ranks = cm._rank_contexts(state, plan)
    kv_stored = plan.groups_in_flight * stored_bytes(layer, ranks, state, kvb, sb) * share
    e_read = e_stored = 0.0
    if layer.moe is not None:
        p = cm._popularity(layer, state)
        ep = cm._ep_size(plan)
        per = (
            cm._expert_elements(layer, plan)
            * fmt_bytes(plan.expert_format or plan.weight_format)
            * (1.0 if ep > 1 else 1.0 / plan.tp)
        )
        groups = cm._expert_devices(layer, plan, p)
        mu, var = device_expert_moments(groups, p, t_ep, cm.calib.rho, per)
        e_read = expected_max_normal(mu, var)
        e_stored = cm._expert_slots(layer, plan) * per
    t_comp = cm._compute_time(layer, plan, state, RankLoad(ctx, t_dev, t_ep))
    overhead = cm._layer_overhead(layer, plan, state, prefill)
    t_const = cm._sync_time(layer, plan, state, t_dev, t_ep) + overhead
    lora_read = cm.lora_read_bytes(layer, plan, len(ctx) + (1 if prefill else 0))
    lora_stored = cm.lora_stored_bytes(layer, plan)
    return LayerTerms(
        read={"weights": dense + lora_read, "expert": e_read, "kv": kv_read},
        stored={"weights": dense + positions + lora_stored, "expert": e_stored, "kv": kv_stored},
        t_comp=t_comp,
        t_const=t_const,
    )


class _Milp:
    """Builds and decodes the placement MILP for one split. See the module docstring."""

    def __init__(self, cm: CostModel, plan: Plan, state: State, mode: Mode):
        self.cm, self.plan, self.state, self.mode = cm, plan, state, mode
        self.outer_norms = sum(cm._outer_norms(plan, state))
        mv = cm.mv
        self.tiers = mv.tier_order
        self.paths = list(mv.paths)
        self.bound = cm._weights_bound()
        self.layers = list(cm.model.layers)
        self.stage_of: list[int] = []
        for s, n in enumerate(plan.stages(len(self.layers))):
            self.stage_of += [s] * n
        cache: dict[Layer, LayerTerms] = {}
        self.layer_keys = [cm._layer_key(layer, state) for layer in self.layers]
        for layer, key in zip(self.layers, self.layer_keys, strict=True):
            if key not in cache:
                cache[key] = layer_terms(cm, layer, plan, state)
        self.terms = [cache[key] for key in self.layer_keys]
        self.nl, self.nc, self.nt, self.npath = (
            len(self.layers), len(CLASSES), len(self.tiers), len(self.paths),
        )  # fmt: skip
        # Layout: x[l, c, t] | z[l] | u[l, p] | head x_h[t] | z_h | embedding x_e[t]
        #         | drafter x_d[t] | z_d (speculative decoding only)
        self.z0 = self.nl * self.nc * self.nt
        self.u0 = self.z0 + self.nl
        self.h0 = self.u0 + self.nl * self.npath
        self.zh = self.h0 + self.nt
        self.e0 = self.zh + 1
        self.nvar = self.e0 + self.nt
        self.drafter = self._drafter_terms(cm, plan, state)
        if self.drafter is not None:
            self.d0 = self.nvar
            self.zd = self.d0 + self.nt
            self.nvar = self.zd + 1
        self.rows: list[dict[int, float]] = []
        self.rlo: list[float] = []
        self.rhi: list[float] = []
        tokens, _ = cm._tokens(state, plan)
        self.max_tokens = max(tokens)
        wb = fmt_bytes(plan.weight_format)
        self.head_bytes = cm.model.vocab * cm.model.head_width * wb / plan.tp
        self.emb_bytes = cm.model.vocab * cm.model.word_width * wb / plan.tp + cm.vision_bytes(plan)

    @staticmethod
    def _drafter_terms(cm: CostModel, plan: Plan, state: State) -> tuple[LayerTerms, bool] | None:
        """The drafter's per-pass terms summed over its layers (a draft model's head counted
        as weights), and whether it has its own head; ``None`` without speculation."""
        if not state.spec_k:
            return None
        dcm, layers, own_head = cm._drafter_or_raise()
        dplan = cm.drafter_plan(plan, own_head)
        dstate = cm.drafter_state(state, own_head)
        read = dict.fromkeys(CLASSES, 0.0)
        stored = dict.fromkeys(CLASSES, 0.0)
        t_comp = t_const = 0.0
        for m in layers:
            lt = layer_terms(dcm, m, dplan, dstate)
            for c in CLASSES:
                read[c] += lt.read[c]
                stored[c] += lt.stored[c]
            t_comp += lt.t_comp
            t_const += lt.t_const
        if own_head:
            v, h = dcm.model.vocab, dcm.model.head_width
            bytes_ = v * h * fmt_bytes(dplan.weight_format) / dplan.tp
            tokens, _ = dcm._tokens(dstate, dplan)
            flops = 2.0 * max(tokens) * v * h / dplan.tp
            peak = dcm._dense_peak(dplan) * float(dcm.mv.compute["efficiency"]["decode"])
            read["weights"] += bytes_
            stored["weights"] += dcm.model.vocab_params * fmt_bytes(dplan.weight_format) / dplan.tp
            t_comp += flops / peak
        return LayerTerms(read, stored, t_comp, t_const), own_head

    def x(self, li: int, c: int, t: int) -> int:
        return (li * self.nc + c) * self.nt + t

    def u(self, li: int, p: int) -> int:
        return self.u0 + li * self.npath + p

    def add(self, row: dict[int, float], lb: float, ub: float) -> None:
        self.rows.append(row)
        self.rlo.append(lb)
        self.rhi.append(ub)

    def read_cost(self, c: int, name: str) -> float:
        """Seconds per byte of class ``c`` read from tier ``name`` (0: resident IMC weights)."""
        if self.bound and c < 2 and name == self.tiers[0]:
            return 0.0
        return 1.0 / self.cm.mv.tier_bw(name)

    def variable_bounds(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        mv = self.cm.mv
        lo, hi = np.zeros(self.nvar), np.ones(self.nvar)
        hi[self.z0 : self.z0 + self.nl] = np.inf
        hi[self.zh] = np.inf
        integ = np.zeros(self.nvar)
        integ[self.u0 : self.u0 + self.nl * self.npath] = 1
        engine = self.mode == "engine"
        no_host_kv = engine and not mv.m["capabilities"].get("decode_from_host")
        for t, name in enumerate(self.tiers):
            uses = set(mv.tiers[name]["uses"])
            for li in range(self.nl):
                if "weights" not in uses:
                    hi[self.x(li, 0, t)] = hi[self.x(li, 1, t)] = 0.0
                if "kv" not in uses or (no_host_kv and mv.tiers[name]["kind"] in HOST_KINDS):
                    hi[self.x(li, 2, t)] = 0.0
                if engine:
                    integ[self.x(li, 0, t)] = integ[self.x(li, 1, t)] = 1
            if "weights" not in uses:
                hi[self.h0 + t] = hi[self.e0 + t] = 0.0
            if engine:
                integ[self.h0 + t] = integ[self.e0 + t] = 1
            if self.drafter is not None:
                # One unit holding weights and KV: the tier must take both.
                kv_ok = "kv" in uses and not (no_host_kv and mv.tiers[name]["kind"] in HOST_KINDS)
                hi[self.d0 + t] = 1.0 if "weights" in uses and kv_ok else 0.0
                integ[self.d0 + t] = 1 if engine else 0
        if self.drafter is not None:
            hi[self.zd] = np.inf
        return lo, hi, integ

    def drafter_rows(self) -> None:
        """``k`` sequential drafter passes, each at least its compute and at least its reads over
        each path and shared node (a lower bound on the evaluated draft time: the layers are
        summed before the maximum), as in the Rust core."""
        if self.drafter is None:
            return
        dt, own_head = self.drafter
        mv, k = self.cm.mv, float(self.state.spec_k)
        self.add({self.d0 + t: 1.0 for t in range(self.nt)}, 1.0, 1.0)
        head_comp = 0.0 if own_head else self.head_comp()
        self.add({self.zd: 1.0}, k * (dt.t_comp + head_comp) * US, np.inf)
        for pid in self.paths:
            row = {self.zd: 1.0}
            for t, name in enumerate(self.tiers):
                if mv.tiers[name]["path"] != pid:
                    continue
                per = sum(dt.read[cls] * self.read_cost(c, name) for c, cls in enumerate(CLASSES))
                row[self.d0 + t] = -k * per * US
                if not own_head:
                    row[self.h0 + t] = -k * self.head_bytes * self.read_cost(0, name) * US
            self.add(row, 0.0, np.inf)
        for nid, node in mv.nodes.items():
            kn = mv.node_sharers(nid, self.plan.devices) / float(node["bytes_per_s"]) * US
            row = {self.zd: 1.0}
            for t, name in enumerate(self.tiers):
                if nid in mv.paths[mv.tiers[name]["path"]].get("via", []):
                    row[self.d0 + t] = -k * sum(dt.read.values()) * kn
            if len(row) > 1:
                self.add(row, 0.0, np.inf)

    def head_comp(self) -> float:
        flops = (
            2.0 * self.max_tokens * self.cm.model.vocab * self.cm.model.head_width / self.plan.tp
        )
        peak = self.cm._dense_peak(self.plan)
        return flops / (peak * float(self.cm.mv.compute["efficiency"]["decode"]))

    def layer_rows(self) -> None:
        """Fractions sum to 1; z >= compute; z >= each path's time; z >= each shared node's."""
        mv = self.cm.mv
        for li, lt in enumerate(self.terms):
            for c in range(self.nc):
                self.add({self.x(li, c, t): 1.0 for t in range(self.nt)}, 1.0, 1.0)
            self.add({self.z0 + li: 1.0}, lt.t_comp * US, np.inf)
            for pi, pid in enumerate(self.paths):
                lat = float(mv.paths[pid].get("latency_ns", 0.0)) * 1e-9
                row = {self.z0 + li: 1.0, self.u(li, pi): -lat * US}
                for t, name in enumerate(self.tiers):
                    if mv.tiers[name]["path"] != pid:
                        continue
                    for c, cls in enumerate(CLASSES):
                        coef = lt.read[cls] * self.read_cost(c, name) * US
                        if coef:
                            row[self.x(li, c, t)] = -coef
                            self.add({self.u(li, pi): 1.0, self.x(li, c, t): -1.0}, 0.0, np.inf)
                self.add(row, 0.0, np.inf)
            for nid, node in mv.nodes.items():
                k = mv.node_sharers(nid, self.plan.devices) / float(node["bytes_per_s"]) * US
                row = {self.z0 + li: 1.0}
                for t, name in enumerate(self.tiers):
                    if nid in mv.paths[mv.tiers[name]["path"]].get("via", []):
                        for c, cls in enumerate(CLASSES):
                            row[self.x(li, c, t)] = -lt.read[cls] * k
                if len(row) > 1:
                    self.add(row, 0.0, np.inf)

    def symmetry_rows(self) -> None:
        """Identical layers of one stage are interchangeable (every row is symmetric under
        permuting them), so each class's members can be ordered without losing an optimum.

        Engine mode orders the whole-layer tier choice, ``sum_t t*(nt*x_w + x_e)``: the
        configuration index of the one-hot binaries. Otherwise layers using the first slow path
        come first (one path only: ordering on more than one path at once could exclude optimal
        solutions)."""
        mv = self.cm.mv
        engine = self.mode == "engine"
        slow = [i for i, pid in enumerate(self.paths) if pid != mv.tiers[self.tiers[0]]["path"]]
        last: dict[tuple[Layer, int], int] = {}
        for li in range(self.nl):
            key = (self.layer_keys[li], self.stage_of[li])
            m = last.get(key)
            last[key] = li
            if m is None:
                continue
            if engine:
                row: dict[int, float] = {}
                for t in range(self.nt):
                    for li_, sign in ((li, 1.0), (m, -1.0)):
                        if t:
                            row[self.x(li_, 0, t)] = sign * t * self.nt
                            row[self.x(li_, 1, t)] = sign * t
                self.add(row, 0.0, np.inf)
            elif slow:
                self.add({self.u(m, slow[0]): 1.0, self.u(li, slow[0]): -1.0}, 0.0, np.inf)

    def head_rows(self) -> None:
        """LM head read every step on the last stage; the embedding is only stored."""
        mv = self.cm.mv
        flops = (
            2.0 * self.max_tokens * self.cm.model.vocab * self.cm.model.head_width / self.plan.tp
        )
        peak = self.cm._dense_peak(self.plan)
        head_comp = flops / (peak * float(mv.compute["efficiency"]["decode"]))
        self.add({self.h0 + t: 1.0 for t in range(self.nt)}, 1.0, 1.0)
        self.add({self.e0 + t: 1.0 for t in range(self.nt)}, 1.0, 1.0)
        self.add({self.zh: 1.0}, head_comp * US, np.inf)
        row = {self.zh: 1.0}
        for t, name in enumerate(self.tiers):
            row[self.h0 + t] = -self.head_bytes * self.read_cost(0, name) * US
        self.add(row, 0.0, np.inf)

    def capacity_rows(self) -> None:
        mv = self.cm.mv
        reserve = self.cm.calib.reserve_fraction
        last = self.plan.pp - 1
        tied_shared = self.cm.model.tied and self.plan.pp == 1
        for s in range(self.plan.pp):
            for t, name in enumerate(self.tiers):
                tier = mv.tiers[name]
                limit = float(tier["capacity_bytes"]) * (1 - reserve.get(tier["kind"], 0.0))
                # Rows are in units of the tier's limit (bytes would be ~1e12 next to time rows
                # in microseconds, which breaks the solver's numerics).
                row: dict[int, float] = {}
                for li, lt in enumerate(self.terms):
                    if self.stage_of[li] == s:
                        for c, cls in enumerate(CLASSES):
                            row[self.x(li, c, t)] = lt.stored[cls] / limit
                if s == last:
                    row[self.h0 + t] = self.head_bytes / limit
                if s == 0 and not tied_shared:
                    row[self.e0 + t] = self.emb_bytes / limit
                if s == last and self.drafter is not None:
                    row[self.d0 + t] = sum(self.drafter[0].stored.values()) / limit
                # Margin for the sliver removal in decode().
                self.add(row, -np.inf, 1 - 1e-6)

    def build(self) -> tuple[FloatArray, LinearConstraint, FloatArray, Bounds]:
        lo, hi, integ = self.variable_bounds()
        self.layer_rows()
        self.symmetry_rows()
        self.head_rows()
        self.drafter_rows()
        self.capacity_rows()
        cost = np.zeros(self.nvar)
        cost[self.z0 : self.z0 + self.nl] = 1.0
        cost[self.zh] = 1.0
        if self.drafter is not None:
            cost[self.zd] = 1.0
        a = lil_matrix((len(self.rows), self.nvar))
        for r, row in enumerate(self.rows):
            for j, v in row.items():
                a[r, j] = v
        cons = LinearConstraint(a.tocsr(), np.array(self.rlo), np.array(self.rhi))
        return cost, cons, integ, Bounds(lo, hi)

    def relaxation(self) -> float | None:
        """LP relaxation: a lower bound on the layers' and head's time over all placements."""
        cost, cons, _, bounds = self.build()
        res = milp(cost, constraints=cons, integrality=np.zeros(self.nvar), bounds=bounds)
        if res.status == 2:
            return None
        if res.x is None:
            raise RuntimeError(f"placement LP relaxation failed: {res.message}")
        return float(res.fun) / US + sum(lt.t_const for lt in self.terms) + self.outer_norms

    def run(self) -> PlacementResult | None:
        """Exact lexicographic placement, stage by stage (decision 0017)."""
        from lamport.reference import stage_placement  # noqa: PLC0415

        return stage_placement.run(self)

    def assemble(self, stages: Sequence[Any]) -> PlacementResult:
        """One result from the stages' solutions (``place_for_stages`` in the Rust model)."""
        layer_placement = {}
        placement = dict(self.plan.placement)
        it = iter(self.layers)
        fun = 0.0
        for sol in stages:
            fun += sol.obj_us
            for w, e, kv in sol.layers:
                layer = next(it)
                classes = {t.cls for t in layer.tensors if t.shard != "expert"}
                layer_placement[layer.index] = {**dict.fromkeys(classes, w), "expert": e, "kv": kv}
            for key, value in (("lm_head", sol.head), ("embedding", sol.emb), ("draft", sol.draft)):
                if value is not None:
                    placement[key] = value
        return self.finish(layer_placement, placement, fun, "canonical")

    def frac(self, values: list[float]) -> dict[str, float]:
        # Drop fractions below the MIP feasibility tolerance: otherwise a 1e-7 sliver could sit on
        # a path whose "used" indicator the solver left at 0, and the model would charge latency.
        v = np.clip(np.array(values), 0.0, None)
        v[v < 1e-6] = 0.0
        v = v / v.sum()
        return {self.tiers[t]: float(v[t]) for t in range(self.nt) if v[t] > 0}

    def finish(self, layer_placement: dict[int, dict[str, dict[str, float]]],
               placement: dict[str, Any], fun: float,
               message: str) -> PlacementResult:  # fmt: skip
        cm, plan, mv = self.cm, self.plan, self.cm.mv
        placed = dataclasses.replace(
            plan,
            layer_placement=layer_placement,
            placement=placement,
            default_placement={self.tiers[0]: 1.0},
            expert_tiers=None,
        )
        step = cm.step(placed, self.state, hal=(self.mode == "hal"))
        objective = fun / US + sum(lt.t_const for lt in self.terms) + self.outer_norms
        if plan.pp > 1:  # pipeline hops: placement-independent, part of one group's loop (Â§5)
            alpha, beta = mv.level_for(2 * plan.tp * plan.dp)
            act = fmt_bytes(plan.act_format)
            objective += plan.pp * (alpha + self.max_tokens * cm.model.hidden * act / beta)
            # Each extra stage's engine step overhead (decision 0013): placement-independent.
            objective += (plan.pp - 1) * cm.stage_overhead(plan, self.mode == "hal")
        if self.drafter is not None:
            objective += self.state.spec_k * self.drafter[0].t_const
        return PlacementResult(placed, step, objective, message)


def relaxed_time(cm: CostModel, plan: Plan, state: State, mode: Mode = "hal") -> float | None:
    """Lower bound on the summed layer and head time of ``plan``'s split over every placement
    (LP relaxation of the placement MILP); ``None`` if no placement fits even fractionally."""
    return _Milp(cm, plan, cm.padded(state), mode).relaxation()


def solve(cm: CostModel, plan: Plan, state: State, mode: Mode = "hal") -> PlacementResult | None:
    """Optimal per-layer placement for ``plan``'s split; ``None`` if nothing fits.

    Coefficients use the compiled (padded) shape; the placed plan is evaluated on ``state``."""
    milp = _Milp(cm, plan, cm.padded(state), mode)
    milp.state = state
    return milp.run()
