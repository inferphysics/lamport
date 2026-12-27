"""Per-stage canonical placement (reference), as the Rust model's ``place_for_stages`` with
decision 0017's exact lexicographic solve.

Stages share no capacity rows or columns, so each is solved on its own. In ``"hal"`` mode,
identical layers of a stage that use the same latency paths (a *mask*) face the same convex
problem, so they share one set of fractions: the stage is solved over integer counts per
(layer type, mask), with each group's fractions as totals (the perspective form), exactly as in
the Rust model. ``"engine"`` mode, and ``"hal"`` with more than five latency paths, solve the
per-layer problem. Each stage problem goes through ``canonical.solve_canonical``. Groups that use
the first slow path take a type's latest layers, slower groups later.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from lamport.reference.canonical import CANON_POS, CANON_RANK_US, Problem, solve_canonical

if TYPE_CHECKING:
    from lamport.reference.placement import LayerTerms, PlacementResult, _Milp

CAP_RHS = 1 - 1e-6  # margin for the sliver removal when decoding
US = 1e6
Fracs = dict[str, float]


@dataclass
class _StageSolution:
    layers: list[tuple[Fracs, Fracs, Fracs]]
    head: Fracs | None
    emb: Fracs | None
    draft: Fracs | None
    obj_us: float


class _Ctx:
    """Per-split tier, path and node data, as ``PlacementContext`` holds it."""

    def __init__(self, m: _Milp) -> None:
        self.m = m
        mv = m.cm.mv
        self.nt, self.np = m.nt, m.npath
        engine = m.mode == "engine"
        no_host_kv = engine and not mv.m["capabilities"].get("decode_from_host")
        self.tier_hi: list[tuple[float, float, float]] = []
        self.weight_hi: list[float] = []
        self.limits: list[float] = []
        self.tier_path: list[int] = []
        reserve = m.cm.calib.reserve_fraction
        for name in m.tiers:
            tier = mv.tiers[name]
            uses = set(tier["uses"])
            w = 1.0 if "weights" in uses else 0.0
            kv = 1.0 if "kv" in uses and not (no_host_kv and tier["kind"] in _host()) else 0.0
            self.tier_hi.append((w, w, kv))
            self.weight_hi.append(w)
            self.limits.append(float(tier["capacity_bytes"]) * (1 - reserve.get(tier["kind"], 0.0)))
            self.tier_path.append(m.paths.index(tier["path"]))
        self.rc = [[m.read_cost(c, name) for c in range(3)] for name in m.tiers]
        self.lat_us = [float(mv.paths[p].get("latency_ns", 0.0)) * 1e-9 * US for p in m.paths]
        self.nodes: list[tuple[float, list[int]]] = []
        for nid, node in mv.nodes.items():
            k_us = mv.node_sharers(nid, m.plan.devices) / float(node["bytes_per_s"]) * US
            tiers = [t for t, name in enumerate(m.tiers)
                     if nid in mv.paths[mv.tiers[name]["path"]].get("via", [])]  # fmt: skip
            self.nodes.append((k_us, tiers))
        first = mv.tiers[m.tiers[0]]["path"]
        slow = [i for i, pid in enumerate(m.paths) if pid != first]
        self.first_slow = slow[0] if slow else None
        self.head_comp_us = m.head_comp() * US
        self.tied_shared = m.cm.model.tied and m.plan.pp == 1
        keys: dict[object, int] = {}
        self.type_of = [keys.setdefault(dataclasses.replace(layer, index=0), len(keys))
                        for layer in m.layers]  # fmt: skip

    def weight(self, read: float, c: int, t: int, from_end: int) -> float:
        """The canonical weight, as ``canonical_weight`` in the Rust model."""
        return (read * self.rc[t][c] * US + CANON_RANK_US * t) * (1 + CANON_POS * from_end)

    def frac(self, values: list[float]) -> Fracs:
        return self.m.frac(values)

    def head_rows(self, p: Problem, has_head: bool, draft_on: bool) -> tuple[list[int], list[int]]:
        """Head (last stage) and drafter columns and rows; returns (head cols, drafter cols)."""
        m, nt = self.m, self.nt
        xh: list[int] = []
        if has_head:
            xh = [p.col(0.0, 0.0, self.weight_hi[t], m.mode == "engine",
                        self.weight(m.head_bytes, 0, t, 0)) for t in range(nt)]  # fmt: skip
            zh = p.col(1.0, 0.0, np.inf)
            p.row(dict.fromkeys(xh, 1.0), 1.0, 1.0)
            p.row({zh: 1.0}, self.head_comp_us, np.inf)
            row = {zh: 1.0}
            for t in range(nt):
                row[xh[t]] = -m.head_bytes * self.rc[t][0] * US
            p.row(row, 0.0, np.inf)
        xd: list[int] = []
        if draft_on and m.drafter is not None:
            dt, own_head = m.drafter
            k = float(m.state.spec_k)
            read = sum(dt.read.values())
            xd = [p.col(0.0, 0.0, min(self.weight_hi[t], self.tier_hi[t][2]), m.mode == "engine",
                        self.weight(read, 0, t, 0)) for t in range(nt)]  # fmt: skip
            zd = p.col(1.0, 0.0, np.inf)
            p.row(dict.fromkeys(xd, 1.0), 1.0, 1.0)
            head_comp = 0.0 if own_head else m.head_comp()
            p.row({zd: 1.0}, k * (dt.t_comp + head_comp) * US, np.inf)
            for pi in range(self.np):
                row = {zd: 1.0}
                for t in range(nt):
                    if self.tier_path[t] != pi:
                        continue
                    per = sum(dt.read[cls] * self.rc[t][c] for c, cls in enumerate(_CLASSES))
                    row[xd[t]] = -k * per * US
                    if not own_head:
                        row[xh[t]] = -k * m.head_bytes * self.rc[t][0] * US
                p.row(row, 0.0, np.inf)
            for k_us, tiers in self.nodes:
                if tiers:
                    p.row({zd: 1.0, **{xd[t]: -k * read * k_us for t in tiers}}, 0.0, np.inf)
        return xh, xd

    def tied_emb(self, types: list[int], layers: list[tuple[Fracs, Fracs, Fracs]],
                 head: Fracs | None) -> Fracs | None:  # fmt: skip
        """``tied_emb_fraction`` in the Rust model."""
        m = self.m
        if head is None:
            return self.largest_weight_tier()
        if m.emb_bytes <= m.head_bytes + 1.0:
            return dict(head)
        used = [0.0] * self.nt
        for tid, lf in zip(types, layers, strict=True):
            lt = self.terms_of(tid)
            for c, cls in enumerate(_CLASSES):
                for name, f in lf[c].items():
                    used[m.tiers.index(name)] += lt.stored[cls] * f
        for name, f in head.items():
            used[m.tiers.index(name)] += m.emb_bytes * f
        if all(u <= lim * (1 + 1e-6) for u, lim in zip(used, self.limits, strict=True)):
            return dict(head)
        return self.largest_weight_tier()

    def largest_weight_tier(self) -> Fracs | None:
        best = None
        for t in range(self.nt):
            if self.weight_hi[t] > 0 and (best is None or self.limits[t] >= self.limits[best]):
                best = t
        return None if best is None else {self.m.tiers[best]: 1.0}

    def terms_of(self, tid: int) -> LayerTerms:
        return self.m.terms[self.type_of.index(tid)]

    def capacity(self, p: Problem, cap: list[dict[int, float]], xh: list[int], xe: list[int],
                 xd: list[int]) -> None:  # fmt: skip
        m = self.m
        for t in range(self.nt):
            row = dict(cap[t])
            lim = self.limits[t]
            if xh:
                row[xh[t]] = m.head_bytes / lim
            if xe:
                row[xe[t]] = m.emb_bytes / lim
            if xd and m.drafter is not None:
                row[xd[t]] = sum(m.drafter[0].stored.values()) / lim
            p.row(row, -np.inf, CAP_RHS)

    def emb_cols(self, p: Problem, need: bool) -> list[int]:
        if not need:
            return []
        xe = [p.col(0.0, 0.0, self.weight_hi[t], self.m.mode == "engine", self.weight(0.0, 0, t, 0))
              for t in range(self.nt)]  # fmt: skip
        p.row(dict.fromkeys(xe, 1.0), 1.0, 1.0)
        return xe


_CLASSES = ("weights", "expert", "kv")


def _host() -> set[str]:
    return {"host", "nvme", "remote_store"}


def _engine_order(
    ctx: _Ctx, types: list[int], xs: np.ndarray, x: list[list[list[int]]], u: list[list[int]]
) -> list[int]:
    """Finish the symmetry break when the positional premium did not resolve a permutation."""
    groups: dict[tuple[int, int, int], list[int]] = {}
    for li, tid in enumerate(types):
        w, e = (next(t for t, j in enumerate(cols) if xs[j] > 0.5) for cols in x[li][:2])
        groups.setdefault((tid, w, e), []).append(li)

    def key(li: int) -> tuple[float, tuple[float, ...]]:
        # Only KV and active paths can differ within the group. Earlier layers pay
        # a higher premium, so give them the less costly assignments.
        read = ctx.terms_of(types[li]).read["kv"]
        kv = tuple(xs[j] for j in x[li][2])
        cost = sum(f * ctx.weight(read, 2, t, 0) for t, f in enumerate(kv))
        return cost + CANON_RANK_US * sum(xs[j] for j in u[li]), kv

    order = list(range(len(types)))
    for slots in groups.values():
        for slot, src in zip(slots, sorted(slots, key=key), strict=True):
            order[slot] = src
    return order


def _standard(  # noqa: PLR0912
    ctx: _Ctx, types: list[int], has_emb: bool, has_head: bool
) -> _StageSolution | None:
    """The per-layer stage problem (``solve_stage_milp_standard``)."""
    m, nt, npath = ctx.m, ctx.nt, ctx.np
    engine = m.mode == "engine"
    nl = len(types)
    p = Problem()
    x = [[[p.col(0.0, 0.0, ctx.tier_hi[t][c], engine and c < 2,
                 ctx.weight(ctx.terms_of(tid).read[_CLASSES[c]], c, t, nl - 1 - li))
           for t in range(nt)] for c in range(3)] for li, tid in enumerate(types)]  # fmt: skip
    z = [p.col(1.0, 0.0, np.inf) for _ in range(nl)]
    u = [[p.col(0.0, 0.0, 1.0, True, CANON_RANK_US * (1 + CANON_POS * (nl - 1 - li)))
          for _ in range(npath)] for li in range(nl)]  # fmt: skip
    need_xe = has_emb and not ctx.tied_shared
    cap: list[dict[int, float]] = [{} for _ in range(nt)]
    for li, tid in enumerate(types):
        lt = ctx.terms_of(tid)
        for c in range(3):
            p.row({x[li][c][t]: 1.0 for t in range(nt)}, 1.0, 1.0)
        p.row({z[li]: 1.0}, lt.t_comp * US, np.inf)
        for pi in range(npath):
            row = {z[li]: 1.0, u[li][pi]: -ctx.lat_us[pi]}
            for t in range(nt):
                if ctx.tier_path[t] != pi:
                    continue
                for c, cls in enumerate(_CLASSES):
                    coef = lt.read[cls] * ctx.rc[t][c] * US
                    if coef:
                        row[x[li][c][t]] = -coef
                        p.row({u[li][pi]: 1.0, x[li][c][t]: -1.0}, 0.0, np.inf)
            p.row(row, 0.0, np.inf)
        for k_us, tiers in ctx.nodes:
            if tiers:
                p.row({z[li]: 1.0, **{x[li][c][t]: -lt.read[cls] * k_us
                                      for t in tiers for c, cls in enumerate(_CLASSES)}},
                      0.0, np.inf)  # fmt: skip
        for t in range(nt):
            for c, cls in enumerate(_CLASSES):
                cap[t][x[li][c][t]] = lt.stored[cls] / ctx.limits[t]
    prev: dict[int, int] = {}
    for li, tid in enumerate(types):
        mi = prev.get(tid)
        prev[tid] = li
        if mi is None:
            continue
        if engine:
            row = {}
            for t in range(1, nt):
                row[x[li][0][t]] = t * nt
                row[x[li][1][t]] = t
                row[x[mi][0][t]] = -t * nt
                row[x[mi][1][t]] = -t
            p.row(row, 0.0, np.inf)
        elif ctx.first_slow is not None:
            p.row({u[li][ctx.first_slow]: 1.0, u[mi][ctx.first_slow]: -1.0}, 0.0, np.inf)
    xh, xd = ctx.head_rows(p, has_head, has_head)
    xe = ctx.emb_cols(p, need_xe)
    ctx.capacity(p, cap, xh, xe, xd)
    got = solve_canonical(p)
    if got is None:
        return None
    xs, obj = got
    order = _engine_order(ctx, types, xs, x, u) if engine else range(nl)
    layers = [tuple(ctx.frac([xs[x[li][c][t]] for t in range(nt)]) for c in range(3))
              for li in order]  # fmt: skip
    return _finish(ctx, types, layers, xs, xh, xe, xd, has_emb, obj)  # type: ignore[arg-type]


def _finish(  # noqa: PLR0917
    ctx: _Ctx, types: list[int], layers: list[tuple[Fracs, Fracs, Fracs]],
            xs: np.ndarray, xh: list[int], xe: list[int], xd: list[int], has_emb: bool,
            obj: float) -> _StageSolution:  # fmt: skip
    head = ctx.frac([xs[c] for c in xh]) if xh else None
    emb: Fracs | None
    if xe:
        emb = ctx.frac([xs[c] for c in xe])
    elif has_emb:
        emb = ctx.tied_emb(types, layers, head)
    else:
        emb = None
    draft = ctx.frac([xs[c] for c in xd]) if xd else None
    return _StageSolution(layers, head, emb, draft, obj)


def _aggregated(  # noqa: PLR0912, PLR0915
    ctx: _Ctx, types: list[int], has_emb: bool,
                has_head: bool) -> _StageSolution | str | None:  # fmt: skip
    """The subset-aggregated stage problem (``solve_stage_milp_hal_aggregated``); ``"fallback"``
    when a type has more than five latency paths."""
    m, nt, npath = ctx.m, ctx.nt, ctx.np
    counts: dict[int, int] = {}
    for tid in types:
        counts[tid] = counts.get(tid, 0) + 1
    infos = []
    for tid in sorted(counts):
        lt = ctx.terms_of(tid)
        active, dummy = [], {}
        for c, cls in enumerate(_CLASSES):
            if lt.stored[cls] == 0.0 and lt.read[cls] == 0.0:
                first = next((t for t in range(nt) if ctx.tier_hi[t][c] > 0), None)
                if first is None:
                    return None
                dummy[c] = {m.tiers[first]: 1.0}
            else:
                active.append(c)
        lat = [
            pi
            for pi in range(npath)
            if ctx.lat_us[pi] > 0
            and any(
                ctx.tier_path[t] == pi
                and ctx.tier_hi[t][c] > 0
                and lt.read[_CLASSES[c]] * ctx.rc[t][c] * US != 0
                for t in range(nt)
                for c in active
            )
        ]
        if len(lat) > 5:
            return "fallback"

        def ok(mask: int, lt: LayerTerms = lt, active: list[int] = active,
               lat: list[int] = lat) -> bool:  # fmt: skip
            def tier_ok(t: int, c: int) -> bool:
                if ctx.tier_hi[t][c] <= 0:
                    return False
                if lt.read[_CLASSES[c]] * ctx.rc[t][c] * US == 0:
                    return True
                pi = ctx.tier_path[t]
                return pi not in lat or bool(mask & (1 << lat.index(pi)))

            return all(any(tier_ok(t, c) for t in range(nt)) for c in active)

        masks = [mask for mask in range(1 << len(lat)) if ok(mask)]
        if not masks:
            return None
        infos.append((tid, counts[tid], active, dummy, lat, masks))
    p = Problem()
    cap: list[dict[int, float]] = [{} for _ in range(nt)]
    groups_cols = []
    for tid, cnt, active, _, lat, masks in infos:
        lt = ctx.terms_of(tid)
        cols = []
        for mask_pos, mask in enumerate(masks):
            from_end = len(masks) - 1 - mask_pos  # more paths take spills first, as in Rust
            mc = p.col(0.0, 0.0, float(cnt), True, CANON_RANK_US * bin(mask).count("1"))
            zc = p.col(1.0, 0.0, np.inf)
            xcols: dict[int, list[tuple[int, int]]] = {}
            for c in active:
                cls = _CLASSES[c]
                row = {mc: -1.0}
                xcols[c] = []
                for t in range(nt):
                    if ctx.tier_hi[t][c] <= 0:
                        continue
                    coef = lt.read[cls] * ctx.rc[t][c] * US
                    pi = ctx.tier_path[t]
                    if coef != 0 and pi in lat and not mask & (1 << lat.index(pi)):
                        continue
                    w = ctx.weight(lt.read[cls], c, t, from_end)
                    col = p.col(0.0, 0.0, cnt * ctx.tier_hi[t][c], False, w)
                    xcols[c].append((t, col))
                    row[col] = 1.0
                    if lt.stored[cls]:
                        cap[t][col] = lt.stored[cls] / ctx.limits[t]
                p.row(row, 0.0, 0.0)
            p.row({zc: 1.0, mc: -lt.t_comp * US}, 0.0, np.inf)
            for pi in range(npath):
                row = {zc: 1.0}
                has = False
                if pi in lat and mask & (1 << lat.index(pi)):
                    row[mc] = -ctx.lat_us[pi]
                    has = True
                for c in active:
                    for t, col in xcols[c]:
                        coef = lt.read[_CLASSES[c]] * ctx.rc[t][c] * US
                        if ctx.tier_path[t] == pi and coef != 0:
                            row[col] = -coef
                            has = True
                if has:
                    p.row(row, 0.0, np.inf)
            for k_us, tiers in ctx.nodes:
                row = {zc: 1.0}
                for c in active:
                    r = lt.read[_CLASSES[c]]
                    if r:
                        for t, col in xcols[c]:
                            if t in tiers:
                                row[col] = -r * k_us
                if len(row) > 1:
                    p.row(row, 0.0, np.inf)
            cols.append((mask, mc, zc, xcols))
        p.row({mc: 1.0 for _, mc, _, _ in cols}, float(cnt), float(cnt))
        groups_cols.append(cols)
    xh, xd = ctx.head_rows(p, has_head, has_head)
    xe = ctx.emb_cols(p, has_emb and not ctx.tied_shared)
    ctx.capacity(p, cap, xh, xe, xd)
    got = solve_canonical(p)
    if got is None:
        return None
    xs, obj = got
    per_type: dict[int, list[tuple[Fracs, Fracs, Fracs]]] = {}
    for (tid, cnt, active, dummy, lat, _), cols in zip(infos, groups_cols, strict=True):
        groups = []
        total = 0
        for mask, mc, zc, xcols in cols:
            n = round(float(xs[mc]))
            if n == 0:
                continue
            total += n
            fr: list[Fracs] = [dict(dummy.get(c, {})) for c in range(3)]
            for c in active:
                buf = [0.0] * nt
                for t, col in xcols[c]:
                    buf[t] = xs[col] / n
                fr[c] = ctx.frac(buf)
            slow = (
                ctx.first_slow is not None
                and ctx.first_slow in lat
                and bool(mask & (1 << lat.index(ctx.first_slow)))
            )
            groups.append((slow, xs[zc] / n, n, (fr[0], fr[1], fr[2])))
        if total != cnt:
            return "fallback"
        groups.sort(key=lambda g: (g[0], g[1]))
        per_type[tid] = [g[3] for g in groups for _ in range(g[2])]
    cursor = dict.fromkeys(per_type, 0)
    layers = []
    for tid in types:
        layers.append(per_type[tid][cursor[tid]])
        cursor[tid] += 1
    return _finish(ctx, types, layers, xs, xh, xe, xd, has_emb, obj)


def run(m: _Milp) -> PlacementResult | None:
    """Canonical placement of every stage, assembled into one result (``place_for_stages``)."""
    ctx = _Ctx(m)
    sizes = m.plan.stages(m.nl)
    sols: list[_StageSolution] = []
    start = 0
    for s, n in enumerate(sizes):
        types = ctx.type_of[start : start + n]
        start += n
        has_emb, has_head = s == 0, s == len(sizes) - 1
        sol: _StageSolution | str | None = "fallback"
        if m.mode == "hal":
            sol = _aggregated(ctx, types, has_emb, has_head)
        if sol == "fallback":
            sol = _standard(ctx, types, has_emb, has_head)
        if sol is None or isinstance(sol, str):
            return None
        sols.append(sol)
    return m.assemble(sols)
