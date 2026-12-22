"""Exact lexicographic placement (decision 0017), as ``solve_canonical`` in
``crates/lamport-core/src/cost/placement.rs``.

A stage's placement problem has a time objective and a canonical one. The time MILP gives the
optimal time; if the problem has integer columns, the canonical MILP with time held at that
optimum chooses them; with them fixed, the time LP's duals give the face of time-optimal
solutions (complementary slackness), the canonical LP picks its vertex, and that vertex is
recomputed from the problem's own coefficients, so the result doesn't depend on the solver path.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import Bounds, LinearConstraint, linprog, milp  # type: ignore[import-untyped]

FloatArray = NDArray[np.float64]

# As in the Rust model: a column within SNAP of a bound is at it; a row within TIGHT (relative) of a
# bound is tight; an equation whose largest coefficient fell below RANK of its original depends
# on earlier ones; a dual or reduced cost above DUAL_TOL (us per unit) binds its row or column.
SNAP, TIGHT, RANK, DUAL_TOL = 1e-6, 1e-6, 1e-9, 1e-6
CANON_RANK_US = 1e-3  # per tier rank: unread bytes settle on the fastest allowed tier
CANON_POS = 1e-7  # relative premium per layer from the stage's end: later layers spill first
CANON_REL_SLACK, CANON_ABS_SLACK_US = 1e-9, 1e-6  # solver noise on the held time optimum


@dataclass
class Problem:
    """A placement problem in solver-neutral form (``Milp`` in the Rust model)."""

    time: list[float] = field(default_factory=list)
    canon: list[float] = field(default_factory=list)
    lo: list[float] = field(default_factory=list)
    hi: list[float] = field(default_factory=list)
    integ: list[bool] = field(default_factory=list)
    rows: list[dict[int, float]] = field(default_factory=list)
    rlo: list[float] = field(default_factory=list)
    rhi: list[float] = field(default_factory=list)

    def col(self, time: float, lo: float, hi: float, integer: bool = False,
            canon: float = 0.0) -> int:  # fmt: skip
        self.time.append(time)
        self.canon.append(canon)
        self.lo.append(lo)
        self.hi.append(hi)
        self.integ.append(integer)
        return len(self.time) - 1

    def row(self, coefs: dict[int, float], lo: float, hi: float) -> None:
        self.rows.append(coefs)
        self.rlo.append(lo)
        self.rhi.append(hi)

    def copy(self) -> Problem:
        return Problem(
            list(self.time), list(self.canon), list(self.lo), list(self.hi),
            list(self.integ), list(self.rows), list(self.rlo), list(self.rhi),
        )  # fmt: skip

    def _dense(self) -> LinearConstraint:
        a = np.zeros((len(self.rows), len(self.time)))
        for r, row in enumerate(self.rows):
            for j, v in row.items():
                a[r, j] = v
        return LinearConstraint(a, np.array(self.rlo), np.array(self.rhi))

    def solve_mip(self, canonical: bool) -> tuple[FloatArray, float] | None:
        """The MILP's optimum (no relative gap), skipping branch and bound when the LP
        relaxation is already integral."""
        cost = np.array(self.canon if canonical else self.time)
        if not any(self.integ):
            got = self.lp().solve(cost)
            return None if got is None else (got[0], float(cost @ got[0]))
        cons, bounds = self._dense(), Bounds(np.array(self.lo), np.array(self.hi))
        relaxed = milp(cost, constraints=cons, integrality=np.zeros(len(cost)), bounds=bounds)
        if relaxed.status == 2:
            return None
        if relaxed.x is not None:
            x = np.asarray(relaxed.x)
            if all(not i or abs(v - round(v)) <= 1e-9 for i, v in zip(self.integ, x, strict=True)):
                return x, float(relaxed.fun)
        res = milp(cost, constraints=cons, integrality=np.array(self.integ, dtype=float),
                   bounds=bounds, options={"mip_rel_gap": 0.0, "time_limit": 60.0})  # fmt: skip
        if res.status == 2:
            return None
        if res.x is None:
            raise RuntimeError(f"placement MILP failed: {res.message}")
        return np.asarray(res.x), float(res.fun)

    def lp(self) -> _Lp:
        return _Lp(list(self.rows), list(self.rlo), list(self.rhi),
                   np.array(self.lo, dtype=float), np.array(self.hi, dtype=float))  # fmt: skip


def solve_canonical(p: Problem) -> tuple[FloatArray, float] | None:
    """The stage's canonical placement and its time objective (microseconds), or ``None``
    if nothing fits."""
    first = p.solve_mip(canonical=False)
    if first is None:
        return None
    fixed = p.copy()
    if any(p.integ):
        held = p.copy()
        bound = first[1] * (1 + CANON_REL_SLACK) + CANON_ABS_SLACK_US
        held.row({j: c for j, c in enumerate(p.time) if c}, -np.inf, bound)
        chosen = held.solve_mip(canonical=True)
        if chosen is None:
            raise RuntimeError("canonical placement: no placement at the time optimum")
        for j, integer in enumerate(p.integ):
            if integer:
                fixed.lo[j] = fixed.hi[j] = float(round(chosen[0][j]))
                fixed.integ[j] = False
    lp = fixed.lp()
    timed = lp.solve(np.array(fixed.time))
    if timed is None:
        raise RuntimeError("canonical placement: the integer choice has no placement")
    face = lp.optimal_face(*timed)
    canon = face.solve(np.array(fixed.canon))
    if canon is None:
        raise RuntimeError("canonical placement: no placement on the time-optimal face")
    exact = face.exact_vertex(canon[0])
    xs = exact if exact is not None else canon[0]
    return xs, float(np.array(p.time) @ xs)


@dataclass
class _Lp:
    """An LP over a ``Problem``'s rows, for the exact canonical pass."""

    rows: list[dict[int, float]]
    rlo: list[float]
    rhi: list[float]
    lo: FloatArray
    hi: FloatArray

    def solve(self, cost: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray] | None:
        """Optimal columns, row duals and column reduced costs (HiGHS via ``linprog``)."""
        n = len(cost)
        ub_rows, ub_rhs, ub_of, eq_rows, eq_rhs, eq_of = [], [], [], [], [], []
        for i, (row, lo, hi) in enumerate(zip(self.rows, self.rlo, self.rhi, strict=True)):
            if lo == hi:
                eq_rows.append(row)
                eq_rhs.append(lo)
                eq_of.append(i)
                continue
            if np.isfinite(hi):
                ub_rows.append(row)
                ub_rhs.append(hi)
                ub_of.append((i, 1.0))
            if np.isfinite(lo):
                ub_rows.append({j: -a for j, a in row.items()})
                ub_rhs.append(-lo)
                ub_of.append((i, -1.0))

        def dense(rows: list[dict[int, float]]) -> FloatArray | None:
            if not rows:
                return None
            m = np.zeros((len(rows), n))
            for r, row in enumerate(rows):
                for j, a in row.items():
                    m[r, j] = a
            return m

        res = linprog(cost, A_ub=dense(ub_rows), b_ub=ub_rhs or None, A_eq=dense(eq_rows),
                      b_eq=eq_rhs or None, bounds=list(zip(self.lo, self.hi, strict=True)),
                      method="highs")  # fmt: skip
        if res.status == 2:
            return None
        if res.x is None:
            raise RuntimeError(f"placement LP failed: {res.message}")
        row_dual = np.zeros(len(self.rows))
        for (i, sign), y in zip(ub_of, res.ineqlin.marginals, strict=True):
            row_dual[i] += sign * y
        for i, y in zip(eq_of, res.eqlin.marginals, strict=True):
            row_dual[i] += y
        col_dual = np.asarray(res.lower.marginals) + np.asarray(res.upper.marginals)
        return np.asarray(res.x), row_dual, col_dual

    def optimal_face(self, x: FloatArray, row_dual: FloatArray, col_dual: FloatArray) -> _Lp:
        """Rows with a nonzero dual and columns with a nonzero reduced cost held at the bound
        ``x`` holds them at: the face of time-optimal solutions (complementary slackness)."""
        rlo, rhi = list(self.rlo), list(self.rhi)
        for i, row in enumerate(self.rows):
            if abs(row_dual[i]) > DUAL_TOL and rlo[i] != rhi[i]:
                act = sum(a * x[j] for j, a in row.items())
                rlo[i] = rhi[i] = _nearer_bound(act, rlo[i], rhi[i])
        lo, hi = self.lo.copy(), self.hi.copy()
        for j in range(len(lo)):
            if abs(col_dual[j]) > DUAL_TOL and lo[j] != hi[j]:
                lo[j] = hi[j] = _nearer_bound(float(x[j]), float(lo[j]), float(hi[j]))
        return _Lp(self.rows, rlo, rhi, lo, hi)

    def _tight(self, i: int, x: FloatArray) -> float | None:
        lo, hi = self.rlo[i], self.rhi[i]
        if lo == hi:
            return lo
        act = mag = 0.0
        for j, a in self.rows[i].items():
            act += a * x[j]
            mag += abs(a * x[j])
        tol = TIGHT * (1.0 + mag)
        if np.isfinite(lo) and abs(act - lo) <= tol:
            return lo
        if np.isfinite(hi) and abs(act - hi) <= tol:
            return hi
        return None

    def exact_vertex(self, v: FloatArray) -> FloatArray | None:
        """The vertex the solver's ``v`` approximates, recomputed from the exact coefficients:
        ``exact_vertex`` in ``cost/placement.rs``, step for step."""
        x, unknown = self._snap(v)
        piv = self._eliminate(v, x, unknown)
        if piv is None:
            return None
        k = len(unknown)
        y = np.zeros(k)
        for p, b, pc in reversed(piv):
            acc = b
            for c in range(k):
                if c != pc:
                    acc -= p[c] * y[c]
            y[pc] = acc / p[pc]
        for j, c in unknown.items():
            lo, hi = float(self.lo[j]), float(self.hi[j])
            tol = 10 * SNAP * max(*(abs(b) for b in (lo, hi) if np.isfinite(b)), 1.0)
            if y[c] < lo - tol or y[c] > hi + tol:
                return None
            x[j] = min(max(float(y[c]), lo), hi)
        return x if self._satisfied(x) else None

    def _snap(self, v: FloatArray) -> tuple[FloatArray, dict[int, int]]:
        """Columns within ``SNAP`` of a bound set to it; the others numbered as unknowns."""
        x = np.array(v, dtype=float)
        unknown: dict[int, int] = {}
        for j in range(len(x)):
            lo, hi = float(self.lo[j]), float(self.hi[j])
            if lo == hi or abs(x[j] - lo) <= SNAP * max(abs(lo), 1.0):
                x[j] = lo
            elif np.isfinite(hi) and abs(x[j] - hi) <= SNAP * max(abs(hi), 1.0):
                x[j] = hi
            else:
                unknown[j] = len(unknown)
        return x, unknown

    def _eliminate(
        self, v: FloatArray, x: FloatArray, unknown: dict[int, int]
    ) -> list[tuple[FloatArray, float, int]] | None:
        """Pivot rows (coefficients over the unknowns, right-hand side, pivot column) from the
        rows tight at ``v`` in row order; ``None`` if they don't determine every unknown."""
        k = len(unknown)
        piv: list[tuple[FloatArray, float, int]] = []
        for i, row in enumerate(self.rows):
            if len(piv) == k:
                break
            b = self._tight(i, v)
            if b is None:
                continue
            a = np.zeros(k)
            rhs = b
            for j, coef in row.items():
                if j in unknown:
                    a[unknown[j]] += coef
                else:
                    rhs -= coef * x[j]
            amax = float(np.max(np.abs(a)))
            if amax == 0.0:
                continue
            for p, pb, pc in piv:
                f = a[pc] / p[pc]
                if f != 0.0:
                    a -= f * p
                    rhs -= f * pb
                    a[pc] = 0.0
            pc = int(np.argmax(np.abs(a)))
            if abs(a[pc]) > RANK * amax:
                piv.append((a, rhs, pc))
        return piv if len(piv) == k else None

    def _satisfied(self, x: FloatArray) -> bool:
        for i, row in enumerate(self.rows):
            act = mag = 0.0
            for j, a in row.items():
                act += a * x[j]
                mag += abs(a * x[j])
            tol = 10 * TIGHT * (1.0 + mag)
            if act < self.rlo[i] - tol or act > self.rhi[i] + tol:
                return False
        return True


def _nearer_bound(v: float, lo: float, hi: float) -> float:
    if not np.isfinite(hi) or (np.isfinite(lo) and abs(v - lo) <= abs(hi - v)):
        return lo
    return hi
