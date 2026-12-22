"""Fit one shape correction, then choose the serving queue discipline.

Only low-load TTFT and mean TPOT participate. The two paths use identical
requests and hardware. The extra scheduling decision changes admission
order, so it requires a second simulation trace even during calibration.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from serving import busy_fraction, feature
from serving_fit import PRIOR, Design, attempt, fit
from serving_response import Response


class Curved(Design):
    """One more column in the log-prefill design, with a bounded domain."""

    def __init__(self, data, kind, basis, observations):
        super().__init__(data, kind)
        self.basis = basis
        self.dim += 1
        for name in (
            "prior",
            "base",
            "start",
            "low",
            "high",
            "level",
            "slope",
            "matrix",
            "deploy",
            "export",
        ):
            arr = getattr(self, name)
            setattr(self, name, np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, 1)]))
        self.low[-1], self.high[-1] = -math.log(1000), math.log(1000)
        self.precision = np.pad(self.precision, ((0, 1), (0, 1)))
        self.precision[-1, -1] = (16 if basis == "curve" else 4) / PRIOR**2
        shape = np.array([feature(p, basis) for p in observations])
        if np.max(abs(shape)) > 0.50000001:
            raise ValueError("outside the serving response domain")
        self.matrix[:, 3, -1] = self.deploy[:, 3, -1] = shape

    def clip(self, z):
        x = super().clip(z)
        columns = self.columns[:, 3]
        margin = 0.5 * (abs(self.slope[:, 3] @ x) + abs(x[-1]))
        x[columns] = np.clip(x[columns], self.low[columns] + margin, -margin)
        return x

    def inside(self, z):
        top = self.level @ z + 0.5 * abs(self.slope @ z)
        top[:, 3] += 0.5 * abs(z[-1])
        return bool(
            (z > self.low).all() and (z < self.high).all() and (top[:, [0, 3]] < -1.0e-10).all()
        )

    def values(self, z):
        return {
            k: v | dict(basis=self.basis, ds=float(z[-1])) for k, v in super().values(z).items()
        }


def fractions(data, points, mode):
    prob = np.asarray([busy_fraction(mode, p.concurrency) for p in points])
    # The analytic TPOT is independent of the serving scheduler.
    prob[data.slices[2]] = 0.0
    return prob


class Scheduled:
    def __init__(self, design, other, mode, points):
        self.data = design.data
        self.primary = design
        self.other = other
        self.frac = fractions(self.data, points, mode)
        for attr in ("base", "prior", "start", "dim", "precision", "clip", "inside", "values"):
            setattr(self, attr, getattr(design, attr))

    def forward(self, z, *, jac=False, deploy=False):
        matrix = self.primary.deploy if deploy else self.primary.matrix
        x = matrix @ z
        left = self.data.response.evaluate(x, jac=jac)
        right = self.other.evaluate(x, jac=jac)
        prob = self.frac
        if not jac:
            return left + prob * (right - left)
        d = left[1] + prob[:, None] * (right[1] - left[1])
        return left[0] + prob * (right[0] - left[0]), (d[:, None, :] @ matrix)[:, 0, :]


def select(data, items, queued):
    """Keep simpler models unless the corrected information criterion improves."""
    best = fit(data)
    if not best:
        return None
    kind, sigma = best["kind"], best["sigma"]
    prompts = [e for e in items if e.target is not None]
    analytic = [e for e in items if e.analytic is not None]
    points = [e.point for e in prompts + items + analytic]
    if [e.point.id for e in items] != [e.point.id for e in queued]:
        raise ValueError("the two schedule traces must be paired")
    other = Response(
        [e.ttft for e in queued if e.target is not None],
        [e.tpot for e in queued] + [e.analytic for e in analytic],
    )
    widths = defaultdict(set)
    for e in prompts:
        widths[e.point.isl].add(e.point.tp)
    design = Design(data, kind)
    for basis in ("area", "length", "curve"):
        if basis == "curve":
            if len(set().union(*widths.values())) < 4:
                continue
        elif sum(len(s) >= 2 for s in widths.values()) < 2:
            continue
        candidate = Curved(data, kind, basis, points)
        result = attempt(candidate, kind, sigma)
        if result and result["criterion"] < best["criterion"]:
            best = result
            design = candidate
    schedule = "ordinary"
    for mode in ("double", "half", "ratio"):
        result = attempt(Scheduled(design, other, mode, points), kind, sigma)
        if result and result["criterion"] < best["criterion"]:
            best = result
            schedule = mode
    return best, schedule, points, other
