"""Fit a serving profile per device from low-load TTFT and ordinary TPOT only."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from lamport import public
from serving import family
from serving_response import Response, Terms

PARAMETERS = ("bw", "hop", "c0", "prefill", "t0")
PRIOR = math.log(public.PRIOR_FACTOR)
NOISE_FLOOR = 0.05


def source(p: public.Point) -> str:
    return p.source.url.partition("/attempts/")[0].rstrip("/")


def scale(x: np.ndarray) -> float:
    return max(NOISE_FLOOR, 1.4826 * float(np.median(abs(x - np.median(x)))))


@dataclass
class Example:
    point: public.Point
    tpot: Terms
    analytic: Terms | None
    ttft: Terms | None
    target: float | None
    alternate_kernel: bool = False


class Data:
    """Pack paired measurements once, splitting TPOT weight between its two predictions."""

    def __init__(
        self, base: dict[str, Any], examples: list[Example], initial: dict[str, float], limit: float
    ):
        self.limit = limit
        sp = public.space(base, PARAMETERS)
        if sp.names != PARAMETERS:
            raise ValueError("unexpected parameter order")
        self.prior = np.log(sp.start)
        self.base = np.log([initial[k] for k in PARAMETERS])
        tt = [e for e in examples if e.target is not None]
        an = [e for e in examples if e.analytic is not None]
        if any(e.point.metric != "tpot" for e in examples) or any(
            e.ttft is None or e.point.concurrency > public.TTFT_MAX_CONCURRENCY for e in tt
        ):
            raise ValueError("requires TPOT and only paired low-concurrency TTFT")
        if not tt or not an:
            raise ValueError("no overlap with the prefill or analytical calibration")
        self.size = len(tt) + len(examples)
        self.slices = (slice(len(tt)), slice(len(tt), self.size), slice(self.size, None))
        self.response = Response(
            [e.ttft for e in tt], [e.tpot for e in examples] + [e.analytic for e in an]
        )
        self.labels = np.array([e.target for e in tt] + [e.point.value for e in examples + an])
        self.weights = np.r_[
            np.full(len(tt), 1 / len(tt)),
            [1 / (len(examples) * (1 + int(e.analytic is not None))) for e in examples],
            np.full(len(an), 1 / (2 * len(examples))),
        ] * (self.size / 2)
        if not np.isclose(self.weights.sum(), self.size) or not np.all(self.labels > 0):
            raise ValueError("invalid training weights or targets")
        obs = tt + examples + an
        urls = np.array([source(e.point) for e in obs])
        self.clusters = [np.flatnonzero(urls == key) for key in np.unique(urls)]
        self.keys = sorted({family(e.point) for e in examples})
        self.groups = np.array([self.keys.index(family(e.point)) for e in obs])
        self.width = np.log2([e.point.tp for e in obs]) / 3 - 0.5
        self.alternate = np.array([e.alternate_kernel for e in obs])
        self.rare = set()
        self.usable = True
        by_kind = defaultdict(list)
        for e in tt:
            by_kind[family(e.point)].append(e.point)
        for key in self.keys:
            pts = by_kind[key]
            if len({p.tp for p in pts}) < 2:
                self.usable = False
            if len({source(p) for p in pts}) < 2:
                self.rare.add(key)
        if self.rare:
            repeated = set(self.keys) - self.rare
            if (
                not repeated
                or len(self.clusters) < 3
                or any(len({p.concurrency for p in pts}) < 2 for pts in by_kind.values())
            ):
                self.usable = False
        if len(self.keys) < 2 or len(self.clusters) < 2 or np.max(abs(self.width)) > 0.5:
            self.usable = False
        if self.alternate.any():
            alt = [e.point for e in tt if e.alternate_kernel]
            if (
                len({source(p) for p in alt}) < 2
                or len({p.tp for p in alt}) < 2
                or len({family(p) for p in alt}) != 1
                or sum(k.split("/")[1] == "-" for k in self.keys) != 2
            ):
                self.usable = False
        ref = self.response.evaluate(np.tile(self.base, (len(obs), 1)))
        self.ref = self.metrics(ref)
        logs = np.log(ref / self.labels)
        self.sigma = np.concatenate([np.full(len(logs[sl]), scale(logs[sl])) for sl in self.slices])

    def metrics(self, pred):
        return tuple(float(np.median(abs(pred[sl] / self.labels[sl] - 1))) for sl in self.slices)

    def improves(self, pred):
        tt, tp, an = self.metrics(pred)
        return tt < self.ref[0] and tp <= self.ref[1] and an <= min(self.limit, self.ref[2])


class Design:
    """Share hop, launch and host. Vary peak utilization with kernel and shard width.

    Optional powers of TP give smooth interpolation within a node. An explicitly
    documented training-only kernel may have its own compute efficiency. At use
    time always apply the ordinary dense kernel's efficiency to that format.
    """

    def __init__(self, data: Data, kind: str, *, shrink: bool = True):
        self.data = data
        self.kind = kind
        n = len(data.keys)
        initial = list(data.base)
        prior = list(data.prior)
        columns = np.tile(np.arange(5), (n, 1))
        slopes = {}
        pools = []
        for col, letter in ((0, "b"), (3, "p")):
            for group in range(1, n):
                columns[group, col] = len(prior)
                initial.append(initial[col])
                prior.append(prior[col])
            pools.append(columns[:, col])
            if letter in kind.split("-")[1]:
                slopes[col] = np.full(n, len(prior))
                prior.append(0.0)
                initial.append(0.0)
        expert = np.array([k.split("/")[1] != "-" for k in data.keys])
        if kind.startswith("split-"):
            pools.append(np.array([slopes[3][0], len(prior)]))
            slopes[3][expert] = len(prior)
            prior.append(0.0)
            initial.append(0.0)
        self.slopes = slopes
        self.columns = columns
        self.prior = np.array(prior)
        self.base = np.array(initial)
        self.start = self.prior.copy()
        self.start[columns[:, 3]] = math.log(0.25)
        self.dim = len(prior)
        self.low = self.prior - math.log(1000)
        self.high = self.prior + math.log(1000)
        self.high[columns[:, [0, 3]].ravel()] = 0.0
        eye = np.eye(self.dim)
        self.level = eye[columns]
        self.slope = np.zeros_like(self.level)
        for col, ix in slopes.items():
            self.slope[:, col] = eye[ix]

        strength = 1 / PRIOR**2
        precision = strength * eye
        for ix in pools:
            precision[np.ix_(ix, ix)] += strength * (np.eye(len(ix)) - 1 / len(ix))
        # A single sweep cannot establish between-sweep variability.
        # Shrink its deviations towards the mean of replicated formats.
        repeated = [j for j, k in enumerate(data.keys) if k not in data.rare]
        for key in sorted(data.rare) if shrink else ():
            for col in (0, 3):
                diff = self.level[data.keys.index(key), col] - self.level[repeated, col].mean(
                    axis=0
                )
                precision += 4 * strength * np.outer(diff, diff)
        self.precision = precision
        self.matrix = self.level[data.groups] + self.slope[data.groups] * data.width[:, None, None]
        self.deploy = self.matrix
        self.export = self.level.copy()
        if data.alternate.any():
            (alt,) = np.unique(data.groups[data.alternate])
            (anchor,) = [j for j in np.flatnonzero(~expert) if j != alt]
            self.deploy = self.matrix.copy()
            for i in np.flatnonzero(data.groups == alt):
                common = self.level[anchor, 3] + data.width[i] * self.slope[anchor, 3]
                self.deploy[i, 3] = common
                if not data.alternate[i]:
                    self.matrix[i, 3] = common
            self.export[alt, 3] = self.level[anchor, 3]

    def clip(self, z):
        x = np.clip(z, self.low, self.high)
        for col, ix in self.slopes.items():
            j = self.columns[:, col]
            delta = 0.5 * abs(x[ix])
            x[j] = np.clip(x[j], self.low[j] + delta, self.high[j] - delta)
        return x

    def inside(self, z):
        top = self.level @ z + 0.5 * abs(self.slope @ z)
        return bool(
            (z > self.low).all() and (z < self.high).all() and (top[:, [0, 3]] < -1.0e-10).all()
        )

    def forward(self, z, *, jac=False, deploy=False):
        matrix = self.deploy if deploy else self.matrix
        if not jac:
            return self.data.response.evaluate(matrix @ z)
        y, j = self.data.response.evaluate(matrix @ z, jac=True)
        return y, (j[:, None, :] @ matrix)[:, 0, :]

    def values(self, z):
        intercept = np.exp(self.export @ z)
        slopes = self.slope @ z
        return {
            key: dict(zip(PARAMETERS, level.tolist(), strict=True))
            | dict(db=float(s[0]), dp=float(s[3]))
            for key, level, s in zip(self.data.keys, intercept, slopes, strict=True)
        }


@dataclass
class Solution:
    z: np.ndarray
    cost: float
    identified: bool
    passed: bool
    max_se: float


def solve(model: Design, start: np.ndarray, sigma: float | np.ndarray, *, cauchy: bool) -> Solution:
    """Damped IRLS on log errors. Use a device prior and run-cluster uncertainty."""
    data = model.data
    center = model.prior
    penalty = model.precision
    target = data.labels
    weight = data.weights

    def objective(z):
        residual = np.log(model.forward(z) / target) / sigma
        if cauchy:
            loss = 0.5 * 2.385**2 * np.log1p((residual / 2.385) ** 2)
        else:
            v = np.minimum(abs(residual), 1.345)
            loss = v * (abs(residual) - 0.5 * v)
        return float(weight @ loss + 0.5 * (z - center) @ penalty @ (z - center))

    def linear(z):
        y, derivative = model.forward(z, jac=True)
        residual = np.log(y / target) / sigma
        jac = derivative / (y * sigma)[:, None]
        if cauchy:
            robust = 1 / (1 + (residual / 2.385) ** 2)
        else:
            robust = np.minimum(1.0, 1.345 / np.maximum(abs(residual), 1.0e-14))
        weighted = jac * (weight * robust)[:, None]
        return weighted.T @ jac + penalty, weighted * residual[:, None], jac

    z = start.copy()
    value = objective(z)
    damping = 0.01
    for _ in range(60):
        hessian, scores, _ = linear(z)
        gradient = scores.sum(axis=0) + penalty @ (z - center)
        movement = 0.0
        while damping < 1.0e9:
            step = np.linalg.solve(hessian + damping * np.diag(np.diag(hessian)), gradient)
            trial = model.clip(z - step)
            cost = objective(trial)
            if cost < value:
                movement = float(max(abs(trial - z)))
                z, value = trial, cost
                damping = max(1.0e-8, damping / 3)
                break
            damping *= 4
        if movement < 1.0e-7:
            break

    hessian, scores, jac = linear(z)
    inverse = np.linalg.inv(hessian)
    clusters = np.array([scores[ix].sum(axis=0) for ix in data.clusters])
    runs = len(clusters)
    middle = clusters.T @ clusters * (runs / max(1, runs - 1)) + penalty
    variance = np.maximum(inverse.diagonal(), (inverse @ middle @ inverse).diagonal())
    se = float(np.sqrt(variance).max())
    sv = np.linalg.svd(jac, compute_uv=False)
    identified = bool(
        model.inside(z)
        and runs >= 2
        and se < PRIOR / 2
        and len(sv) == model.dim
        and sv[-1] > max(1.0e-12, sv[0] * 1.0e-6)
    )
    passed = bool(
        identified
        and data.improves(model.forward(z))
        and data.improves(model.forward(z, deploy=True))
    )
    return Solution(z, value, identified, passed, se)


def stable(model: Design, pair: list[Solution]) -> bool:
    """Check the predictive effect of different minima on every training metric."""
    for deploy in (True, False):
        a, b = [model.forward(result.z, deploy=deploy) for result in pair]
        delta = abs(np.log(a / b))
        if any(np.percentile(delta[sl], 90) > NOISE_FLOOR for sl in model.data.slices):
            return False
    return True


def restart(
    model: Design, pair: list[Solution], sigma: float, *, constrained: bool = False
) -> list[Solution]:
    """Start on each side of the collective crossover if the initial fits disagree."""
    response = model.data.response
    mask = (response.alpha > 0) & (response.beta > 0) & (response.row[response.link] < response.n)
    crossing = response.beta[mask] / response.alpha[mask]
    if not len(crossing):
        crossing = np.exp(model.prior[1:2])
    answer = []
    for j, initial in enumerate((model.base, model.start)):
        candidates = [pair[j]]
        q = 1 / (4 - j)
        for factor, quantile in ((0.5, q), (2.0, 1 - q)):
            trial = initial.copy()
            trial[1] = math.log(factor * float(np.quantile(crossing, quantile)))
            candidates.append(solve(model, model.clip(trial), sigma, cauchy=True))
        # Each start must supply its own feasible minimum. Never copy the
        # successful solution from one side into the other side's pool.
        if constrained:
            candidates = [s for s in candidates if s.passed] or candidates
        answer.append(min(candidates, key=lambda r: r.cost))
    return answer


def attempt(model, kind, sigma, *, constrained=False):
    """Require identified fits and stable predictions from both starting points."""
    data = model.data
    dim = model.dim
    if data.size <= dim + 1:
        return None
    warm = [solve(model, x, sigma, cauchy=False) for x in (model.base, model.start)]
    pair = [solve(model, s.z, sigma, cauchy=True) for s in warm]
    if pair[0].passed != pair[1].passed or not stable(model, pair):
        pair = restart(model, pair, sigma, constrained=constrained)
    if not all(s.passed for s in pair) or not stable(model, pair):
        return None
    best = min(pair, key=lambda s: s.cost)
    score = best.cost + dim + dim * (dim + 1) / (data.size - dim - 1)
    return dict(
        kind=kind,
        criterion=score,
        sigma=sigma,
        values=model.values(best.z),
        max_se=max(s.max_se for s in pair),
        n=data.size,
    )


def fit(data: Data) -> dict[str, Any] | None:
    """Select only identified solutions that pass both TPOT checks from both starts."""
    if not data.usable:
        return None
    kinds = ["full-flat", "full-p", "full-pb"]
    if not data.rare and len({key.split("/")[1] == "-" for key in data.keys}) == 2:
        kinds.extend(["split-p", "split-pb"])
    # Estimate scale before adding the single-source penalty.
    anchor = Design(data, kinds[0], shrink=False)
    starts = (anchor.base, anchor.start)
    original = min(
        (solve(anchor, x, data.sigma, cauchy=False) for x in starts), key=lambda r: r.cost
    )
    residual = np.log(anchor.forward(original.z) / data.labels)
    sigma = float(np.median([scale(residual[sl]) for sl in data.slices]))
    # Prefer the ordinary two-start optimum. If no design qualifies, a
    # cheaper but infeasible restart may have displaced a valid solution.
    for constrained in (False, True):
        candidates = [
            attempt(Design(data, kind), kind, sigma, constrained=constrained) for kind in kinds
        ]
        accepted = [v for v in candidates if v]
        if accepted:
            return min(accepted, key=lambda v: v["criterion"])
    return None
