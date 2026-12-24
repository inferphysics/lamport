"""Optional smooth efficiency corrections on the deployment path.

Fit logit changes using sensitivities of both replay and analytic costs.
Marginalize a shared log-error intercept for each run and measurement type.
None of those intercepts are exported. A held-out width can interpolate
using only the format, prompt length and tensor-parallel width.
"""

from __future__ import annotations

import math

import numpy as np
from serving import family, feature
from serving_fit import PRIOR, source
from serving_schedule import fractions


def _parameters(p, group):
    width = math.log2(p.tp) / 3 - 0.5
    prefill = group["prefill"] * math.exp(group["dp"] * width)
    if "basis" in group:
        prefill *= math.exp(feature(p, group["basis"]) * group["ds"])
    bw = group["bw"] * math.exp(group["db"] * width)
    return [bw, group["hop"], group["c0"], prefill, group["t0"]]


def _precision(points, cut, weights):
    """Woodbury inverse of diagonal noise plus a source random intercept."""
    groups = [(source(p), i < cut) for i, p in enumerate(points)]
    index = {key: j for j, key in enumerate(sorted(set(groups)))}
    indicators = np.eye(len(index))[[index[key] for key in groups]]
    scaled = weights[:, None] * indicators
    middle = np.eye(len(index)) + indicators.T @ scaled
    inv = np.diag(weights) - scaled @ np.linalg.solve(middle, scaled.T)
    return 0.5 * (inv + inv.T)


def _kernel(kind, rows, nodes):
    """Matérn 3/2, one octave per axis. Optionally share half the variance."""
    a = np.array([x[1:] for x in rows])
    b = np.array([x[1:] for x in nodes])
    distance = np.sqrt(3 * ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=-1))
    left = np.array([x[0] for x in rows])
    right = np.array([x[0] for x in nodes])
    same = left[:, None] == right[None, :]
    if kind == "shared":
        dense = np.array([x.split("/")[1] == "-" for x in left])
        anchor = np.array([x.split("/")[1] == "-" for x in right])
        same = 0.5 * same + 0.5 * (dense[:, None] == anchor[None, :])
    return (1.0 + distance) * np.exp(-distance) * same


def _block(points, derivative, mode, kind, column):
    """Place knots only where a relevant physical parameter affects the trace."""
    coords = [(family(p), math.log2(p.isl / 1024), math.log2(p.tp)) for p in points]
    if column == "bw" and mode != "context":
        coords = [(fmt if mode == "shard" else "all/-/all/0", 0.0, t) for fmt, _, t in coords]
    knots = sorted({k for k, x in zip(coords, derivative, strict=True) if abs(x) > 1.0e-10})
    if not knots:
        return None
    factor = np.linalg.cholesky(_kernel(kind, knots, knots))
    values = _kernel(kind, coords, knots)
    basis = np.linalg.solve(factor, values.T).T * (PRIOR / 4)
    return knots, factor, values, basis


def _estimate(data, blocks, design, precision, whitened, residual, mode, kind):
    """One linearized update with unit Gaussian priors in whitened coordinates."""
    rank = design.shape[1]
    sv = np.linalg.svd(whitened @ design, compute_uv=False)
    runs = len(data.clusters)
    if runs < 2 or len(sv) != rank or sv[-1] <= max(1e-12, sv[0] * 1.0e-6):
        return None
    normal = np.eye(rank) + design.T @ precision @ design
    rhs = -design.T @ precision @ residual
    beta = np.linalg.solve(normal, rhs)
    sign, logdet = np.linalg.slogdet(normal)
    evidence = 0.5 * float(rhs @ beta - logdet)
    if sign <= 0 or evidence <= 0:
        return None
    inv = np.linalg.inv(normal)
    scores = design * (precision @ (residual + design @ beta))[:, None]
    grouped = np.array([scores[k].sum(axis=0) for k in data.clusters])
    robust = inv @ (np.eye(rank) + grouped.T @ grouped * runs / (runs - 1)) @ inv
    nodes = []
    weights = []
    offset = 0
    delta = np.zeros((len(residual), 2))
    for j, (knots, factor, values, basis) in enumerate(blocks):
        part = slice(offset, offset + len(knots))
        offset = part.stop
        for cov in (inv, robust):
            variance = np.sum(basis * (basis @ cov[part, part]), axis=1)
            if np.max(variance) >= (PRIOR / 2) ** 2:
                return None
        coefficients = (PRIOR / 4) * np.linalg.solve(factor.T, beta[part])
        delta[:, j] = values @ coefficients
        nodes.extend([(("prefill", "bw")[j], *k) for k in knots])
        weights.extend(coefficients.tolist())
    field = dict(mode=mode, kernel=kind, nodes=nodes, weights=weights)
    return field, delta, evidence, 0.5 * float(beta @ beta)


def refine(data, points, queued, fit, schedule):
    params = np.array([_parameters(p, fit["values"][family(p)]) for p in points])
    log = np.log(params)
    cols = [3, 0]
    eff = params[:, cols]
    mix = fractions(data, points, schedule)
    sigma = fit["sigma"]

    def evaluate(delta, jac=False):
        x = log.copy()
        x[:, cols] -= np.log(eff + (1 - eff) * np.exp(-delta))
        a = data.response.evaluate(x, jac=jac)
        b = queued.evaluate(x, jac=jac) if mix.any() else a
        if not jac:
            return a + mix * (b - a)
        y = a[0] + mix * (b[0] - a[0])
        derivative = a[1][:, cols] + mix[:, None] * (b[1][:, cols] - a[1][:, cols])
        return y, derivative * (1 - np.exp(x[:, cols]))

    def loss(y):
        errors = np.log(y / data.labels) / sigma
        return 0.5 * 2.385**2 * float(data.weights @ np.log1p((errors / 2.385) ** 2))

    start, dy = evaluate(0.0, True)
    residual = np.log(start / data.labels) / sigma
    derivative = dy / (sigma * start[:, None])
    weights = data.weights / (1 + (residual / 2.385) ** 2)
    precision = _precision(points, data.slices[0].stop, weights)
    whitened = np.linalg.cholesky(precision).T
    best = None
    gain = 0.0
    for mode in ("source", "pooled", "shard", "context"):
        columns = ("prefill",) if mode == "source" else ("prefill", "bw")
        for kind in ("independent", "shared"):
            blocks = [
                _block(points, derivative[:, j], mode, kind, col) for j, col in enumerate(columns)
            ]
            if any(x is None for x in blocks):
                continue
            matrix = np.column_stack([x[3] * derivative[:, j, None] for j, x in enumerate(blocks)])
            result = _estimate(data, blocks, matrix, precision, whitened, residual, mode, kind)
            if result is None:
                continue
            field, delta, evidence, penalty = result
            # Check nonlinear predictions with the original deployment guards.
            final = evaluate(delta)
            if (
                evidence > gain
                and loss(start) - loss(final) > penalty
                and data.improves(final)
                and data.metrics(final)[0] < data.metrics(start)[0]
            ):
                best = field
                gain = evidence
    return best
