"""Steady current on a package sheet, two memory wafers and a logic die.

This DC screen uses local loads and fixed currents. There is no voltage
regulator, Al routing, inductive response or feedback from temperature.
"""

from __future__ import annotations

import argparse
import math
import runpy
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import bmat, coo_matrix, diags, eye, kron
from scipy.sparse.linalg import splu

HOME = Path(__file__).resolve().parent
L = runpy.run_path(str(HOME / "layout.py"))
S = runpy.run_path(str(HOME / "spreading.py"))
Field = dict[tuple[float, float], str]
V = 0.63
C4 = 0.0208
LEAD = 0.038
BACK = 0.0023
FRONT = 0.015
MEMORY = 0.120
VIA = 2 * 0.7 * 2 / 25  # Twice the length / area scaled resistance for each 20 um.
JOINT = 0.099 / 4
OFFSET = 34
JOG = 12
RHO = (1 + 0.00393 * (85 - 20)) / 5.88e7 * 1e6  # ohm um
MA = 200
SLOT = 12


def estimates() -> tuple[float, ...]:
    """Back sheet, front sheet, via bulk, branch with a 6 um tall link."""
    return (
        RHO / (2 * 9 * 0.52),
        RHO / (3.5 * 20 / 48),
        RHO * 40 / (math.pi * 2.5**2),
        C4 + RHO * ((OFFSET + JOG) / (16 * 4) + 6 / (math.pi * 7**2)),
    )


def clearance(pads: Field) -> tuple[float, float]:
    """Edge clearance for a 50 um pillar. Minimum center spacing."""
    clearance_um = math.inf
    gap = math.inf
    prior: list[tuple[float, float]] = []
    for x, y in sorted(pads):
        clearance_um = min(clearance_um, x - 25, 3000 - x - 25, y - 25, 5904 - y - 25)
        for u, v in reversed(prior):
            if x - u > gap:
                break
            gap = min(gap, math.hypot(x - u, y - v))
        prior.append((x, y))
    return clearance_um, gap


def vias() -> Field:
    """The first twelve micrometres of every strip carry external nets."""
    out: Field = {}
    for i in range(16):
        xbase, ybase = 24 + i % 4 * 738, 24 + i // 4 * 1464
        n = 30 if i % 4 in (0, 3) else 20 if i < 4 else 13 if i >= 12 else 0
        for j in range(8):
            y = ybase + j * 183 + 6
            for t in range(60):
                x = xbase + 15 + SLOT * t
                pos = (x, y)
                assert pos not in out
                depth = t if i % 4 < 2 else 59 - t
                sig = 8 * (depth // 5) + j < n and depth % 5 == 1
                out[pos] = "S" if sig else "PG"[(t + i + j) % 2]
    assert len(out) == 16 * 8 * 60 and Counter(out.values())["S"] == 306
    return out


def taps(pads: Field, offset: int = OFFSET) -> Field:
    """Alternate lead direction by column, leaving room for the row above or below."""
    columns = {x: i for i, x in enumerate(sorted({x for x, _ in pads}))}
    out = {}
    for (x, y), name in pads.items():
        dy = offset if columns[x] % 2 == 0 else -offset
        dx = (JOG if x >= 1500 else -JOG) if offset else 0
        point = (x + dx, y + dy) if name in ("P", "G") else (x, y)
        assert point not in out
        out[point] = name
    return out


@dataclass(frozen=True)
class Limits:
    watts: float
    peak_ma: float
    via_ma: float
    lower_ma: float
    whole_ma: float
    drop_mv: float
    heat_w: float
    peak_c: float
    copper_c: float
    outer_c: float
    limit_w: float


def _stencil(length: int):
    d = np.full(length, 2.0)
    d[0] = d[-1] = 1
    return diags((-np.ones(length - 1), d, -np.ones(length - 1)), (-1, 0, 1))


def _nodes(sites: Field, rail: str, nx: int, ny: int, step: float):
    """Interpolate voltages. Its transpose distributes currents to the same four pixels."""
    xy = np.array([pos for pos, name in sites.items() if name == rail])
    xs, ys = (xy / step - 0.5).T
    x0, y0 = np.floor([xs, ys]).astype(int)
    a, b = xs - x0, ys - y0
    assert x0.min() >= 0 and y0.min() >= 0 and x0.max() < nx - 1 and y0.max() < ny - 1
    indices = (y0 * nx + x0)[:, None] + np.array([0, 1, nx, nx + 1])
    w = np.array([(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b]).T
    return coo_matrix(
        (w.ravel(), (np.repeat(np.arange(len(xs)), 4), indices.ravel())), shape=(len(xs), nx * ny)
    ).tocsr()


def changed(current: float, fraction: float, driving: float) -> float:
    """Single branch scaled in resistance. driving is its in-circuit Z / original R."""
    if fraction <= 0 or not 0 <= driving <= 1:
        raise ValueError
    return current / (fraction + (1 - fraction) * driving)


def worst_branch(amps: np.ndarray, contacts, lu, lead: float) -> tuple[np.ndarray, np.ndarray]:
    """Peak when ONE branch resistance is reduced. Cover every site per load.

    For an interpolation vector x the effective resistance x.T A^-1 x of
    the original positive definite grid cannot be negative. A branch scaled
    by f in (0,1] therefore carries at most its original current divided
    by f. Compute the exact impedance only for candidates that can still
    raise a column maximum. Share each solve across both changes and loads.
    """
    ratios = (1 - 0.20 * min(C4 / lead, 1), 0.80)
    peaks = np.zeros((2, amps.shape[1]))
    max_possible = amps.max(axis=0)
    order = np.argsort(-(amps / max_possible).max(axis=1))
    for ix in order:
        current = amps[ix]
        if all(np.all(current <= f * peak) for f, peak in zip(ratios, peaks, strict=True)):
            continue
        x = np.r_[contacts.getrow(ix).toarray().ravel(), np.zeros(lu.shape[0] - contacts.shape[1])]
        z = float(x @ lu.solve(x) / lead)
        for f, peak in zip(ratios, peaks, strict=True):
            peak[:] = np.maximum(peak, np.array([changed(a, f, z) for a in current]))
    assert np.all(max_possible <= peaks) and np.all(peaks <= max_possible / min(ratios))
    return peaks[0], peaks[1]


def loss_on_grid(v: np.ndarray, result: np.ndarray, res: float) -> None:
    """Half the heat of each square on each adjacent node."""
    for axis in (0, 1):
        part = np.diff(v, axis=axis) ** 2 / (2 * res)
        for end in (slice(1, None), slice(None, -1)):
            view = (end, slice(None)) if axis == 0 else (slice(None), end)
            result[view] += part


def coupled_solve(system, mesh, sheets, lead, series, nw, nt, demand):
    """PCG with the exact inverse of four *uniformly* tied planes.

    Only the preconditioner smears contacts. The residual is against
    every discrete edge, resistance and interpolation stencil.
    """
    from scipy.fft import dctn, idctn
    from scipy.sparse.linalg import LinearOperator, cg

    root = np.sqrt(sheets)
    points = math.prod(mesh.shape)
    # Factor out lateral conductance, diagonalize the 4x4 vertical block.
    b = np.diff(np.eye(4), axis=0)
    block = b.T @ np.diag(nt / np.asarray(series)) @ b
    block[0, 0] += nw / lead
    lam, basis = np.linalg.eigh(block * np.outer(root, root) / points)
    assert lam.min() > 0
    matrix = root[:, None] * basis
    step = 24 * 125 / mesh.shape[1]
    weights = 1 / (lam[:, None, None] + mesh.mu[None] * (step / 1000) ** 2)

    def pre(v):
        q = (matrix.T @ v.reshape(4, -1)).reshape(weights.shape)
        q = dctn(q, norm="ortho", axes=(1, 2))
        p = idctn(q * weights, norm="ortho", axes=(1, 2)).reshape(4, -1)
        return (matrix @ p).ravel()

    op = LinearOperator(system.shape, matvec=pre, dtype=float)
    result = np.empty_like(demand)
    for j in range(demand.shape[1]):
        rhs = demand[:, j]
        x, info = cg(system, rhs, M=op, rtol=2e-9, maxiter=500)
        if info != 0:
            raise ArithmeticError("Power mesh did not converge")
        result[:, j] = x
    return result


def grid(
    pads: Field,
    *,
    scale: int = 1,
    lead: float = LEAD,
    sheet: float = BACK,
    front: float = FRONT,
    mem: float = MEMORY,
    via: float = VIA,
    joint: float = JOINT,
    offset: int = OFFSET,
    volts: float = V,
    fast: bool = True,
    k: float = 0.120,
    oxide: float = 0.0012,
    plate: float = 3.8,
) -> list[Limits]:
    """B outer metal, B CMOS, A CMOS, logic. No parallel feed via signal strips."""
    if scale < 1 or min(sheet, lead, front, mem, via, joint, volts) <= 0:
        raise ValueError
    step = 24 / scale
    nx, ny = 125 * scale, 246 * scale
    mesh = S["Mesh"](nx, ny)
    assert nx * step == 3000 and ny * step == 5904
    feed = vias()
    contacts = taps(pads, offset)
    cases = [
        {"stress": False},
        {},
        {"dram_fraction": 1.0},
        {"dram_fraction": 1.0, "move": False},
        {"dram_fraction": 1.0, "focused": True},
        {"dram_fraction": 1.0, "bias": 0.55},
        {"dram_fraction": 1.0, "bias": 0.501},
        {"dram_fraction": 1.0, "factory": 21.0, "focused": True},
        {"dram_fraction": 1.0, "factory": 32.768},
    ]
    sources = [S["heat"](mesh, 14, **kw) for kw in cases]
    loads = np.stack(sources, axis=-1)[::-1].reshape(3, nx * ny, -1) * mesh.pixel / volts
    total = loads.sum((0, 1))
    demand = np.vstack((np.zeros_like(loads[0]), *loads))
    drops = np.zeros_like(demand)
    loss = np.zeros_like(demand).reshape(4, nx * ny, -1)
    results = []
    lap = kron(_stencil(ny), eye(nx)) + kron(eye(ny), _stencil(nx))
    sheets = (sheet, mem, mem, front)
    series = (via / 2, via + joint, via / 2 + joint)
    for rail in ("P", "G"):
        w = _nodes(contacts, rail, nx, ny, step)
        t = _nodes(feed, rail, nx, ny, step)
        a, b, c = [t.T @ t / r for r in series]
        system = bmat(
            [
                [lap / sheet + w.T @ w / lead + a, -a, None, None],
                [-a, lap / mem + a + b, -b, None],
                [None, -b, lap / mem + b + c, -c],
                [None, None, -c, lap / front + c],
            ],
            format="csc",
        )
        if fast:
            lu = None
            dv = coupled_solve(
                system.tocsr(), mesh, sheets, lead, series, w.shape[0], t.shape[0], demand
            )
        else:
            lu = splu(system)
            dv = lu.solve(demand)
        layers = np.split(dv, 4)
        amps = w @ layers[0] / lead
        assert dv.min() > 0 and amps.min() > 0
        np.testing.assert_allclose(system @ dv, demand, atol=1e-9)
        np.testing.assert_allclose(amps.sum(0), total, rtol=1e-7)
        drops += dv
        loss[0] += (w.T @ (amps**2)) * lead
        maxima = []
        for i, r in enumerate(series):
            transfer = t @ (layers[i + 1] - layers[i]) / r
            np.testing.assert_allclose(transfer.sum(0), loads[i:].sum((0, 1)), rtol=1e-7)
            maxima.append(abs(transfer).max(0))
            loss[i : i + 2] += ((t.T @ (transfer**2)) * (r / 2))[None]
        for index, (v, res) in enumerate(zip(layers, sheets, strict=True)):
            loss_on_grid(v.reshape(ny, nx, -1), loss[index].reshape(ny, nx, -1), res)
        peak = amps.max(0)
        lower, whole = (
            (peak / (1 - 0.2 * min(C4 / lead, 1)), peak / 0.8)
            if fast
            else worst_branch(amps, w, lu, lead)
        )
        results.append(np.stack((peak, np.max(maxima, axis=0), lower, whole)))
        del system, lu, dv, layers
    np.testing.assert_allclose(loss.sum((0, 1)), (drops * demand).sum(0), rtol=1e-7)
    peak, through, one, all_in = np.maximum(*results) * 1e3
    out = []
    link = S["links"](mesh, feed, res=series[1], keep=0.25)
    for j, q in enumerate(sources):
        watts = float(total[j] * volts)
        net = loss[::-1, :, j].reshape(4, *mesh.shape) / mesh.pixel
        q2 = np.concatenate([q, np.zeros_like(net[:1])]) + net
        heat = mesh.integrate(net)
        assert math.isclose(mesh.integrate(q2), watts + heat)
        steady = S["solve"](mesh, q2, k=k, oxide=oxide, plate=plate)
        copper = S["solve"](mesh, q2, k=k, oxide=oxide, plate=plate, link=link)
        outside = np.concatenate([q, net.sum(0, keepdims=True)])
        outer = S["solve"](mesh, outside, k=k, oxide=oxide, plate=plate)
        out.append(
            Limits(
                watts,
                float(peak[j]),
                float(through[j]),
                float(one[j]),
                float(all_in[j]),
                float(1e3 * drops[:, j].max()),
                heat,
                float(17 + steady.max()),
                float(17 + copper.max()),
                float(17 + outer.max()),
                float(watts * MA / all_in[j]),
            )
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default=1, type=int, choices=(1, 2, 3))
    ap.add_argument(
        "--direct", action="store_true", help="Use LU and solve changed branches explicitly."
    )
    ap.add_argument("--controls", action="store_true")
    args = ap.parse_args()
    if args.scale > 1 and args.direct:
        ap.error("Use scale 1 for direct branch checks")
    pads = L["staggered"]()
    print("edge, pitch", clearance(pads), "resistances, ohm", estimates())
    print(
        "package",
        Counter(n if n in ("P", "G") else "S" for n in pads.values()),
        "via",
        Counter(vias().values()),
    )
    print(
        "case, chip W, bump mA, via mA, -20% pillar mA, -20% lead mA,",
        "drop mV, loss W, max C, copper C, outer C, branch limit W",
        flush=True,
    )
    options: list[dict] = [{}]
    if args.controls:
        options.extend(
            [
                {"front": 0.030},
                {"sheet": 0.0036},
                {"lead": C4, "offset": 0},
                {"lead": 0.064},
                {"via": 0.056},
                {"via": 0.224},
                {"mem": 0.240},
                {"k": 0.100},
                {"oxide": 0.001},
                {"volts": 0.60},
                {"plate": 5.0},
            ]
        )
    for kw in options:
        print(kw)
        rows = grid(pads, scale=args.scale, fast=not args.direct, **kw)
        for name, r in zip(
            ("nominal", "stress", "cells", "local", "one", "55pc", "501", "raw", "refresh"),
            rows,
            strict=True,
        ):
            print(name, *(f"{x:.5f}" for x in vars(r).values()), flush=True)


if __name__ == "__main__":
    main()
