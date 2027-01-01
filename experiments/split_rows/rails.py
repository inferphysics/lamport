"""Steady current on a package sheet, a dual-deck memory wafer and logic.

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
LEAD = 0.063
BACK = 0.0015
FRONT = 0.015
MEMORY = 0.120
VIA = 0.083  # 2 * 0.7 * 2.9 / 7**2, 29 um through films. See ARRAY.md.
JOINT = 0.099 / 4  # 44.2 milliohm hybrid contacts with series allowance, ARRAY.md.
OFFSET = 34
JOG = 12
RHO = (1 + 0.00393 * (85 - 20)) / 5.88e7 * 1e6  # ohm um
MA = 200
SLOT = 11


def estimates() -> tuple[float, ...]:
    """Back sheet, front sheet, via bulk, branch with a 6 um tall link."""
    return (
        RHO / (2 * 12 * 0.60),
        RHO / (3.5 * 20 / 48),
        RHO * 36 / (math.pi * 3.5**2),
        C4 + RHO * ((OFFSET + JOG) / (12 * 2) + 6 / (math.pi * 7**2)),
    )


def clearance(pads: Field) -> tuple[float, float]:
    """Edge clearance for a 50 um pillar. Minimum center spacing."""
    clearance_um = math.inf
    gap = math.inf
    prior: list[tuple[float, float]] = []
    for x, y in sorted(pads):
        clearance_um = min(clearance_um, x - 25, 2880 - x - 25, y - 25, 5040 - y - 25)
        for u, v in reversed(prior):
            if x - u > gap:
                break
            gap = min(gap, math.hypot(x - u, y - v))
        prior.append((x, y))
    return clearance_um, gap


Point = tuple[float, float]
Box = tuple[float, float, float, float]


def gap(a: Box, b: Box) -> float:
    """Euclidean distance between closed boxes, allowing zero area."""
    u = max(0, a[0] - b[2], b[0] - a[2])
    v = max(0, a[1] - b[3], b[1] - a[3])
    return math.hypot(u, v)


def routes(pads: Field, sites: Field, offset: int = OFFSET) -> dict[Point, Point]:
    """One bend per signal in the escape layer below the pad leads.

    Use the nearest site by rectilinear length within a local strip.
    Do not allow close approaches at the lower via endpoint. Prove
    trace separation independently by checking bounding boxes.
    """
    from scipy.spatial import cKDTree

    tops = taps(pads, offset)
    supply = cKDTree([xy for xy, k in tops.items() if k in ("P", "G")])
    xy = np.array(list(sites), dtype=float)
    candidates = xy[supply.query(xy)[0] >= 16]
    result = {}
    for point, name in pads.items():
        if name in ("P", "G"):
            continue
        dx, dy = np.abs(candidates - point).T
        d = np.where(dx <= 22, dx + dy, np.inf)
        i = d.argmin()
        assert d[i] <= 90
        x, y = candidates[i]
        result[point] = (float(x), float(y))
    assert len(result) == len(set(result.values())) == 306
    return result


def clear_paths(pads: Field, signal: dict[Point, Point]) -> tuple[float, ...]:
    """Return worst excursions, box gaps, signal spacings and lead-to-lead gap.

    2 um wide signal, 8 um land at either end, 14 um feed post.
    Use exact line-to-point distance for every neighboring power tap.
    """
    from scipy.spatial import cKDTree

    tops = taps(pads)
    power = np.array([xy for xy, k in tops.items() if k in ("P", "G")])
    tree = cKDTree(power)
    lb = []
    wires: list[Box] = []
    longest = dx = dy = 0.0
    landing = path = separate = post = math.inf
    for (x, y), (u, v) in signal.items():
        dx = max(dx, abs(x - u))
        dy = max(dy, abs(y - v))
        longest = max(longest, abs(x - u) + abs(y - v))
        bottom, top = sorted((y, v))
        left, right = sorted((x, u))
        center = (left, bottom, right, top)
        for box in wires:
            separate = min(separate, gap(center, box))
        wires.append(center)
        for end in ((x, y), (u, v)):
            landing = min(landing, tree.query(end)[0])
        for i in tree.query_ball_point((x, y), 130):
            a, b = power[i]
            dot = (a, b, a, b)
            path = min(path, gap(dot, (x, bottom, x, top)), gap(dot, (left, v, right, v)))
    # Charge every lead (even absent ones) the full 14 um diameter.
    # Use exact boxes on staggered columns. Check right and left jogs.
    for x, y in sorted(pads):
        shift = OFFSET if round((x - 50) / 69.5) % 2 == 0 else -OFFSET
        end = x + (JOG if x >= 1440 else -JOG)
        box = min(x, end), min(y, y + shift), max(x, end), max(y, y + shift)
        for old in reversed(lb):
            if box[0] - old[2] > 100:
                break
            post = min(post, gap(old, box))
        lb.append(box)
    assert longest <= 90 and min(landing - 11, path - 8, separate - 8, post - 14) >= 2
    return longest, dx, dy, landing, path, separate, post


def vias() -> Field:
    """The first twelve micrometres of every strip carry external nets."""
    out: Field = {}
    for i in range(16):
        xbase, ybase = 24 + i % 4 * 708, 24 + i // 4 * 1248
        for j in range(8):
            y = ybase + j * 156 + 6
            for t in range(64):
                x = xbase + 7.5 + SLOT * t
                pos = (x, y)
                assert pos not in out
                out[pos] = "PG"[(t + i + j) % 2]
    for xy in routes(L["staggered"](), out).values():
        out[xy] = "S"
    assert len(out) == 16 * 8 * 64 and Counter(out.values())["S"] == 306
    return out


def taps(pads: Field, offset: int = OFFSET) -> Field:
    """Alternate lead direction by column, leaving room for the row above or below."""
    columns = {x: i for i, x in enumerate(sorted({x for x, _ in pads}))}
    out = {}
    for (x, y), name in pads.items():
        dy = offset if columns[x] % 2 == 0 else -offset
        dx = (JOG if x >= 1440 else -JOG) if offset else 0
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
    """PCG with the exact inverse of three *uniformly* tied planes.

    Only the preconditioner smears contacts. The residual is against
    every discrete edge, resistance and interpolation stencil.
    """
    from scipy.fft import dctn, idctn
    from scipy.sparse.linalg import LinearOperator, cg

    root = np.sqrt(sheets)
    points = math.prod(mesh.shape)
    # Factor out lateral conductance, diagonalize the 3x3 vertical block.
    b = np.diff(np.eye(3), axis=0)
    block = b.T @ np.diag(nt / np.asarray(series)) @ b
    block[0, 0] += nw / lead
    lam, basis = np.linalg.eigh(block * np.outer(root, root) / points)
    assert lam.min() > 0
    matrix = root[:, None] * basis
    step = 24 * 120 / mesh.shape[1]
    weights = 1 / (lam[:, None, None] + mesh.mu[None] * (step / 1000) ** 2)

    def pre(v):
        q = (matrix.T @ v.reshape(3, -1)).reshape(weights.shape)
        q = dctn(q, norm="ortho", axes=(1, 2))
        p = idctn(q * weights, norm="ortho", axes=(1, 2)).reshape(3, -1)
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
    credit: float = 0.10,
) -> list[Limits]:
    """Outer metal, memory CMOS, logic. No parallel feed via signal strips."""
    if scale < 1 or min(sheet, lead, front, mem, via, joint, volts) <= 0:
        raise ValueError
    step = 24 / scale
    nx, ny = 120 * scale, 210 * scale
    mesh = S["Mesh"](nx, ny)
    assert nx * step == 2880 and ny * step == 5040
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
        {"dram_fraction": 1.0, "cells": 1.0, "bias": 0.55},
        {"dram_fraction": 1.0, "cells": 0.0},
        {"dram_fraction": 1.0, "factory": 25.0, "focused": True},
        {"dram_fraction": 1.0, "factory": 32.768},
        {"dram_fraction": 1.0, "cells": 0.75, "bias": 0.55},
        {"dram_fraction": 1.0, "factory": 7.0, "focused": True, "logic_test": 10.0},
    ]
    sources = [S["heat"](mesh, 14, **kw) for kw in cases]
    # All memory draw is fed from periphery even if heat is in the films.
    loads = np.stack([np.stack([x[1:].sum(0), x[0]]) for x in sources], axis=-1)
    loads = loads.reshape(2, nx * ny, -1) * mesh.pixel / volts
    total = loads.sum((0, 1))
    demand = np.vstack((np.zeros_like(loads[0]), *loads))
    drops = np.zeros_like(demand)
    loss = np.zeros_like(demand).reshape(3, nx * ny, -1)
    results = []
    lap = kron(_stencil(ny), eye(nx)) + kron(eye(ny), _stencil(nx))
    sheets = (sheet, mem, front)
    series = (via, via * 7 / 29 + joint)
    for rail in ("P", "G"):
        w = _nodes(contacts, rail, nx, ny, step)
        t = _nodes(feed, rail, nx, ny, step)
        a, b = [t.T @ t / r for r in series]
        system = bmat(
            [
                [lap / sheet + w.T @ w / lead + a, -a, None],
                [-a, lap / mem + a + b, -b],
                [None, -b, lap / front + b],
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
        layers = np.split(dv, 3)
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
    link = S["links"](mesh, feed, res=series[0], keep=0.25)
    for j, q in enumerate(sources):
        watts = float(total[j] * volts)
        net = loss[::-1, :, j].reshape(3, *mesh.shape) / mesh.pixel
        q2 = q.copy()
        q2[[0, 1, 3]] += net
        heat = mesh.integrate(net)
        assert math.isclose(mesh.integrate(q2), watts + heat)
        steady = S["solve"](mesh, q2, k=k, oxide=oxide, credit=credit, sheets=sheets, plate=plate)
        copper = S["solve"](
            mesh, q2, k=k, oxide=oxide, credit=credit, sheets=sheets, plate=plate, link=link
        )
        outside = q.copy()
        outside[-1] += net.sum(0)
        outer = S["solve"](
            mesh, outside, k=k, oxide=oxide, credit=credit, sheets=sheets, plate=plate
        )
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
    print("escape", clear_paths(pads, routes(pads, vias())))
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
                {"sheet": 0.0023},
                {"lead": C4, "offset": 0},
                {"lead": 0.064},
                {"via": 0.0415},
                {"via": 0.166},
                {"mem": 0.240},
                {"k": 0.100},
                {"oxide": 0.001},
                {"volts": 0.60},
                {"plate": 5.0},
                {"credit": 0.0},
                {"credit": 0.05},
                {"credit": 0.20},
                {"via": 0.28},
            ]
        )
    for kw in options:
        print(kw)
        rows = grid(pads, scale=args.scale, fast=not args.direct, **kw)
        for name, r in zip(
            (
                "nominal",
                "stress",
                "cells",
                "local",
                "one",
                "55pc",
                "501",
                "hot",
                "bottom",
                "raw",
                "refresh",
                "75pc",
                "paired",
            ),
            rows,
            strict=True,
        ):
            print(name, *(f"{x:.5f}" for x in vars(r).values()), flush=True)


if __name__ == "__main__":
    main()
