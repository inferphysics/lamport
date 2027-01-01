"""DC transfer check from the package contacts through the logic wafer.

Solve two coupled sheets for each polarity. Voltages are drops, relative to
ideal package rails. Heat is returned where dissipation occurs in x and y.
The projection onto logic in z is deliberate. See ARRAY.md for sources,
limitations, units and the separate check on the memory risers.
"""

from __future__ import annotations

import argparse
import math
import runpy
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
LEAD = 0.064
BACK = 0.0023
FRONT = 0.015
VIA = 0.044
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
        RHO * 30 / (math.pi * 2.5**2),
        C4 + RHO * ((OFFSET + JOG) / (8 * 3) + 6 / (math.pi * 5**2)),
    )


def before() -> Field:
    return {(96 + 90 * x, 84 + 90 * y): n for (x, y), n in L["pad_map"]().items()}


def clearance(pads: Field) -> tuple[float, float]:
    """Edge clearance for a 50 um pillar. Minimum center spacing."""
    clearance_um = math.inf
    gap = math.inf
    prior: list[tuple[float, float]] = []
    for x, y in sorted(pads):
        clearance_um = min(clearance_um, x - 25, 3072 - x - 25, y - 25, 4848 - y - 25)
        for u, v in reversed(prior):
            if x - u > gap:
                break
            gap = min(gap, math.hypot(x - u, y - v))
        prior.append((x, y))
    return clearance_um, gap


def vias() -> Field:
    """Keep out squares below the SRAM, links, codec and rotated dot tiles."""
    sites: Field = {}
    for i in range(16):
        x, y = 24 + i % 4 * 756, 24 + i // 4 * 1200
        left = 91.4 if i % 4 >= 2 else 166
        for u in (left - 57, left + 480.60 + 57):
            for t in range(87):
                sites[x + u, y + 156 + SLOT * t] = "PG"[(i + t) % 2]
        for t in range(44):
            sites[x + 115 + SLOT * t, y + 143] = "PG"[t % 2]
        # Separate reserved space for all external signal vias.
        n = 30 if i % 4 in (0, 3) else 20 if i < 4 else 13 if i >= 12 else 0
        for t in range(n):
            u = 220 + SLOT * t
            sites[x + (u if i % 4 < 2 else 738 - u), y + 126] = "S"
    assert len(sites) == 3488 + 306
    return sites


def taps(pads: Field, offset: int = OFFSET) -> Field:
    """Alternate lead direction by column, leaving room for the row above or below."""
    columns = {x: i for i, x in enumerate(sorted({x for x, _ in pads}))}
    out = {}
    for (x, y), name in pads.items():
        dy = offset if columns[x] % 2 == 0 else -offset
        dx = (JOG if x >= 1536 else -JOG) if offset else 0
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
    logic_c: float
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
        x = np.r_[contacts.getrow(ix).toarray().ravel(), np.zeros(contacts.shape[1])]
        z = float(x @ lu.solve(x) / lead)
        for f, peak in zip(ratios, peaks, strict=True):
            peak[:] = np.maximum(peak, np.array([changed(a, f, z) for a in current]))
    assert np.all(max_possible <= peaks) and np.all(peaks <= max_possible / min(ratios))
    return peaks[0], peaks[1]


def risers(watts: float, *, volts: float = V, active: float = 1.0) -> tuple[float, float, float]:
    """Feed four equal draws. Charge four vias and four joins per path to the far plane."""
    if not (0 < active <= 1 and volts > 0 and watts >= 0):
        raise ValueError
    contacts = 16 * 268 * 3 * active
    peak = watts / volts / contacts
    r = 0.70 + 0.099
    return (
        1000 * peak,
        1000 * peak * 2 * r * (1 + 0.75 + 0.5 + 0.25),
        contacts * peak**2 * 2 * r * (1 + 0.75**2 + 0.5**2 + 0.25**2),
    )


def grid(
    pads: Field,
    *,
    scale: int = 1,
    lead: float = LEAD,
    sheet: float = BACK,
    front: float = FRONT,
    via: float = VIA,
    panels: int = 14,
    offset: int = OFFSET,
    filled: float = 0.88,
    k: float = 0.120,
    reserve: bool = False,
) -> list[Limits]:
    """Two conducting faces on each polarity. Steady, fixed currents at the load."""
    if scale < 1 or min(sheet, lead, front, via) <= 0:
        raise ValueError
    step = 24 / scale
    nx, ny = 128 * scale, 202 * scale
    mesh = S["Mesh"](nx, ny)
    assert math.isclose(nx * step, 3072) and math.isclose(ny * step, 4848)
    lap = kron(_stencil(ny), eye(nx)) + kron(eye(ny), _stencil(nx))
    feed = vias()
    if reserve:
        mesh.reserve(feed.keys())
    nominal = S["heat"](mesh, panels, stress=False)
    hard = S["heat"](mesh, panels, holes=feed.keys())
    local = S["heat"](mesh, panels, move=False, holes=feed.keys())
    sources = (nominal, hard, hard, local)
    # In the distributed control charge memory directly below each cell.
    # Otherwise draw that current at the internal power strips.
    loads = np.stack(
        [
            q.sum(0) if j == 2 else q[0] + mesh.scale(mesh.strips, mesh.integrate(q[1:]))
            for j, q in enumerate(sources)
        ],
        axis=-1,
    )
    load = loads.reshape(-1, len(sources)) * mesh.pixel / V
    total = load.sum(axis=0)
    demand = np.vstack((np.zeros_like(load), load))
    drops = np.zeros_like(demand)
    loss = np.zeros_like(load)
    contacts = taps(pads, offset)
    results = []
    for rail in ("P", "G"):
        c = _nodes(contacts, rail, nx, ny, step)
        t = _nodes(feed, rail, nx, ny, step)
        tie = t.T @ t / via
        # No current through the edges. Each TSV transfers between sheets.
        system = bmat(
            [[lap / sheet + c.T @ c / lead + tie, -tie], [-tie, lap / front + tie]], format="csc"
        )
        lu = splu(system)
        dv = lu.solve(demand)
        back, top = np.split(dv, 2)
        amps = c @ back / lead
        transfer = t @ (top - back) / via
        assert dv.min() > 0 and amps.min() > 0
        np.testing.assert_allclose(system @ dv, demand, atol=1e-9)
        np.testing.assert_allclose(amps.sum(0), total, rtol=1e-7)
        np.testing.assert_allclose(transfer.sum(0), total, rtol=1e-7)
        drops += dv
        loss += (c.T @ (amps**2)) * lead + (t.T @ (transfer**2)) * via
        for voltage, res in ((back, sheet), (top, front)):
            v = voltage.reshape(ny, nx, -1)
            field = loss.reshape(v.shape)
            for axis in (0, 1):
                part = np.diff(v, axis=axis) ** 2 / (2 * res)
                for one in (slice(1, None), slice(None, -1)):
                    view = (one, slice(None)) if axis == 0 else (slice(None), one)
                    field[view] += part
        lower, whole = worst_branch(amps, c, lu, lead)
        results.append(np.stack((amps.max(0), abs(transfer).max(0), lower, whole)))
        del system, lu, dv, back, top

    # Match I^2 R on every edge and via to load-weighted voltage drop.
    np.testing.assert_allclose(loss.sum(0), (drops * demand).sum(0), rtol=1e-7)
    peak, through, one, all_in = np.maximum(*results) * 1e3
    out = []
    for j, case in enumerate(sources):
        q = case.copy()
        watts = float(total[j] * V)
        rise = risers(mesh.integrate(q[1:]))[2]
        q[0] += loss[:, j].reshape(mesh.shape) / mesh.pixel + mesh.scale(mesh.strips, rise)
        heat = float(loss[:, j].sum() + rise)
        assert math.isclose(mesh.integrate(q), watts + heat)
        steady = S["solve"](mesh, q, k=k, filled=filled)
        q[0] += q[1:].sum(axis=0)
        q[1:] = 0
        concentrated = S["solve"](mesh, q, k=k, filled=filled)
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
                float(17 + concentrated.max()),
                float(watts * MA / all_in[j]),
            )
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default=1, type=int, choices=(1, 2, 3))
    ap.add_argument("--reserve", action="store_true", help="remove thermal pads over vias")
    ap.add_argument("--controls", action="store_true")
    args = ap.parse_args()
    pads = L["staggered"]()
    print("edge, pitch", clearance(pads), "resistances, ohm", estimates())
    for case in (0.5, 1):
        w = S["MEMORY_W"] + S["extra"](14)
        print("risers W, mA, mV, loss W", w * case, *risers(w * case))
    print(
        "panels, case, chip W, bump mA, via mA, -20% pillar mA, -20% lead mA,",
        "drop mV, heat W, C, logic C, branch limit W",
    )
    cases: list[dict] = [{"panels": 14}]
    if args.controls:
        cases.extend(
            [
                {"front": 0.030},
                {"sheet": 0.0036},
                {"lead": C4, "offset": 0},
                {"via": 0.060},
                {"filled": 1.2},
                {"k": 0.1},
                {"lead": 0.037},
                {"offset": 0},
            ]
        )
    for options in cases:
        print(options)
        result = grid(pads, scale=args.scale, reserve=args.reserve, **options)
        for name, r in zip(("design", "stress", "distributed", "local"), result, strict=True):
            print(
                options.get("panels", 14), name, *(f"{x:.5f}" for x in vars(r).values()), flush=True
            )
    if args.controls:
        print("90 um square", grid(before(), offset=0, scale=args.scale, reserve=args.reserve)[1])


if __name__ == "__main__":
    main()
