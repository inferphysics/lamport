"""Steady temperature sensitivity of a layered stack. See PROCESS.md.

Lengths mm, power W, heat flux W/mm², k in W/(mm K), areal resistance
in mm² K/W. Requires the SciPy reference extra. No changes to the sizer.
"""

from __future__ import annotations

import argparse
import math
import runpy
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import dctn, idctn

W, H, BAY = 0.708, 1.248, 0.018
M = 3.75
WIDTH, HEIGHT = 2.880, 5.040
AREA = WIDTH * HEIGHT
COOLER = 3.8
PANEL_W = 8.192 * 0.43
PREFETCH_W = 16 * 1056 * 2.157468e-5 * 4
STATIC_W = 15.0
FIXED_W = STATIC_W + 8 * (8.192 * 0.143 + 0.1848 * 1.22)
HEIGHT_FACTOR = 1.28
MEMORY_W = 8 * 2.048 * 0.88 * HEIGHT_FACTOR
SILICON = 0.007
WAFERS = 1
Array = np.ndarray


@lru_cache
def extra(panels: int) -> float:
    layout = runpy.run_path(str(Path(__file__).with_name("layout.py")))
    restored = sum(layout["opens"](panels, True))
    lower_ms = 9.627485 if panels == 14 else 9.211137
    return restored * 6e-6 * HEIGHT_FACTOR / lower_ms


class Mesh:
    """Insulated sides. A pixel crossed by an edge gets fractional coverage."""

    def __init__(self, nx: int, ny: int) -> None:
        self.shape = (ny, nx)
        self.pixel = AREA / (nx * ny)

        def axis(length: float, count: int) -> tuple[Array, Array]:
            step = length / count
            return np.arange(count + 1) * step, (
                2 * np.sin(np.arange(count) * math.pi / (2 * count)) / step
            ) ** 2

        self.x, ax = axis(WIDTH, nx)
        self.y, ay = axis(HEIGHT, ny)
        self.mu = ay[:, None] + ax
        self.banks = np.zeros(self.shape)
        self.strips = np.zeros(self.shape)
        self.origins = [(0.024 + i % 4 * W, 0.024 + i // 4 * H) for i in range(16)]
        self.memory = np.zeros(self.shape)
        for x, y in self.origins:
            self.banks += self.box(x, y, W, H)
            for i in range(8):
                top = y + i * H / 8
                self.strips += self.box(x, top + 0.012, W, 0.006)
                self.memory += self.box(x, top + BAY, W, H / 8 - BAY)
        assert math.isclose(self.integrate(self.strips), 16 * 8 * W * 0.006)
        assert math.isclose(self.integrate(self.memory), 16 * W * (H - 8 * BAY))
        assert math.isclose(self.integrate(self.banks), (WIDTH - 0.048) * (HEIGHT - 0.048))

    def box(self, x: float, y: float, width: float, height: float) -> Array:
        assert min(x, y) >= 0 and x + width <= WIDTH and y + height <= HEIGHT
        col = np.diff(np.clip(self.x - x, 0, width))
        row = np.diff(np.clip(self.y - y, 0, height))
        return row[:, None] * col / self.pixel

    def integrate(self, flux: Array) -> float:
        return float(np.sum(flux) * self.pixel)

    def scale(self, image: Array, watts: float) -> Array:
        return image * (watts / self.integrate(image))


def heat(
    mesh: Mesh,
    panels: int,
    *,
    dram_fraction: float = 0.5,
    stress: bool = True,
    move: bool = True,
    focused: bool = False,
    prefetch: float = PREFETCH_W,
    cells: float = 0.50,
    factory: float = 0.0,
    logic_test: float = 0.0,
    bias: float = 0.5,
) -> Array:
    """Allow independent activity in the arithmetic panels during grouped test."""
    if panels != 14 or not 0 <= dram_fraction <= 1 or not 0 <= bias <= 1 or factory < 0:
        raise ValueError
    if logic_test < 0 or (logic_test and not factory):
        raise ValueError
    vacant = (5, 10)
    forms: dict[str, Array] = {}
    boxes: list[tuple[float, float, float, float]] = []

    def place(name: str, x: float, y: float, w: float, h: float) -> None:
        for u, v, right, bottom in boxes:
            assert (
                x + w <= u + 1e-10
                or y + h <= v + 1e-10
                or x >= right - 1e-10
                or y >= bottom - 1e-10
            )
        boxes.append((x, y, x + w, y + h))
        if name not in forms:
            forms[name] = np.zeros(mesh.shape)
        forms[name] += mesh.box(x, y, w, h)

    # Two bands of SRAM and delivery per port. Charge at the block power
    # density, with an optional relocation to the unoccupied panel sites.
    reg = 0.2916e-6 / 0.4
    delivery = reg * 264576 + 128 * 0.024192 * 0.02592
    sram = M * 2**20 * 0.274e-6
    macro_area = sram + delivery + 0.25
    frac = len(vacant) / 8 if move else 0.0
    panel_width = 1.050624
    panel = np.zeros(mesh.shape)
    index = 0
    for i, (x, y) in enumerate(mesh.origins):
        # The panel is quarter-turned. Leave a narrow strip on either
        # outside edge for the peer links. Six slices per edge.
        col = i % 4
        if i in (0, 3):
            for j in range(6):
                place("links", x if not i else x + W - 0.1, y + 0.6 * (1 + j), 0.1, 0.6)
        if i in (1, 2):
            place("links", x + (W - 0.544 if i == 1 else 0.004), y, 0.54, 0.06 / 0.54)
        offset = (W - 0.1 - 0.40284) / 2
        left = x + offset + (0.1 if col < 2 else 0)
        top = y + H - panel_width
        # Keep each north codec in its own port, beside the host block.
        edge = x + (0.006 if i == 1 else W - 0.120 if i == 2 else 0.18)
        place("ecc", edge, y + 0.065, 0.114048, 0.11394)
        place("select", edge + (-0.04 if i == 2 else 0.116), y + 0.110, 0.035424, 0.03564)
        depth = macro_area * (1 - frac) / (32 * panel_width)
        for pos in (left - depth, left + 0.40284):
            place("bands", pos, top, depth, panel_width)
        if i in vacant:
            if move:
                place("bands", left + 0.002, top + 0.12, 0.398, macro_area * frac / 0.796)
            continue
        # Four groups of eight rows feeding one converter strip.
        # Only the attention panels need all four rows of stagger blocks.
        for j in range(4):
            if not j or index < 8:
                place("stagger", left, top, 0.00297, panel_width)
            left += 0.00297
            for name, h, w in (("feed", 0.00270, 32 * 0.159318), ("patch", 0.08208, 128 * 6.33082)):
                place(name, left, top, h, panel_width)
                panel += mesh.scale(mesh.box(left, top, h, panel_width), w)
                left += h
        place("round", left, top, 0.05184, panel_width)
        panel += mesh.scale(mesh.box(left, top, 0.05184, panel_width), 64 * 3.66836)
        index += 1
    assert math.isclose(mesh.integrate(forms["links"]), 14 * 0.06)
    assert index == panels
    assert math.isclose(mesh.integrate(forms["bands"]), macro_area)
    assert math.isclose(mesh.integrate(forms["stagger"]), (panels + 24) * 0.00297 * panel_width)
    spare = mesh.banks - sum(forms.values())
    assert spare.min() > -1e-9
    remaining = (
        1.92
        + 0.625
        + 0.46
        + 0.04
        + 6 * 0.035424 * 0.03564
        + (1 - 16 * 45.43 / 800) * (WIDTH - 0.048) * (HEIGHT - 0.048)
        + 0.36
        + 0.05
        + 0.10
        + 0.55
        + (15 - panels) * 0.00297 * panel_width
    )
    assert mesh.integrate(spare) >= remaining

    # External vias pass through one memory wafer and land
    # on logic. There is no through-silicon keepout on this die.
    watts_per_stage = 0.159318e-3 / 16
    blocks = {
        "bands": 8 * 8.192 * 0.143 + (264576 + 270336 / 2) * watts_per_stage + 128 * 0.00242303,
        "ecc": 16 * 0.0387016,
        "select": 16 * 0.000325105,
        "links": 8 * 0.1848 * 1.22,
        "stagger": 312 * 0.00229805,
    }
    idle = 55 * AREA / 400
    other = idle / AREA + mesh.scale(mesh.strips, 0.184169 + 0.25)
    for name, watts in blocks.items():
        other += mesh.scale(forms[name], watts)
    rest = FIXED_W - PREFETCH_W - mesh.integrate(other)
    assert rest >= 0 and prefetch >= 0
    other += mesh.scale(spare, rest)
    memory = MEMORY_W + extra(panels) if stress else 8 * 1.6 * 0.77 * HEIGHT_FACTOR
    if factory:
        memory = factory
    compute = logic_test if factory else panels * PANEL_W
    if not 0 <= cells <= 1:
        raise ValueError
    q = np.zeros((4, *mesh.shape))
    q[0] = other + mesh.scale(panel, compute) + mesh.scale(mesh.banks, memory * (1 - dram_fraction))
    q[1] = mesh.scale(mesh.memory, prefetch + memory * dram_fraction * (1 - cells))
    loads = (0.0, 1.0) if focused else (1.0 - bias, bias)
    for i, f in enumerate(loads):
        q[i + 2] = mesh.scale(mesh.memory, f * memory * dram_fraction * cells)
    total = FIXED_W - PREFETCH_W + prefetch + compute + memory
    assert q.min() >= 0 and math.isclose(mesh.integrate(q), total)
    return q


def links(mesh: Mesh, sites: dict, res: float = 0.083, *, keep: float = 0.50):
    """Parallel conduction at power paths through the two cell films only.

    Interpolate each via on exactly the electrical mesh, here in mm.
    The factor keep derates the electronic term before subtracting
    the background conduction through the same footprint.
    """
    from scipy.sparse import coo_matrix

    if not 0 <= keep <= 1 or res <= 0:
        raise ValueError
    xs, ys = np.array([pos for pos, value in sites.items() if value in ("P", "G")]).T
    x, y = xs / (1000 * mesh.x[1]) - 0.5, ys / (1000 * mesh.y[1]) - 0.5
    u, v = np.floor([x, y]).astype(int)
    i, j = x - u, y - v
    ny, nx = mesh.shape
    assert u.min() >= 0 and v.min() >= 0 and u.max() < nx - 1 and v.max() < ny - 1
    ix = (v * nx + u)[:, None] + np.array([0, 1, nx, nx + 1])
    weights = np.array([(1 - i) * (1 - j), i * (1 - j), (1 - i) * j, i * j]).T
    t = coo_matrix(
        (weights.ravel(), (np.repeat(np.arange(len(xs)), 4), ix.ravel())), shape=(len(xs), nx * ny)
    ).tocsr()
    return t, keep * 2.44e-8 * 290.15 / res


def bridge(
    mesh: Mesh, link, diag: Array, cross: Array, inv: Array, a: Array, resistance: float
) -> Array:
    """Schur complement in the heat current of each link. Return net injection in modes."""
    from scipy.sparse.linalg import LinearOperator, cg

    t, credit = link
    g = max(credit - math.pi * 0.0035**2 / resistance, 0.0)
    pos = np.zeros_like(diag)
    pos[7] = 1
    pos[3] = -1
    resp = tridiagonal(pos, inv, cross)
    diff = resp[7] - resp[3]
    assert diff.min() > 0

    def inject(x):
        return dctn((t.T @ x).reshape(mesh.shape) / mesh.pixel, norm="ortho")

    def pull(x):
        return t @ idctn(x, norm="ortho").ravel()

    def evaluate(x):
        return x + g * pull(diff * inject(x))

    baseline = g * pull(a[7] - a[3])
    op = LinearOperator((len(baseline),) * 2, matvec=evaluate, dtype=float)
    flows, info = cg(op, baseline, rtol=1e-10)
    assert info == 0
    assert np.max(np.abs(evaluate(flows) - baseline)) < 1e-10
    return pos * inject(flows)


def tridiagonal(rhs: Array, inv: Array, cross: Array) -> Array:
    a = rhs.copy()
    a[0] *= inv[0]
    for i in range(1, len(rhs)):
        a[i] = (a[i] + cross[i - 1] * a[i - 1]) * inv[i]
    for i in reversed(range(len(rhs) - 1)):
        a[i] += cross[i] * a[i + 1] * inv[i]
    return a


def solve(
    mesh: Mesh,
    sources: Array,
    *,
    logic: float = 0.030,
    silicon: float = SILICON,
    cells: float = 0.01128,
    k: float = 0.120,
    oxide: float = 0.0012,
    plate: float = COOLER,
    joint: float = 1.2,
    metal_logic: float = 3.5,
    metal_memory: float = 1.5,
    link=None,
    credit: float = 0.10,
    sheets: tuple[float, float, float] = (0.0015, 0.120, 0.015),
) -> Array:
    """Compute temperature rise in the cooling, logic, cell and backside planes.

    Logic Si, wiring plus bond, memory Si, first memory deposit,
    intermediate wiring, second deposit and outside wiring.
    Assign cell heat at the far end of each deposit. The last source
    also includes any power lost on the package plane.
    """
    if (
        min(logic, silicon, cells, k, oxide, plate, joint) <= 0
        or metal_logic < 0
        or metal_memory <= 0
        or not 0 <= credit <= 1
        or min(sheets) <= 0
    ):
        raise ValueError
    layers = [
        (logic, k),
        (0.0, 1 / (joint + metal_logic)),
        (silicon, k),
        (cells, oxide),
        (0.0, 1 / metal_memory),
        (cells, oxide),
        (0.0, 1 / metal_memory),
    ]
    v = np.sqrt(mesh.mu)
    axes = (-2, -1)
    src = np.zeros((8, *mesh.shape))
    assert sources.shape == (4, *mesh.shape)
    src[[1, 3, 5, 7]] = sources
    diag = np.zeros_like(src)
    diag[0] = 1 / plate
    for plane, resistance in zip((7, 3, 1), sheets, strict=True):
        diag[plane] += credit * 2 * 2.44e-8 * 290.15 * mesh.mu / resistance
    cross = np.zeros_like(src[:-1])
    for i, (t, g) in enumerate(layers):
        if t:
            arg = t * v
            own = np.full_like(v, g / t)
            other = own.copy()
            nz = arg > 0
            own[nz] = g * v[nz] / np.tanh(arg[nz])
            other[nz] = g * v[nz] / np.sinh(arg[nz])
        else:
            other = own = g
        diag[i] += own
        diag[i + 1] += own
        cross[i] = other
    rhs = dctn(src, norm="ortho", axes=axes)
    inv = np.empty_like(diag)
    inv[0] = 1 / diag[0]
    for i in range(1, len(rhs)):
        inv[i] = 1 / (diag[i] - cross[i - 1] ** 2 * inv[i - 1])
    a = tridiagonal(rhs, inv, cross)
    if link is not None:
        r = 2 * (cells / oxide + metal_memory)
        rhs -= bridge(mesh, link, diag, cross, inv, a, r)
        a = tridiagonal(rhs, inv, cross)
    residual = diag * a - rhs
    residual[1:] -= cross * a[:-1]
    residual[:-1] -= cross * a[1:]
    assert np.abs(residual).max() < 1e-7
    temp = idctn(a, norm="ortho", axes=axes)
    assert math.isclose(mesh.integrate(temp[0]) / plate, mesh.integrate(src), abs_tol=1e-7)
    return temp


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scale", type=int, default=1, choices=(1, 2, 3))
    args = ap.parse_args()
    mesh = Mesh(120 * args.scale, 210 * args.scale)
    for label, opts in (
        ("nominal", dict(stress=False)),
        ("normal", {}),
        ("all memory", dict(dram_fraction=1.0)),
        ("unmoved", dict(dram_fraction=1.0, move=False)),
        ("top only", dict(dram_fraction=1.0, focused=True)),
    ):
        q = heat(mesh, 14, **opts)
        watts = mesh.integrate(q)
        print(label, "W", watts, "layers", [round(mesh.integrate(x), 5) for x in q])
        t = solve(mesh, q)
        print("C at 17 C inlet, before distribution losses", np.round(17 + t.max(axis=(1, 2)), 3))


if __name__ == "__main__":
    main()
