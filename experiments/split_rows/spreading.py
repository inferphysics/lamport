"""Steady temperature sensitivity of a layered stack. See PROCESS.md.

Lengths mm, power W, heat flux W/mm², k in W/(mm K), areal resistance
in mm² K/W. Requires the SciPy reference extra. No changes to the sizer.
"""

from __future__ import annotations

import argparse
import math
import runpy
from collections.abc import Collection
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import dctn, idctn

W, H, S = 0.738, 1.200, 0.018
M = 3.75
WIDTH, HEIGHT = 3.072, 4.848
AREA = WIDTH * HEIGHT
COOLER = 3.8
PANEL_W = 8.192 * 0.45
FIXED_W = 12.13 + 8 * (8.192 * 0.143 + 0.1848 * 1.22)
HEIGHT_FACTOR = 1.28
MEMORY_W = 8 * 2.048 * 0.88 * HEIGHT_FACTOR
SILICON = 0.007
PLANES = 4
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
        self.pad = np.zeros(self.shape)
        self.origins = [(0.024 + i % 4 * (W + S), 0.024 + i // 4 * H) for i in range(16)]
        for x, y in self.origins:
            self.banks += self.box(x, y, W, H)
            self.strips += self.box(x + W, y, S, H)
            a, b = 0.00175 * (int(W / 0.00175) - 2), 0.00175 * (int(H / 0.00175) - 2)
            self.pad += self.box(x + (W - a) / 2, y + (H - b) / 2, a, b)
        self.pad *= 0.94 / self.pad.mean()
        assert self.pad.max() <= 1
        assert math.isclose(
            self.integrate(self.banks + self.strips), (WIDTH - 0.048) * (HEIGHT - 0.048)
        )

    def reserve(self, holes: Collection[tuple[float, float]]) -> int:
        """Omit whole 1.75 um pad cells touched by 12 um via boxes on every joint."""
        pitch = 1750
        cols, rows = 419, 683
        normalized = 0.94 * AREA / (16 * rows * cols * (pitch * 1e-6) ** 2)
        keep = np.zeros(self.shape)
        removed = 0

        def overlap(axis: Array, bounds: Array):
            from scipy.sparse import csr_matrix

            delta = np.diff(
                np.clip(axis[:, None] - 1e-6 * bounds[None, :-1], 0, pitch * 1e-6), axis=0
            )
            return csr_matrix(delta)

        for x, y in self.origins:
            left = round(1e6 * (x + W / 2)) - cols * pitch // 2
            top = round(1e6 * (y + H / 2)) - rows * pitch // 2
            occupied = np.ones((rows, cols))
            for u, v in holes:
                dx, dy = round(1000 * u) - left, round(1000 * v) - top
                x0, x1 = max(0, (dx - 6000) // pitch), min(cols, (dx + 6000 + pitch - 1) // pitch)
                y0, y1 = max(0, (dy - 6000) // pitch), min(rows, (dy + 6000 + pitch - 1) // pitch)
                if x0 < x1 and y0 < y1:
                    occupied[y0:y1, x0:x1] = 0
            ax = overlap(self.x, left + np.arange(cols + 1) * pitch)
            ay = overlap(self.y, top + np.arange(rows + 1) * pitch)
            keep += (ax @ (ay @ occupied).T).T
            removed += int(occupied.size - occupied.sum())
        assert math.isclose(keep.sum(), (16 * rows * cols - removed) * (pitch * 1e-6) ** 2)
        restricted = normalized * keep / self.pixel
        assert np.all(restricted <= self.pad + 1e-9)
        self.pad = restricted
        return removed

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
    holes: Collection[tuple[float, float]] = (),
) -> Array:
    """Nominal or sustained stress. No clock gating or idle discount."""
    if panels != 14 or not 0 <= dram_fraction <= 1:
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
            place("links", x + (W - 0.604 if i == 1 else 0.004), y, 0.60, 0.10)
        left = x + (0.0914 if col >= 2 else 0.166)
        top = y + H - panel_width
        edge = x + (0.110, 0.004, W - 0.120, W - 0.278)[col]
        place("ecc", edge, y, 0.114048, 0.11394)
        place(
            "select",
            edge + (-0.040 if col == 2 else 0.116),
            y + 0.101 if i in (1, 2) else y,
            0.035424,
            0.03564,
        )
        depth = macro_area * (1 - frac) / (32 * panel_width)
        for pos in (left - depth, left + 0.48060):
            place("bands", pos, top, depth, panel_width)
        if i in vacant:
            if move:
                place("bands", left + 0.009, top + 0.28, 0.44, macro_area / 3.52)
            continue
        # Four groups of eight rows feeding one converter strip.
        # Only the attention panels need all four rows of stagger blocks.
        for j in range(4):
            if not j or index < 8:
                place("stagger", left, top, 0.00297, panel_width)
            left += 0.00297
            for name, h, w in (("feed", 0.00270, 32 * 0.159318), ("patch", 0.10152, 128 * 6.62679)):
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
        + 0.06
        + (15 - panels) * 0.00297 * panel_width
    )
    assert mesh.integrate(spare) >= remaining

    # The via reservation is part of 'remaining'. Check the physical
    # rectangles before any averaging onto the thermal grid.
    if holes:
        x, y, right, bottom = 1000 * np.asarray(boxes).T
        for a, b in holes:
            distance = np.maximum(np.maximum(x - a, a - right), np.maximum(y - b, b - bottom))
            if distance.min() < 6:
                raise ValueError(f"via {(a, b)} intersects placed logic")

    watts_per_stage = 0.159318e-3 / 16
    blocks = {
        "bands": 8 * 8.192 * 0.143 + (264576 + 265216 / 2) * watts_per_stage + 128 * 0.00242303,
        "ecc": 16 * 0.0386184,
        "select": 16 * 0.000325105,
        "links": 8 * 0.1848 * 1.22,
        "stagger": 312 * 0.00229805,
    }
    idle = 55 * AREA / 400
    other = idle / AREA + mesh.scale(mesh.strips, 0.650075)
    for name, watts in blocks.items():
        other += mesh.scale(forms[name], watts)
    other += mesh.scale(spare, FIXED_W - mesh.integrate(other))
    memory = MEMORY_W + extra(panels) if stress else 8 * 1.6 * 0.77 * HEIGHT_FACTOR
    q = np.zeros((1 + PLANES, *mesh.shape))
    q[0] = (
        other
        + mesh.scale(panel, panels * PANEL_W)
        + mesh.scale(mesh.banks, memory * (1 - dram_fraction))
    )
    q[1:] = mesh.scale(mesh.banks, memory * dram_fraction / PLANES)
    assert q.min() >= 0 and math.isclose(mesh.integrate(q), FIXED_W + panels * PANEL_W + memory)
    return q


def solve(
    mesh: Mesh,
    heat_flux: Array,
    *,
    k: float = 0.13,
    filled: float = 0.8,
    rim: float = 1.2,
    logic: float = 0.030,
    memory: float = SILICON,
    plate: float = COOLER,
) -> Array:
    """Return temperature rise at the logic and both faces of every memory plane."""
    if min(k, filled, rim, logic, memory, plate) <= 0:
        raise ValueError
    contact = mesh.pad / filled + (1 - mesh.pad) / rim
    base = 0.5 * (contact.min() + contact.max())
    v = np.sqrt(mesh.mu)
    # A uniform layer is exact in depth for each lateral difference mode.
    back = k * v * np.tanh(logic * v)
    diag = np.full_like(v, k / memory)
    cross = diag.copy()
    nz = v > 0
    diag[nz] = k * v[nz] / np.tanh(memory * v[nz])
    cross[nz] = k * v[nz] / np.sinh(memory * v[nz])

    # Block elimination on nine faces. Use constant conductance in the
    # tridiagonal solve, iterating the residual of the true contact map.
    src = np.zeros((1 + 2 * PLANES, *mesh.shape))
    src[0] = heat_flux[0]
    src[1::2] = heat_flux[1:]
    inv = np.empty_like(src)
    inv[0] = 1 / (back + base)
    for i in range(1, len(src)):
        d = diag + (1 / plate if i == len(src) - 1 else base)
        inv[i] = 1 / (d - (base if i % 2 else cross) ** 2 * inv[i - 1])
    temp = np.zeros_like(src)
    axes = (-2, -1)
    for _iteration in range(50):
        diff = (contact - base) * (temp[:-1:2] - temp[1::2])
        rhs = src.copy()
        rhs[:-1:2] -= diff
        rhs[1::2] += diff
        a = dctn(rhs, axes=axes, norm="ortho")
        a[0] *= inv[0]
        for i in range(1, len(src)):
            a[i] += (base if i % 2 else cross) * a[i - 1]
            a[i] *= inv[i]
        for i in range(len(src) - 2, -1, -1):
            a[i] += (cross if i % 2 else base) * inv[i] * a[i + 1]
        solution = idctn(a, axes=axes, norm="ortho")
        if np.max(abs(solution - temp)) < 1e-8:
            break
        temp = solution
    else:
        raise ArithmeticError("contact iteration failed to converge")

    # Reconstruct outward flux and check balance on every face and at the plate.
    flow = dctn(solution, axes=axes, norm="ortho")
    flow[0] *= back
    below = flow[1::2].copy()
    flow[1::2] = diag * below - cross * flow[2::2]
    flow[2::2] = diag * flow[2::2] - cross * below
    net = idctn(flow, axes=axes, norm="ortho")
    transfer = contact * (solution[:-1:2] - solution[1::2])
    net[:-1:2] += transfer
    net[1::2] -= transfer
    net[-1] += solution[-1] / plate
    assert np.max(abs(net - src)) < 1e-6
    assert abs(mesh.integrate(solution[-1] / plate) - mesh.integrate(src)) < 1e-6
    return solution


def verify() -> None:
    """Check the zero mode against all five uniform sheet sources."""
    mesh = Mesh(28, 24)
    for i in range(PLANES + 1):
        q = np.zeros((PLANES + 1, *mesh.shape))
        q[i] = 1
        both = solve(mesh, q, filled=0.82, rim=0.82)
        count = PLANES - i
        r = COOLER + count * 0.82 + (count + int(i > 0)) * SILICON / 0.13
        assert np.max(abs(both[0] - r)) < 1e-8
        assert np.max(abs(both[-1] - COOLER)) < 1e-8


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scale", type=int, choices=(1, 2, 4), default=1)
    factor = parser.parse_args().scale
    verify()
    mesh = Mesh(112 * factor, 160 * factor)
    print("grid", mesh.shape)
    for n in (14,):
        nominal = heat(mesh, n, stress=False)
        high = heat(mesh, n)
        low = heat(mesh, n, dram_fraction=0.0)
        local = heat(mesh, n, move=False)
        print("panels", n, "W", mesh.integrate(nominal), mesh.integrate(high))
        print("W/mK filled R, um logic DRAM, nominal stress all-at-logic local-bands")
        for k, contact, logic, dram in (
            (130, 0.8, 30, 7),
            (120, 0.8, 30, 7),
            (120, 0.88, 30, 7),
            (100, 0.8, 30, 7),
            (100, 0.88, 30, 7),
            (120, 0.8, 15, 10),
            (120, 0.88, 15, 10),
            (120, 0.8, 25, 8),
            (120, 0.8, 40, 10),
            (120, 0.88, 40, 10),
            (100, 0.88, 40, 10),
        ):
            times = []
            for sources in (nominal, high, low, local):
                rise = solve(
                    mesh,
                    sources,
                    k=k / 1000,
                    filled=contact,
                    logic=logic / 1000,
                    memory=dram / 1000,
                )
                times.append(f"{17 + rise.max():.4f}")
            print(k, contact, logic, dram, *times, flush=True)


if __name__ == "__main__":
    main()
