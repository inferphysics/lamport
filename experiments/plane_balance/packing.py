"""Packing checks in micrometres. No routing, process or yield qualification."""

from __future__ import annotations

import math
from collections import Counter
from itertools import product
from typing import NamedTuple

from experiments.plane_balance.layout import ARRAY_X, SITE, Layout


class Contacts(NamedTuple):
    pairs: int
    per_rail: int
    free: int
    longest: int
    thermal_fraction: float


def contacts(site: Layout) -> Contacts:
    """Allocate each four-net group and six rails on one port of one interface.

    Keep both ends of each redundant path seven pitches apart. If the last
    group doesn't fit vertically, rotate the four bridges into the end band.
    """
    cols, rows = site.strip // SITE, site.height // SITE
    full = rows // 14
    taken: set[tuple[int, int]] = set()
    supply = Counter[str]()
    spans = []
    assert site.nets % 4 == 0
    for tile in range(site.nets // 4):
        col, block = divmod(tile, full)
        if col < cols:
            left, top, dx, dy = col, block * 14, 0, 1
        else:
            # Last seven rows, e.g. two vertical lists far apart on the six-plane port.
            assert cols >= 8 and rows % 14 >= 7 and tile == cols * full
            left, top, dx, dy = 0, rows - 7, 1, 0
        for pos in range(7):
            x, y = left, top + pos
            mate = (x + 7 * dx, y + 7 * dy)
            for index, cell in enumerate(((x, y), mate)):
                assert 0 <= cell[0] < cols and 0 <= cell[1] < rows
                assert cell not in taken
                taken.add(cell)
                if pos % 2:
                    supply["PG"[(pos // 2 + index) % 2]] += 1
            if not pos % 2:
                spans.append(SITE * (abs(mate[0] - x) + abs(mate[1] - y)))
    assert len(spans) == site.nets and supply["P"] == supply["G"]
    assert len(taken) == 2 * (site.nets + supply["P"])
    # One pitch of keepout on both sides of the thermal pad matrix.
    nx, ny = int(ARRAY_X / 1.75) - 2, int(site.height / 1.75) - 2
    fraction = 16 * nx * ny * 1.75**2 / (site.area * 1e6)
    return Contacts(len(spans), supply["P"], cols * rows - len(taken), max(spans), fraction)


def supplies(site: Layout) -> int:
    """Lesser of available power and ground positions on a 90 µm external grid."""
    nx, ny = 4 * site.width // 90, 4 * site.height // 90
    occupied: set[tuple[int, int]] = set()

    def claim(x: int, y: int) -> None:
        assert 0 <= x < nx and 0 <= y < ny and (x, y) not in occupied
        occupied.add((x, y))

    # Pair TX with RX on the opposite edge. Twenty positions per slice,
    # two signals in depth with a power or ground position between them.
    for lane, group, signal in product(range(3), range(2), range(20)):
        offset = lane * 3 + 2 * (signal % 2)
        pos = ny // 2 - 10 + 10 * group + signal // 2
        claim(offset, pos)
        claim(nx - 1 - offset, pos)
    for pin in range(40):
        claim(nx // 2 - 10 + pin // 2, 2 * (pin % 2))
    for pin in range(26):
        claim(nx // 2 - 13 + pin, ny - 1)
    assert len(occupied) == 306
    return (nx * ny - len(occupied)) // 2


class Shots(NamedTuple):
    full: int
    partial: int
    sites: int
    clearance: float


def fields(
    site: Layout,
    x0: float,
    y0: float,
    *,
    street: float = 12.5,
    monitor: float = 102.5,
    edge: int = 2000,
    extra_x: float = 0,
) -> Shots:
    """Enumerate complete rectangles in full and partial 26 x 33 mm shots.

    Inputs include 90 µm for marks plus a cut on one side of each field.
    An additional 200 µm of radial margin is required for each whole site.
    """
    w, h = site.dimensions_mm
    pitch_x, pitch_y = w * 1000 + street, h * 1000 + street
    nx = int((26000 - extra_x) // pitch_x)
    ny = int((33000 - monitor) // pitch_y)
    size_x, size_y = nx * pitch_x + extra_x, ny * pitch_y + monitor
    r = 150000 - edge
    assert 0 <= x0 < size_x and 0 <= y0 < size_y
    extent_x, extent_y = math.ceil(r / size_x) + 1, math.ceil(r / size_y) + 1
    count = Counter[tuple[int, int]]()
    clearance = float(r)
    for i in range(-extent_x, extent_x):
        for j in range(-extent_y, extent_y):
            for u, v in product(range(nx), range(ny)):
                x = x0 + i * size_x + u * pitch_x
                y = y0 + j * size_y + v * pitch_y
                far = math.hypot(max(abs(x), abs(x + pitch_x)), max(abs(y), abs(y + pitch_y)))
                if far <= r - 200:
                    count[i, j] += 1
                    clearance = min(clearance, r - far)
    full = sum(t == nx * ny for t in count.values())
    return Shots(full, len(count) - full, sum(count.values()), clearance)
