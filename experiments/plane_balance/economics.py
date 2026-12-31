"""Reconstruct the stack bill and apply one change at a time, in USD."""

from __future__ import annotations

import math
from typing import NamedTuple

from experiments.plane_balance.factory import program
from experiments.plane_balance.layout import RIM, Layout

# Keep the longer 976-row screen as the allowance. See the test ledger.
SCREEN = 3.930936048


def test_charge(area: float, planes: int, *, serial: bool = False) -> float:
    """Use an eight-port parallel test, or serialize the memory program."""
    logic = area * 6 / 50
    array = max(SCREEN, 14 * logic / 8) * (8 if serial else 1)
    seconds = (1 + 0.018 * planes) * logic + array
    return math.ceil(100 * seconds * 0.0382 * 321.943 / 218.056) / 100


class Bill(NamedTuple):
    sites: int
    test: float
    good: float
    card: float


def bill(
    area: float,
    planes: int,
    *,
    bond: float = 0.995,
    dram: float = 5992,
    defect: float = 0.08,
    global_yield: float = 0.975,
    logic: float = 8000,
    join: float = 1000,
    test: float | None = None,
    independent: bool = False,
    shared: bool = False,
    street: float = 0.0125,
    edge: float = 2,
) -> Bill:
    """Simplified cost equations for equal-area logic and memory on eight stacks."""
    r = (150 - edge) / (math.sqrt(area) + street)
    sites = math.floor(math.pi * r * (r - math.sqrt(2)))
    memory = global_yield * (1 + defect * area / 1000) ** -10
    base = (1 + 0.09 * area / 1000) ** -10
    good = base * memory ** (planes if independent else 1) * bond**planes
    if test is None:
        test = test_charge(area, planes)
    tested = ((logic + planes * (dram + join)) / sites + test) / good
    card = 8 * (tested / 0.99 + 0.025253 * area)
    if shared:
        # AccelStack OS.cost_RE. Every attach must succeed on one substrate.
        substrate = 4 * area * 8
        factor = 2.0 if substrate > 900 else (1.75 if substrate > 289 else 1.5)
        card = (8 * (tested + 0.005 * area) + substrate * 0.005 * factor) / 0.99**8
    return Bill(sites, test, good * 0.99, card)


def full_test(site: Layout, area: float | None = None) -> Bill:
    """The bonded stack using the timed 16-port screen at the chosen site area."""
    a = site.area if area is None else area
    return bill(a, site.planes, test=program(site, area=a).dollars)


def parity(five: Layout, six: Layout) -> float:
    """Junction success rate at equal cost with the other inputs unchanged."""
    lo, hi = 0.8, 1.0

    def difference(bond: float) -> float:
        def cost(x: Layout) -> float:
            return bill(x.area, x.planes, bond=bond).card

        return cost(six) - cost(five)

    assert difference(lo) > 0 > difference(hi)
    for _ in range(45):
        mid = (lo + hi) / 2
        if difference(mid) > 0:
            lo = mid
        else:
            hi = mid
    return hi


def expanded(site: Layout, array_um2: float) -> float:
    """Grow the array only, at fixed aspect. Retain the original wider pad strip."""
    gain = max(1.0, math.sqrt(array_um2 / (site.array_x * site.height)))
    x = 4 * (site.array_x * gain + site.strip) + 2 * RIM
    y = 4 * site.height * gain + 2 * RIM
    return x * y / 1e6


def ddr_area(cells: int) -> float:
    """Whole-die 16 Gb DDR5 control with eight stored checks per 128 data bits."""
    return 36e6 * 0.83 * cells / (16 * 2**30 * (136 / 128) * 1.30 * 1.25)


def margins(site: Layout, panels: int, *, wide_test: bool = False) -> dict[str, float]:
    """Price only. No claim that larger dice retain the selected clocks or yield."""
    a, n = site.area, site.planes
    control = expanded(site, ddr_area(site.cells))

    def cost(size: float) -> Bill:
        return full_test(site, size) if wide_test else bill(size, n)

    base = cost(a)
    return {
        "nominal": base.card,
        "joins 95%": bill(a, n, test=base.test, bond=0.95).card,
        "memory loss per plane": bill(a, n, test=base.test, independent=True).card,
        "shared substrate": bill(a, n, test=base.test, shared=True).card,
        "all three": bill(a, n, test=base.test, bond=0.95, independent=True, shared=True).card,
        "DDR5 check": cost(control).card,
        "street 15 um": bill(a, n, test=base.test, street=0.015).card,
        "edge 3 mm": bill(a, n, test=base.test, edge=3).card,
        "edge 5 mm": bill(a, n, test=base.test, edge=5).card,
        "serial memory test": bill(a, n, test=test_charge(a, n, serial=True)).card,
        "repeat test": bill(a, n, test=2 * base.test).card,
        "full controllers": cost(max(a, site.logic(panels) + 5 - 0.625)).card,
        "0.35 SRAM": cost(max(a, site.logic(panels) + 3.93216 * (0.35 - 0.274))).card,
        "tenth extra logic": cost(max(a, site.logic(panels) * 1.1)).card,
    }
