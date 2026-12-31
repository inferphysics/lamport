"""Follow a 27 nm pitch through packing, service, test time and cost.

The 30 nm comparison and original sensitivity grid are in report.py.
USD, um, ns unless noted. No fit to a target score.
"""

from __future__ import annotations

import math
from dataclasses import replace

from experiments.plane_balance.audit import audit
from experiments.plane_balance.economics import Bill, bill, ddr_area, expanded
from experiments.plane_balance.factory import program, spot_coverage
from experiments.plane_balance.layout import ROW_ALLOWANCE, Layout, triangular_site
from experiments.plane_balance.packing import contacts, fields, supplies
from experiments.plane_balance.repair import crossover, margin
from experiments.plane_balance.report import extra_rows
from experiments.plane_balance.seams import check_seams
from experiments.plane_balance.thermal import screen
from experiments.plane_balance.timeline import Work, estimate

SITE = triangular_site(4, pitch=0.027)
BASE = triangular_site()
PANELS = 15
EMPTY = (5,)
# Interpolate between the nearest entries supplying each input. See silicon file.
WAFER = (2 * 5992 + 9346) / 3
D0 = (2 * 0.08 + 0.09) / 3
GLOBAL = (7 * 0.969 + 4 * 0.975) / 11


def delay(x: Layout) -> int:
    """A distributed-line sensitivity with the old timing as a floor."""
    ratio = (x.physical_lines * x.cell / x.bit_pitch) / (
        BASE.physical_lines * BASE.cell / BASE.bit_pitch
    )
    return 4 + 2 * math.ceil(50 * max(1.0, ratio**2) - 1e-10)


WORK = Work(SITE, PANELS, opening=delay(SITE), rewrite=True)


def cost(
    x: Layout = SITE,
    *,
    wafer: float = WAFER,
    defect: float = D0,
    global_yield: float = GLOBAL,
    bond: float = 0.995,
    edge: float = 2,
    street: float = 0.0125,
    independent: bool = False,
    shared: bool = False,
    paired_ns: int = 140,
    rate: int = 512,
    repeat: int = 1,
    min_area: float = 0.0,
    panels: int = PANELS,
) -> Bill:
    """Recompute area, array timing, test time and price together."""
    area = max(x.area, x.logic(panels), min_area)
    test = program(x, area=area, opening=delay(x), paired_ns=paired_ns, rate_mb_s=rate)
    return bill(
        area,
        x.planes,
        test=test.dollars * repeat,
        dram=wafer,
        defect=defect,
        global_yield=global_yield,
        bond=bond,
        independent=independent,
        shared=shared,
        edge=edge,
        street=street,
    )


def equal_price(target: float) -> float:
    """Invert the linear dependence on the per-plane wafer bill."""
    b = cost()
    return WAFER + (target - b.card) * b.good * b.sites / (8 * SITE.planes)


def cases() -> dict[str, Bill]:
    """One change per entry unless combined explicitly."""
    # Compare other coordinates with the same anchors, holding defect costs fixed.
    return {
        "nominal": cost(),
        "10 nm bill only": cost(wafer=5992),
        "7 nm bill only": cost(wafer=9346),
        "log prices": cost(wafer=(5992**2 * 9346) ** (1 / 3)),
        "log F": cost(wafer=5992 + 3354 * math.log(10 / 9) / math.log(10 / 7)),
        "wafer +1%": cost(wafer=1.01 * WAFER),
        "wafer +2%": cost(wafer=1.02 * WAFER),
        "wafer +10%": cost(wafer=1.10 * WAFER),
        "old global yield": cost(global_yield=0.975),
        "double D0": cost(defect=2 * D0),
        "95% joins": cost(bond=0.95),
        "memory by plane": cost(independent=True),
        "one substrate": cost(shared=True),
        "all three": cost(bond=0.95, independent=True, shared=True),
        "street 15 um": cost(street=0.015),
        "edge 3 mm": cost(edge=3),
        "edge 5 mm": cost(edge=5),
        "repeat test": cost(repeat=2),
        "no reuse": cost(paired_ns=232),
        "128 MB/s": cost(rate=128),
        "96 MB/s": cost(rate=96),
        "174 ns paired": cost(paired_ns=174),
        "176 ns paired": cost(paired_ns=176),
        "80 appends": cost(triangular_site(4, pitch=0.027, append=80)),
        "two row spares": cost(replace(SITE, row_spares=8)),
        "two column spares": cost(replace(SITE, spares=32)),
        "sense 2 um": cost(replace(SITE, sense=2.0)),
        "83% local": cost(replace(SITE, target=0.83)),
        "27.1 nm": cost(triangular_site(4, pitch=0.0271)),
        "27.5 nm": cost(triangular_site(4, pitch=0.0275)),
        "DDR area": cost(min_area=expanded(SITE, ddr_area(SITE.cells))),
        "controllers": cost(min_area=SITE.logic(PANELS) + 5 - 0.625),
        "logic +10%": cost(min_area=SITE.logic(PANELS) * 1.1),
    }


def price_report() -> None:
    print("nominal geometry", SITE)
    print("array", SITE.array_x, SITE.height, "sense", SITE.band, "driver", SITE.driver)
    print("usage", SITE.used, SITE.groups, SITE.capacity)
    print("seal included", SITE.dimensions_mm, SITE.area, "logic", SITE.logic(PANELS))
    print(
        "contacts, external supplies, seam checks",
        contacts(SITE),
        supplies(SITE),
        check_seams(SITE),
    )
    for shot in (
        fields(SITE, 100, 24100),
        fields(SITE, 100, 24100, monitor=150),
        fields(SITE, 100, 24100, extra_x=102.5),
    ):
        print("fields", shot)
    print("factory", program(SITE, opening=WORK.opening))
    print("masked probe coverage", spot_coverage(SITE))
    print("pitch, planes, memory, logic, opening, tester, card")
    for pitch in (0.03, 0.027):
        for n in (3, 4, 5, 6):
            x = triangular_site(n, pitch=pitch)
            print(pitch, n, x.area, x.logic(PANELS), delay(x), end=" ")
            try:
                b = (
                    cost(x, wafer=5992, defect=0.08, global_yield=0.975)
                    if pitch == 0.03
                    else cost(x)
                )
            except ValueError as exc:
                if n != 3 or "refresh" not in str(exc):
                    raise
                print(str(exc))
            else:
                print(b.test, f"{b.card:.6f}")
    for label, result in cases().items():
        print(label, result)
    for rows in (False, True):
        ctrl = replace(SITE, row_spares=8) if rows else replace(SITE, spares=32)
        price = cost(ctrl).card
        print(
            "rows" if rows else "columns",
            margin(SITE, price, nominal=cost().card),
            crossover(SITE, price, rows=rows, nominal=cost().card),
        )
    for target in (113.60, 117.305448):
        print("parity with", target, "at", equal_price(target))


def timing_report() -> None:
    baseline = estimate(WORK)
    for p in range(12, 17):
        w = replace(WORK, panels=p)
        print("panels", p, estimate(w))
    for change in [
        replace(WORK, opening=104),
        replace(WORK, opening=136),
        replace(WORK, opening=144),
        replace(WORK, opening=152),
        replace(WORK, refresh=48),
        replace(WORK, hop=100),
        replace(WORK, transfer=34),
        replace(WORK, transfer=36),
        replace(WORK, preload=False),
        replace(WORK, pack_writes=False),
        replace(WORK, opening=144, hop=100, transfer=34),
    ]:
        print(
            "open, refresh, hop, transfer, preload, packed, engine, scheduled",
            change.opening,
            change.refresh,
            change.hop,
            change.transfer,
            change.preload,
            change.pack_writes,
            *estimate(change)[:2],
        )
    for head in (False, True):
        print(
            "head" if head else "decoder",
            audit(WORK, head=head),
            "shifted by 1 ns",
            audit(WORK, head=head, late=1).collisions,
        )
    rows = extra_rows(WORK, baseline)
    extra = (
        8 * (2.048 * 0.88 - 1.6 * 0.77)
        + 6 * rows * 1036 / 1024 / 1e6 / baseline.scheduled_ms
        - ROW_ALLOWANCE
    )
    print("extra rows, stress W", rows, extra)
    print(
        "coarse winner",
        min((screen(SITE, PANELS, vacant=(i,), concentrated=True).rise, i) for i in range(16)),
    )
    for n in (1, 2, 4):
        h = screen(SITE, PANELS, vacant=EMPTY, concentrated=True, scale=n, parts=4 * n)
        print("grid", n, h, h.cap(25))
    for label, heat in (
        ("corner", screen(SITE, PANELS, vacant=(0,), concentrated=True, scale=2, parts=8)),
        ("spread", screen(SITE, PANELS, vacant=EMPTY, scale=2, parts=8)),
        ("overlay", screen(SITE, PANELS, vacant=EMPTY, overlay=True, scale=2, parts=8)),
        (
            "contact",
            screen(SITE, PANELS, vacant=EMPTY, concentrated=True, contact=0.88, scale=2, parts=8),
        ),
        ("bulk", screen(SITE, PANELS, vacant=EMPTY, concentrated=True, k=0.1, scale=2, parts=8)),
        (
            "stress",
            screen(SITE, PANELS, vacant=EMPTY, concentrated=True, extra=extra, scale=2, parts=8),
        ),
        (
            "stress+contact+bulk",
            screen(
                SITE,
                PANELS,
                vacant=EMPTY,
                concentrated=True,
                contact=0.88,
                k=0.1,
                extra=extra,
                scale=2,
                parts=8,
            ),
        ),
    ):
        print(label, f"{heat.rise + 25:.4f}")


if __name__ == "__main__":
    price_report()
    timing_report()
