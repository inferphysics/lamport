"""Print the cost and feasibility checks for the plane partition."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations

from experiments.plane_balance.audit import audit
from experiments.plane_balance.economics import bill, ddr_area, full_test, margins, parity
from experiments.plane_balance.factory import program, spot_coverage
from experiments.plane_balance.layout import (
    LAYERS,
    PRIOR_SENSE,
    ROW_ALLOWANCE,
    Layout,
    triangular_site,
)
from experiments.plane_balance.packing import contacts, fields, supplies
from experiments.plane_balance.repair import crossover, loss, margin, windows
from experiments.plane_balance.seams import check_seams
from experiments.plane_balance.thermal import screen
from experiments.plane_balance.timeline import Estimate, Work, estimate

SIX = Layout(6)
FIVE = Layout(5, 64)
STUDY = triangular_site()
VACANT = (5, 10)


def extra_rows(w: Work, timing: Estimate) -> int:
    """Refresh and unconsumed bank rows above the data-stream energy term."""
    # Each group opens 32 banks on each of 16 ports. A full stripe uses
    # 32 bank rows. Each of 32 embedding lookups needs just two 4 KiB
    # pages (debit only two bank rows for a conservative energy allowance).
    refresh = 2 * LAYERS * w.refresh
    opens = LAYERS * (timing.body_opens + 2) + timing.head_opens + 34
    used = (2147 * LAYERS + 2008 + 2) * 32 + 2 * 32
    if w.rewrite:
        opens += 2 * LAYERS
    return (refresh + opens) * 512 - used


def pricing() -> None:
    print("planes append rows/half area logic14 priced-area card")
    for x in [Layout(4), FIVE, Layout(5), SIX, Layout(7), Layout(8)]:
        a = max(x.area, x.logic(14))
        print(
            x.planes,
            x.append,
            x.lines,
            f"{x.area:.6f} {x.logic(14):.6f} {a:.6f}",
            f"{bill(a, x.planes).card:.3f}",
        )
    print("Six-plane ablations, USD/card")
    for name, a, test in [
        ("#455", 4.476 * 4.064, 0.36),
        ("#474", 4.429512 * 4.064, 0.25),
        ("#474 with $0.36 test", 4.429512 * 4.064, 0.36),
        ("side stripes, old width", 4.476 * 4.040, None),
        ("side stripes, narrower contacts", Layout(6, domains=4, sense=PRIOR_SENSE).area, None),
        ("also share boundaries", Layout(6, sense=PRIOR_SENSE).area, None),
        ("2 um budget, no sharing", Layout(6, domains=4).area, None),
        ("2 um budget, shared", SIX.area, None),
    ]:
        print(name, f"{a:.6f} {bill(a, 6, test=test).card:.4f}")
    for x in [FIVE, Layout(5)]:
        print("parity, five-plane append", x.append, f"{parity(x, SIX):.8f}")
    print("USD/card, six @14, five @15 (64 and 80 appended positions)")
    options = [margins(SIX, 14), margins(FIVE, 15), margins(Layout(5), 15)]
    for key in options[0]:
        print(key, *(f"{x[key]:.2f}" for x in options))
    for size in [10.0, 12.5, 15.0]:
        print("cut", size, "um, depth limit", (size - 6 * 0.2 - 2 * 0.3) * 10, "um")
    for gap in (0, 102.5, 150, 200):
        print("monitor", gap, fields(SIX, 2010, 3730, monitor=gap))
    print("both axes", fields(SIX, 2010, 3730, extra_x=102.5))


def factory() -> None:
    wide = triangular_site(common=False, row_spares=8)
    print("separate bus, eight and sixteen ports", bill(wide.area, wide.planes), full_test(wide))
    print("common bus, eight and sixteen ports", bill(STUDY.area, STUDY.planes), full_test(STUDY))
    rows = replace(STUDY, row_spares=8)
    separate = replace(STUDY, common=False)
    print("4 row spares, separate commands", full_test(separate))
    print("8 row spares, common commands", full_test(rows), fields(rows, 1400, 1900))
    print("ns", program(STUDY))
    print("fault cases, mask separation", spot_coverage(STUDY))
    for hit, rate in [
        (140, 512),
        (148, 512),
        (150, 512),
        (160, 512),
        (204, 512),
        (140, 256),
        (140, 128),
    ]:
        s = program(STUDY, paired_ns=hit, rate_mb_s=rate)
        print(
            "paired ns, MB/s, raw times, test, card",
            hit,
            rate,
            s.array.time,
            s.interface.time,
            s.dollars,
            bill(STUDY.area, STUDY.planes, test=s.dollars).card,
        )


def sweep() -> None:
    print("Staggered pitches. Price screens only. Area is max(memory, logic).")
    print("planes, append, spares, bands, pitch, array, logic, card")
    for case in [
        *(triangular_site(i) for i in range(4, 9)),
        triangular_site(append=80),
        triangular_site(spares=32),
        triangular_site(sense=2),
        triangular_site(sense=2, spares=32),
        replace(STUDY, domains=4),
        replace(STUDY, target=0.83),
        *(triangular_site(pitch=p / 1000) for p in [30.25, 30.5, 31, 32]),
    ]:
        quote = full_test(case, max(case.area, case.logic(14)))
        print(
            case.planes,
            case.append,
            case.spares,
            case.sense,
            f"{1000 * case.bit_pitch:.3f} {case.area:.6f} {case.logic(14):.6f} {quote.card:.4f}",
        )
    for key, value in margins(STUDY, 14, wide_test=True).items():
        print(key, f"{value:.3f}")
    print(
        "locality checks, 16, 17, no dummies",
        windows(STUDY),
        windows(STUDY, 17),
        windows(STUDY, dummy=0),
    )
    control = triangular_site(spares=32)
    print("32-column control", control.dimensions_mm, fields(control, 4250, 15825))
    larger = full_test(control).card
    prior_rows = full_test(replace(STUDY, row_spares=8)).card
    for ref in [
        larger,
        prior_rows,
        full_test(triangular_site(common=False, row_spares=8)).card,
        121.80,
        bill(SIX.area, 6).card,
    ]:
        limit = margin(STUDY, ref)
        print(
            "price, loss at parity, per-plane limit",
            ref,
            limit,
            1 - (1 - limit) ** (1 / STUDY.planes),
        )
    print("one vs two groups, faults/mat at parity", crossover(STUDY, larger))
    print("one vs two quartets, faults/strip at parity", crossover(STUDY, prior_rows, rows=True))
    for u in (0.001, 0.002):
        print("row bundle rate and loss", u, loss(STUDY, u, rows=True))
    for rate in [0.0001, 0.0004, 0.0005, 0.001]:
        print("rate and relative loss", rate, loss(STUDY, rate))
    for gap in (0, 102.5, 150, 200):
        print("monitor", gap, fields(STUDY, 1400, 1900, monitor=gap))
    print("both axes", fields(STUDY, 1400, 1900, extra_x=102.5))


def evaluate(w: Work, x0: int, y0: int, inlet: float) -> None:
    site, p = w.site, w.panels
    print("layout", site.planes, "planes", p, "panels")
    print("stripes, groups used, total", site.meta(LAYERS) + 2, site.used, site.groups)
    print("height, strip, die, logic", site.height, site.strip, site.dimensions_mm, site.logic(p))
    print("sense, driver", site.band, site.driver)
    print(
        "cell fill, DDR5 area ratio",
        site.cells * site.cell / (site.array_x * site.height),
        ddr_area(site.cells) / (site.array_x * site.height),
    )
    print("seams", check_seams(site))
    print("bonds, supplies", contacts(site), supplies(site))
    print(
        "wafer",
        fields(site, x0, y0),
        full_test(site) if site == STUDY else bill(site.area, site.planes),
    )
    baseline = estimate(w)
    print(baseline)
    for head in (False, True):
        print(
            "head" if head else "decoder",
            audit(w, head=head),
            "late",
            audit(w, head=head, late=1).collisions,
        )
    print("engine and explicit TPOT, ms")
    for variant in [
        replace(w, preload=False, pack_writes=False),
        replace(w, preload=False, pack_writes=False, opening=124),
        replace(w, rewrite=True),
        replace(w, hop=100),
        replace(w, hop=150),
        replace(w, transfer=34),
        replace(w, opening=124, rewrite=True),
        replace(w, opening=124, rewrite=True, refresh=48),
        replace(w, opening=124, rewrite=True, hop=100),
    ]:
        t = estimate(variant)
        print(
            variant.opening,
            variant.hop,
            variant.transfer,
            variant.refresh,
            "stage" if variant.preload else "serial",
            "RMW" if variant.rewrite else "init",
            f"{t.engine_ms:.6f} {t.scheduled_ms:.6f}",
        )
    rows = extra_rows(w, baseline)
    extra = (
        8 * (2.048 * 0.88 - 1.6 * 0.77)
        + 6 * rows * 1036 / 1024 / 1e6 / baseline.scheduled_ms
        - ROW_ALLOWANCE
    )
    print("extra rows", rows, "stress increment", extra)
    print("inlet", inlet, "C. W, average C, peak C, scaled W")
    gaps = None
    if site == STUDY:
        gaps = VACANT[: 16 - p]
        trials = sorted(
            (round(screen(site, p, concentrated=True, vacant=v).rise + inlet, 6), v)
            for v in combinations(range(16), 16 - p)
        )
        print("layouts, coldest two, warmest", len(trials), trials[:2], trials[-1])
        print("corner control", screen(site, p, scale=4, parts=16, concentrated=True))
    for name, case in [
        ("distributed", screen(site, p, vacant=gaps, scale=2, parts=8)),
        ("panels x1", screen(site, p, vacant=gaps, concentrated=True)),
        ("panels x2", screen(site, p, vacant=gaps, concentrated=True, scale=2, parts=8)),
        ("panels x4", screen(site, p, vacant=gaps, concentrated=True, scale=4, parts=16)),
        ("overlay", screen(site, p, vacant=gaps, scale=2, parts=8, overlay=True)),
        (
            "contact",
            screen(site, p, vacant=gaps, scale=2, parts=8, concentrated=True, contact=0.88),
        ),
        ("k=100", screen(site, p, vacant=gaps, scale=2, parts=8, concentrated=True, k=0.1)),
        (
            "all memory",
            screen(site, p, vacant=gaps, scale=2, parts=8, concentrated=True, fraction=1),
        ),
        (
            "all logic",
            screen(site, p, vacant=gaps, scale=2, parts=8, concentrated=True, fraction=0),
        ),
        ("stress", screen(site, p, vacant=gaps, scale=2, parts=8, concentrated=True, extra=extra)),
    ]:
        print(
            name,
            f"{case.watts:.6f} {case.average + inlet:.4f} {case.rise + inlet:.4f} "
            f"{case.cap(inlet):.2f}",
        )


if __name__ == "__main__":
    factory()
    sweep()
    evaluate(Work(STUDY, 14), 1400, 1900, 25)
    evaluate(Work(STUDY, 15), 1400, 1900, 25)
    print("Earlier geometry controls")
    pricing()
    evaluate(Work(SIX, 14), 2010, 3730, 17)
    evaluate(Work(FIVE, 15), 30, 11450, 25)
