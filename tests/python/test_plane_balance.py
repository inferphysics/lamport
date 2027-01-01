"""Offline checks for the proposed TP8 accelerator. No external weights or GPUs."""

from __future__ import annotations

import importlib
import json
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import yaml
from lamport import machine
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "experiments" / "plane_balance"
PRICES = ROOT / "silicon" / "plane-balance.yaml"


@pytest.fixture
def study(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(ROOT))
    return importlib.import_module("experiments.plane_balance.report")


@pytest.mark.parametrize("planes,tail,groups", [(6, 80, 11027), (5, 64, 11017), (5, 80, 11027)])
def test_page_inventory(study: ModuleType, planes: int, tail: int, groups: int) -> None:
    x = study.Layout(planes, tail)
    # Recount one local Q head group, KV head, pair of FFN branches and output.
    weights = 8192 * (1024 + 256 + 1024 + 3 * 3584)
    cache = 4096 * 32 * 256
    assert (weights + cache) == 134 * 2**20
    assert x.meta(0) * 65536 == (weights + cache) * 80 + 2 * 16064 * 8192
    # BF16 norms, one FP32 scale per group of 64 outputs, KV and input scales,
    # sine and cosine values for the new position of each request.
    assert (
        2 * 8192 * 2 + (1280 + 8192 + 7168 + 8192) // 64 * 4 + 4 * 32 * 4 + 32 * 128 * 2 * 2 < 65536
    )
    assert 2 * 16064 // 64 * 4 + 8192 * 2 < 2 * 65536
    pages = set()
    for layer in range(80):
        for start in range(0, tail, 16):
            batch = [x.append_page(layer, q, start) for q in range(32)]
            assert min(batch) >= 16 * (x.meta(layer) + 1) and max(batch) < 16 * x.meta(layer + 1)
            assert batch == list(range(batch[0], batch[0] + 32))
            assert batch[0] % 16 == 0
            assert all(x.append_page(layer, q, start + 15) == page for q, page in enumerate(batch))
            pages.update(batch)
    assert len(pages) == 80 * 32 * (tail // 16)
    assert x.used == groups and x.used * 100 <= 95 * x.groups
    assert 100 * x.used > 95 * (x.groups - 16 * planes)
    assert x.capacity == x.groups * 2**20 == planes * 16 * 64 * 2 * x.lines * 2048
    with pytest.raises(ValueError):
        x.append_page(79, 31, tail)


def test_decode_every_stripe(study: ModuleType) -> None:
    for x in study.SIX, study.FIVE, study.STUDY:
        # The inverse is independent of the forward division order.
        for stripe in range(x.groups * 16):
            plane, pair, row = x.address(stripe)
            assert 0 <= plane < x.planes and 0 <= pair < 32 and 0 <= row < 2 * x.lines
            assert (
                16 * plane + 32 * x.planes * row + (pair // 16) * 16 * x.planes + pair % 16
                == stripe
            )
        with pytest.raises(ValueError):
            x.address(16 * x.groups)
        assert all(x.address(x.meta(i)) != x.address(2144 * i) for i in range(80))


def test_shared_wordline_constraints(study: ModuleType) -> None:
    seams = importlib.import_module("experiments.plane_balance.seams")
    for domains in [1, 2, 4]:
        x = replace(study.SIX, domains=domains)
        assert study.check_seams(x) == (512, 256 + domains, 4096)
        for phase in range(4):
            strips = set()
            for slot in range(16):
                code = 4 * slot + phase
                for odd in range(2):
                    mat, strip = seams.landing(x, 0, code, odd)
                    assert strip == (mat - 1 + odd) % 64 and strip not in strips
                    strips.add(strip)
            assert len(strips) == 32
    # Separate addresses on neighboring ports would also activate the unwanted
    # half. One shared row address per column is a requirement, including repair.
    a = seams.landing(study.SIX, 0, 0, 0)
    b = seams.landing(study.SIX, 1, 0, 1)
    assert a.mat == b.mat and a.sensor + 1 == b.sensor
    assert seams.landing(study.SIX, 1, 1, 0).sensor == b.sensor


def test_contact_routing_and_wafer_counts(study: ModuleType) -> None:
    for x, left, top, n in [
        (study.SIX, 2010, 3730, 3746),
        (study.FIVE, 30, 11450, 3214),
        (study.STUDY, 1400, 1900, 3402),
    ]:
        c = study.contacts(x)
        assert c.pairs == x.nets and c.per_rail * 4 == 3 * x.nets
        assert c.longest == 14 and c.thermal_fraction >= 0.94
        assert 2 * (c.pairs + c.per_rail) + c.free == x.strip * x.height // 4
        assert x.band >= x.sense and x.cells * x.cell <= x.array_x * x.height * 71 / 83
        assert study.supplies(x) >= 900
        shots = study.fields(x, left, top)
        assert shots.sites == n >= study.bill(x.area, x.planes).sites
        assert shots.partial > 0 and shots.clearance >= 200
    assert study.fields(study.SIX, 2010, 3730, extra_x=102.5).sites < 3740


@pytest.mark.parametrize("n,panels,tail", [(6, 14, 80), (5, 15, 64), (5, 14, 64)])
def test_trace_lifetimes(study: ModuleType, n: int, panels: int, tail: int) -> None:
    site = study.STUDY if (n, panels) == (5, 14) else study.Layout(n, tail)
    w = study.Work(site, panels)
    for head in (True, False):
        for opening in (104, 124):
            candidate = replace(w, opening=opening, rewrite=True)
            assert candidate.refresh_ns + candidate.append_ns < w.exchange
            q = study.audit(candidate, head=head)
            assert q.accesses == (2008 if head else 2145) * 65536 // 16
            assert q.min_age >= 35 and q.free_before_wrap >= 47
            assert q.overlaps and not q.collisions
            assert q.staged == (0 if head else 17)
            delayed = study.audit(candidate, head=head, late=1)
            assert delayed.collisions == delayed.overlaps > 0
    t = study.estimate(w)
    assert t.engine_ms < t.scheduled_ms < 10
    assert t.body_opens == 135
    assert t.max_refresh_ms < 32 and 3 * t.scheduled_ms < 32
    assert study.extra_rows(w, t) <= 3414656
    assert study.ROW_ALLOWANCE > (3414656 + 160 * 512) * 1036 / 1024 * 1.8 / 9.2e6
    # Prove coverage of two complete programs from any phase of the refresh ring.
    assert 2 * 80 * 2 * w.refresh >= w.site.groups


def test_attention_packets_and_commands(study: ModuleType) -> None:
    timeline = importlib.import_module("experiments.plane_balance.timeline")
    check = importlib.import_module("experiments.plane_balance.audit").check_issue
    w = study.Work(study.SIX, 14, rewrite=True)
    for i in (0, 1, 15, 16, 79):
        stream = timeline.Window(w, 2144 * i, side=w.site.meta(i))
        stream.block()
        check(stream)
        assert stream.opens == 135
        ticks = [t for lo, hi, t, _ in stream.reads if hi - lo == 32]
        assert [t - ticks[0] for t in ticks] == sorted(
            192 * j + k for j in range(128) for k in (0, 448)
        )
        assert stream.fills[16] < 0 < stream.fills[17]
        assert stream.reads[0][3] + 44 <= 0


def test_serial_limit_and_barrier_budget(study: ModuleType) -> None:
    w = study.Work(study.SIX, 14, opening=124)
    serial = replace(w, preload=False, pack_writes=False)
    assert study.estimate(serial).scheduled_ms == pytest.approx(10.026053, abs=1e-6)
    assert study.estimate(replace(w, rewrite=True)).scheduled_ms < 10
    assert study.estimate(replace(w, rewrite=True, hop=100)).scheduled_ms > 10
    assert study.estimate(replace(w, opening=104, transfer=34)).scheduled_ms > 10
    assert (
        study.estimate(study.Work(study.FIVE, 15, opening=124, hop=100, rewrite=True)).scheduled_ms
        < 10
    )


def test_heat_balance_and_limits(study: ModuleType) -> None:
    thermal = importlib.import_module("experiments.plane_balance.thermal")
    z = thermal.resistance(np.array([0.0, 1.0, 10.0, 100.0]), 6, 0.82, 0.12, 4)
    assert z[0] == pytest.approx(3.8 + 6 * (0.82 + 0.010 / 0.12))
    assert np.all(np.diff(z) < 0)
    x = study.SIX
    warm = study.screen(x, 14, scale=1, concentrated=True)
    fine = study.screen(x, 14, scale=2, parts=8, concentrated=True)
    assert 0 < warm.average < warm.rise < 68
    assert fine.rise == pytest.approx(warm.rise, abs=0.01)
    assert study.screen(x, 14, contact=0.88, concentrated=True).rise > 68
    assert study.screen(x, 14, overlay=True).rise > 68
    assert fine.cap(17) == 97.82
    assert fine.watts == pytest.approx(x.power(14))
    assert fine.watts < fine.cap(17) < x.power(15)
    assert study.screen(study.FIVE, 15, concentrated=True).rise < 60


def test_reprice_and_rank(study: ModuleType) -> None:
    x, y = study.SIX, study.FIVE
    assert x.logic(14) < x.area < x.logic(15)
    assert y.logic(15) < y.area
    assert study.bill(4.476 * 4.064, 6).card == pytest.approx(128.84, abs=0.005)
    assert study.bill(4.429512 * 4.064, 6, test=0.25).card == pytest.approx(126.52, abs=0.005)
    cross = study.parity(y, x)
    assert 0.95 < cross < 0.995
    assert study.bill(x.area, 6, bond=cross).card == pytest.approx(
        study.bill(y.area, 5, bond=cross).card
    )
    assert study.bill(x.area, 6, bond=0.95).card > study.bill(y.area, 5, bond=0.95).card
    assert study.bill(x.area, 6).card < study.bill(y.area, 5).card
    assert (
        study.bill(x.area, 6, independent=True).card > study.bill(y.area, 5, independent=True).card
    )


def test_repair_groups_and_interleave(study: ModuleType) -> None:
    repair = importlib.import_module("experiments.plane_balance.repair")
    for groups in [64, 65]:
        for failed in range(groups + 1):
            mapping = repair.routes(groups, 1, [failed, failed])
            assert mapping is not None
            assert set(mapping) == set(range(groups + 1)) - {failed}
            for second in range(failed):
                assert repair.routes(groups, 1, [failed, second]) is None
                alt = repair.routes(groups, 2, [failed, second])
                assert alt is not None and len(set(alt)) == groups
                assert not set(alt).intersection([failed, second])
    x = study.STUDY
    assert study.windows(x) == (x.bitlines // 2 - 15, 0)
    assert study.windows(x, 17)[1] > 0
    assert study.windows(x, dummy=0)[1] == 120
    assert study.windows(study.FIVE) == (17137, 0)


def test_repair_price_limit(study: ModuleType) -> None:
    x = study.STUDY
    full = study.triangular_site(spares=32)
    assert full.capacity == x.capacity and full.bitlines == x.bitlines + 512
    assert study.fields(full, 4250, 15825).sites == 3355
    control = study.full_test(full).card
    u = study.crossover(x, control)
    assert 0.0004 < u < 0.0005
    per_mat = (1 + u) / (1 + u + u * u / 2)
    retained = per_mat ** (32 * 4 * 257 * 5)
    package = 8 * x.area * 0.025253
    assert (study.full_test(x).card - package) / retained + package == pytest.approx(control)
    assert study.loss(x, u) == pytest.approx(1 - retained)
    assert study.loss(x, 0) == 0
    assert study.loss(x, 0.0004) < study.margin(x, control) < study.loss(x, 0.0005)


def test_staggered_geometry_and_thermal_limit(study: ModuleType) -> None:
    x = study.STUDY
    assert x.bitlines == 33792 and x.array_x == 1061 and x.height == 1098
    assert x.driver >= 1.416 and x.band >= 1.8
    assert x.cell == pytest.approx(0.030**2 * np.sqrt(3) / 2)
    assert x.bit_pitch == pytest.approx(0.030)
    assert x.logic(14) < x.area and x.area == pytest.approx(19.305120)
    assert x.capacity == 12163481600
    assert study.check_seams(x) == (512, 257, 4096)
    hot = study.screen(x, 14, concentrated=True, scale=4, parts=16, vacant=study.VACANT)
    assert hot.watts == pytest.approx(x.power(14))
    assert 59.6 < hot.rise < 60
    corners = study.screen(x, 14, concentrated=True, scale=4, parts=16)
    assert corners.average == pytest.approx(hot.average)
    assert corners.rise - hot.rise > 0.2
    with pytest.raises(ValueError, match="unused"):
        study.screen(x, 14, vacant=(5, 5))
    assert hot.cap(25) == 96.46
    assert hot.cap(27) < x.power(14)
    assert x.power(14) < hot.cap(25) < x.power(15)


def test_four_plane_cooling(four: ModuleType) -> None:
    x = four.SITE
    hot = four.screen(x, 15, concentrated=True, scale=4, parts=16, vacant=four.EMPTY)
    assert hot.watts == pytest.approx(100.406496)
    assert hot.rise == pytest.approx(54.259094, abs=1e-6)
    assert hot.cap(25) == 111.03
    prices = yaml.safe_load(PRICES.read_text(encoding="utf-8"))
    assert hot.cap(25) == prices["power"]["cap_w"]["value"]
    assert hot.cap(31) < x.power(15) < hot.cap(30)
    with pytest.raises(ValueError, match="panel exceeds"):
        four.screen(replace(x, cell=x.cell / 2), 15)


@pytest.fixture
def four(study: ModuleType) -> ModuleType:
    return importlib.import_module("experiments.plane_balance.four")


def test_four_plane_layout(four: ModuleType, study: ModuleType) -> None:
    x = four.SITE
    assert (x.planes, x.lines, x.physical_lines, x.used, x.groups) == (4, 728, 736, 11017, 11648)
    assert x.used <= x.groups * 95 // 100
    assert (
        x.band >= 1.8 and x.driver >= 1.416 and x.cells * x.cell <= x.array_x * x.height * 71 / 83
    )
    assert (x.array_x, x.height, x.strip) == (960, 1230, 14)
    assert x.area == pytest.approx(19.593792)
    assert x.area > x.logic(15) and x.logic(15) == pytest.approx(18.2306106112)
    assert 546.48 < x.array_x < 1050.624 <= x.height
    assert study.check_seams(x) == (512, 257, 4096)
    pads = study.contacts(x)
    assert pads[:4] == (1084, 813, 511, 14) and pads.thermal_fraction > 0.95
    assert study.supplies(x) == 1008
    shots = study.fields(x, 100, 24100)
    assert shots[:3] == (76, 34, 3347)
    assert shots.clearance > 212 and shots.sites >= four.cost().sites
    assert study.fields(x, 100, 24100, monitor=150).sites < four.cost().sites
    for stripe in range(x.groups * 16):
        p, pair, row = x.address(stripe)
        assert (p, pair, row) == (
            stripe >> 4 & 3,
            (stripe >> 6 & 1) * 16 + stripe % 16,
            stripe >> 7,
        )
    for layer in range(80):
        for k in range(9):
            addr = 48 + 9 * layer + k
            p, pair, row = x.address(x.meta(layer) + k)
            assert (p, pair, row - x.lines) == (
                addr >> 4 & 3,
                (addr >> 6 & 1) * 16 + addr % 16,
                643 + (addr >> 7),
            )


def test_four_plane_timing(four: ModuleType, study: ModuleType) -> None:
    w = four.WORK
    assert w.opening == 132 and four.delay(study.STUDY) == 104
    assert w.rate == 1600 and w.rewrite
    assert w.exchange - w.refresh_ns - w.append_ns == 402
    t = study.estimate(w)
    assert t.body_opens == 135 and t.head_opens == 136
    assert t.max_refresh_ms < 20 and 3 * t.scheduled_ms < 32
    assert 2 * 80 * 2 * w.refresh >= w.site.groups
    assert study.extra_rows(w, t) == 3496576
    assert study.estimate(replace(w, panels=14)).scheduled_ms > 10
    assert study.estimate(replace(w, opening=144)).scheduled_ms < 10
    assert study.estimate(replace(w, opening=152)).scheduled_ms > 10
    assert study.estimate(replace(w, transfer=34)).scheduled_ms > 10
    for head in (False, True):
        q = study.audit(w, head=head)
        assert (q.min_age, q.free_before_wrap, q.staged) == (
            35,
            417 if head else 47,
            0 if head else 17,
        )
        assert q.collisions == 0 < q.overlaps
        assert study.audit(w, head=head, late=1).collisions > 0


def test_four_plane_repair(four: ModuleType) -> None:
    repair = importlib.import_module("experiments.plane_balance.repair")
    x = four.SITE
    for j in range(732):
        rows = repair.wordlines(x, [j])
        assert rows is not None and j not in rows
        assert len(rows) == len(set(rows)) == 728 and max(rows) < 732
        assert repair.wordlines(x, [j, (j + 4) % 732]) is None
    for by_row in (True, False):
        ctrl = replace(x, row_spares=8) if by_row else replace(x, spares=32)
        price = four.cost(ctrl).card
        demand = four.crossover(x, price, rows=by_row, nominal=four.cost().card)
        f = four.margin(x, price, nominal=four.cost().card)
        assert repair.loss(x, demand, rows=by_row) == pytest.approx(f)
        assert f == pytest.approx(0.00530638 if by_row else 0.01563686, abs=1e-8)


def test_longer_rows_at_tester(four: ModuleType, study: ModuleType) -> None:
    run = study.program(four.SITE, opening=four.WORK.opening)
    a, io = run.array, run.interface
    assert a.parts["service"] == 305549496
    assert a.time == 2322106936 and io.time == 186480672 and run.dollars == 0.28
    assert (a.holds, a.sweeps, io.sweeps) == (2, 204, 68)
    assert max(a.longest, io.longest) <= 15000000
    # One plane in one window would fail the refresh deadline. Check whole pairs.
    n = four.SITE.groups
    chunk = (15000000 - 132 * n) // (232 + 140)
    assert chunk < n * 16 // 4 < 2 * chunk
    assert a.parts["read, invert up"] == (n * 16 * (232 + 140) + 4 * 2 * 132 * n) * 8
    assert a.raw == 44 * n * 16 + (512 * 8 + (n - 32) * 2) * 2 * 3
    assert four.cost(paired_ns=232).test == 0.29
    with pytest.raises(ValueError, match="opening"):
        study.program(four.SITE, opening=131)
    with pytest.raises(ValueError, match="refresh"):
        four.cost(study.triangular_site(3, pitch=0.027))


def test_process_prices(four: ModuleType, study: ModuleType) -> None:
    assert four.WAFER == 7110 and pytest.approx(1 / 12) == four.D0
    assert pytest.approx(0.969 + 4 / 11 * 0.006) == four.GLOBAL
    assert 7203 < four.equal_price(113.60) < 7204
    for target in (113.60, 117.305448):
        assert four.cost(wafer=four.equal_price(target)).card == pytest.approx(target)
    assert four.cost(wafer=four.WAFER * 1.02).card > 113.60
    assert four.cost(global_yield=0.975).card < four.cost().card
    assert four.cost(independent=True).card > 128
    assert four.cost(
        study.STUDY, wafer=5992, defect=0.08, global_yield=0.975
    ).card == pytest.approx(study.full_test(study.STUDY).card)


def test_machine_and_saved_score(study: ModuleType, four: ModuleType) -> None:
    prices = load_silicon(PRICES)
    d = json.loads((STUDY / "sizing.json").read_text(encoding="utf-8"))
    assert machine.check(STUDY / "machine.yaml").ok
    assert d["grid_size"] == 8 and not d["warnings"]
    assert d["prices_sha256"] == prices.sha256
    x = four.SITE
    w = four.WORK
    assert prices.fixed_mm2 == pytest.approx(x.fixed)
    assert prices.power_cap_w == study.screen(
        x, 15, concentrated=True, scale=4, parts=16, vacant=four.EMPTY
    ).cap(25)
    assert prices.static_w == pytest.approx(x.static)
    raw = yaml.safe_load(PRICES.read_text(encoding="utf-8"))
    wb = raw["wafer_bonded"]
    assert wb["layer_per_area"]["value"] * x.area * x.planes == pytest.approx(x.capacity)
    assert wb["dram_wafer_price"]["value"] == four.WAFER
    assert wb["defect_density_per_cm2"]["value"] == four.D0
    assert wb["dram_wafer_yield"]["value"] == four.GLOBAL
    assert wb["max_layers"]["value"] == x.planes
    device = machine.load(STUDY / "machine.yaml").data["device"]
    assert next(p for p in device["paths"] if p["id"] == "stack")["latency_ns"] == w.opening
    invoice = four.cost()
    assert wb["test_price"]["value"] == invoice.test
    # Include attachment exactly once, also in the displayed worked example.
    invoice_text = (STUDY / "README.md").read_text(encoding="utf-8").split("## Card bill", 1)[1]
    assert f"  = {invoice.good:.8f}\n" in invoice_text
    assert f"= {invoice.card:.6f} USD" in invoice_text
    assert invoice.card == pytest.approx(112.62, abs=0.005)
    best = d["results"][0]["best"]
    assert not best["excluded"] and best["values"] == [8, 122880e9]
    assert best["cost"] == pytest.approx(invoice.card)
    t = study.estimate(w)
    assert best["tpot_s"] * 1000 == pytest.approx(t.engine_ms)
    assert t.scheduled_ms == pytest.approx(9.852313, abs=1e-6)
    score = importlib.import_module("experiments.hackathon.score")
    assert score.chip(STUDY / "sizing.json", PRICES) == 0


def test_wordline_replacement(study: ModuleType) -> None:
    repair = importlib.import_module("experiments.plane_balance.repair")
    x = study.STUDY
    assert x.physical_lines == 588 and x.row_spares == 4
    larger = replace(x, row_spares=8)
    for j in range(x.lines + x.row_spares):
        mapping = repair.wordlines(x, [j])
        assert mapping is not None and len(mapping) == len(set(mapping)) == 580
        assert j not in mapping and max(mapping) < 584
        for logical, actual in enumerate(mapping):
            assert actual == (580 + logical % 4 if j // 4 == logical // 4 else logical)
        # Multiple faults in one quartet need just one replacement.
        assert mapping == repair.wordlines(x, [j, j ^ 3])
        other = (j + 4) % 584
        assert repair.wordlines(x, [j, other]) is None
        alt = repair.wordlines(larger, [j, other])
        assert alt is not None and not {j, other}.intersection(alt)
    with pytest.raises(ValueError, match="outside"):
        repair.wordlines(x, [584])
    ref = study.full_test(larger).card
    assert study.fields(larger, 1400, 1900).sites >= study.full_test(larger).sites
    u = study.crossover(x, ref, rows=True)
    assert 0.0015 < u < 0.0016
    per_strip = (1 + u) / (1 + u + u * u / 2)
    assert 1 - per_strip**5140 == pytest.approx(study.margin(x, ref))


def test_broadcast_and_controls(study: ModuleType) -> None:
    x = study.STUDY
    c = study.contacts(x)
    assert (x.nets, x.strip, c.free, c.per_rail) == (1088, 14, 35, 816)
    assert study.supplies(x) == 975
    # The test policy and physical change can be priced independently.
    previous = replace(x, common=False, row_spares=8)
    assert previous.nets == 1196 and previous.strip == 16
    assert previous.capacity == x.capacity
    assert study.bill(previous.area, 5).card == pytest.approx(119.24, abs=0.005)
    assert study.full_test(previous).card == pytest.approx(118.19, abs=0.005)
    assert study.full_test(x).card < study.full_test(replace(x, common=False)).card
    assert study.bill(x.area, 5).card > study.full_test(previous).card


def test_full_width_screen(study: ModuleType) -> None:
    factory = importlib.import_module("experiments.plane_balance.factory")
    x = study.STUDY
    run = study.program(x)
    a, link = run.array, run.interface
    assert (a.holds, a.sweeps, link.holds, link.sweeps) == (2, 168, 0, 85)
    assert max(a.longest, link.longest) <= 15_000_000
    assert a.row_hits == 16 * x.groups * 16
    assert a.raw == 44 * x.groups * 16 + (640 * 8 + 11560 * 2) * 2 * 3
    assert link.raw == x.planes * (4 * 16 * 1036 + 4)
    assert a.time == sum(a.parts.values()) == 2_055_981_280
    assert link.time == sum(link.parts.values()) == 195_671_160
    assert run.array_charged == pytest.approx(a.time / 1e9)
    assert run.interface_charged == pytest.approx(run.logic * 0.09)
    assert run.dollars == 0.26
    assert study.program(x, paired_ns=148).dollars == 0.26
    assert study.program(x, paired_ns=150).dollars == 0.27
    cold = study.program(x, paired_ns=204)
    assert cold.dollars == 0.28 and cold.array.sweeps > a.sweeps
    assert study.program(x, rate_mb_s=128).interface.sweeps > link.sweeps
    with pytest.raises(ValueError, match="transfer"):
        study.program(x, paired_ns=98)
    stripes = set()
    for plane, stripe, masks in factory.probes(x):
        assert x.address(stripe)[0] == plane and stripe not in stripes
        stripes.add(stripe)
        assert set(masks[:2]) == {0xAAAA, 0x5555}
        assert len(masks) == (8 if x.address(stripe)[2] in (0, 579, 580, 1159) else 2)
    assert len(stripes) == 11560 + 640 and len({s // 16 for s in stripes}) == 11600
    assert study.spot_coverage(x) == (640 * 240 * 2 + 11560 * 128 * 2, 1, 4)
