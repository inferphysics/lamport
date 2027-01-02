"""Independent checks of the parallel-ring card and the stock engine grid."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import runpy
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments/parallel_ring"
PRICE = HERE / "prices.yaml"
RING = runpy.run_path(str(HERE / "ring.py"))
CASE = RING["Design"]
AREA = 5.736**2
CAPACITY = 4 * 1024 * 1452 * 2048
PEAK = 14 * 32 * 64 * 2 * 2e9


def search(m: dict[str, Any], context: int = 4096) -> dict[str, Any] | None:
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    engine = _core.CostModel.from_machine_json(model, json.dumps(m))
    req = json.dumps(dict(weight_format="fp8", kv_format="fp8", compute_format="fp8"))
    state = json.dumps({"contexts": [float(context)] * 32})
    result: dict[str, Any] | None = json.loads(
        engine.search(req, state, m["device_count"], [1], "engine")
    )["best"]
    return result


def test_banks_and_pad_fields() -> None:
    # Each port has 64 pairs of banks on each plane. The same route
    # must work for the 32-pair and interleaved 16-pair alternatives.
    bank = 1452 * 2048 * 8 * 0.83 * 1e6 / (0.59 * 2**30)
    assert bank <= 177.7 * 175.6 and 32 * 177.7 <= 5688
    assert 32 * 175.6 + 2 * 30 + 8 <= 5688
    assert 4 * (36 * 13 + 2) * 3 <= 5688
    assert 10 * 3 == 30 and (10 - 2) * 36 * 4 == 1024 + 4 * 32
    locate = RING["locate"]
    expected = set(itertools.product(range(4), range(2), range(8), range(32)))
    for span in (16, 32):
        coords = [locate(p, s, span) for p in range(8) for s in range(256)]
        assert {row for row, *_ in coords} == {0}
        assert {x[1:] for x in coords} == expected and len(coords) == len(expected)
        assert all(
            locate(p, s + 1451 * 256, span) == (1451, *coords[p * 256 + s][1:])
            for p in range(8)
            for s in range(256)
        )
        for first in range(0, 256, span):
            group = {locate(p, s, span) for p in range(8) for s in range(first, first + span)}
            assert len({x[1] for x in group}) == 1
            if span == 16:
                other = {
                    locate(p, s, span)
                    for p in range(8)
                    for s in range(first + span, first + 2 * span)
                }
                assert not {x[1] for x in group}.intersection(x[1] for x in other)
                group.update(other)
            assert len(group) * 2 == 512


def test_page_layout() -> None:
    # Demand complete 4 KiB pages and complete eight-port stripes.
    rows = 1452 * 95 // 100
    assert rows == 1379 and RING["ROWS"] * 256 * 8 * 4096 == CAPACITY
    shapes = [(8192, 1280), (1024, 8192), (8192, 7168), (3584, 8192)]
    weights = sum(a * b for a, b in shapes)
    factors = sum(math.ceil(a / 128) * math.ceil(b / 128) for a, b in shapes)
    assert weights == 26112 * 4096 and factors == 6528
    meta = 2 * 8192 * 2 + 32 * 128 * 2 * 2 + 4 * factors + 32 * 2 * 4
    assert math.ceil(meta / 4096) == RING["META"] == 19
    cache = 32 * 4096 * 2 * 128
    count = weights // 4096 + cache // 4096 + 19
    assert count == RING["PAGES"] == 34323
    assert math.ceil(count / 8) == RING["STRIPES"] == 4291
    # Each head wave fetches all 64 columns of the final panel,
    # even though the last 32 logits in each shard are discarded.
    table = math.ceil(128256 / (8 * 64)) * 64
    assert table == 16064 and table * 8192 == RING["TABLE"] * 8 * 4096
    assert math.ceil((2 * 126 * 64 * 4 + 16384) / (8 * 4096)) == 3
    append = 80 * 32 * 80 * 2 * 128
    assert append == 1600 * 8 * 4096
    assert rows * 256 - 80 * 4291 - 2 * 4016 - 3 - 1600 == 109
    # Scratch use by phase. Keep the current KV and all layer metadata
    # live even when they could be released before the reductions.
    shared = 48 * 8 + 2 + 16 + 20 + 19
    peaks = [
        128 + 128 + 56 + 56,  # dense
        128 + 16 + 16 + 4 + 16 + 32 + 4,  # attention
        3 * 128 + 32,  # reduction
        128 + 56 + 8 * 28,  # head
    ]
    assert shared + max(peaks) == 857 <= 1152 * 95 // 100


def test_dense_waves_and_cache() -> None:
    c = CASE()
    body = RING["layer"](c)
    assert sum(p.pages for p in body) == 34323
    for name, k, waves in [
        ("qkv", 128, [10] * 2),
        ("out", 16, [13] * 8 + [12] * 2),
        ("gate", 128, [14] * 8),
        ("down", 56, [13] * 8 + [12] * 2),
        ("logits", 128, [14] * 17 + [13]),
    ]:
        packets = (
            RING["dense"](c, name, 8192, 16064)
            if name == "logits"
            else [p for p in body if p.name == name]
        )
        assert [p.pages for p in packets] == [v for v in waves for _ in range(k)]
        assert [i for i, p in enumerate(packets, 1) if p.drain] == [
            k * i for i in range(1, len(waves) + 1)
        ]
        assert all(p.hold == 32 and p.pages * 4096 <= 1792 * p.hold for p in packets)
        if name == "logits":
            assert sum(p.pages for p in packets) == 4016 * 8
            assert [p.exchange for p in packets if p.exchange] == [
                7 * (100 + math.ceil(2048 * w / 115.2)) + 128 for w in waves
            ]
    kv = [p for p in body if p.name == "kv"]
    assert len(kv) == 135
    assert [p.pages for p in kv] == [32] * 2 + [64] * 126 + [32] * 2 + [0] * 5
    # Independent time and bandwidth limits of the four stages.
    assert c.tick >= 8 + (256 + 70) / 2
    assert c.tick >= 8192 * 8 / 480 + 48
    assert max(128, 8192 * 2 / 240) + 39 + 32 <= c.tick
    assert 2 * 16 * 64 == 2048
    assert 2048 + 2048 + 6144 == 10240
    assert len(kv) == 128 + 4 + 3
    assert c.norm > 2 * 32 * 8192 / 960
    assert 230.4 / 2 * 6 < 960
    assert kv[-1].drain > 128 * 32 * 8 / 240 + 39
    assert max(20480 * 4, 14336 * 5) / 960 < 192
    assert 13 * 32 * 64 * 6 / 144 <= 4096


@pytest.mark.parametrize(("span", "advance", "burst"), [(32, 0, 16), (16, 80, 18)])
def test_no_early_read_or_slot_reuse(span: int, advance: int, burst: int) -> None:
    c = CASE(span=span, advance=advance, burst=burst)
    phases = {4291 * i % span for i in range(80)}
    assert len(phases) == span
    layers = RING["layer"](c)
    head = RING["dense"](c, "logits", 8192, 16064)
    for final, phase in [*((False, p) for p in phases), (True, 4291 * 80 % span)]:
        steps = head if final else layers
        trace = RING["stream"](c, phase, steps)
        assert len(trace.writes) == (4016 if final else 4291)
        last_read = [0] * len(trace.writes)
        barrier = {0: 0}
        time = offset = stall = 0
        for req, start in zip(steps, trace.reads, strict=True):
            first = offset // 8
            offset += req.pages
            last = (offset - 1) // 8
            if req.pages:
                assert start == max(time, trace.writes[last] + burst + 2 + 16)
                for s in range(first, last + 1):
                    assert trace.writes[s] + burst + 2 + 16 <= start
                    last_read[s] = start + req.hold
            else:
                assert start == time
            stall += start - time
            time = start + req.hold + req.drain
            if req.exchange:
                barrier[last + 1] = time + (req.exchange if final else 3700)
                assert req.exchange >= barrier[last + 1] - time
            time += req.exchange + req.after
        assert time == trace.elapsed and stall == trace.stalls
        assert offset == (32128 if final else 34323)
        assert len(barrier) == (19 if final else 3)
        # Rebuild the schedule from physical pages and independently
        # reconstructed last uses. Multi-page packets may share a stripe.
        finish = gate = 0
        for i, start in enumerate(trace.writes):
            credit = last_read[i - 48] + 2 if i >= 48 else 0
            assert start >= max(credit, finish)
            here = RING["locate"](0, phase + i, span)
            cold = i in barrier or here[:2] != RING["locate"](0, phase + i - 1, span)[:2]
            assert cold == (i in trace.opens)
            if cold:
                opened = trace.opens[i]
                assert opened == max(credit, finish - advance, barrier.get(i, 0), gate)
                gate = opened + 100
            assert start == max(credit, finish, gate)
            finish = start + burst
        assert all(last_read) and time >= finish


def test_refresh_and_bad_inputs() -> None:
    c = CASE()
    assert c.reduction() == 14 * (100 + math.ceil(32768 / 115.2)) + 96 == 5486
    assert c.reduction() > 37 * 100
    assert math.ceil(4291 / 32) + 3 == 138
    assert 4291 * 4096 / (4291 * 16 + 138 * 100) > 200
    groups = {(row, plane, half) for row in range(1452) for plane in range(4) for half in range(2)}
    for initial in (0, 1234, len(groups) - 1):
        seen = set()
        for i in range(2 * 160 * 37):
            row, which = divmod((initial + i) % len(groups), 8)
            seen.add((row, which % 4, which // 4))
        assert seen == groups and 3 * 10 < 32
    for fail in [CASE(slots=8), CASE(span=64), CASE(advance=101)]:
        with pytest.raises(ValueError):
            RING["stream"](fail, 0, RING["layer"](fail))


def test_timing_limits() -> None:
    run = RING["replay"]
    r = run()
    assert (r.layer_min, r.layer_max, r.head, r.gathers, r.stalls) == (
        96884,
        96984,
        82598,
        46159,
        13780,
    )
    assert r.total == pytest.approx(9.898279776, abs=1e-8)
    # Boundaries that distinguish the packet trace from the stock model.
    assert run(CASE(burst=17)).total > 10
    assert run(CASE(append_reads=1)).total == pytest.approx(r.total + 47360 / 1e6)
    assert run(CASE(slots=24)).total < 10
    assert run(CASE(hop=200)).total > 10
    assert run(CASE(act=120, refresh=120)).total < 10
    assert run(CASE(tick=208)).total < 10 < run(CASE(tick=224)).total
    assert run(CASE(span=16, advance=80, burst=18)).total < 10
    assert run(CASE(span=16, advance=80, burst=18, append_reads=1)).total < 10
    assert run(CASE(span=16, advance=80, burst=19)).total > 10


def test_power_and_area() -> None:
    book = load_silicon(PRICE)
    m = machine.load(HERE / "machine.yaml").data
    assert book.stacked_layers(m) == pytest.approx((4, CAPACITY // 4))
    assert book.bonded_sites(AREA) == 1894
    assert book.area_mm2(m) == pytest.approx(
        dict(
            fixed=11.883372544,
            compute=114.688 * 0.088023105,
            links=3.66,
            memory_interface=5.27,
            sram=0.274 * 4.718592,
        )
    )
    seal = AREA - 5.688**2
    assert book.fixed_mm2 == pytest.approx(
        3.67 + 2 * 1.25 + 4.57 + seal + 0.16 + 596736 * 0.2916 / 400000
    )
    assert sum(book.area_mm2(m).values()) - seal == pytest.approx(RING["logic_area"]())
    assert 0.70 < 5.688**2 - RING["logic_area"]() < 0.71
    idle = AREA * 55 / 400 + 0.73 + 2 * 0.38 + 2 * 0.48 + (596736 + 8192 * 32) * 0.159937 / 16000
    assert math.ceil(100 * idle) / 100 == book.static_w == 15.56
    breakdown = book.breakdown(m)
    assert breakdown["area_mm2"] == pytest.approx(AREA)
    assert book.cost(m) == pytest.approx(RING["bill"](AREA)[1], abs=1e-8)
    assert breakdown["power_w"] == pytest.approx(108.526464)
    raw = breakdown["power_w"] + 8 * (2048 * 0.88 - 1600 * 0.77) / 1000
    cap = math.floor(50 * AREA * 100 / (7.1 + 4 * 1.2 + 300 / 130)) / 100
    assert raw < cap == 115.78
    assert (
        35 + raw * (7.1 + 4 * 1.2 + 300 / 130) / AREA
        < 85
        < 40 + raw * (7.1 + 4 * 1.2 + 300 / 130) / AREA
    )


def test_cost_sensitivity() -> None:
    side = RING["enclosure"]
    assert side() == 5736
    assert side(density=16 * 1.3 / 37.47) == 5908
    assert side(fraction=1) == 6285
    assert side(pitch=4) == 5757
    assert side(extra=5) == 6103
    assert side(extra=1.01) == 5764
    assert side(extra=1.25) == 5785
    for stacks, width, expected in [
        (8, 5.736, (219.51, 241.13, 327.11)),
        (8, 5.784, (223.48, 245.45, 331.18)),
        (4, 8.124, (236.16, 259.09, 293.06)),
    ]:
        test = RING["screen"](width**2, 9)
        assert (
            tuple(round(RING["bill"](width**2, stacks=stacks, test=p)[1], 2) for p in (0, test, 10))
            == expected
        )
    assert round(RING["bill"](AREA, independent=True)[1], 2) == 261.81


def test_wafer() -> None:
    pitch = 5736 + 80
    assert 4 * pitch <= 26000 and 5 * pitch <= 33000
    rows = RING["wafer_rows"]()
    assert len(rows) == 25 and 50 * pitch <= 294000 < 52 * pitch
    for y, width in enumerate(rows):
        assert width % 2 == 0
        for x in range(-26, 26):
            radii = [math.hypot(i * pitch, j * pitch) for i in (x, x + 1) for j in (y, y + 1)]
            assert (max(radii) <= 147000) == (-width // 2 <= x < width // 2)
    book = load_silicon(PRICE)
    assert book.bonded_edge_loss_mm == 3 and book.bonded_scribe_mm == 0.08
    assert book.bonded_sites(AREA) < 2 * sum(rows) == 1908


def test_array_order() -> None:
    # Each four-slot group issues a triplet per port. Only the
    # pattern parity matters for separating active and idle ports.
    seen: set[tuple[int, int]] = set()
    lanes = set(range(8))
    for shift in (0, 1):
        eligible = []
        for i in range(4):
            idle = {(2 * i + shift + j) % 8 for j in (0, 1)}
            active = lanes - idle
            assert len(active) == 6
            seen.update(itertools.product(active, idle))
            eligible.append(active)
        for p in lanes:
            assert sum(p in ports for ports in eligible) == 3
            assert {(rot + p) % 4 for rot in range(4)} == set(range(4))
    assert seen == set(itertools.permutations(lanes, 2))
    assert CAPACITY // 4096 == 8 * 4 * 1452 * 64
    assert RING["ARRAY"] * 6 == (4 * 10 + 4) * (CAPACITY // 4096)
    assert RING["LINKS"] == 2 * 1024 * 2 * 4 * 8 + 16
    interval = 6e9 * AREA / 50
    for ops, sweeps, budget in [(21807104, 303, interval * 8 / 6), (131088, 2, interval * 0.04)]:
        for slot in (200, 225, 226):
            elapsed = 0
            for start in range(0, ops, 72000):
                block = min(72000, ops - start) * slot + 100 * 8 * 1452
                assert block < 32_000_000
                elapsed += block
            assert elapsed == ops * slot + sweeps * 1161600
            assert elapsed == RING["sweep_ns"](ops, slot)
            assert (elapsed < budget) == (slot < 226 or ops == 131088)
    assert RING["screen"](AREA) == 0.53
    assert 72000 * 200 + 1161600 == 15_561_600
    signatures = {i | ((i ^ 0xFFFF) << 16) for i in range(8192)}
    assert len(signatures) == 8192 and all(k.bit_count() == 16 for k in signatures)
    assert 1452 * 64 * 8 * 4 * 32 * 16 < 2**31


def test_pruned_grid_against_every_point() -> None:
    grid = json.loads((HERE / "grid.json").read_bytes())
    points = {tuple(row["values"]): row for row in grid["points"]}
    assert grid["evaluated"] == len(grid["points"]) == len(points) == 11
    assert grid["prices_sha256"] == hashlib.sha256(PRICE.read_bytes()).hexdigest()
    assert grid["grids"] == [[1, 2, 4, 8], [p * 8.192e12 for p in range(10, 18)]]
    book = load_silicon(PRICE)
    m = machine.load(HERE / "machine.yaml").data
    valid = []
    for count, peak in itertools.product(*grid["grids"]):
        d = sizing.vary(sizing.vary(m, "level.card.devices", int(count)), "peak.fp8", peak)
        best = search(d)
        assert (best is None) == (count < 8)
        cost = book.cost(d)
        assert bool(book.excluded(d)) == (peak > 15 * 8.192e12)
        if (count, peak) in points:
            point = points[count, peak]
            assert point["cost"] == pytest.approx(cost)
            assert point["excluded"] == book.excluded(d)
            if best is None:
                assert point["tpot_s"] is None
            else:
                assert point["tpot_s"] == pytest.approx(best["step"]["tpot"], rel=1e-9)
        if best is not None and best["step"]["tpot"] <= 0.010 and not book.excluded(d):
            assert best["step"]["feasible"] and best["step"]["realisable_engine"]
            assert best["plan"]["tp"] == count
            valid.append((cost, count, peak))
    assert len(valid) == 2 and min(valid) == (book.cost(m), 8, PEAK)
    winner = grid["results"][0]["best"]
    assert winner["values"] == [8, PEAK] and winner["cost"] == pytest.approx(book.cost(m))


def test_engine_limits() -> None:
    m = machine.load(HERE / "machine.yaml").data
    best = search(m)
    assert best and best["step"]["capacity_used"] == {"scratch": 0, "stacked_dram": 2808768 * 4096}
    assert best["step"]["tpot"] == pytest.approx(0.00947110058957, abs=1e-11)
    assert search(m, 4198) and not search(m, 4199)
    for param, rate, ok in [
        ("level.card.bytes_per_s", 115.2e9, False),
        ("tier.stacked_dram.read_bytes_per_s", 1400e9, False),
        ("tier.stacked_dram.read_bytes_per_s", 1440e9, True),
        ("peak.fp8", 13 * 8.192e12, False),
    ]:
        b = search(sizing.vary(m, param, rate))
        assert b and (b["step"]["tpot"] <= 0.010) == ok


def test_attention_pipeline() -> None:
    # Four cohorts share the two vector units. Alternate the probability
    # tiles. Revisit a cohort only after its preceding merge.
    ticks = [p for p in RING["layer"](CASE()) if p.name == "kv"]
    complete = [-1] * 4
    tiles: list[int | None] = [None, None]
    for tick, packet in enumerate(ticks):
        pages = 0
        for stage in range(4):
            job = tick - stage
            if not 0 <= job < 132:
                continue
            window, cohort = divmod(job, 4)
            slot = job % 2
            if stage == 0:
                assert complete[cohort] == window - 1
            if stage == 1:
                assert tiles[slot] is None
                tiles[slot] = job
            if stage == 2:
                assert tiles[slot] == job
                tiles[slot] = None
            if stage == 3:
                complete[cohort] = window
            if stage in (0, 2) and window < 32:
                pages += 8 * 128 * 128 // 4096
        assert packet.pages == pages
    assert complete == [32] * 4 and tiles == [None, None]
    # A row write or a column read selects different banks throughout.
    for row in range(64):
        assert len({(row + col) % 128 for col in range(128)}) == 128
    for col in range(128):
        assert len({(row + col) % 128 for row in range(64)}) == 64


def test_link_placement() -> None:
    # Place identical dies. Rotate the second row to face the control pads out.
    side, pitch, gap = 5736, 130, 1000
    rim = (side - 41 * pitch) // 2
    west = [(i, j) for i in range(4) for j in range(6, 36)]
    east = [(41 - i, j) for i, j in west]
    host = [(j, i) for i in range(3) for j in range(15, 28)]
    assert len(west) == len(east) == 4 * (19 + 8) + 12
    assert len(host) == 19 + 8 + 12
    assert rim == 203 and len(set(west + east + host)) == 279

    def place(rank: int, group: list[tuple[int, int]]) -> list[tuple[int, int]]:
        row = rank // 4
        col = 7 - rank if row else rank
        points = []
        for x, y in group:
            assert 0 <= x <= 41 and 0 <= y <= 41
            a, b = (41 - x, 41 - y) if row else (x, y)
            points.append(
                (col * (side + gap) + rim + a * pitch, row * (side + gap) + rim + b * pitch)
            )
        return points

    all_pads = {xy for i in range(8) for xy in place(i, west + east + host)}
    assert len(all_pads) == 8 * 279
    assert all(0 < x < 25944 and 0 < y < 12472 for x, y in all_pads)
    for i in range(8):
        src, dst = place(i, east), place((i + 1) % 8, west)
        for (x, y), (u, v) in zip(src, dst, strict=True):
            if i in (3, 7):
                assert x == u and abs(y - v) <= 10506
            else:
                assert y == v and abs(x - u) <= 2186


def test_two_directions() -> None:
    # Track the senders included in each chunk. A staged update prevents a
    # single hop from forwarding a message twice around the ring.
    for direction in (-1, 1):
        chunks = [[{i} for _ in range(8)] for i in range(8)]
        for t in range(14):
            tx = [(i, (i - t * direction) % 8) for i in range(8)]
            packets = [chunks[i][k].copy() for i, k in tx]
            for (i, k), packet in zip(tx, packets, strict=True):
                dest = chunks[(i + direction) % 8][k]
                if t < 7:
                    assert not packet.intersection(dest)
                else:
                    assert packet == set(range(8))
                dest.update(packet)
        assert all(q == set(range(8)) for card in chunks for q in card)


@pytest.mark.parametrize("first", [False, True])
def test_current_token(first: bool) -> None:
    # The trace processes the masked current token last. Compare with
    # using it to initialize the recurrence and with a direct softmax.
    scores = [800.0 * math.sin(i / 70) for i in range(4097)]
    values = [math.cos(0.7 * i) for i in range(4097)]
    order = [*range(0, 4096, 128), 4096]
    if first:
        order.insert(0, order.pop())
    high, den, num = -math.inf, 0.0, 0.0
    for start in order:
        block = scores[start : start + 128]
        nxt = max(high, *block)
        remap = math.exp(high - nxt)
        weights = [math.exp(x - nxt) for x in block]
        den = den * remap + sum(weights)
        num = num * remap + sum(w * values[start + i] for i, w in enumerate(weights))
        high = nxt
    top = max(scores)
    ref = [math.exp(x - top) for x in scores]
    direct = sum(a * b for a, b in zip(ref, values, strict=True)) / sum(ref)
    assert num / den == pytest.approx(direct, abs=1e-12)
