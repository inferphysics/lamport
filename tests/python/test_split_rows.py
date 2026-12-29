"""Rebuild the card, check physical units and compare the grid to an exhaustive replay."""

from __future__ import annotations

import itertools
import json
import math
import runpy
from pathlib import Path
from typing import Any

import pytest
from lamport import machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/split_rows"
PRICES = ROOT / "silicon/n7-split-rows.yaml"
R = runpy.run_path(str(EXP / "replay.py"))
PEAK = 14 * 32 * 64 * 2 * 2e9
CAPACITY = 24 * 64 * 3 * 1292 * 2048


def _machine() -> dict[str, Any]:
    return machine.load(EXP / "machine.yaml").data


def test_rebuild_from_stock() -> None:
    original = machine.load(ROOT / "machines/fractile-like.yaml").data
    for key, value in {
        "level.node.devices": 1,
        "level.card.devices": 8,
        "tier.sram.capacity_bytes": 9 * 2**19,
        "tier.sram.read_bytes_per_s": 6656e9,
        "tier.stacked_dram.capacity_bytes": CAPACITY,
        "tier.stacked_dram.read_bytes_per_s": 24 * 1024 * 0.5e9 / 8 * (15 / 16),
        "tier.host.read_bytes_per_s": 12e9,
        "level.card.bytes_per_s": 8 * 16 * 16e9 / 8 * 0.9,
        "level.node.bytes_per_s": 12e9,
        "peak.bf16": PEAK,
    }.items():
        original = sizing.vary(original, key, value)
    host = next(p for p in original["device"]["paths"] if p["id"] == "host_link")
    host["write_bytes_per_s"] = 12e9
    del original["device"]["compute"]["peak_flops_per_s"]["fp8"]
    original["topology"][0]["hop_ns"] = 80
    original["device"]["tiers"][0]["uses"] = ["scratch"]
    original["device"]["tiers"][1]["uses"] = ["weights", "kv"]
    m = _machine()
    for key in ("source", "description", "name"):
        original[key] = m[key]
    assert original == m


def test_geometry_and_power() -> None:
    m = _machine()
    b = load_silicon(PRICES)
    area = 6.672**2
    assert 138 * 202 > 1292 * 2048 * 8 * 0.83e6 / (0.59 * 2**30)
    assert 8 * 138 == 1104 and 8 * 202 + 36 < 1656
    assert 6 * 1104 == 4 * 1656 == 6672 - 2 * 24
    assert (1104 // 3 - 2) // 13 * (36 // 3 - 2) == (1024 + 3 * 32) // 4 == 280
    assert R["footprint"]() == 6672
    assert R["footprint"](fraction=0.86) == 6792
    assert R["footprint"](pitch=4) == 6720
    assert b.area_mm2(m) == pytest.approx(
        {
            "compute": 14 * 32 * 64 * 44 / (4 * 128 * 128),
            "fixed": (800 / 16 - 45.43) + 3.67 + 3 * 1.25 + (area - 6.624**2) + 0.07,
            "sram": 4.5 * 2**20 * 0.274e-6,
            "links": (9 * 19 + 12) * 0.02,
            "memory_interface": 24 * 5 / 16,
        }
    )
    assert b.stacked_layers(m) == pytest.approx((3, CAPACITY / 3))
    active = sum(b.area_mm2(m).values()) - (area - 6.624**2)
    assert active < 6.624**2 < active + 1.375
    assert b.bonded_sites(area) == 1392
    assert [R["sites_in_disk"](6672, 3000, cross=x) for x in (False, True)] == [
        1397,
        1396,
    ]
    assert 3 * 6752 <= 26000 and 4 * 6752 <= 33000
    totals = b.breakdown(m)
    assert totals["area_mm2"] == pytest.approx(area)
    assert b.cost(m) == pytest.approx(R["card"](test=R["grouped_fee"]()))
    assert b.cost(m) < R["card"](street=0.2, test=R["grouped_fee"]())
    assert b.static_w == math.ceil(100 * (area * 55 / 400 + 0.73 + 3 * 0.38 + 2 * 0.48)) / 100
    watts = totals["power_w"]
    assert watts == pytest.approx(
        b.static_w + 114.688 * 0.204 + 8 * (1.44 * 0.77 + 6.656 * 0.219 + 0.2424 * 1.67)
    )
    ceiling = math.floor(100 * area * 50 / (10.8 + 3 * 1.2 + 250 / 130)) / 100
    assert watts < ceiling == pytest.approx(136.35)
    assert R["temperature"](watts) < R["temperature"](watts, cooler=27) < 85
    assert R["temperature"](watts, cooler=27, hotspot=20) > 85


def test_peer_and_host_edges() -> None:
    # Same layout on every stack. Two rows of four, rotated by 180 degrees across the gap.
    sites: set[tuple[int, int]] = set()
    signal_count = 0
    for edge, slices in enumerate((4, 4, 1)):
        width = 9 * slices + 4
        start = (50 - width) // 2
        assert start >= 3 and start + width <= 47
        for i, j in itertools.product(range(start, start + width), range(3)):
            point = ((j, i), (49 - j, i), (i, j))[edge]
            assert point not in sites
            sites.add(point)
        signal_count += 19 * slices + 4
    assert (max(max(site) for site in sites) + 1) * 130 <= 6624
    assert len(sites) == 279 and signal_count == 183
    cfg = R["Config"]()
    assert cfg.link == pytest.approx(16 * 16 * 8 * 0.9 / 8)
    assert cfg.exchange == 14 * (80 + math.ceil(32768 / (cfg.link / 2))) + 96
    assert math.ceil(100 * 9 * 512 * 0.7 / (8 * (cfg.link + 12))) == 167


def test_reduce_then_gather() -> None:
    # Each half of each chunk traverses one of two counter-rotating rings.
    # A bit per contributing rank detects duplicate or missing partials.
    for direction in (-1, 1):
        data = [[1 << i] * 8 for i in range(8)]
        for step in range(14):
            packets = [(i, (i + direction) % 8, (i - direction * step) % 8) for i in range(8)]
            assert len({dst for _, dst, _ in packets}) == 8
            for src, dst, chunk in packets:
                bits = data[src][chunk]
                if step < 7:
                    assert bits.bit_count() == step + 1 and bits & data[dst][chunk] == 0
                    data[dst][chunk] |= bits
                else:
                    assert bits == 255
                    data[dst][chunk] = bits
            if step == 6:
                assert all(row.count(255) == 1 for row in data)
        assert data == [[255] * 8] * 8
        # Logit blocks have a single source and only need the gather.
        heard = [{rank} for rank in range(8)]
        for step in range(7):
            for rank in range(8):
                sender = (rank - direction * step) % 8
                dest = (rank + direction) % 8
                assert sender in heard[rank] and sender not in heard[dest]
                heard[dest].add(sender)
        assert all(len(sources) == 8 for sources in heard)


def test_interleaved_planes() -> None:
    n = R["PAGES"]
    assert n * 4096 == CAPACITY
    for address in (-1, n):
        with pytest.raises(ValueError):
            R["locate"](address)
    for bank in (-1, 64):
        with pytest.raises(ValueError):
            R["inverse"](0, 0, bank, 0)
    for row in (0, 1, 1226, 1227, 1291):
        seen = set()
        for i in range(row * 2304, (row + 1) * 2304):
            port, plane, pair, rr = R["locate"](i)
            assert rr == row and 0 <= pair < 32
            assert (plane, pair) == ((0, 2, 1)[(i // 384) % 3], (i // 24) % 32)
            for bank in (pair, pair + 32):
                assert R["inverse"](port, plane, bank, row) == i
                seen.add((port, plane, bank))
        assert len(seen) == 24 * 3 * 64


def test_page_ledger() -> None:
    r = R["step"](_machine(), packed=True)
    assert r["capacity_used"] == {"host": 0, "sram": 0, "stacked_dram": 11504713728}
    assert math.floor(r["capacity_limit"]["stacked_dram"] / 4096) == R["LIMIT"] == 2827929
    tables = 8192 * 16032 // 4096
    kv = 4096 * 32 * 128 * 2 // 4096
    weights = sum(k * n for k, n in R["DENSE"]) // 4096
    assert (weights + kv + 4) * 80 + 2 * tables == r["capacity_used"]["stacked_dram"] / 4096
    assert weights == 26112 and kv == 8192 and tables == 32064
    norms = 2 * 8192 * 2
    scales = 4 * (weights // 4 + kv // 4)
    assert norms + scales + 32 * 128 * 2 * 2 + 32 * 2 * 4 == 83712 < 24 * 4096
    assert 2 * 126 * 64 * 4 + 8192 * 2 < 2 * 24 * 4096
    assert R["STRIPES"] == 1431 and R["TABLE"] == 32128
    assert R["HEAD_AT"] == 80 * 1431
    assert R["HEAD_AT"] + 1339 == R["INPUT_AT"]
    assert R["INPUT_AT"] + 1339 + 2 == R["TAIL_AT"]
    assert R["TAIL_AT"] * 24 + 80 * 32 * 6 == 2827200 == R["LIMIT"] - 729
    for token in range(16032):
        a = R["INPUT_AT"] * 24 + token * 2
        assert a // 24 == (a + 1) // 24 < R["META_AT"]
    occupied = set()
    for layer, token in itertools.product(range(80), range(0, 96, 16)):
        pages = [R["tail"](layer, q, token) for q in range(32)]
        assert len({p // 24 for p in pages}) == 2
        assert max(pages) < R["LIMIT"]
        assert all(R["tail"](layer, q, token + 15) == p for q, p in enumerate(pages))
        occupied.update(pages)
    assert len(occupied) == 15360 and min(occupied) == R["TAIL_AT"] * 24
    assert max(occupied) == 2827199
    with pytest.raises(ValueError):
        R["tail"](0, 0, 96)
    assert R["scratch"]() == (1032, 902, 960)
    assert max(R["scratch"]()) * 4096 < r["capacity_limit"]["sram"] < max(R["scratch"](23)) * 4096


def check_trace(s: Any) -> None:
    """Independent event sweep for credits, bus exclusivity, bank arbitration and read rate."""
    cfg = s.c
    end = 0
    live: list[list[tuple[int, int, bool]]] = [[] for _ in range(cfg.groups)]
    reads: list[list[tuple[int, int]]] = [[] for _ in s.fill]
    cursor = 0
    for a, z, start, stop in s.events:
        assert a == cursor and z > a and end <= start < stop
        end, cursor = stop, z
        assert (z - a) * 4096 <= 2048 * (stop - start)
        banks = set()
        for j in range(a // cfg.ports, (z - 1) // cfg.ports + 1):
            assert j % cfg.groups not in banks and 128 * (stop - start) >= 4096
            banks.add(j % cfg.groups)
            assert s.fill[j] + cfg.burst + 2 <= start
            reads[j].append((start, stop))
            live[j % cfg.groups].append((start, stop, False))
    assert len(s.fill) == math.ceil(cursor / cfg.ports)
    for k, t in enumerate(s.fill):
        assert reads[k]
        # Plane and bank depend on stripe number only. Evaluate port 0 of the reference layout.
        addr = R["locate"]((s.first + k) * 24)
        cold = k == 0 or k in s.restarts or addr[2] in (0, 16)
        prior = s.fill[k - 1] + cfg.burst if k else 0
        early = cfg.overlap if cold and k and k not in s.restarts else 0
        if k in s.restarts:
            assert prior <= s.restarts[k]
            prior = s.restarts[k]
        if early:
            assert R["locate"]((s.first + k - 1) * 24)[1] != addr[1]
        assert t >= prior - early + cfg.gap * cold
        if k >= cfg.groups:
            last = reads[k - cfg.groups][-1][1]
            assert last + cfg.delay + 2 <= t - cfg.gap * cold
        live[k % cfg.groups].append((t, t + cfg.burst, True))
    for activity in live:
        stop = 0
        prev = False
        for start, end, is_write in sorted(activity):
            assert stop + int(is_write != prev) <= start
            stop, prev = end, is_write


def test_streams() -> None:
    cfg = R["Config"]()
    assert cfg.interval == 176 and cfg.exchange == 5206
    assert cfg.bandwidth == 1440 < 24 * 4096 * 96 / (96 * 64 + 6 * 36)
    assert (24 * 64 + 2048 + 3072) * 1e9 == 6656e9
    for phase in range(32):
        s = R["Stream"](phase, cfg)
        s.layer()
        check_trace(s)
        read, write, both = R["control"](s)
        assert read == len(s.events) and len(s.fill) <= write <= len(s.fill) + 160
        assert 1463 <= write <= 1466 and 3 <= both <= 13
        assert list(s.restarts.values()) == [s.edges[2] + 140 + cfg.refresh_time]
        assert s.stalls > 0 and s.cursor == 34328
    s = R["Stream"](R["HEAD_AT"], cfg)
    s.dense(R["HEAD"])
    assert s.cursor == 32128
    assert R["control"](s)[0] == 128 * 18
    assert len(s.restarts) == 17
    for i, k in enumerate(s.restarts, 1):
        _, end, _, stop = s.events[128 * i - 1]
        assert k == math.ceil(end / 24)
        assert s.restarts[k] == stop + cfg.delay + 47 + cfg.delay
    check_trace(s)
    with pytest.raises(ValueError):
        R["Stream"](0, R["Config"](groups=3))


def test_product_order_and_ports() -> None:
    """Check packet placement, including concurrent K and V traffic on the same ports."""
    cfg = R["Config"]()
    s = R["Stream"](0, cfg)
    s.layer()
    packets = iter(s.events)
    assert next(packets)[:2] == (0, 24)

    def matrix(widths: list[int], k: int) -> None:
        for width in widths:
            for _ in range(k // 64):
                a, z, start, end = next(packets)
                assert z - a == width <= 14 and end - start == 32
                assert len({p % 24 for p in range(a, z)}) == width

    matrix([10, 10], 8192)
    last = -cfg.interval
    for i in range(130):
        a, z, start, end = next(packets)
        assert start - last >= cfg.interval and end - start == 128
        last = start
        assert z - a == 32 * (int(i < 128) + int(i >= 2))
        for half in (0, 1):
            slots = set()
            for base in range(a + 16 * half, z, 32):
                for page in range(base, base + 16):
                    assert page < z
                    slots.add((page // 24 % cfg.groups, page % 24))
            assert len(slots) == (z - a) // 2
            assert len(slots) * 4096 <= 2048 * 64
    matrix([13] * 8 + [12] * 2, 1024)
    assert s.edges[1] >= last + 6 * cfg.interval + cfg.delay + 128
    assert s.edges[2] + 140 + cfg.refresh_time == s.restarts[535]
    assert s.restarts[535] + cfg.gap <= s.fill[535]
    matrix([14] * 8, 8192)
    matrix([13] * 8 + [12] * 2, 3584)
    assert not list(packets)


def test_online_attention() -> None:
    # Four round-robin request groups. Include the fresh position as its own final packet.
    order = R["attention_order"](True)
    assert len(order) == 135
    assert sum(32 for pair in order for x in pair if x is not None and x < 128) == 8192
    for a, b in enumerate(order[:132]):
        assert b[0] == a and order[a + 2][1] == a
        if a >= 4:
            assert order[a - 2][1] == a - 4
    query = [math.cos(i) * 16 for i in range(4097)]
    value = [(i % 71) - 10.0 for i in range(4097)]
    largest = -math.inf
    numerator = denominator = 0.0
    for i in range(0, 4097, 128):
        window = query[i : i + 128]
        new = max(largest, *window)
        alpha = math.exp(largest - new)
        probs = [math.exp(x - new) for x in window]
        denominator = denominator * alpha + sum(probs)
        numerator = numerator * alpha + sum(
            p * v for p, v in zip(probs, value[i : i + 128], strict=True)
        )
        largest = new
    peak = max(query)
    direct = [math.exp(x - peak) for x in query]
    assert numerator / denominator == pytest.approx(
        sum(p * v for p, v in zip(direct, value, strict=True)) / sum(direct), abs=1e-11
    )
    # One 64-by-128 tile, diagonal interleave.
    for row in range(64):
        assert {(row + col) % 128 for col in range(128)} == set(range(128))
    for col in range(128):
        assert len({(row + col) % 128 for row in range(64)}) == 64


def test_refresh_and_limits() -> None:
    cfg = R["Config"]()
    assert cfg.rotation == 2 and cfg.refresh_time == 2500 < cfg.exchange
    assert R["surplus"]() == 248
    refreshed = set()
    for step, layer, barrier in itertools.product(range(2), range(80), range(2)):
        index = ((step * 80 + layer) * 2 + barrier) * 25
        for slot in range(index, index + 25):
            base = (slot % 7752) * 16 * 24
            _, plane, pair, row = R["locate"](base)
            refreshed.add((plane, pair, row))
    assert len(refreshed) == 3 * 2 * 1292
    d = _machine()

    def trial(**kwargs: Any) -> float:
        c = R["Config"](**kwargs)
        s = R["simulated"](d, c)
        v = R["replay"](s, c)
        return float(v[1])

    good = trial()
    assert R["step"](d)["tpot"] * 1000 < good < 10
    assert good * cfg.rotation < 32
    assert trial(reread=True) < 10 < trial(interleave=False)
    assert trial(overlap=48) < 10 < trial(overlap=32)
    assert trial(panels=13) > 10
    assert trial(slices=3) > 10
    assert trial(hop=100) < 10 < trial(hop=200)
    assert trial(score_ops=8) > 10
    assert trial(burst=65) < 10 < trial(burst=66)


def test_full_grid() -> None:
    m = _machine()
    book = load_silicon(PRICES)
    report = json.loads((EXP / "sizing.json").read_text(encoding="utf-8"))
    assert book.sha256 == report["prices_sha256"]
    assert report["params"] == ["level.card.devices", "peak.bf16"]
    peaks = [panels * 32 * 64 * 2 * 2e9 for panels in range(10, 18)]
    assert report["grids"] == [[1, 2, 4, 8], peaks]
    (result,) = report["results"]
    best = result["best"]
    assert result["tpot_target_s"] == pytest.approx(0.01)
    assert best["values"] == [8, PEAK]
    assert best["excluded"] is None and best["split"]["tp"] == 8
    passing = []
    for n, peak in itertools.product((1, 2, 4, 8), peaks):
        d = sizing.vary(m, "level.card.devices", n)
        d = sizing.vary(d, "peak.bf16", peak)
        if book.excluded(d) is not None:
            continue
        if n == 1:
            # The engine search prunes its only candidate at this width.
            with pytest.raises(ValueError, match="no feasible plan"):
                R["step"](d)
            continue
        s = R["step"](d)
        if s["tpot"] <= 0.01:
            passing.append((book.cost(d), s["tpot"], n, peak, s["capacity_used"]["host"]))
    assert min(passing) == pytest.approx((best["cost"], best["tpot_s"], 8, PEAK, 0))
    assert {(n, int(peak / 8192e9)) for _, _, n, peak, _ in passing} == {
        (8, i) for i in range(14, 18)
    }


def test_screening() -> None:
    interval = 6 * 6.672**2 / 50
    march, check = R["probe_budget"](24, 32, 3, 1292)
    assert (march, check) == (3422818080, 17672256)
    assert march + check <= interval * 1e9 and check <= 0.01 * interval * 1e9
    assert R["screen_seconds"](6.672, 3) == pytest.approx(7 * interval)
    assert R["fee"](6.672, 3, interface=0.01) == 1.22
    assert R["fee"](6.672, 3) == 2.11
    assert R["fee"](8.436, 4) == 4.34
    assert R["fee"](11.568, 4) == 8.16
    matrix = {k: (a, b, c) for k, a, b, c in R["matrix"]()}
    assert matrix["before test"] == pytest.approx((237.238461, 257.555153, 275.919628))
    assert matrix["grouped"] == pytest.approx((242.868051, 263.237714, 281.820365))
    assert matrix["short"] == pytest.approx((249.957164, 271.503257, 290.496044))
    assert matrix["full"] == pytest.approx((259.235562, 282.466582, 301.946664))
    assert matrix["full twice"] == pytest.approx((281.232664, 307.378011, 327.973701))
    assert matrix["flat $10"] == pytest.approx((341.490127, 314.954759, 307.815506))
    assert R["card"](11.568, 2, 4, test=10, edge=5) == pytest.approx(315.93405)
    assert R["card"](independent=True) > R["card"]()
    assert R["card"](R["footprint"](16 * 1.30 / 37.47) / 1000) < matrix["full"][1]


def test_grouped_screen() -> None:
    sc = runpy.run_path(str(EXP / "screen/screen.py"))
    interval = 6 * 6.672**2 / 50
    commands = 3 * (44 * 3 * 32 * 1292 + 24 * 4 * 1024 + 4)
    assert commands == 16_667_148
    for ns in (164, 200, 225):
        a, b, c, d = sc["budget"](8, ns)
        assert a + b + c + d == commands * ns + 303 * 775_200
        assert a + b <= 0.75 * interval * 1e9
        assert c + d <= 0.03 * interval * 1e9
    assert sum(sc["budget"](8, 250)) > 0.78 * interval * 1e9
    assert R["grouped_fee"]() == math.ceil(1.78 * interval * 3.82 * 321.943 / 218.056) / 100 == 0.54
    assert math.ceil(24366.387600 * 1e-6 / 0.4 * 100) / 100 == 0.07
    assert 43.692894208 + 0.07 < 6.624**2
    sc["validate"]()


def test_extra_ports_for_slower_links() -> None:
    """The 200 ns control keeps the same physical links and widens the memory path."""
    cfg = R["Config"](ports=26, rows=1193, hop=200)
    assert 128 * 203 > 1193 * 2048 * 8 * 0.83e6 / (0.59 * 2**30)
    assert 4 * 128 < 513 and 16 * 203 + 72 < 3333
    assert 2 * 3333 <= 13 * 513 == 6717 - 2 * 24
    assert (513 // 3 - 2) // 13 * (72 // 3 - 2) >= 280
    area = sum(load_silicon(PRICES).area_mm2(_machine()).values()) - (6.672**2 - 6.624**2)
    assert area + 2 * 5 / 16 < 6.669**2
    assert cfg.stripes == 1321 and cfg.bandwidth == 1560
    # Round each layer's tail separately so its first append always needs two stripes.
    packed = 26 * (cfg.stripes * 80 + 2 * math.ceil(32128 / 26) + 2 + 8 * 80)
    assert packed == 2828644 < int(0.95 * 26 * 3 * 32 * 1193)
    assert max(R["scratch"](ports=26)) == 1074 < 0.95 * 1152
    for phase in range(32):
        s = R["Stream"](phase, cfg)
        s.layer()
        check_trace(s)
        R["control"](s)
    s = R["Stream"](cfg.stripes * 80, cfg)
    s.dense(R["HEAD"])
    check_trace(s)
    r = R["simulated"](_machine(), cfg)
    engine, schedule, *_ = R["replay"](r, cfg)
    assert engine < schedule < 10
    assert R["card"](6.717) == pytest.approx(263.0876, abs=0.0001)
