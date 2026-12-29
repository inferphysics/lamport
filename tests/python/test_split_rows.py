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
PRICES = ROOT / "silicon/etched-rows.yaml"
R = runpy.run_path(str(EXP / "replay.py"))
PEAK = 14 * 32 * 64 * 2 * 2e9
CAPACITY = 16 * 64 * 4 * 1452 * 2048


def _machine() -> dict[str, Any]:
    return machine.load(EXP / "machine.yaml").data


def test_rebuild_from_stock() -> None:
    original = machine.load(ROOT / "machines/fractile-like.yaml").data
    for key, value in {
        "level.node.devices": 1,
        "level.card.devices": 8,
        "tier.sram.capacity_bytes": 9 * 2**19,
        "tier.sram.read_bytes_per_s": 10240e9,
        "tier.stacked_dram.capacity_bytes": CAPACITY,
        "tier.stacked_dram.read_bytes_per_s": 16 * 1024 * 1e9 / 8 * (25 / 32),
        "tier.host.read_bytes_per_s": 12e9,
        "level.card.bytes_per_s": 8 * 16 * 16e9 / 8 * 0.9,
        "level.node.bytes_per_s": 12e9,
        "peak.fp8": PEAK,
    }.items():
        original = sizing.vary(original, key, value)
    host = next(p for p in original["device"]["paths"] if p["id"] == "host_link")
    host["write_bytes_per_s"] = 12e9
    del original["device"]["compute"]["peak_flops_per_s"]["bf16"]
    original["topology"][0]["hop_ns"] = 100
    original["device"]["tiers"][0]["uses"] = ["scratch"]
    original["device"]["tiers"][1]["uses"] = ["weights", "kv"]
    m = _machine()
    for key in ("source", "description", "name"):
        original[key] = m[key]
    assert original == m


def test_geometry_and_power() -> None:
    m = _machine()
    b = load_silicon(PRICES)
    area = 5.732**2
    assert 177.625 * 175.625 > 1452 * 2048 * 8 * 0.83e6 / (0.59 * 2**30)
    assert 8 * 177.625 == 8 * 175.625 + 16 == 1421
    assert 4 * 1421 == 5732 - 2 * 24
    assert (1421 // 2 - 2) // 14 * (16 // 2 - 2) >= (1024 + 4 * 32) // 4 == 288
    assert R["footprint"]() == 5732
    assert R["footprint"](fraction=0.86) == 5832
    assert R["footprint"](pitch=4) == 5812
    blocks = 512 * 35.424 * 35.64 + 64 * 17.712 * 55.08 + 128 * 35.424 * 2.70
    assert blocks == pytest.approx(32 * 35.424 * (16 * 35.64 + 55.08 + 4 * 2.7))
    assert 5 * 32 * 35.424 < 5736 and 3 * (16 * 35.64 + 55.08 + 4 * 2.7) < 5736
    offsets = [i + i // 8 + 1 for i in range(32)]
    align = 32 * sum(range(64)) * 8 + 14 * sum(offsets) * 10
    assert align == 596736
    assert 20 * 1024 * 16 * 0.2916 / 0.4 * 1e-6 < 0.25
    assert b.area_mm2(m) == pytest.approx(
        {
            "compute": 14 * blocks * 1e-6,
            "fixed": (800 / 16 - 45.43)
            + 3.67
            + 2 * 1.25
            + 16 * 1.421 * 0.016
            + (area - 5.684**2)
            + 0.05
            + align * 0.2916e-6 / 0.4,
            "sram": 4.5 * 2**20 * 0.274e-6,
            "links": (9 * 19 + 12) * 0.02,
            "memory_interface": 5.25,
        }
    )
    assert b.stacked_layers(m) == pytest.approx((4, CAPACITY / 4))
    active = sum(b.area_mm2(m).values()) - (area - 5.684**2)
    assert active < 5.684**2 < active + blocks * 1e-6
    assert b.bonded_sites(area) == 1972
    assert [R["sites_in_disk"](5732, 2000, 10, cross=x) for x in (False, True)] == [2001, 1984]
    assert [R["sites_in_disk"](5732, 3000, cross=x) for x in (False, True)] == [1901, 1908]
    assert 4 * 5812 <= 26000 and 5 * 5812 <= 33000
    totals = b.breakdown(m)
    assert totals["area_mm2"] == pytest.approx(area)
    assert b.cost(m) == pytest.approx(R["etched"]())
    assert b.cost(m) < R["card"](street=0.2, test=R["grouped_fee"]())
    idle = math.ceil(100 * (area * 55 / 400 + 0.73 + 2 * 0.38 + 2 * 0.48)) / 100
    transfer = (align + 16 * 1024 * 16 / 2) * 0.159937 / 16 / 1000
    ties = 16 * 1152 * (4 * (3 + 0.08) + 5 * 14 * 0.2) * 1e-15 * 1.2**2 * 1e9
    assert b.static_w == math.ceil(100 * (idle + transfer + ties)) / 100
    full = 512 * 8.12464 + 64 * 3.61945 + 128 * 0.159937
    assert math.ceil(100 * full / 8192) == 54
    watts = totals["power_w"]
    assert watts == pytest.approx(
        b.static_w + 114.688 * 0.54 + 8 * (1.6 * 0.77 + 10.24 * 0.219 + 0.2424 * 1.67)
    )
    limit = math.floor(100 * area * 50 / (7.1 + 4 * 1.2 + 300 / 130)) / 100
    high = watts + 8 * (2.048 * 0.88 - 1.6 * 0.77)
    assert watts < high < limit == pytest.approx(115.62)
    assert R["temperature"](watts) < R["temperature"](high) < 85
    assert R["temperature"](watts, cooler=10.8) > 85
    assert R["temperature"](watts, cooler=10.8, inlet=17) > 85
    assert R["temperature"](watts, cooler=10.8, inlet=16) < 85
    assert R["temperature"](high + 3 * ties) < 85


def test_streets() -> None:
    process = runpy.run_path(str(EXP / "singulation.py"))
    wafer, cut = process["wafer"], process["cut"]
    assert 4 * 5742 + 100 <= 26000 and 5 * 5742 + 100 <= 33000
    assert wafer(0, 0).count == R["sites_in_disk"](5732, 2000, 10, cross=True)
    layout = wafer()
    assert (layout.count, layout.complete, layout.partial) == (1976, 84, 28)
    assert layout.clearance_um == pytest.approx(253.33253)
    assert layout.count - 4 == load_silicon(PRICES).bonded_sites(5.732**2)
    assert wafer(200).count < 1972
    standard = cut()
    assert standard.common_nm == 8600 and standard.rim_nm == 22900 and standard.usable
    assert cut(0, 0).common_nm == 10_000
    assert cut(349).usable and not cut(350).usable and not cut(depth_nm=86_000).usable
    assert not cut(1100, 0, 50_000).usable


def test_process_cost() -> None:
    etched = R["etched"]
    current = etched()
    peer = etched(street=0.08, edge=2.25)
    assert current == pytest.approx(173.826755)
    assert current < etched(test=0.68) < peer < etched(test=2.01)
    assert etched(edge=3, street=0.08, logic=9500) == pytest.approx(R["card"](test=0.46))
    assert etched(bond=0.95) < etched(bond=0.95, street=0.08, edge=2.25)
    assert current < R["shared"](current) < R["shared"](peer)
    for comparison in [peer, etched(street=0.08)]:
        for loss in (0.0, 0.01):
            usd, fraction = R["headroom"](comparison, loss)
            assert etched(extra=usd, loss=loss) == pytest.approx(comparison)
            assert etched(loss=fraction) == pytest.approx(comparison)


def test_peer_and_host_edges() -> None:
    # Same layout on every stack. Two rows of four, rotated by 180 degrees across the gap.
    sites: set[tuple[int, int]] = set()
    signal_count = 0
    for edge, slices in enumerate((4, 4, 1)):
        width = 9 * slices + 4
        start = (43 - width) // 2
        assert start >= 0 and start + width <= 43
        for i, j in itertools.product(range(start, start + width), range(3)):
            point = ((j, i), (42 - j, i), (i, j))[edge]
            assert point not in sites
            sites.add(point)
        signal_count += 19 * slices + 4
    assert (max(max(site) for site in sites) + 1) * 130 <= 5684
    assert len(sites) == 279 and signal_count == 183
    cfg = R["Config"]()
    assert cfg.link == pytest.approx(16 * 16 * 8 * 0.9 / 8)
    assert cfg.exchange == 14 * (100 + math.ceil(32768 / (cfg.link / 2))) + 96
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
    for row in (0, 1, 1371, 1372, 1451):
        seen = set()
        for i in range(row * 2048, (row + 1) * 2048):
            port, plane, pair, rr = R["locate"](i)
            assert rr == row and 0 <= pair < 32
            assert (plane, pair) == ((0, 2, 1, 3, 2, 0, 3, 1)[(i // 256) % 8], (i // 16) % 32)
            for bank in (pair, pair + 32):
                assert R["inverse"](port, plane, bank, row) == i
                seen.add((port, plane, bank))
        assert len(seen) == 16 * 4 * 64


def test_page_ledger() -> None:
    r = R["step"](_machine(), packed=True)
    assert r["capacity_used"] == {"host": 0, "sram": 0, "stacked_dram": 11504713728}
    assert math.floor(r["capacity_limit"]["stacked_dram"] / 4096) == R["LIMIT"] == 2825011
    tables = 8192 * 16032 // 4096
    kv = 4096 * 32 * 128 * 2 // 4096
    weights = sum(k * n for k, n in R["DENSE"]) // 4096
    assert (weights + kv + 4) * 80 + 2 * tables == r["capacity_used"]["stacked_dram"] / 4096
    assert weights == 26112 and kv == 8192 and tables == 32064
    norms = 2 * 8192 * 2
    scales = 4 * (1280 + 8192 + 7168 + 8192) // 64 + 2 * 32 * 4
    assert norms + scales + 32 * 128 * 2 * 2 + 32 * 2 * 4 < 16 * 4096
    assert 2 * 126 * 64 * 4 + 8192 * 2 < 2 * 16 * 4096
    assert R["STRIPES"] == 2145 and R["TABLE"] == 32128
    assert R["HEAD_AT"] == 80 * 2145
    assert R["HEAD_AT"] + 2008 == R["INPUT_AT"]
    assert R["INPUT_AT"] + 2008 + 2 == R["TAIL_AT"]
    assert R["TAIL_AT"] * 16 + 80 * 32 * 5 == 2822688 == R["LIMIT"] - 2323
    for token in range(16032):
        a = R["INPUT_AT"] * 16 + token * 2
        assert a // 16 == (a + 1) // 16 < R["META_AT"]
    occupied = set()
    for layer, token in itertools.product(range(80), range(0, 80, 16)):
        pages = [R["tail"](layer, q, token) for q in range(32)]
        assert len({p // 16 for p in pages}) == 2
        assert max(pages) < R["LIMIT"]
        assert all(R["tail"](layer, q, token + 15) == p for q, p in enumerate(pages))
        occupied.update(pages)
    assert len(occupied) == 12800 and min(occupied) == R["TAIL_AT"] * 16
    assert max(occupied) == 2822687
    with pytest.raises(ValueError):
        R["tail"](0, 0, 80)
    assert R["scratch"]() == (944, 814, 872)
    assert max(R["scratch"]()) * 4096 < r["capacity_limit"]["sram"] < max(R["scratch"](34)) * 4096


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
        assert (z - a) * 4096 <= 4096 * (stop - start)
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
        addr = R["locate"]((s.first + k) * 16)
        cold = k == 0 or k in s.restarts or addr[2] in (0, 16)
        prior = s.fill[k - 1] + cfg.burst if k else 0
        early = cfg.overlap if cold and k and k not in s.restarts else 0
        if k in s.restarts:
            assert prior <= s.restarts[k]
            prior = s.restarts[k]
        if early:
            assert R["locate"]((s.first + k - 1) * 16)[1] != addr[1]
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
    assert cfg.interval == 200 and cfg.exchange == 5486
    assert cfg.bandwidth == 1600 < 16 * 4096 * 16 / (16 * 32 + 100)
    assert (16 * 128 + 4096 + 4096) * 1e9 == 10240e9
    for phase in range(32):
        s = R["Stream"](phase, cfg)
        s.layer()
        check_trace(s)
        read, write, both = R["control"](s)
        assert read == len(s.events) == 2131
        openings = sum(
            not k or k in s.restarts or (phase + k) % 16 == 0 for k in range(len(s.fill))
        )
        assert write == len(s.fill) + openings + 37
        assert 2317 <= write <= 2318 and 25 <= both <= 34
        assert list(s.restarts.values()) == [s.edges[2] + 140 + cfg.refresh_time]
        assert s.stalls > 0 and s.cursor == 34320
    s = R["Stream"](R["HEAD_AT"], cfg)
    s.dense(R["HEAD"])
    assert s.cursor == 32128
    assert R["control"](s)[0] == 128 * 18
    assert len(s.restarts) == 17
    for i, k in enumerate(s.restarts, 1):
        _, end, _, stop = s.events[128 * i - 1]
        assert k == math.ceil(end / 16)
        assert s.restarts[k] == stop + cfg.delay + 53 + 32 + 16 + cfg.delay
    check_trace(s)
    with pytest.raises(ValueError):
        R["Stream"](0, R["Config"](groups=3))


def test_product_order_and_ports() -> None:
    """Check packet placement, including concurrent K and V traffic on the same ports."""
    cfg = R["Config"]()
    s = R["Stream"](0, cfg)
    s.layer()
    packets = iter(s.events)
    assert next(packets)[:2] == (0, 16)

    def matrix(widths: list[int], k: int) -> None:
        for width in widths:
            for _ in range(k // 64):
                a, z, start, end = next(packets)
                assert z - a == width <= 14 and end - start == 32
                assert len({p % 16 for p in range(a, z)}) == width

    matrix([10, 10], 8192)
    last = -cfg.interval
    for i in range(130):
        a, z, start, end = next(packets)
        assert start - last >= cfg.interval and end - start == 64
        last = start
        assert z - a == 32 * (int(i < 128) + int(i >= 2))
        slots = {(page // 16 % cfg.groups, page % 16) for page in range(a, z)}
        assert len(slots) == z - a <= 64
        assert (z - a) * 4096 == (z - a) * (end - start) * 64
        for p in range(16):
            assert sum(port == p for _, port in slots) == (z - a) // 16
    matrix([13] * 8 + [12] * 2, 1024)
    assert s.edges[1] >= last + 6 * cfg.interval + cfg.delay + 128
    assert s.edges[2] + 140 + cfg.refresh_time == s.restarts[801]
    assert s.restarts[801] + cfg.gap <= s.fill[801]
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
    assert cfg.rotation == 2 and cfg.refresh_time == 3700 < cfg.exchange
    assert R["surplus"]() == 224
    refreshed = set()
    for step, layer, barrier in itertools.product(range(2), range(80), range(2)):
        index = ((step * 80 + layer) * 2 + barrier) * 37
        for slot in range(index, index + 37):
            base = (slot % 11616) * 16 * 16
            _, plane, pair, row = R["locate"](base)
            refreshed.add((plane, pair, row))
    assert len(refreshed) == 4 * 2 * 1452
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
    assert trial(tick=208) < 10 < trial(tick=216)
    assert trial(panels=13) > 10
    assert trial(slices=3) > 10
    assert trial(hop=100) < 10 < trial(hop=200)
    assert trial(score_ops=10) > 10
    assert trial(gap=120) < 10 < trial(burst=36)


def test_full_grid() -> None:
    m = _machine()
    book = load_silicon(PRICES)
    report = json.loads((EXP / "sizing.json").read_text(encoding="utf-8"))
    assert book.sha256 == report["prices_sha256"]
    assert report["params"] == ["level.card.devices", "peak.fp8"]
    peaks = [panels * 32 * 64 * 2 * 2e9 for panels in range(10, 18)]
    assert report["grids"] == [[1, 2, 4, 8], peaks]
    (result,) = report["results"]
    best = result["best"]
    assert result["tpot_target_s"] == pytest.approx(0.01)
    assert best["values"] == [8, PEAK]
    assert best["excluded"] is None and best["split"]["tp"] == 8
    hot = sizing.vary(m, "peak.fp8", PEAK * 16 / 14)
    assert "power" in str(book.excluded(hot))
    passing = []
    for n, peak in itertools.product((1, 2, 4, 8), peaks):
        d = sizing.vary(m, "level.card.devices", n)
        d = sizing.vary(d, "peak.fp8", peak)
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
        (8, i) for i in range(14, 16)
    }


def test_screening() -> None:
    interval = 6 * 5.732**2 / 50
    march, check = R["probe_budget"](16, 32, 4, 1452)
    assert (march, check) == (2627771520, 11909504)
    assert march + check <= interval * 1e9 and check <= 0.01 * interval * 1e9
    assert R["screen_seconds"](5.732, 4) == pytest.approx(9 * interval)
    assert R["fee"](5.732, 4, interface=0.01) == 1.13
    assert R["fee"](5.732, 4) == 2.01
    assert R["fee"](8.124, 4) == 4.03
    assert R["fee"](6.672, 3) == 2.11
    matrix = {k: (a, b, c) for k, a, b, c in R["matrix"]()}
    assert matrix["before test"] == pytest.approx((183.231112, 183.533849, 186.854246))
    assert matrix["all ports"] == pytest.approx((186.360428, 187.646985, 189.986741))
    assert matrix["selected"] == pytest.approx((187.343927, 188.272896, 191.060739))
    assert matrix["eight ports"] == pytest.approx((187.343927, 187.646985, 191.060739))
    assert matrix["four ports"] == pytest.approx((189.310926, 189.614136, 193.029735))
    assert matrix["short"] == pytest.approx((193.334333, 193.637856, 197.146728))
    assert matrix["full"] == pytest.approx((201.202328, 201.506463, 205.112214))
    assert matrix["full twice"] == pytest.approx((219.173544, 219.479076, 223.370182))
    assert matrix["flat $10"] == pytest.approx((272.640146, 272.949836, 276.354089))
    for bond in (0.94, 0.95, 0.97, 0.995):
        controls = {k: (a, b, c) for k, a, b, c in R["matrix"](bond)}
        for name in (
            "before test",
            "selected",
            "all ports",
            "eight ports",
            "short",
            "full",
            "full twice",
            "flat $10",
        ):
            a, b, c = controls[name]
            assert a < b < c
    assert {k: (a, b, c) for k, a, b, c in R["matrix"](0.95)}["selected"] == pytest.approx(
        (224.093520, 225.209525, 228.541603)
    )
    larger = R["footprint"](16 * 1.30 / 37.47) / 1000
    assert larger == 5.908
    assert R["card"](larger) == pytest.approx(214.594156)
    assert R["card"](larger, test=R["grouped_fee"](larger)) == pytest.approx(199.880066)
    assert matrix["full"][0] < matrix["full"][1] < R["card"](larger)
    assert matrix["selected"][0] < matrix["all ports"][1] < matrix["selected"][2]


def test_grouped_screen() -> None:
    sc = runpy.run_path(str(EXP / "screen/screen.py"))
    interval = 6 * 5.732**2 / 50
    commands = 4 * (44 * 2 * 32 * 1452 + 16 * 4 * 1024 + 4)
    assert commands == 16_617_488
    for ns in (164, 200, 220):
        a, b, c, d = sc["budget"](8, ns)
        assert a + b + c + d == commands * ns + 308 * 1_161_600
        assert a + b <= interval * 1e9
        assert c + d <= 0.04 * interval * 1e9
    assert sum(sc["budget"](8, 225)[:2]) > interval * 1e9
    assert sum(sc["budget"](8, 250)) > 1.04 * interval * 1e9
    assert R["grouped_fee"]() == math.ceil(2.04 * interval * 3.82 * 321.943 / 218.056) / 100 == 0.46
    assert math.ceil(16120.377 * 1e-6 / 0.4 * 100) / 100 == 0.05
    sc["validate"]()


def test_finite_attention() -> None:
    # Test finite operands after the real-arithmetic recurrence.
    trial = runpy.run_path(str(EXP / "dot/attention.py"))
    rmse, high, constant, last = trial["compare"]()
    assert rmse <= high < 0.01
    assert constant < 1e-6 and last < 1e-6


def test_panel_ends() -> None:
    # Convert final arrival from edge counts at 2 GHz to ns. Trace one drain.
    cfg = R["Config"]()
    for paths in (True, False):
        span = 128 if paths else 8192
        base = (span + (8 if paths else 35) + 7 + 1) & ~1
        events: dict[int, int] = {}
        for i, j in itertools.product(range(32), range(64)):
            edge = base + j + 2 * (31 - i) + 30
            assert edge % 2 == j % 2
            events[edge] = events.get(edge, 0) + 1
        assert max(events.values()) == 32
        assert sum(events.values()) == 2048
        stop = math.ceil((max(events) + 1) / 2)
        if paths:
            assert stop + cfg.delay <= cfg.interval
        else:
            assert stop <= span // 2 + 101
    assert cfg.local > 14 * 64 * 4 + 128
    assert cfg.local > 2 * 4 * 64 * 4 + 256 + 64 + 256 + 512 + 128 + 256 + 256


def test_contacts() -> None:
    z = runpy.run_path(str(EXP / "bonds.py"))
    assert z["audit"]() == ({"S": 36864, "P": 13824, "G": 13824}, 81, 31)
    assert z["switched_w"]() == pytest.approx(0.6985875456)
    assert z["SPAN"] == 14
    assert z["connected"]((1, 2, 1, 2), ties=True)
    assert not z["connected"]((1, 2, 1, 2), ties=False)
    assert not z["connected"]((0, 3, 0, 0), ties=True)
