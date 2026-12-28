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
PEAK = 51 * 32 * 64 * 2 * 2e9
CAPACITY = 96 * 50 * 4 * 1240 * 2048


def _machine() -> dict[str, Any]:
    return machine.load(EXP / "machine.yaml").data


def test_rebuild_from_stock() -> None:
    original = machine.load(ROOT / "machines/fractile-like.yaml").data
    for key, value in {
        "level.node.devices": 1,
        "level.card.devices": 2,
        "tier.sram.capacity_bytes": 11 * 2**20,
        "tier.sram.read_bytes_per_s": 22528e9,
        "tier.stacked_dram.capacity_bytes": CAPACITY,
        "tier.stacked_dram.read_bytes_per_s": 96 * 1024 * 0.5e9 / 8 * (15 / 16),
        "tier.host.read_bytes_per_s": 12e9,
        "level.card.bytes_per_s": 6 * 16 * 16e9 / 8 * 0.9,
        "level.node.bytes_per_s": 12e9,
        "peak.bf16": PEAK,
    }.items():
        original = sizing.vary(original, key, value)
    host = next(p for p in original["device"]["paths"] if p["id"] == "host_link")
    host["write_bytes_per_s"] = 12e9
    del original["device"]["compute"]["peak_flops_per_s"]["fp8"]
    m = _machine()
    for key in ("source", "description", "name"):
        original[key] = m[key]
    assert original == m


def test_geometry_and_power() -> None:
    m = _machine()
    b = load_silicon(PRICES)
    area = 11.568**2
    # One rim around the whole stack. No shared area between ports.
    assert 144 * 186 > 1240 * 2048 * 8 * 0.83e6 / (0.59 * 2**30)
    assert 5 * 144 == 720 and 10 * 186 + 54 <= 1920
    assert 16 * 720 == 6 * 1920 == 11568 - 2 * 24
    assert (720 // 3 - 2) // 13 * (54 // 3 - 2) == 288 == (1024 + 128) // 4
    assert R["footprint"](tight=True) == 11568
    assert R["footprint"](0.58) == 11664
    assert R["footprint"](16 * 1.30 / 37.47) == 11904
    assert b.area_mm2(m) == pytest.approx(
        {
            "compute": 51 * 32 * 64 * 44 / (4 * 128 * 128),
            "fixed": 3 * (800 / 16 - 45.43) + 3.67 + 7 * 1.25 + (area - 11.52**2),
            "sram": 11 * 2**20 * 0.274e-6,
            "links": (7 * 19 + 8) * 0.02,
            "memory_interface": 6 * 5,
        }
    )
    assert b.stacked_layers(m) == pytest.approx((4, CAPACITY / 4))
    active = sum(b.area_mm2(m).values()) - (area - 11.52**2)
    assert 11.472**2 < active < 11.520**2 < active + 1.375
    assert b.bonded_sites(area) == 431
    totals = b.breakdown(m)
    assert totals["area_mm2"] == pytest.approx(area)
    assert b.cost(m) == pytest.approx(R["card"](area))
    assert b.cost(m) < R["card"](area, street=0.2) < R["card"](8.388**2, stacks=4, street=0.2)
    assert b.static_w == math.ceil(100 * (area * 55 / 400 + 0.73 + 7 * 0.38 + 6 * 0.48)) / 100
    watts = totals["power_w"]
    assert watts == pytest.approx(
        b.static_w + 417.792 * 0.204 + 8 * (5.76 * 0.77 + 22.528 * 0.219 + 0.1848 * 1.70)
    )
    ceiling = math.floor(100 * area * 50 / (27 + 4 * 1.2 + 300 / 130)) / 100
    assert watts < ceiling == pytest.approx(196.17)
    assert R["temperature"](watts) < 85 < R["temperature"](watts, cooler=34)


def test_peer_and_host_edges() -> None:
    # Keep endpoints on opposite sides. Each 9 x 3 slot includes
    # all eight supply/return pads, plus a 4 x 3 auxiliary per link.
    sites: set[tuple[int, int]] = set()
    signal_count = 0
    for slices, row in ((6, 0), (1, 85)):
        width = 9 * slices + 4
        start = (88 - width) // 2
        assert start >= 1 and start + width < 88
        for x, y in itertools.product(range(start, start + width), range(row, row + 3)):
            assert (x, y) not in sites
            sites.add((x, y))
        signal_count += 19 * slices + 4
    assert (max(y for _, y in sites) + 1) * 130 <= 11520
    assert len(sites) == 213 and signal_count == 141
    cfg = R["Config"]()
    assert cfg.link == pytest.approx(16 * 16 * 6 * 0.9 / 8)
    assert cfg.exchange == 296 + math.ceil(524288 / cfg.link)
    assert math.ceil(100 * 7 * 512 * 0.7 / (8 * (cfg.link + 12))) == 170


def test_interleaved_planes() -> None:
    n = R["PAGES"]
    assert n * 4096 == CAPACITY
    for address in (-1, n):
        with pytest.raises(ValueError):
            R["locate"](address)
    for bank in (-1, 50):
        with pytest.raises(ValueError):
            R["inverse"](0, 0, bank, 0)
    planes = []
    for stripe in range(200):
        plane, pair, row = R["locate"](stripe * 96)[1:]
        if pair in (0, 12):
            planes.append(plane)
        else:
            assert planes[-1] == plane
        assert pair == stripe % 25 and row == stripe // 100
    assert all(a != b for a, b in itertools.pairwise(planes))
    assert all(planes.count(q) == 4 for q in range(4))
    # Every row within the reserved capacity decodes to the same physical limit.
    for row in (0, 1, 1177, 1178, 1239):
        seen = set()
        for i in range(row * 9600, (row + 1) * 9600):
            port, plane, pair, rr = R["locate"](i)
            assert rr == row and 0 <= pair < 25
            for bank in (pair, pair + 25):
                assert R["inverse"](port, plane, bank, row) == i
                seen.add((port, plane, bank))
        assert len(seen) == 96 * 4 * 50


def test_page_ledger() -> None:
    m = _machine()
    r = R["step"](m, packed=True)
    assert r["capacity_used"] == {"host": 0, "sram": 0, "stacked_dram": 46014922752}
    assert r["capacity_limit"]["stacked_dram"] == 11308800 * 4096 == R["LIMIT"] * 4096
    tables = 128256
    kv = 4096 * 32 * 4 * 128 * 2 // 4096
    weights = sum(k * n for k, n in R["DENSE"]) // 4096
    assert (weights + kv + 4) * 80 + 2 * tables == r["capacity_used"]["stacked_dram"] / 4096
    assert weights == 104448 and kv == 32768
    norms = 2 * 8192 * 2
    scales = 4 * (weights // 4 + kv // 4)
    assert math.ceil((norms + scales) / 4096) == 42
    # Allow a rotary table for the batch as well as the two norms.
    assert norms + scales + 32 * 128 * 2 * 2 + 32 * 4 * 2 * 4 <= 48 * 4096
    assert 2 * 501 * 64 * 4 + 8192 * 2 < 2 * 96 * 4096
    assert R["STRIPES"] == 1431
    assert R["HEAD_AT"] == 80 * 1431
    assert R["HEAD_AT"] + tables // 96 == R["INPUT_AT"]
    assert R["INPUT_AT"] + tables // 96 + 2 == R["TAIL_AT"]
    assert R["TAIL_AT"] * 96 + 80 * 32 * 24 + 576 == R["LIMIT"]
    for layer, token in itertools.product(range(80), range(0, 96, 4)):
        pages = [R["tail"](layer, q, token) for q in range(32)]
        assert len({p % 96 for p in pages}) == 32
        assert pages[-1] < R["LIMIT"] and pages[-1] // 96 == pages[0] // 96
    assert R["tail"](79, 31, 95) == 11308223
    with pytest.raises(ValueError):
        R["tail"](0, 0, 96)
    assert R["scratch"]() == (2524, 2204, 2274)
    assert max(R["scratch"]()) * 4096 < r["capacity_limit"]["sram"] < max(R["scratch"](9)) * 4096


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
        assert (z - a) * 4096 <= 8192 * (stop - start)
        banks = set()
        for j in range(a // 96, (z - 1) // 96 + 1):
            assert j % cfg.groups not in banks and 128 * (stop - start) >= 4096
            banks.add(j % cfg.groups)
            assert s.fill[j] + cfg.burst + 2 <= start
            reads[j].append((start, stop))
            live[j % cfg.groups].append((start, stop, False))
    assert len(s.fill) == math.ceil(cursor / 96)
    for k, t in enumerate(s.fill):
        assert reads[k]
        addr = R["locate"]((s.first + k) * 96)
        cold = k == 0 or k in s.restarts or addr[2] in (0, 12)
        prior = s.fill[k - 1] + cfg.burst if k else 0
        early = cfg.overlap if cold and k and k not in s.restarts else 0
        if k in s.restarts:
            assert prior <= s.restarts[k]
            prior = s.restarts[k]
        if early:
            assert R["locate"]((s.first + k - 1) * 96)[1] != addr[1]
        assert t >= prior - early + cfg.gap * cold
        if k >= 2 * cfg.groups:
            last = reads[k - 2 * cfg.groups][-1][1]
            assert last + cfg.delay + 2 <= t - cfg.gap * cold
        live[k % cfg.groups].append((t, t + cfg.burst, True))
    for activity in live:
        stop = 0
        prev = False
        for start, end, is_write in sorted(activity):
            assert stop + int(is_write != prev) * cfg.line <= start
            stop, prev = end, is_write


def test_streams() -> None:
    cfg = R["Config"]()
    assert cfg.interval == 176 and cfg.exchange == 3331
    assert cfg.bandwidth == 5760 < 96 * 4096 * 100 / (100 * 64 + 8 * 36)
    assert (96 * 64 + 8192 + 8192) * 1e9 == 22528e9
    for phase in range(25):
        s = R["Stream"](phase, cfg)
        s.layer()
        check_trace(s)
        read, write, both = R["control"](s)
        assert read == len(s.events) and len(s.fill) <= write <= len(s.fill) + 160
        assert 1469 <= write <= 1473 and both == 0
        assert list(s.restarts.values()) == [s.edges[2] + 208 + cfg.refresh_time]
        assert s.stalls > 0 and s.cursor == 137312
    s = R["Stream"](R["HEAD_AT"], cfg)
    s.dense(R["HEAD"])
    assert s.cursor == 128256
    assert R["control"](s)[0] == 128 * 20
    assert len(s.restarts) == 19
    for i, k in enumerate(s.restarts, 1):
        _, end, _, stop = s.events[128 * i - 1]
        assert k == math.ceil(end / 96)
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
    assert next(packets)[:2] == (0, 96)

    def matrix(widths: list[int], k: int) -> None:
        for width in widths:
            for _ in range(k // 64):
                a, z, start, end = next(packets)
                assert z - a == width <= 51 and end - start == 32
                assert len({p % 96 for p in range(a, z)}) == width

    matrix([40, 40], 8192)
    last = -cfg.interval
    for i in range(130):
        a, z, start, end = next(packets)
        assert start - last >= cfg.interval and end - start == 128
        last = start
        assert z - a == 128 * (int(i < 128) + int(i >= 2))
        for half in (0, 1):
            slots = set()
            for base in range(a + 64 * half, z, 128):
                for page in range(base, base + 64):
                    assert page < z
                    slots.add((page // 96 % cfg.groups, page % 96))
            assert len(slots) == (z - a) // 2
            assert len(slots) * 4096 <= 8192 * 64
    matrix([43, 43, 42], 4096)
    assert s.edges[1] >= last + 6 * cfg.interval + cfg.delay + 160
    assert s.edges[2] + 208 + cfg.refresh_time == s.restarts[535]
    assert s.restarts[535] + cfg.gap <= s.fill[535]
    matrix([50] * 8 + [48], 8192)
    matrix([43, 43, 42], 14336)
    assert not list(packets)


def test_online_attention() -> None:
    # Four round-robin request groups. Include the fresh position as its own final packet.
    order = R["attention_order"](True)
    assert len(order) == 135
    assert sum(128 for pair in order for x in pair if x is not None and x < 128) == 32768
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
    # Two independent 128x128 tiles, diagonal interleave.
    for row in range(128):
        assert {(row + col) % 128 for col in range(128)} == set(range(128))
    for col in range(128):
        assert {(row + col) % 128 for row in range(128)} == set(range(128))


def test_refresh_and_limits() -> None:
    cfg = R["Config"]()
    assert cfg.rotation == 2 and cfg.refresh_time == 3100 < cfg.exchange
    assert R["surplus"]() == 0
    refreshed = set()
    for step, layer, barrier in itertools.product(range(2), range(80), range(2)):
        index = ((step * 80 + layer) * 2 + barrier) * 31
        for slot in range(index, index + 31):
            base = (slot // 2 * 25 + (slot % 2) * 12) * 96
            _, plane, pair, row = R["locate"](base)
            refreshed.add((plane, pair, row))
    assert len(refreshed) == 4 * 2 * 1240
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
    assert trial(groups=6) < 10 < trial(groups=5)
    assert trial(overlap=48) < 10 < trial(overlap=0)
    assert trial(panels=50) > 10
    assert trial(slices=5) > 10
    assert trial(overlap=48, reread=True, delay=15) > 10
    assert trial(limit=32 / 33) < 10 < trial(limit=32 / 34)
    assert trial(score_ops=9) > 10 and trial(limit=0.7) > 10


def test_full_grid() -> None:
    m = _machine()
    book = load_silicon(PRICES)
    report = json.loads((EXP / "sizing.json").read_text(encoding="utf-8"))
    assert book.sha256 == report["prices_sha256"]
    assert report["params"] == ["level.card.devices", "peak.bf16"]
    peaks = [panels * 32 * 64 * 2 * 2e9 for panels in (44, 46, 48, 50, 51, 52, 53, 54, 56, 60, 64)]
    assert report["grids"] == [[1, 2, 4, 8], peaks]
    (result,) = report["results"]
    best = result["best"]
    assert result["tpot_target_s"] == pytest.approx(0.01)
    assert best["values"] == [2, PEAK]
    assert best["excluded"] is None and best["split"]["tp"] == 2
    passing = []
    for n, peak in itertools.product((1, 2, 4, 8), peaks):
        d = sizing.vary(m, "level.card.devices", n)
        d = sizing.vary(d, "peak.bf16", peak)
        if book.excluded(d) is not None:
            continue
        s = R["step"](d)
        if s["tpot"] <= 0.01:
            passing.append((book.cost(d), s["tpot"], n, peak, s["capacity_used"]["host"]))
    assert min(passing) == pytest.approx((best["cost"], best["tpot_s"], 2, PEAK, 0))
    # Even with the same speed target, dropping the seal from the price
    # would let a 52nd panel fit at equal cost by consuming its area.
    (next_peak,) = [q for q in passing if q[2:4] == (2, PEAK + 8192e9)]
    assert next_peak[0] > best["cost"]
