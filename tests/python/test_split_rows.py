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
L = runpy.run_path(str(EXP / "layout.py"))
PEAK = 14 * 32 * 64 * 2 * 2e9
CAPACITY = 16 * 64 * 7 * 832 * 2048


def _machine() -> dict[str, Any]:
    return machine.load(EXP / "machine.yaml").data


def test_rebuild_from_stock() -> None:
    original = machine.load(ROOT / "machines/fractile-like.yaml").data
    for key, value in {
        "level.node.devices": 1,
        "level.card.devices": 8,
        "tier.sram.capacity_bytes": 17 * 2**18,
        "tier.sram.read_bytes_per_s": 8192e9,
        "tier.stacked_dram.capacity_bytes": CAPACITY,
        "tier.stacked_dram.read_bytes_per_s": 16 * 1024 * 1e9 / 8 * (25 / 32),
        "tier.host.read_bytes_per_s": 12e9,
        "level.card.bytes_per_s": 6 * 16 * 16e9 / 8 * 0.9,
        "level.node.bytes_per_s": 12e9,
        "peak.fp8": PEAK,
    }.items():
        original = sizing.vary(original, key, value)
    host = next(p for p in original["device"]["paths"] if p["id"] == "host_link")
    host["write_bytes_per_s"] = 12e9
    del original["device"]["compute"]["peak_flops_per_s"]["bf16"]
    original["topology"][0]["hop_ns"] = 75
    original["device"]["tiers"][0]["uses"] = ["scratch"]
    original["device"]["tiers"][1]["uses"] = ["weights", "kv"]
    m = _machine()
    for key in ("source", "description", "name"):
        original[key] = m[key]
    assert original == m


def test_geometry_and_power() -> None:
    m = _machine()
    b = load_silicon(PRICES)
    area = 4.848 * 3.768
    assert 4 * (1176 + 24) == 4848 - 2 * 24
    assert 4 * 930 == 3768 - 2 * 24
    assert (930 // 2 - 2) // 14 * (24 // 2 - 2) >= (1024 + 7 * 32) // 4 == 312
    assert R["footprint"]() == 4372
    assert R["footprint"](fraction=0.86) == 4444
    assert R["footprint"](pitch=4) == 4480
    assert R["footprint"](16 * 1.30 / 37.47) == 4500
    assert R["END_AT"] * 16 > 16 * 32 * 7 * 830 * 0.95
    blocks = 512 * 32.832 * 30.24 + 64 * 16.416 * 51.84 + 128 * 32.832 * 2.70
    assert blocks == pytest.approx(32 * 32.832 * (16 * 30.24 + 51.84 + 4 * 2.7))
    assert 32 * 32.832 < 1176 and 16 * 30.24 + 51.84 + 4 * 2.7 < 930
    offsets = [i + i // 8 + 1 for i in range(32)]
    align = 32 * sum(range(64)) * 8 + 14 * sum(offsets) * 10
    assert align == 596736
    assert 20 * 1024 * 16 * 0.2916 / 0.4 * 1e-6 < 0.25
    fanout = 16 * 192 * 16
    assert fanout * 0.2916e-6 / 0.40 < 0.04
    assert b.area_mm2(m) == pytest.approx(
        {
            "compute": 14 * blocks * 1e-6,
            "fixed": (1 - 16 * 45.43 / 800) * (4.8 * 3.72)
            + 2 * 0.23
            + 5 * 35.424 * 35.64 * 1e-6
            + 2 * 1.25
            + 16 * 0.930 * 0.024
            + (area - (4.8 * 3.72))
            + 0.05
            + 0.04
            + align * 0.2916e-6 / 0.4,
            "sram": 4.25 * 2**20 * 0.274e-6,
            "links": 14 * 0.15,
            "memory_interface": 2 * 5 / 16 + 0.25,
        }
    )
    assert b.stacked_layers(m) == pytest.approx((7, CAPACITY / 7))
    active = sum(b.area_mm2(m).values()) - (area - (4.8 * 3.72))
    assert active == pytest.approx(17.71458830208)
    assert active < (4.8 * 3.72) < active + blocks * 1e-6
    assert b.bonded_sites(area) == 3591
    assert [
        R["sites_in_disk"](4848, 2000, 12.5, cross=x, height_um=3768) for x in (False, True)
    ] == [3603, 3612]
    totals = b.breakdown(m)
    assert totals["area_mm2"] == pytest.approx(area)
    assert b.cost(m) == pytest.approx(R["etched"]())
    idle = math.ceil(100 * (area * 55 / 400 + 0.73 + 2 * 0.38 + 2 * 0.48)) / 100
    transfer = (align + 16 * 1024 * 16 / 2 + fanout) * 0.159318 / 16 / 1000
    ties = 16 * 1248 * (7 * (3 + 0.08) + 8 * 14 * 0.2) * 1e-15 * 1.2**2 * 1e9
    assert b.static_w == math.ceil(100 * (idle + transfer + ties)) / 100
    full = 512 * 7.99232 + 64 * 3.66836 + 128 * 0.159318
    assert math.ceil(100 * full / 8192) == 54
    watts = totals["power_w"]
    assert watts == pytest.approx(
        b.static_w + 114.688 * 0.54 + 8 * (1.6 * 0.77 + 8.192 * 0.143 + 0.1848 * 1.22)
    )
    limit = math.floor(100 * area * 58 / (3.6 + 0.2 + 7 * 0.82 + 80 / 130)) / 100
    high = watts + 8 * (2.048 * 0.88 - 1.6 * 0.77)
    assert watts < high < limit == pytest.approx(104.32)
    assert R["temperature"](watts) < R["temperature"](high) < 85
    assert R["temperature"](watts, cooler=7.1) > 85
    assert R["temperature"](watts, inlet=25) > 85
    assert R["temperature"](watts, silicon=350) > 85
    assert R["temperature"](watts + 3 * ties) < 85 < R["temperature"](high + 3 * ties)


def test_streets() -> None:
    process = runpy.run_path(str(EXP / "singulation.py"))
    wafer, cut = process["wafer"], process["cut"]
    fx = process["NX"] * process["PX_UM"]
    fy = process["NY"] * process["PY_UM"] + process["EXTRA_UM"]
    assert (fx, fy) == (24302.5, 30346.5)
    assert fx <= 26000 and fy <= 33000
    assert wafer(0, 0, x0=0, y0=0).count == R["sites_in_disk"](
        4848, 2000, 12.5, cross=True, height_um=3768
    )
    layout = wafer()
    assert (layout.count, layout.complete, layout.partial) == (3598, 68, 38)
    assert layout.clearance_um == pytest.approx(243.605108)
    target = load_silicon(PRICES).bonded_sites(4.848 * 3.768)
    assert layout.count - 7 == target
    assert wafer(200).count < target and target > wafer(across=102.5).count
    assert wafer(150).count == 3588
    assert wafer(margin_um=200).count >= target
    with pytest.raises(ValueError):
        wafer(across=4000)
    with pytest.raises(ValueError):
        wafer(102.5005)
    standard = cut()
    assert standard.common_nm == 10500 and standard.rim_nm == 22300 and standard.usable
    assert cut(0, 0).common_nm == 12_500
    assert cut(271).usable and not cut(272).usable
    assert not cut(depth_nm=105_000).usable
    assert not cut(600, 0, 60_000).usable
    wide = cut(depth_nm=110_000, street_nm=15_000)
    assert wide.usable and wide.common_nm == 13_000
    assert wafer(105, 200, street_nm=15_000, y0=10900).count == 3594
    assert R["etched"](street=0.015) == pytest.approx(147.444426)
    with pytest.raises(ValueError):
        cut(street_nm=15_001)


def test_cooler_allowance() -> None:
    # 100 nm on each side, Si/oxide and dielectric boundary on the joint.
    r = 0.200 / 1.36 + 2 * 0.0036 + 1 / 150
    assert r < 0.20
    assert 0.200 / 1.25 + 2 * 0.0036 + 1 / 150 < 0.20
    assert 0.250 / 1.25 + 2 * 0.0036 + 1 / 150 > 0.20
    # Exclude the rim and all sixteen pad fields before budgeting Cu dummy fill.
    # Reserve at least one lattice step all around each filled rectangle.
    n = math.floor((1176 - 2 * 1.75) / 1.75)
    rows = math.floor((930 - 2 * 1.75) / 1.75)
    frac = n * rows * 16 * 1.75**2 / (4848 * 3768)
    assert (n, rows, 16 * n * rows) == (670, 529, 5670880)
    assert frac > 0.94
    assert 1 / (0.94 / 0.88 + 0.06 / 1.2) < 0.90
    assert 1 / (frac / 0.8 + (1 - frac) / 1.2) <= 0.82
    w = load_silicon(PRICES).breakdown(_machine())["power_w"]
    assert w == pytest.approx(96.942816)
    peak = w + 8 * (2.048 * 0.88 - 1.6 * 0.77)
    assert R["temperature"](peak) == pytest.approx(83.429887)
    assert R["temperature"](peak, cooler=4.0) < 85 < R["temperature"](peak, cooler=4.8)
    assert R["temperature"](peak, inlet=18) < 85 < R["temperature"](peak, inlet=19)
    assert R["temperature"](peak, silicon=100) < 85 < R["temperature"](peak, silicon=120)
    assert R["temperature"](w, interface=0.9) < 85 < R["temperature"](peak, interface=0.9)
    assert R["temperature"](w, interface=1.2) > 85


def test_process_cost() -> None:
    etched = R["etched"]
    current = etched()
    _, selected, previous, peer = R["comparison"]()[2]
    assert selected == current == pytest.approx(147.287849)
    assert previous == pytest.approx(155.631918) and peer == pytest.approx(154.259173)
    assert current < etched(test=0.58) < peer < previous < etched(test=1.86)
    assert current < R["shared"](current) < R["shared"](previous, 4.388)
    assert R["comparison"](independent=True)[2][1:] == pytest.approx(
        (186.151968, 197.614858, 195.717698)
    )
    published = R["comparison"]()[1][3]
    assert published == pytest.approx(153.195151)
    for comparison in [peer, previous, published]:
        for loss in (0.0, 0.01):
            usd, fraction = R["headroom"](comparison, loss)
            assert etched(extra=usd, loss=loss) == pytest.approx(comparison)
            assert etched(loss=fraction) == pytest.approx(comparison)


def test_yield_and_prices() -> None:
    for bond, saved in [(0.95, 11.460193), (0.97, 9.932079), (0.995, 8.344069)]:
        _, a, b, c = R["comparison"](bond)[2]
        assert a < c < b
        assert b - a == pytest.approx(saved, abs=1e-6)
        assert c > R["comparison"](bond)[1][3] > a
    for wafer, target in [(4988, 129.958542), (5239, 134.290869), (5992, 147.287849)]:
        _, a, b, c = R["comparison"](wafer=wafer)[2]
        assert a == pytest.approx(target) and a < c < b
    assert R["area_control"](ctrl=0.35)[1] == pytest.approx(148.918984)
    assert R["area_control"](extra=0.8)[1] == pytest.approx(152.869207)


def test_shared_sensing() -> None:
    assert L["array_check"]() * 16 * 7 == CAPACITY
    for coords in [(1, 0, 0, 2), (0, 64, 0, 1), (0, 8, 416, 2), (1, 0, 1, 512)]:
        with pytest.raises(ValueError):
            L["address"](*coords)
    with pytest.raises(ValueError):
        L["cell"](64, 0, 0, 1)
    assert L["pitch_budget"]() == pytest.approx((0.633945, 1.685143))
    assert pytest.approx(L["size"]()) == 64 * 65 * 428 * 524 * 0.001 * 83 / 71
    assert L["size"]() < 1176 * 930 < L["size"](spare_col=16)
    assert L["density_check"](0.83 * 0.95) < 1176 * 930 < L["density_check"](0.83)
    assert L["sell"](L["size"]()) == pytest.approx((4.848 * 3.768, R["etched"]()))
    assert L["sell"](L["size"](ecc=32))[1] == pytest.approx(156.092945)
    assert L["opens"]() == (3031040, 173696)
    raw = 96.942816 + 8 * (2.048 * 0.88 - 1.6 * 0.77)
    assert raw + sum(L["opens"]()) * 6e-6 / 9.96968 < 104.32


def test_terminal_access() -> None:
    assert 16 * 2 * 384 * 128 == 384 * 4096
    for head, pages, overlap in [(False, 34320, 766594), (True, 32128, 844817)]:
        assert L["fifo"](head) == (32 * pages, overlap, 0)
        n, busy, conflicts = L["fifo"](head, slip=1)
        assert n == 32 * pages and busy == conflicts > 0


def test_peer_and_host_edges() -> None:
    pads = L["pad_map"]()
    assert len(pads) == 53 * 41 and 53 * 90 <= 4800 and 41 * 90 <= 3720
    assert sum(s == "P" for s in pads.values()) == sum(s == "G" for s in pads.values()) == 934
    assert 934 * 0.2 * 0.63 > 104.32
    for (x, y), name in pads.items():
        if name.startswith("E"):
            other = pads[52 - x, y]
            assert (
                other.startswith("W")
                and name[1:] == other[1:3] + ("TX" if other[3:5] == "RX" else "RX") + other[5:]
            )
    assert 4 * 4.848 + 3 < 30 and 2 * 3.768 + 1 < 19
    assert 30 * 19 < 4 * 8 * 4.848 * 3.768
    cfg = R["Config"]()
    assert cfg.link == pytest.approx(16 * 16 * 6 * 0.9 / 8)
    assert cfg.exchange == 14 * (75 + math.ceil(32768 / (cfg.link / 2))) + 96
    assert math.ceil(100 * 14 * 256 * 0.5 / (8 * (cfg.link + 12))) == 122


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
    for row in (0, 1, 580, 581, 831):
        seen = set()
        for i in range(row * 3584, (row + 1) * 3584):
            port, plane, pair, rr = R["locate"](i)
            assert rr == row and 0 <= pair < 32
            assert (plane, pair) == ((i // 256) % 7, i // 16 % 16 + 16 * (i // 1792 % 2))
            for bank in (pair, pair + 32):
                assert R["inverse"](port, plane, bank, row) == i
                seen.add((port, plane, bank))
        assert len(seen) == 16 * 7 * 64


def test_page_ledger() -> None:
    r = R["step"](_machine(), packed=True)
    assert r["capacity_used"] == {"host": 0, "sram": 0, "stacked_dram": 11504713728}
    assert math.floor(r["capacity_limit"]["stacked_dram"] / 4096) == R["LIMIT"] == 2832793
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
    assert R["HEAD_AT"] == 80 * 2160
    assert R["HEAD_AT"] + 2008 == R["INPUT_AT"]
    assert R["INPUT_AT"] + 2008 + 2 == R["END_AT"]
    assert R["END_AT"] * 16 == 2829088 == R["LIMIT"] - 3705
    for token in range(16032):
        a = R["INPUT_AT"] * 16 + token * 2
        assert a // 16 == (a + 1) // 16 < R["META_AT"]
    occupied = set()
    for layer, token in itertools.product(range(80), range(0, 80, 16)):
        pages = [R["tail"](layer, q, token) for q in range(32)]
        assert len({p // 16 for p in pages}) == 2
        assert min(pages) >= (layer * 2160 + 2145) * 16
        assert max(pages) < (layer + 1) * 2160 * 16 <= R["HEAD_AT"] * 16
        assert all(R["tail"](layer, q, token + 15) == p for q, p in enumerate(pages))
        occupied.update(pages)
    assert len(occupied) == 12800 and min(occupied) == 2145 * 16
    assert max(occupied) == (80 * 2160 - 5) * 16 - 1
    with pytest.raises(ValueError):
        R["tail"](0, 0, 80)
    assert R["scratch"]() == (976, 846, 904)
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
        assert (z - a) * 4096 <= 2048 * (stop - start)
        banks = set()
        for j in range(a // cfg.ports, (z - 1) // cfg.ports + 1):
            assert j % cfg.groups not in banks and 128 * (stop - start) >= 4096
            banks.add(j % cfg.groups)
            assert s.fill[j] + cfg.burst + cfg.receive + 2 <= start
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
    assert cfg.interval == 192 and cfg.exchange == 6466
    assert cfg.bandwidth == 1600 < 16 * 4096 * 16 / (16 * 32 + 100)
    assert (16 * 128 + 2048 + 4096) * 1e9 == 8192e9
    for phase in range(32):
        s = R["Stream"](phase, cfg)
        s.layer()
        check_trace(s)
        read, write, both = R["control"](s)
        assert read == len(s.events) == 2257
        openings = sum(
            not k or k in s.restarts or (phase + k) % 16 == 0 for k in range(len(s.fill))
        )
        assert write == len(s.fill) + openings + 37
        assert 2317 <= write <= 2318 and both == 0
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
    """Check packet placement, including staggered K and V reads through the same ports."""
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
    # At a 64 ns offset the second half can use the very same read lanes.
    # No cached operand may arrive later than its scheduled stage in this trace.
    begin = s.edges[0] + 215 - cfg.delay
    visiting: set[tuple[int, int]] = set()
    for i in range(130):
        for half, packet in enumerate((i, i - 2)):
            if not 0 <= packet < 128:
                continue
            visiting.add((packet, half))
            a, z, start, end = next(packets)
            assert start == begin + i * cfg.interval + 64 * half
            assert end - start == 64 and z - a == 32
            slots = {(page // 16 % cfg.groups, page % 16) for page in range(a, z)}
            assert len(slots) == 32
            assert (z - a) * 4096 == 2048 * (end - start)
            for p in range(16):
                assert sum(port == p for _, port in slots) == 2
    assert len(visiting) == 256
    matrix([13] * 8 + [12] * 2, 1024)
    assert s.edges[1] == begin + cfg.delay + 135 * cfg.interval + 64 + 49 + 144
    assert s.edges[2] + 140 + cfg.refresh_time == s.restarts[801]
    assert s.restarts[801] + cfg.gap <= s.fill[801]
    matrix([14] * 8, 8192)
    matrix([13] * 8 + [12] * 2, 3584)
    assert not list(packets)


def test_staggered_pipeline() -> None:
    cfg = R["Config"]()
    tick = cfg.interval
    # Time at FIFO issue, including on-chip current K and V.
    # Defer PV and merge by 64 ns. Keep the four request groups independent.
    paths = 128 + 4
    qk = [i * tick for i in range(paths)]
    score = [t + tick for t in qk]
    pv = [t + tick + 64 for t in score]
    merge = [t + tick for t in pv]
    first = min(qk)
    stop = first + 135 * tick + 64
    for i in range(paths):
        assert qk[i] + 169 <= score[i]
        assert score[i] + 185 <= pv[i]
        assert pv[i] + 169 <= merge[i]
        if i + 1 < paths:
            assert score[i] + 185 <= score[i + 1]
            assert merge[i] + 176 <= merge[i + 1]
        # Two slots for P. A reader uses 64 ns of its slot.
        if i + 2 < paths:
            assert pv[i] + 64 <= score[i + 2]
        if i + 4 < paths:
            assert merge[i] + 176 <= score[i + 4]
        assert merge[i] + 176 <= stop
    reads = sorted(qk + pv)
    assert all(y - x >= 64 for x, y in itertools.pairwise(reads))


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
    assert R["surplus"]() == 192
    refreshed = set()
    for step, layer, barrier in itertools.product(range(2), range(80), range(2)):
        index = ((step * 80 + layer) * 2 + barrier) * 37
        for slot in range(index, index + 37):
            base = (slot % 11648) * 16 * 16
            _, plane, pair, row = R["locate"](base)
            refreshed.add((plane, pair, row))
    assert len(refreshed) == 7 * 2 * 832
    d = _machine()

    def trial(**kwargs: Any) -> float:
        c = R["Config"](**kwargs)
        s = R["simulated"](d, c)
        v = R["replay"](s, c)
        return float(v[1])

    good = trial()
    assert R["step"](d)["tpot"] * 1000 < good < 10
    assert good == pytest.approx(9.96968177551, abs=1e-8)
    assert good * cfg.rotation < 32
    assert trial(reread=True) < 10 < trial(interleave=False)
    assert trial(tick=194) < 10 < trial(tick=196)
    assert trial(panels=13) > 10
    assert trial(slices=2) > 10
    assert trial(hop=85) < 10 < trial(hop=90)
    assert trial(score_ops=10) > 10
    assert trial(gap=120) > 10 and trial(burst=36) > 10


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
    interval = 6 * 4.848 * 3.768 / 50
    march, check = R["probe_budget"](16, 32, 7, 832)
    assert (march, check) == (1506718720, 11912704)
    assert march + check <= interval * 1e9 and check <= 0.018 * interval * 1e9
    side = math.sqrt(4.848 * 3.768)
    assert R["screen_seconds"](side, 7) == pytest.approx(15 * interval)
    assert R["fee"](side, 7, interface=0.018) == 1.01
    assert R["fee"](side, 7) == 1.86
    matrix = {k: (a, b, c) for k, a, b, c in R["comparison"]()}
    assert matrix["before test"] == pytest.approx((144.100223, 152.261559, 150.889771))
    assert matrix["all ports"] == pytest.approx((146.313853, 154.656288, 153.195151))
    assert matrix["eight ports"] == pytest.approx((147.287849, 155.631918, 154.259173))
    assert matrix["four ports"] == pytest.approx((149.235843, 157.671873, 156.209879))
    assert matrix["short"] == pytest.approx((153.043285, 161.663088, 160.199960))
    assert matrix["full"] == pytest.approx((160.569624, 169.645517, 168.091454))
    assert matrix["full twice"] == pytest.approx((177.039025, 187.029475, 185.293138))
    assert matrix["flat $10"] == pytest.approx((232.645388, 240.955223, 239.558242))
    _, a, b, c = R["comparison"](0.95)[2]
    assert (a, b, c) == pytest.approx((202.228121, 213.688314, 211.803294))
    assert a < c < b


def test_grouped_screen() -> None:
    sc = runpy.run_path(str(EXP / "screen/screen.py"))
    interval = 6 * 4.848 * 3.768 / 50
    commands = 7 * (44 * 2 * 32 * 832 + 16 * 4 * 1024 + 4)
    assert commands == 16_859_164
    for ns in (164, 200, 214, 216):
        a, b, c, d = sc["budget"](8, ns)
        assert a + b + c + d == commands * ns + 371 * 1_164_800
        assert a + b <= 1.75 * interval * 1e9
        assert c + d <= 0.126 * interval * 1e9
    assert sum(sc["budget"](8, 217)[:2]) > 1.75 * interval * 1e9
    assert sum(sc["budget"](8, 250)) > 1.876 * interval * 1e9
    assert (
        R["grouped_fee"]() == math.ceil(2.876 * interval * 3.82 * 321.943 / 218.056) / 100 == 0.36
    )
    assert math.ceil(16230.32478 * 1e-6 / 0.4 * 100) / 100 == 0.05
    sc["validate"]()


def test_stream_image() -> None:
    ctrl = runpy.run_path(str(EXP / "control/image.py"))
    image, entries = ctrl["audit"]()
    assert entries == [(109204, 0, 2359), (135414, 4616, 6750)]
    assert len(image) * 8 == 72432 < 32 * 4096
    writers = [*range(2359), *range(4616, 6750)]
    readers = [*range(2359, 4616), *range(6750, 9054)]
    for cmds in (writers, readers):
        assert len({addr % 8192 for addr in cmds}) == len(cmds)
    assert {i for i, word in enumerate(image) if word >> 63} == {2358, 4615, 6749, 9053}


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
    assert cfg.local - 16 > 14 * 64 * 4 + 128
    assert cfg.local - 16 > 2 * 4 * 64 * 4 + 256 + 64 + 256 + 512 + 128 + 256 + 256


def test_contacts() -> None:
    z = runpy.run_path(str(EXP / "bonds.py"))
    assert z["audit"]() == ({"S": 39936, "P": 14976, "G": 14976}, 2187, 255)
    assert z["switched_w"]() == pytest.approx(1.2640223232)
    assert z["SPAN"] == 14
    assert z["connected"]((1, 2, 1, 2, 1, 2, 1), ties=True)
    assert not z["connected"]((1, 2, 1, 2, 1, 2, 1), ties=False)
    assert not z["connected"]((0, 3, 0, 0, 0, 0, 0), ties=True)
