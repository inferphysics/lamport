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
CAPACITY = 16 * 64 * 6 * 976 * 2048


def _machine() -> dict[str, Any]:
    return machine.load(EXP / "machine.yaml").data


def test_rebuild_from_stock() -> None:
    original = machine.load(ROOT / "machines/fractile-like.yaml").data
    for key, value in {
        "level.node.devices": 1,
        "level.card.devices": 8,
        "tier.sram.capacity_bytes": 15 * 2**18,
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


def test_geometry() -> None:
    m = _machine()
    b = load_silicon(PRICES)
    area = 4.476 * 4.064
    assert 4 * (1085 + 22) == 4476 - 2 * 24
    assert 4 * 1004 == 4064 - 2 * 24
    assert (1004 // 2 - 2) // 14 * (22 // 2 - 2) >= (1036 + 6 * 32) // 4 == 307
    assert R["footprint"]() == 4720
    assert R["footprint"](fraction=0.86) == 4804
    assert R["footprint"](pitch=4) == 4820
    assert R["footprint"](16 * 1.30 / 37.47) == 4864
    assert R["END_AT"] * 16 > 16 * 32 * 6 * 969 * 0.95
    blocks = 512 * 32.832 * 30.24 + 64 * 16.416 * 51.84 + 128 * 32.832 * 2.70
    assert blocks == pytest.approx(32 * 32.832 * (16 * 30.24 + 51.84 + 4 * 2.7))
    assert 32 * 32.832 < 1085 and 16 * 30.24 + 51.84 + 4 * 2.7 < 1004
    offsets = [i + i // 8 + 1 for i in range(32)]
    assert 15 * sum(offsets) * 10 == 86400
    delivery = 4 * 16 * 1024 + 2 * 39 * 1024 + 2 * 16384
    assert delivery == 178176
    align = 86400 + delivery
    steering = 128 * 24.192 * 25.92 + 312 * 131.328 * 2.97
    assert math.isclose(32 * 32.832, 8 * 131.328)
    assert 16 * 30.24 + 51.84 + 4 * (2.7 + 2.97) < 1004
    assert steering * 1e-6 + align * 0.2916e-6 / 0.4 == pytest.approx(0.39483293184)
    assert 20 * 1036 * 16 * 0.2916 / 0.4 * 1e-6 < 0.25
    fanout = 16 * 192 * 16
    assert fanout * 0.2916e-6 / 0.40 < 0.04
    assert b.area_mm2(m) == pytest.approx(
        {
            "compute": 14 * blocks * 1e-6,
            "fixed": (1 - 16 * 45.43 / 800) * (4.428 * 4.016)
            + 2 * 0.23
            + 22 * 35.424 * 35.64 * 1e-6
            + 16 * 114.048 * 113.94 * 1e-6
            + 1.25
            + 0.67
            + 16 * 1.004 * 0.022
            + (area - (4.428 * 4.016))
            + 0.06
            + 0.04
            + steering * 1e-6
            + align * 0.2916e-6 / 0.4,
            "sram": 3.75 * 2**20 * 0.274e-6,
            "links": 14 * 0.15,
            "memory_interface": 2 * 5 / 16 + 0.25,
        }
    )
    assert b.stacked_layers(m) == pytest.approx((6, CAPACITY / 6))
    active = sum(b.area_mm2(m).values()) - (area - (4.428 * 4.016))
    assert active == pytest.approx(17.17972444416)
    assert active + blocks * 1e-6 < (4.428 * 4.016) < active + 2 * blocks * 1e-6
    assert active + blocks * 1e-6 == pytest.approx(17.75386944768)
    assert b.bonded_sites(area) == 3607
    assert [
        R["sites_in_disk"](4476, 2000, 12.5, cross=x, height_um=4064) for x in (False, True)
    ] == [3623, 3620]
    totals = b.breakdown(m)
    assert totals["area_mm2"] == pytest.approx(area)
    assert b.cost(m) == pytest.approx(R["etched"]())


def test_power() -> None:
    area = 4.476 * 4.064
    b = load_silicon(PRICES)
    totals = b.breakdown(_machine())
    fanout = 16 * 192 * 16
    align = 264576
    idle = math.ceil(100 * (area * 55 / 400 + 0.73 + 0.38 + 0.20 + 2 * 0.48)) / 100
    transfer = (align + 16 * 1036 * 16 / 2 + fanout) * 0.159318 / 16 / 1000
    ties = 16 * 1228 * (6 * (3 + 0.08) + 7 * 14 * 0.2) * 1e-15 * 1.2**2 * 1e9
    checks = 16 * 12 * 0.88e-3
    protect = 16 * (38.6184 + 0.325105) / 1000
    remap = 1.01505e-3
    monitors = (4 * (0.0979809 + 0.0480217) + 128 * 0.0301012) / 1000
    drive = (128 * 2.42303 + 312 * 2.29805) / 1000
    fixed = idle + transfer + ties + checks + protect + remap + monitors + drive
    assert fixed == pytest.approx(12.1263844716, abs=1e-10)
    assert b.static_w == math.ceil(100 * fixed) / 100
    full = 512 * 7.99232 + 64 * 3.66836 + 128 * 0.159318
    assert math.ceil(100 * full / 8192) == 54
    watts = totals["power_w"]
    assert watts == pytest.approx(
        b.static_w + 114.688 * 0.54 + 8 * (1.6 * 0.77 + 8.192 * 0.143 + 0.1848 * 1.22)
    )
    limit = math.floor(100 * area * 58 / (3.6 + 0.2 + 6 * 0.82 + 75 / 130)) / 100
    high = watts + 8 * (2.048 * 0.88 - 1.6 * 0.77)
    assert watts < high < limit == pytest.approx(113.48)
    assert R["temperature"](watts) < R["temperature"](high) < 85
    assert R["temperature"](watts, cooler=7.1) > 85
    assert R["temperature"](watts, inlet=25) < 85
    assert R["temperature"](watts, silicon=400) > 85
    assert R["temperature"](high + 3 * ties) < 85


def test_streets() -> None:
    process = runpy.run_path(str(EXP / "singulation.py"))
    wafer, cut = process["wafer"], process["cut"]
    fx = process["NX"] * process["PX_UM"]
    fy = process["NY"] * process["PY_UM"] + process["EXTRA_UM"]
    assert (fx, fy) == (22442.5, 32714.5)
    assert fx <= 26000 and fy <= 33000
    assert wafer(0, 0, x0=0, y0=0).count == R["sites_in_disk"](
        4476, 2000, 12.5, cross=True, height_um=4064
    )
    layout = wafer()
    assert (layout.count, layout.complete, layout.partial) == (3612, 73, 34)
    assert layout.clearance_um == pytest.approx(203.257805)
    target = load_silicon(PRICES).bonded_sites(4.476 * 4.064)
    assert layout.count - 5 == target
    assert wafer(200).count < target and target > wafer(across=102.5).count
    assert wafer(150).count == 3604
    assert wafer(margin_um=200).count >= target
    with pytest.raises(ValueError):
        wafer(across=4000)
    with pytest.raises(ValueError):
        wafer(102.5005)
    standard = cut()
    assert standard.common_nm == 10700 and standard.rim_nm == 22500 and standard.usable
    assert cut(0, 0).common_nm == 12_500
    assert cut(233).usable and not cut(234).usable
    assert not cut(depth_nm=107_000).usable
    assert not cut(700, 0, 60_000).usable
    wide = cut(depth_nm=110_000, street_nm=15_000)
    assert wide.usable and wide.common_nm == 13_200
    assert wafer(105, 200, street_nm=15_000, x0=1920, y0=7500).count == 3605
    assert R["etched"](street=0.015) == pytest.approx(129.009409)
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
    n = math.floor((1085 - 2 * 1.75) / 1.75)
    rows = math.floor((1004 - 2 * 1.75) / 1.75)
    frac = n * rows * 16 * 1.75**2 / (4476 * 4064)
    assert (n, rows, 16 * n * rows) == (618, 571, 5646048)
    assert frac > 0.94
    assert 1 / (0.94 / 0.88 + 0.06 / 1.2) < 0.90
    assert 1 / (frac / 0.8 + (1 - frac) / 1.2) <= 0.82
    w = load_silicon(PRICES).breakdown(_machine())["power_w"]
    assert w == pytest.approx(load_silicon(PRICES).static_w + 82.962816)
    peak = w + 8 * (2.048 * 0.88 - 1.6 * 0.77)
    warm = peak + 8.192 * 0.54
    assert R["temperature"](warm, cooler=4.0) < 85 < R["temperature"](warm, cooler=5.8)
    assert R["temperature"](warm, inlet=20) < 85 < R["temperature"](warm, inlet=26)
    assert R["temperature"](warm, silicon=140) < 85 < R["temperature"](warm, silicon=260)
    assert R["temperature"](warm, interface=0.9) < 85 < R["temperature"](warm, interface=1.2)


def test_process_cost() -> None:
    etched = R["etched"]
    current = etched()
    _, selected, previous, peer = R["comparison"]()[2]
    assert selected == current == pytest.approx(128.840067)
    assert previous == pytest.approx(147.287849) and peer == pytest.approx(154.259173)
    assert current < etched(test=0.57) < etched(test=1.61) < previous < peer
    assert etched(test=2 * R["grouped_fee"]()) == pytest.approx(132.011342)
    assert current < R["shared"](current) < R["shared"](previous, math.sqrt(4.848 * 3.768))
    assert R["comparison"](independent=True)[2][1:] == pytest.approx(
        (156.444697, 186.151968, 195.717698)
    )
    published = R["comparison"]()[1][3]
    assert etched(wafer=1.19 * 5992, loss=0.01) < previous < etched(wafer=1.20 * 5992, loss=0.01)
    assert etched(wafer=1.25 * 5992, loss=0.01) < published < etched(wafer=1.25 * 5992, loss=0.02)
    assert published == pytest.approx(153.195151)
    for comparison in [peer, previous, published]:
        for loss in (0.0, 0.01):
            usd, fraction = R["headroom"](comparison, loss)
            assert etched(extra=usd, loss=loss) == pytest.approx(comparison)
            assert etched(loss=fraction) == pytest.approx(comparison)
            assert etched(wafer=5992 + usd / 6, loss=loss) == pytest.approx(comparison)


def test_grouped_stacks() -> None:
    m = _machine()
    for devices, target in [
        (8, (18.190464, 125.668793, 9.627486)),
        (4, (36.185856, 130.804696, 9.410123)),
        (2, (71.944320, 141.181754, 9.107397)),
    ]:
        assert R["stack_count"](m, devices) == pytest.approx(target, abs=1e-6)
    assert m == _machine()
    with pytest.raises(ValueError):
        R["stack_count"](m, 3)


def test_yield_and_prices() -> None:
    for bond, saved in [(0.95, 33.326483), (0.97, 25.799670), (0.995, 18.447782)]:
        _, a, b, c = R["comparison"](bond)[2]
        assert a < b < c
        assert b - a == pytest.approx(saved, abs=1e-6)
        assert c > R["comparison"](bond)[1][3] > a
    for wafer, target in [(4988, 114.128121), (5239, 117.806108), (5992, 128.840067)]:
        _, a, b, c = R["comparison"](wafer=wafer)[2]
        assert a == pytest.approx(target) and a < b < c
    assert R["area_control"](ctrl=0.35)[1] == pytest.approx(130.931192)
    assert R["area_control"](extra=0.8)[1] == pytest.approx(134.588783)


def test_shared_sensing() -> None:
    assert L["array_check"]() * 16 * 6 == CAPACITY
    for coords in [(1, 0, 0, 2), (0, 64, 0, 1), (0, 8, 488, 2), (1, 1, 1, 1040), (12, 1, 0, 1024)]:
        with pytest.raises(ValueError):
            L["address"](*coords)
    with pytest.raises(ValueError):
        L["cell"](64, 0, 0, 1)
    assert L["pitch_budget"]() == pytest.approx((1.417143, 2.264711))
    assert L["packing"]() == (34304, 33152, 1114880000)
    assert sum(L["mat_lines"](x) == 1040 for x in range(32)) == 24
    assert L["size"]() == pytest.approx((24 * 1076 + 8 * 1060) * 65 * 500 * 0.0008 * 83 / 71)
    assert L["size"]() < 1085 * 1004 < L["size"](cell_area=0.0009)
    assert L["cross_check"]() == pytest.approx(1123069.314396)
    assert L["cross_check"](spare=(8, 16)) < L["cross_check"](spare=(0, 16)) < 1085 * 1004
    assert 1085 * 1004 < L["cross_check"]() < L["cross_check"](uniform=True)
    assert L["density_check"](0.83, 0.59) > L["density_check"](0.83) > 1085 * 1004
    assert L["sell"](L["size"]()) == pytest.approx((4.476 * 4.064, R["etched"]()))
    assert L["sell"](L["size"](cell_area=0.001))[1] == pytest.approx(154.918319)
    assert L["opens"]() == (3031040, 173696)
    assert L["opens"](15) == (3031040, 178816)
    raw = load_silicon(PRICES).static_w + 82.962816 + 8 * (2.048 * 0.88 - 1.6 * 0.77)
    assert raw + 8.192 * 0.54 + sum(L["opens"](15)) * 6e-6 / 9.70282 < 113.48


def test_spare_taps() -> None:
    assert L["repair_check"]() == (17137, 0)
    assert L["repair_check"](guard=0) == (17073, 120)
    with pytest.raises(AssertionError):
        L["repair_check"](guard=-1)


def test_protection() -> None:
    ecc = runpy.run_path(str(EXP / "ecc/check.py"))
    assert ecc["exhaust"]() == (1036, 30, math.comb(1066, 2))
    assert ecc["page_proof"]() == ([8, 12, 16, 20, 24, 25, 25, 25], 496)
    with pytest.raises(ValueError):
        ecc["location"](0, 0, 6, 0, 0, 0)
    assert L["burst_check"]() == (49008, 16320)
    # The second raw background alternates in physical mat coordinates.
    for beat, row, wire in itertools.product(range(16), (0, 1, 487, 488, 975), range(1036)):
        _, _, line, bit = L["cell"](0, row, beat, wire)
        phase = (wire // 32 if wire < 1024 else wire) ^ beat ^ row
        assert (line ^ bit ^ phase) % 2 == 0


def test_terminal_access() -> None:
    assert 16 * 2 * 256 * 128 == 256 * 4096
    for panels, body, head in [(14, 766509, 844817), (15, 788302, 880960)]:
        for last, pages, overlap in [(False, 34320, body), (True, 32128, head)]:
            assert L["fifo"](last, panels=panels) == (32 * pages, overlap, 0)
            n, busy, conflicts = L["fifo"](last, panels=panels, slip=1)
            assert n == 32 * pages and busy == conflicts > 0


def test_staggered_banks() -> None:
    d = runpy.run_path(str(EXP / "distribution.py"))
    assert d["connections"]() == (16, 39, 3)
    assert 16 * 2 * 8 * 256 * 16 == 256 * 4096
    for panels, head, wrap, overlap, slip, late in [
        (14, False, 1400, 6168242, 6164754, 47),
        (14, True, 1728, 6722094, 6725292, 337),
        (15, False, 1400, 6331324, 6328572, 47),
        (15, True, 1840, 6858456, 6872112, 417),
    ]:
        pages = 32128 if head else 34320
        n = pages * 32 * 8
        for frequent in (False, True):
            assert d["schedule"](head, panels, frequent) == (pages, wrap, 16)
            assert d["banks"](head, panels, frequent) == (n, overlap, 0, 35, late)
            assert d["banks"](head, panels, frequent, 1) == (n, slip, slip, 34, late + 1)


def test_peer_and_host_edges() -> None:
    pads = L["pad_map"]()
    assert len(pads) == 49 * 44 and 49 * 90 <= 4428 and 44 * 90 <= 4016
    assert sum(s == "P" for s in pads.values()) == sum(s == "G" for s in pads.values()) == 925
    assert 1.15 * 100.54 < 925 * 0.2 * 0.63 < 1.16 * 100.54
    for (x, y), name in pads.items():
        if name.startswith("E"):
            other = pads[48 - x, y]
            assert (
                other.startswith("W")
                and name[1:] == other[1:3] + ("TX" if other[3:5] == "RX" else "RX") + other[5:]
            )
    assert 4 * 4.476 + 3 < 30 and 2 * 4.064 + 1 < 19
    assert 30 * 19 < 4 * 8 * 4.476 * 4.064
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
    for row in (0, 1, 487, 488, 975):
        seen = set()
        for i in range(row * 3072, (row + 1) * 3072):
            port, plane, pair, rr = R["locate"](i)
            assert rr == row and 0 <= pair < 32
            assert (plane, pair) == ((i // 256) % 6, i // 16 % 16 + 16 * (i // 1536 % 2))
            for bank in (pair, pair + 32):
                assert R["inverse"](port, plane, bank, row) == i
                seen.add((port, plane, bank))
        assert len(seen) == 16 * 6 * 64


def test_page_ledger() -> None:
    r = R["step"](_machine(), packed=True)
    assert r["capacity_used"] == {"host": 0, "sram": 0, "stacked_dram": 11504713728}
    assert math.floor(r["capacity_limit"]["stacked_dram"] / 4096) == R["LIMIT"] == 2848358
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
    assert R["END_AT"] * 16 == 2829088 == R["LIMIT"] - 19270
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
    assert R["scratch"]() == (850, 718, 776)
    assert R["scratch"](panels=15) == (854, 718, 788)
    assert (
        max(R["scratch"](panels=15)) * 4096
        < r["capacity_limit"]["sram"]
        < max(R["scratch"](21)) * 4096
    )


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


@pytest.mark.parametrize("panels", [14, 15])
def test_streams(panels: int) -> None:
    cfg = R["Config"](panels=panels)
    assert cfg.interval == 192 and cfg.exchange == 6466
    assert cfg.bandwidth == 1600 < 16 * 4096 * 16 / (16 * 32 + 100)
    assert (16 * 128 + 2048 + 4096) * 1e9 == 8192e9
    for phase in range(32):
        s = R["Stream"](phase, cfg)
        s.layer()
        check_trace(s)
        read, write, both = R["control"](s)
        assert read == len(s.events) == (2257 if panels == 14 else 2185)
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
    waves = 18 if panels == 14 else 17
    assert R["control"](s)[0] == 128 * waves
    assert len(s.restarts) == waves - 1
    for i, k in enumerate(s.restarts, 1):
        _, end, _, stop = s.events[128 * i - 1]
        assert k == math.ceil(end / 16)
        assert s.restarts[k] == stop + cfg.delay + 53 + 32 + 16 + cfg.delay
    check_trace(s)
    with pytest.raises(ValueError):
        R["Stream"](0, R["Config"](groups=3))


@pytest.mark.parametrize("panels", [14, 15])
def test_product_order_and_ports(panels: int) -> None:
    """Check packet placement, including staggered K and V reads through the same ports."""
    cfg = R["Config"](panels=panels)
    s = R["Stream"](0, cfg)
    s.layer()
    packets = iter(s.events)
    assert next(packets)[:2] == (0, 16)

    def matrix(widths: list[int], k: int) -> None:
        for width in widths:
            for _ in range(k // 64):
                a, z, start, end = next(packets)
                assert z - a == width <= panels and end - start == 32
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
    out = [13] * 8 + [12] * 2 if panels == 14 else [15] * 2 + [14] * 7
    matrix(out, 1024)
    assert s.edges[1] == begin + cfg.delay + 135 * cfg.interval + 64 + 49 + 144
    assert s.edges[2] + 140 + cfg.refresh_time == s.restarts[801]
    assert s.restarts[801] + cfg.gap <= s.fill[801]
    matrix([14] * 8, 8192)
    matrix(out, 3584)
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
            assert merge[i] + 183 <= merge[i + 1]
        # Two slots for P. A reader uses 64 ns of its slot.
        if i + 2 < paths:
            assert pv[i] + 64 <= score[i + 2]
        if i + 4 < paths:
            assert merge[i] + 183 <= score[i + 4]
        assert merge[i] + 183 <= stop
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
    assert R["surplus"]() == 128
    refreshed = set()
    for step, layer, barrier in itertools.product(range(2), range(80), range(2)):
        index = ((step * 80 + layer) * 2 + barrier) * 37
        for slot in range(index, index + 37):
            base = (slot % 11712) * 16 * 16
            _, plane, pair, row = R["locate"](base)
            refreshed.add((plane, pair, row))
    assert len(refreshed) == 6 * 2 * 976
    d = _machine()

    def trial(**kwargs: Any) -> float:
        c = R["Config"](**kwargs)
        s = R["simulated"](d, c)
        v = R["replay"](s, c)
        return float(v[1])

    good = trial()
    assert R["step"](d)["tpot"] * 1000 < good < 10
    assert good == pytest.approx(9.91363377551, abs=1e-8)
    assert good * cfg.rotation < 32
    assert trial(reread=True) < 10 < trial(interleave=False)
    assert trial(tick=198) < 10 < trial(tick=200)
    assert trial(panels=13) > 10
    assert trial(panels=15) == pytest.approx(9.702822, abs=1e-6)
    for panels in (14, 15):
        assert trial(panels=panels, frequent=True) == trial(panels=panels)
    assert trial(slices=2) > 10
    assert trial(panels=15, hop=200) < 10 < trial(panels=15, hop=210)
    assert trial(panels=15, burst=34) < 10
    assert trial(panels=15, clock=1.90) < 10 < trial(panels=15, clock=1.88)
    stress = {"panels": 15, "hop": 100, "gap": 120, "reread": True}
    assert trial(**stress) < 10 < trial(**stress, burst=34)
    assert trial(hop=111) < 10 < trial(hop=112)
    assert trial(score_ops=10) > 10
    assert trial(gap=120) > 10 and trial(burst=36) > 10


def test_refresh_programs() -> None:
    ctrl = runpy.run_path(str(EXP / "control/image.py"))
    for panels, span, short, long, size, begin, last, overlap, extra in [
        (14, 108527, 15875974, 19841310, 9076, 4638, 6772, 766509, 173696),
        (15, 105987, 15972494, 19844480, 8886, 4566, 6710, 788302, 178816),
    ]:
        words, positions = ctrl["audit"](panels, True)
        assert len(words) == size and positions[0] == (span - 27, 0, 2381)
        assert positions[1][1:] == (begin, last)
        for indices in (
            [*range(2381), *range(begin, last)],
            [*range(2381, begin), *range(last, size)],
        ):
            assert len({i % 8192 for i in indices}) == len(indices)
        assert L["fifo"](False, panels=panels, frequent=True) == (1098240, overlap, 0)
        assert L["opens"](panels, True) == (3932160, extra)
        assert short < 16_000_000 < long < 20_000_000
        # Replay a circular pointer directly. Place all overhead outside the layer run.
        for mode, bound in [(False, long), (True, short)]:
            _, events, _ = ctrl["program"](False, panels, mode)
            times = [e.time for e in events if e.args[0] == 3]
            assert ctrl["retention"](panels, mode) == (span, 80 * len(times), bound)
            stamps = [
                step * 10_000_000 + layer * span + t
                for step in range(3)
                for layer in range(80)
                for t in times
            ]
            # Include all starting phases in a step, even those crossing two boundaries.
            assert len(stamps) >= 11712 + len(times) * 80
            waits = [stamps[i + 11712] - stamps[i] for i in range(len(times) * 80)]
            assert max(waits) == bound
        assert R["Config"](panels=panels, frequent=True).refresh_time == 4800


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
    hot = sizing.vary(m, "peak.fp8", PEAK * 20 / 14)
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
    # The engine visits equal-cost points in grid order. Verify both ties.
    by_grid = sorted(passing, key=lambda row: (row[0], row[2], row[3]))
    assert by_grid[0] == pytest.approx((best["cost"], best["tpot_s"], 8, PEAK, 0))
    assert by_grid[1] == pytest.approx((best["cost"], 0.00920953799788, 8, 15 * 8192e9, 0))
    assert by_grid[0][0] == by_grid[1][0]
    assert {(n, int(peak / 8192e9)) for _, _, n, peak, _ in passing} == {(8, 14), (8, 15)}
    for panels in (16, 17):
        assert "power" in str(book.excluded(sizing.vary(m, "peak.fp8", panels * 8192e9)))


def test_spatial_limits() -> None:
    study = runpy.run_path(str(EXP / "spreading.py"))
    study["verify"]()
    mesh = study["Mesh"](150, 128)
    q, solve = study["heat"], study["solve"]
    book = load_silicon(PRICES)
    w = book.breakdown(_machine())["power_w"]
    assert w == pytest.approx(95.092816)
    # The finer 600 by 512 grid has a slightly higher peak. Round up there.
    assert book.power_cap_w == math.floor(w * 68 / (81.31 - 17) * 100) / 100 == 100.54
    for panels in (14, 15):
        nominal = q(mesh, panels, stress=False)
        stress = q(mesh, panels)
        expected = w + (panels - 14) * 8.192 * 0.54
        assert mesh.integrate(nominal) == pytest.approx(expected)
        assert mesh.integrate(stress) == pytest.approx(
            expected + 8 * (2.048 * 0.88 - 1.6 * 0.77) + study["extra"](panels)
        )
        peak = 17 + solve(mesh, nominal, k=0.120).max()
        assert peak == pytest.approx(81.2717 if panels == 14 else 81.3348, abs=0.001)
        assert expected < book.power_cap_w < 68 * expected / (peak - 17)
        assert 17 + solve(mesh, stress, k=0.120).max() < 85
        assert 17 + solve(mesh, stress, k=0.120, logic=0.010).max() > 85
        bad = solve(mesh, stress, k=0.120, filled=0.88)
        assert bad.max() + 17 > 87
        assert solve(mesh, stress, k=0.120, filled=0.88, logic=0.040).max() + 17 < 85
        moved = q(mesh, panels, move=True)
        assert mesh.integrate(stress) == pytest.approx(mesh.integrate(moved))
        assert solve(mesh, moved, k=0.120, filled=0.88).max() < bad.max()
    cut = runpy.run_path(str(EXP / "singulation.py"))["cut"]
    assert not cut(depth_nm=130_000).usable
    assert cut(depth_nm=130_000, street_nm=15_000).usable


def test_screening() -> None:
    interval = 6 * 4.476 * 4.064 / 50
    march, check = R["probe_budget"](16, 32, 6, 976)
    assert (march, check) == (1767887360, 12045056)
    assert march + check <= interval * 1e9 and check <= 0.018 * interval * 1e9
    side = math.sqrt(4.476 * 4.064)
    assert R["screen_seconds"](side, 6) == pytest.approx(13 * interval)
    assert R["fee"](side, 6, interface=0.018) == 0.88
    assert R["fee"](side, 6) == 1.61
    matrix = {k: (a, b, c) for k, a, b, c in R["comparison"]()}
    assert matrix["before test"] == pytest.approx((125.668793, 144.100223, 150.889771))
    assert matrix["all ports"] == pytest.approx((127.959158, 146.313853, 153.195151))
    assert matrix["eight ports"] == pytest.approx((128.840067, 147.287849, 154.259173))
    assert matrix["four ports"] == pytest.approx((130.689978, 149.235843, 156.209879))
    assert matrix["short"] == pytest.approx((133.420797, 153.043285, 160.199960))
    assert matrix["full"] == pytest.approx((139.851437, 160.569624, 168.091454))
    assert matrix["full twice"] == pytest.approx((154.034080, 177.039025, 185.293138))
    assert matrix["flat $10"] == pytest.approx((213.759748, 232.645388, 239.558242))
    _, a, b, c = R["comparison"](0.95)[2]
    assert (a, b, c) == pytest.approx((168.901638, 202.228121, 211.803294))
    assert a < b < c


def test_grouped_screen() -> None:
    sc = runpy.run_path(str(EXP / "screen/screen.py"))
    interval = 6 * 4.476 * 4.064 / 50
    commands = 6 * (44 * 2 * 32 * 976 + 16 * 4 * 1036 + 4)
    assert commands == 16_888_344
    for ns in (164, 200, 214, 215, 216, 224, 225, 228):
        a, b, c, d = sc["budget"](8, ns)
        assert a + b + c + d == commands * ns + 342 * 1_171_200
        assert (a + b <= 1.75 * interval * 1e9) == (ns <= 214)
        assert c + d <= 0.108 * interval * 1e9
    assert sum(sc["budget"](8, 216)[:2]) == 3_843_035_136
    assert sum(sc["budget"](8, 216)[2:]) == 205_397_568
    gap = 16_000_000 - 1_171_200
    assert gap // 216 == 68_651
    assert math.ceil(624640 / (gap // 216)) == 10
    assert gap // 216 > 62464
    assert 3_843_035_136 + 24 * 1_171_200 == 3_871_143_936 > 1.75 * interval * 1e9
    assert sum(sc["budget"](8, 200)[:2]) > 1.5 * interval * 1e9
    assert sum(sc["budget"](8, 229)[:2]) > 1.75 * interval * 1e9
    assert sum(sc["budget"](8, 250)) > 1.858 * interval * 1e9
    floor = 1.75 * interval
    actual = 3.6431872 + 0.287748848
    assert actual > floor
    seconds = max(floor, actual) + 1.108 * interval
    assert R["grouped_fee"]() == math.ceil(seconds * 3.82 * 321.943 / 218.056) / 100 == 0.36
    bist = 16580.50722 * 1e-6 / 0.4 + 4 * (9.936 * 9.99 + 8.64**2) * 1e-6
    bist += 128 * 6.912 * 8.64 * 1e-6
    assert bist == pytest.approx(0.04979102805)
    assert math.ceil(bist * 100) / 100 == 0.05
    sc["validate"]()


def test_retention_screen() -> None:
    sc = runpy.run_path(str(EXP / "screen/screen.py"))
    hold = sc["retention"]
    added, bits, alarms = hold()
    assert added == 64_000_000
    assert bits == 2_998_272 * 32 * 1036 == 99_398_713_344
    assert alarms == 2 * 11_712
    assert hold(16_171_200)[2] == hold(18_000_000)[2] == 0
    assert hold(18_000_002)[2] == alarms
    for invalid in (1_171_198, 32_000_001):
        with pytest.raises(ValueError):
            hold(invalid)
    allowance = 1.75 * 6 * 4.476 * 4.064 / 50 * 1e9
    for ns in (200, 210, 211, 216, 221, 222):
        total = sum(sc["budget"](8, ns)[:2]) + added
        assert total == 16_490_496 * ns + 242 * 1_171_200 + 2 * 30_828_800
        assert (total <= allowance) == (ns <= 210)
    assert allowance - sum(sc["budget"](8, 210)[:2]) - added == pytest.approx(11_905_280)
    assert sum(sc["budget"]()) + added == 3_842_219_200
    assert sum(sc["budget"](8, 216)[:2]) + added == 3_907_035_136


def test_service_rate_screen() -> None:
    # Two templates, queue, command pages and status. No extra SRAM capacity.
    assert 16 * 16 * 4096 == 1 << 20
    assert math.floor(3.75 * 256 * 0.95) > 2 * 256 + 256 + 32 + 2
    assert math.comb(16 * 1036, 2) == 137_373_600
    assert 6 * 16 * 1036 * 2 * 2 == 397_824
    assert 6 * 16 * 11 * 1600 == 1_689_600
    assert 50 * 8 + 8 + 32 * 2 <= 512
    size = 6 * (2 * (1 << 20) + 512)
    assert size == 12_585_984
    interval = 6 * 4.476 * 4.064 / 50
    allowance = 0.108 * interval
    sc = R["SCREEN"]
    raw = sum(sc["budget"](8, 200)[2:]) / 1e9
    assert raw == 0.199032
    core = 6 * 1600 / 1e9
    assert math.ceil(size / (allowance - raw - core)) == 342_878_688
    assert math.ceil(size / (allowance - raw - core - 0.006)) == 409_875_940
    charge = sc["extended_budget"]
    assert charge() == (3_930_936_048, 229_623_600, 36)
    assert charge(16) == (2_169_451_248, 229_623_600, 26)
    assert charge(4) == (7_482_014_448, 229_623_600, 57)
    assert charge(rate=256)[1] * 1e-9 > allowance
    assert charge(rate=20) == (4_170_392_448, 834_340_800, 41)
    assert R["etched"](test=0.41) == pytest.approx(129.280522)
    assert charge(access_ns=193)[0] <= interval * 1.75e9 < charge(access_ns=194)[0]
    assert charge(access_ns=216)[2] == 38
    assert charge(control_ns=1533)[0] <= interval * 1.75e9 < charge(control_ns=1534)[0]
    with pytest.raises(ValueError):
        charge(rate=0)
    with pytest.raises(ValueError):
        charge(control_ns=-1)


def test_full_rate_groups() -> None:
    trips = (921 + 16) * 2 * 6 * 4
    assert trips == 44976 and trips * 2048 == 92110848
    assert trips * 512 == 23027712
    assert trips * 2**20 == 47160754176
    assert trips * 512 * 16 * 1036 // 4 == 95426838528
    assert 2**21 + 8192 + 64 * trips == 4983808
    assert 6_000_000 + 6048 * trips + 4983808 * 1000 // 512 == 287_748_848
    assert 22 * 12 * 4 * 15 == 15840 and 22 * 12 * 4 * 5 == 5280
    assert 12 * (976 - 921) == 660
    assert R["END_AT"] * 16 <= 921 * 12 * 256


def test_optional_rewrite() -> None:
    sc = R["SCREEN"]
    assert 6 * (60 * 2 * 32 * 976 + 16 * 4 * 1036 + 4) == 22_884_888
    assert sum(sc["budget"](extended=True)) + 64_000_000 == 5_125_854_400
    assert sc["extended_budget"](extended=True) == (5_214_571_248, 229_623_600, 44)
    assert R["etched"](test=0.44) == pytest.approx(129.544795)
    assert sc["extended_budget"](rate=20, extended=True)[2] == 48


def test_open_row_writes() -> None:
    sc = R["SCREEN"]
    hits = sc["page_hits"](True)
    assert hits == (5_996_544, 5_996_304)
    assert sum(hits) == 2 * 4 * 4 * 6 * 2 * 976 * 32 - 240
    charge = sc["extended_budget"]
    assert charge(extended=True, hit_ns=200) == charge(extended=True)
    assert charge(extended=True, hit_ns=100) == (4_015_286_448, 229_623_600, 37)
    assert charge(extended=True, hit_ns=100, close_after_write=True)[2] == 40
    assert charge(extended=True, hit_ns=102)[2] == 37
    assert charge(extended=True, hit_ns=120)[2] == 38
    assert R["etched"](test=0.40) == pytest.approx(129.192431)
    for ns in (63, 201):
        with pytest.raises(ValueError):
            charge(extended=True, hit_ns=ns)
    with pytest.raises(ValueError):
        charge(4, extended=True, hit_ns=100)


def test_repair() -> None:
    repair = runpy.run_path(str(EXP / "control/repair.py"))
    assign, verify = repair["assign"], repair["verify"]
    encode, spare = repair["encode"], repair["destination"]
    assert (repair["LIVE"], repair["TOTAL"], repair["SLOTS"]) == (11052, 11712, 16)
    assert (R["ROWS"] - 960) * 12 * 256 < R["PAGES"] - R["LIMIT"]
    for group in range(11052):
        assert verify(assign([group]), [group]) == {group: spare(group, 0)}
    example = [*range(12), 134, 10799, 10800, 10925]
    expected = {group: spare(group, i) for i, group in enumerate(example)}
    assert verify([encode(g) for g in example], example) == expected
    assert repair["check"](example) == 16
    assert repair["check"]([0, 11051, 11051, 11052, 11711]) == 2
    # Group 1 can only use slot zero. Move group 0 out of the way.
    bad = [0, 1, *[spare(1, i) for i in range(1, 16)]]
    assert verify(assign(bad), bad) == {0: spare(0, 1), 1: spare(1, 0)}
    for case in ([*bad, spare(1, 0)], [-1], [11712], list(range(17))):
        with pytest.raises(ValueError):
            assign(case)
    table = assign([0])
    for bit in range(15):
        for slot in range(16):
            altered = table.copy()
            altered[slot] ^= 1 << bit
            with pytest.raises(ValueError):
                verify(altered, [0])
    for invalid in [table[1:], assign([]), [0, *table[:-1]], [encode(1), *table[1:]]]:
        with pytest.raises(ValueError):
            verify(invalid, [0])
    with pytest.raises(ValueError):
        verify(table, [0, spare(0, 0)])


def test_stream_image() -> None:
    ctrl = runpy.run_path(str(EXP / "control/image.py"))
    for panels, size, first, last, split, cut in [
        (14, 72432, 108500, 135558, 4616, 6750),
        (15, 70912, 105960, 134794, 4544, 6688),
    ]:
        image, entries = ctrl["audit"](panels)
        assert entries == [(first, 0, 2359), (last, split, cut)]
        assert len(image) * 8 == size < 32 * 4096
        writers = [*range(2359), *range(split, cut)]
        readers = [*range(2359, split), *range(cut, len(image))]
        for cmds in (writers, readers):
            assert len({addr % 8192 for addr in cmds}) == len(cmds)
        assert {i for i, word in enumerate(image) if word >> 63} == {
            2358,
            split - 1,
            cut - 1,
            len(image) - 1,
        }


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
    assert cfg.local - 16 > 15 * 64 * 4 + 128
    assert cfg.local - 16 > 2 * 4 * 64 * 4 + 256 + 64 + 256 + 512 + 128 + 256 + 256


def test_contacts() -> None:
    z = runpy.run_path(str(EXP / "bonds.py"))
    assert z["audit"]() == ({"S": 39296, "P": 14736, "G": 14736}, 729, 127)
    assert z["switched_w"]() == pytest.approx(1.0774020096)
    assert z["SPAN"] == 14
    assert z["connected"]((1, 2, 1, 2, 1, 2), ties=True)
    assert not z["connected"]((1, 2, 1, 2, 1, 2), ties=False)
    assert not z["connected"]((0, 3, 0, 0, 0, 0), ties=True)


@pytest.mark.parametrize("panels", [14, 15])
def test_early_normalization(panels: int) -> None:
    norm = runpy.run_path(str(EXP / "normalize.py"))
    check = norm["schedule"]
    for hot in (False, True):
        first, second = check(panels, hot, backed=True)
        assert (first.slack, second.slack) == (16, 17)
        for row in (first, second):
            assert row.overlap == 4064 and row.rows == 4096
            assert row.peak == 276 and row.active_ns == 4192 and not row.collisions
    assert check(panels, wait=31)[0].collisions == 128
    assert check(panels, wait=33)[0].collisions == 126
    assert check(panels, injection=81)[0].slack < 0
    assert 64 * 32 / 130 < 16 and R["Config"]().tick > 128 + 39 + 16
    assert 2 * 32 * 8192 / 740 + 64 < 800
    assert math.ceil(4 * 20480 / 740) + 64 < 215
    assert math.ceil(5 * 14336 / 740) + 64 < 215
    assert math.ceil(15 * 32 * 64 * 6 / 140) + 16 < 4096


def test_paired_charges() -> None:
    paired = runpy.run_path(str(EXP / "screen/paired/budget.py"))
    paired["check"]()
    assert paired["SITE"] == pytest.approx(R["SIDE"] ** 2)
    base = paired["budget"]()
    assert paired["card"](base.price) == pytest.approx(R["etched"]())
    assert paired["budget"](read=100).price == 38
    assert paired["budget"](cold=True).price == 52
    assert 122880 % 8 == 0 and 122880 * 900 // 8 + paired["REFRESH"] < 16_000_000
    assert 65536 * 200 + paired["REFRESH"] < 16_000_000
    logic = (204.032520 + 96 * 4.446900 + 16 * 1031.199660) / 0.40
    logic += 4 * (9.936 * 9.99 + 8.64**2) + 128 * 6.912 * 8.64
    assert logic * 1e-6 == pytest.approx(0.051165084)
    assert math.ceil(logic / 10000) / 100 == 0.06
    with pytest.raises(ValueError):
        paired["budget"](read=63)
