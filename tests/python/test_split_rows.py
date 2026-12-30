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


def test_geometry() -> None:
    m = _machine()
    b = load_silicon(PRICES)
    area = 4.752 * 4.064
    assert 4 * (1152 + 24) == 4752 - 2 * 24
    assert 4 * 1004 == 4064 - 2 * 24
    assert (1004 // 2 - 2) // 14 * (24 // 2 - 2) >= (1036 + 6 * 32) // 4 == 307
    assert R["footprint"]() == 4720
    assert R["footprint"](fraction=0.86) == 4804
    assert R["footprint"](pitch=4) == 4820
    assert R["footprint"](16 * 1.30 / 37.47) == 4864
    assert R["END_AT"] * 16 > 16 * 32 * 6 * 969 * 0.95
    blocks = 512 * 32.832 * 30.24 + 64 * 16.416 * 51.84 + 128 * 32.832 * 2.70
    assert blocks == pytest.approx(32 * 32.832 * (16 * 30.24 + 51.84 + 4 * 2.7))
    assert 32 * 32.832 < 1152 and 16 * 30.24 + 51.84 + 4 * 2.7 < 1004
    offsets = [i + i // 8 + 1 for i in range(32)]
    common = 32 * sum(range(64)) * 8
    assert common + 14 * sum(offsets) * 10 == 596736
    align = common + 15 * sum(offsets) * 10
    assert align == 602496
    assert 20 * 1036 * 16 * 0.2916 / 0.4 * 1e-6 < 0.25
    fanout = 16 * 192 * 16
    assert fanout * 0.2916e-6 / 0.40 < 0.04
    assert b.area_mm2(m) == pytest.approx(
        {
            "compute": 14 * blocks * 1e-6,
            "fixed": (1 - 16 * 45.43 / 800) * (4.704 * 4.016)
            + 2 * 0.23
            + 22 * 35.424 * 35.64 * 1e-6
            + 16 * 114.048 * 113.94 * 1e-6
            + 2 * 1.25
            + 16 * 1.004 * 0.024
            + (area - (4.704 * 4.016))
            + 0.05
            + 0.04
            + align * 0.2916e-6 / 0.4,
            "sram": 4.25 * 2**20 * 0.274e-6,
            "links": 14 * 0.15,
            "memory_interface": 2 * 5 / 16 + 0.25,
        }
    )
    assert b.stacked_layers(m) == pytest.approx((6, CAPACITY / 6))
    active = sum(b.area_mm2(m).values()) - (area - (4.704 * 4.016))
    assert active == pytest.approx(18.07120323072)
    assert active + blocks * 1e-6 < (4.704 * 4.016) < active + 2 * blocks * 1e-6
    assert active + blocks * 1e-6 == pytest.approx(18.64534823424)
    assert b.bonded_sites(area) == 3393
    assert [
        R["sites_in_disk"](4752, 2000, 12.5, cross=x, height_um=4064) for x in (False, True)
    ] == [3407, 3408]
    totals = b.breakdown(m)
    assert totals["area_mm2"] == pytest.approx(area)
    assert b.cost(m) == pytest.approx(R["etched"]())


def test_power() -> None:
    area = 4.752 * 4.064
    b = load_silicon(PRICES)
    totals = b.breakdown(_machine())
    fanout = 16 * 192 * 16
    align = 602496
    idle = math.ceil(100 * (area * 55 / 400 + 0.73 + 2 * 0.38 + 2 * 0.48)) / 100
    transfer = (align + 16 * 1036 * 16 / 2 + fanout) * 0.159318 / 16 / 1000
    ties = 16 * 1228 * (6 * (3 + 0.08) + 7 * 14 * 0.2) * 1e-15 * 1.2**2 * 1e9
    checks = 16 * 12 * 0.88e-3
    protect = 16 * (38.6184 + 0.325105) / 1000
    remap = 1.01505e-3
    monitors = 4 * 0.0984375e-3
    fixed = idle + transfer + ties + checks + protect + remap + monitors
    assert fixed == pytest.approx(14.7899979776, abs=1e-10)
    assert b.static_w == math.ceil(100 * fixed) / 100
    full = 512 * 7.99232 + 64 * 3.66836 + 128 * 0.159318
    assert math.ceil(100 * full / 8192) == 54
    watts = totals["power_w"]
    assert watts == pytest.approx(
        b.static_w + 114.688 * 0.54 + 8 * (1.6 * 0.77 + 8.192 * 0.143 + 0.1848 * 1.22)
    )
    limit = math.floor(100 * area * 58 / (3.6 + 0.2 + 6 * 0.82 + 70 / 130)) / 100
    high = watts + 8 * (2.048 * 0.88 - 1.6 * 0.77)
    assert watts < high < limit == pytest.approx(120.98)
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
    assert (fx, fy) == (23822.5, 32714.5)
    assert fx <= 26000 and fy <= 33000
    assert wafer(0, 0, x0=0, y0=0).count == R["sites_in_disk"](
        4752, 2000, 12.5, cross=True, height_um=4064
    )
    layout = wafer()
    assert (layout.count, layout.complete, layout.partial) == (3400, 68, 34)
    assert layout.clearance_um == pytest.approx(201.667167)
    target = load_silicon(PRICES).bonded_sites(4.752 * 4.064)
    assert layout.count - 7 == target
    assert wafer(200).count < target and target > wafer(across=102.5).count
    assert wafer(150).count == 3387
    assert wafer(margin_um=200).count >= target
    with pytest.raises(ValueError):
        wafer(across=4000)
    with pytest.raises(ValueError):
        wafer(102.5005)
    standard = cut()
    assert standard.common_nm == 10700 and standard.rim_nm == 22500 and standard.usable
    assert cut(0, 0).common_nm == 12_500
    assert cut(316).usable and not cut(317).usable
    assert not cut(depth_nm=107_000).usable
    assert not cut(700, 0, 60_000).usable
    wide = cut(depth_nm=110_000, street_nm=15_000)
    assert wide.usable and wide.common_nm == 13_200
    assert wafer(105, 200, street_nm=15_000, x0=2280, y0=2080).count == 3397
    assert R["etched"](street=0.015) == pytest.approx(137.344006)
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
    n = math.floor((1152 - 2 * 1.75) / 1.75)
    rows = math.floor((1004 - 2 * 1.75) / 1.75)
    frac = n * rows * 16 * 1.75**2 / (4752 * 4064)
    assert (n, rows, 16 * n * rows) == (656, 571, 5993216)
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
    assert selected == current == pytest.approx(137.190644)
    assert previous == pytest.approx(147.287849) and peer == pytest.approx(154.259173)
    assert current < etched(test=0.61) < previous < etched(test=1.70) < peer
    assert etched(test=2 * R["grouped_fee"]()) == pytest.approx(140.544480)
    assert current < R["shared"](current) < R["shared"](previous, math.sqrt(4.848 * 3.768))
    assert R["comparison"](independent=True)[2][1:] == pytest.approx(
        (167.317437, 186.151968, 195.717698)
    )
    published = R["comparison"]()[1][3]
    assert published == pytest.approx(153.195151)
    assert etched(wafer=1.10 * 5992) < previous < etched(wafer=1.10 * 5992, loss=0.01)
    assert etched(wafer=1.15 * 5992, loss=0.01) < published < etched(wafer=1.15 * 5992, loss=0.02)
    for comparison in [peer, previous, published]:
        for loss in (0.0, 0.01):
            usd, fraction = R["headroom"](comparison, loss)
            assert etched(extra=usd, loss=loss) == pytest.approx(comparison)
            assert etched(loss=fraction) == pytest.approx(comparison)
            assert etched(wafer=5992 + usd / 6, loss=loss) == pytest.approx(comparison)


def test_grouped_stacks() -> None:
    m = _machine()
    for devices, target in [
        (8, (19.312128, 133.836809, 9.627486)),
        (4, (38.429184, 139.659184, 9.410123)),
        (2, (76.404480, 151.551653, 9.107397)),
    ]:
        assert R["stack_count"](m, devices) == pytest.approx(target, abs=1e-6)
    assert m == _machine()
    with pytest.raises(ValueError):
        R["stack_count"](m, 3)


def test_yield_and_prices() -> None:
    for bond, saved in [(0.95, 22.375668), (0.97, 16.109026), (0.995, 10.097205)]:
        _, a, b, c = R["comparison"](bond)[2]
        assert a < b < c
        assert b - a == pytest.approx(saved, abs=1e-6)
        assert c > R["comparison"](bond)[1][3] > a
    for wafer, target in [(4988, 121.520997), (5239, 125.438409), (5992, 137.190644)]:
        _, a, b, c = R["comparison"](wafer=wafer)[2]
        assert a == pytest.approx(target) and a < b < c
    assert R["area_control"](ctrl=0.35)[1] == pytest.approx(137.846538)
    assert R["area_control"](extra=0.8)[1] == pytest.approx(141.346519)


def test_shared_sensing() -> None:
    assert L["array_check"]() * 16 * 6 == CAPACITY
    for coords in [(1, 0, 0, 2), (0, 64, 0, 1), (0, 8, 488, 2), (1, 0, 1, 528), (2, 1, 0, 512)]:
        with pytest.raises(ValueError):
            L["address"](*coords)
    with pytest.raises(ValueError):
        L["cell"](64, 0, 0, 1)
    assert L["pitch_budget"]() == pytest.approx((1.392641, 2.264711))
    assert pytest.approx(L["size"]()) == 64 * 65 * 500 * 548 * 0.0008 * 83 / 71
    assert L["size"]() < 1152 * 1004 < L["size"](cell_area=0.0009)
    assert L["density_check"](0.83) < 1152 * 1004 < L["density_check"](0.83, 0.59)
    assert L["sell"](L["size"]()) == pytest.approx((4.752 * 4.064, R["etched"]()))
    assert L["sell"](L["size"](cell_area=0.001))[1] == pytest.approx(158.677410)
    assert L["opens"]() == (3031040, 173696)
    assert L["opens"](15) == (3031040, 178816)
    raw = load_silicon(PRICES).static_w + 82.962816 + 8 * (2.048 * 0.88 - 1.6 * 0.77)
    assert raw + 8.192 * 0.54 + sum(L["opens"](15)) * 6e-6 / 9.76170 < 120.98


def test_protection() -> None:
    ecc = runpy.run_path(str(EXP / "ecc/check.py"))
    assert ecc["exhaust"]() == (1036, 30, math.comb(1066, 2))
    assert ecc["page_proof"]() == ([8, 12, 16, 20, 24, 25, 25, 25], 496)
    with pytest.raises(ValueError):
        ecc["location"](0, 0, 6, 0, 0, 0)
    assert L["burst_check"]() == (48288, 16064)
    # The second raw background alternates in physical mat coordinates.
    for beat, row, wire in itertools.product(range(16), (0, 1, 487, 488, 975), range(1036)):
        _, _, line, bit = L["cell"](0, row, beat, wire)
        phase = (wire // 32 if wire < 1024 else wire) ^ beat ^ row
        assert (line ^ bit ^ phase) % 2 == 0


def test_terminal_access() -> None:
    assert 16 * 2 * 384 * 128 == 384 * 4096
    for panels, body, head in [(14, 765858, 844817), (15, 787947, 880960)]:
        for last, pages, overlap in [(False, 34320, body), (True, 32128, head)]:
            assert L["fifo"](last, panels=panels) == (32 * pages, overlap, 0)
            n, busy, conflicts = L["fifo"](last, panels=panels, slip=1)
            assert n == 32 * pages and busy == conflicts > 0


def test_peer_and_host_edges() -> None:
    pads = L["pad_map"]()
    assert len(pads) == 52 * 44 and 52 * 90 <= 4704 and 44 * 90 <= 4016
    assert sum(s == "P" for s in pads.values()) == sum(s == "G" for s in pads.values()) == 991
    assert 991 * 0.2 * 0.63 > 120.98
    for (x, y), name in pads.items():
        if name.startswith("E"):
            other = pads[51 - x, y]
            assert (
                other.startswith("W")
                and name[1:] == other[1:3] + ("TX" if other[3:5] == "RX" else "RX") + other[5:]
            )
    assert 4 * 4.752 + 3 < 30 and 2 * 4.064 + 1 < 19
    assert 30 * 19 < 4 * 8 * 4.752 * 4.064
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
    assert R["scratch"]() == (976, 846, 904)
    assert R["scratch"](panels=15) == (980, 846, 916)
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
    assert good == pytest.approx(9.97251377551, abs=1e-8)
    assert good * cfg.rotation < 32
    assert trial(reread=True) < 10 < trial(interleave=False)
    assert trial(tick=194) < 10 < trial(tick=196)
    assert trial(panels=13) > 10
    assert trial(panels=15) == pytest.approx(9.761702, abs=1e-6)
    for panels in (14, 15):
        assert trial(panels=panels, frequent=True) == trial(panels=panels)
    assert trial(slices=2) > 10
    assert trial(panels=15, hop=150) < 10 < trial(panels=15, hop=200)
    assert trial(panels=15, burst=34) < 10
    assert trial(panels=15, clock=1.90) > 10
    stress = {"panels": 15, "hop": 100, "gap": 120, "reread": True}
    assert trial(**stress) < 10 < trial(**stress, burst=34)
    assert trial(hop=85) < 10 < trial(hop=90)
    assert trial(score_ops=10) > 10
    assert trial(gap=120) > 10 and trial(burst=36) > 10


def test_refresh_programs() -> None:
    ctrl = runpy.run_path(str(EXP / "control/image.py"))
    for panels, span, short, long, size, begin, last, overlap, extra in [
        (14, 109263, 15848006, 19840062, 9076, 4638, 6772, 765858, 173696),
        (15, 106723, 15944526, 19843232, 8886, 4566, 6710, 787947, 178816),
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
    assert by_grid[0][0] == by_grid[1][0] < by_grid[2][0]
    assert {(n, int(peak / 8192e9)) for _, _, n, peak, _ in passing} == {
        (8, i) for i in range(14, 18)
    }


def test_screening() -> None:
    interval = 6 * 4.752 * 4.064 / 50
    march, check = R["probe_budget"](16, 32, 6, 976)
    assert (march, check) == (1767887360, 12045056)
    assert march + check <= interval * 1e9 and check <= 0.018 * interval * 1e9
    side = math.sqrt(4.752 * 4.064)
    assert R["screen_seconds"](side, 6) == pytest.approx(13 * interval)
    assert R["fee"](side, 6, interface=0.018) == 0.93
    assert R["fee"](side, 6) == 1.70
    matrix = {k: (a, b, c) for k, a, b, c in R["comparison"]()}
    assert matrix["before test"] == pytest.approx((133.836809, 144.100223, 150.889771))
    assert matrix["all ports"] == pytest.approx((136.131539, 146.313853, 153.195151))
    assert matrix["eight ports"] == pytest.approx((137.190644, 147.287849, 154.259173))
    assert matrix["four ports"] == pytest.approx((139.220597, 149.235843, 156.209879))
    assert matrix["short"] == pytest.approx((142.044880, 153.043285, 160.199960))
    assert matrix["full"] == pytest.approx((148.840809, 160.569624, 168.091454))
    assert matrix["full twice"] == pytest.approx((163.844808, 177.039025, 185.293138))
    assert matrix["flat $10"] == pytest.approx((222.095630, 232.645388, 239.558242))
    _, a, b, c = R["comparison"](0.95)[2]
    assert (a, b, c) == pytest.approx((179.852453, 202.228121, 211.803294))
    assert a < b < c


def test_grouped_screen() -> None:
    sc = runpy.run_path(str(EXP / "screen/screen.py"))
    interval = 6 * 4.752 * 4.064 / 50
    commands = 6 * (44 * 2 * 32 * 976 + 16 * 4 * 1036 + 4)
    assert commands == 16_888_344
    for ns in (164, 200, 216, 225, 228):
        a, b, c, d = sc["budget"](8, ns)
        assert a + b + c + d == commands * ns + 342 * 1_171_200
        assert a + b <= 1.75 * interval * 1e9
        assert c + d <= 0.108 * interval * 1e9
    assert sum(sc["budget"](8, 216)[:2]) == 3_843_035_136
    assert sum(sc["budget"](8, 216)[2:]) == 205_397_568
    gap = 16_000_000 - 1_171_200
    assert gap // 216 == 68_651
    assert math.ceil(624640 / (gap // 216)) == 10
    assert gap // 216 > 62464
    assert 3_843_035_136 + 24 * 1_171_200 == 3_871_143_936 < 1.75 * interval * 1e9
    assert sum(sc["budget"](8, 200)[:2]) > 1.5 * interval * 1e9
    assert sum(sc["budget"](8, 229)[:2]) > 1.75 * interval * 1e9
    assert sum(sc["budget"](8, 250)) > 1.858 * interval * 1e9
    assert (
        R["grouped_fee"]() == math.ceil(2.858 * interval * 3.82 * 321.943 / 218.056) / 100 == 0.38
    )
    bist = 16577.64954 * 1e-6 / 0.4 + 4 * 35.424 * 35.64 * 1e-6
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
    allowance = 1.75 * 6 * 4.752 * 4.064 / 50 * 1e9
    for ns in (200, 216, 225, 226):
        total = sum(sc["budget"](8, ns)[:2]) + added
        assert total == 16_490_496 * ns + 242 * 1_171_200 + 2 * 30_828_800
        assert (total <= allowance) == (ns <= 225)
    assert allowance - sum(sc["budget"](8, 225)[:2]) - added == pytest.approx(97_280)
    assert sum(sc["budget"]()) + added == 3_842_219_200
    assert sum(sc["budget"](8, 216)[:2]) + added == 3_907_035_136


def test_service_rate_screen() -> None:
    # 16 pages on each port, all ports active. No extra SRAM capacity.
    assert 16 * 16 * 4096 == 1 << 20
    assert math.floor(4.25 * 256 * 0.95) > 2 * 256 + 384 + 32
    assert math.comb(16 * 1036, 2) == 137_373_600
    assert 6 * 16 * 1036 * 2 * 2 == 397_824
    assert 6 * 16 * 11 * 1575 == 1_663_200
    assert 50 * 8 + 8 + 32 * 2 <= 512  # program, status and disabled repair table
    size = 6 * (2 * (1 << 20) + 512)
    assert size == 12_585_984
    interval = 6 * 4.752 * 4.064 / 50
    allowance = 0.108 * interval
    budget = runpy.run_path(str(EXP / "screen/screen.py"))["budget"]
    raw = sum(budget(8, 200)[2:]) / 1e9
    assert raw == 0.199032
    core = 6 * 1575 / 1e9
    assert math.ceil(size / (allowance - raw - core)) == 245_610_230
    assert math.ceil(size / (allowance - raw - core - 0.006)) == 278_181_846

    def charge(mbps: int) -> tuple[float, float]:
        duration = raw + core + 0.006 + size / (mbps * 1e6)
        seconds = interval * 2.858 + max(0, duration - allowance)
        cost = math.ceil(seconds * 3.82 * 321.943 / 218.056) / 100
        return duration, R["etched"](test=cost)

    assert charge(512) == pytest.approx((0.22962345, 137.190644))
    assert charge(256)[0] > allowance
    assert charge(20) == pytest.approx((0.83434065, 137.455421))
    assert charge(512)[0] + (228 - 200) * 397848 * 1e-9 < allowance
    assert 0.04144412385 + 4 * 0.00126251136 < 0.05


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
        (14, 72432, 109236, 135558, 4616, 6750),
        (15, 70912, 106696, 134794, 4544, 6688),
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
