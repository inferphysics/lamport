"""Rebuild the card, check physical units and compare the grid to an exhaustive replay."""

from __future__ import annotations

import itertools
import json
import math
import runpy
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/split_rows"
PRICES = ROOT / "silicon/etched-rows.yaml"
R = runpy.run_path(str(EXP / "replay.py"))
L = runpy.run_path(str(EXP / "layout.py"))
PEAK = 14 * 32 * 64 * 2 * 2e9
CAPACITY = 16 * 64 * 4 * 1456 * 2048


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
    next(x for x in original["device"]["paths"] if x["id"] == "stack")["latency_ns"] = 120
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
    area = 3.000 * 5.904
    assert 4 * 738 == 3000 - 2 * 24
    assert 4 * 1464 == 5904 - 2 * 24
    assert 8 * (159 + 24) == 1464
    assert 3 * 3 * 16 * 8 >= 1056 + 36
    assert CAPACITY == 2 * 2 * 16 * 64 * 1456 * 2048
    assert R["PLANES"] == 4 and R["WAFERS"] == 2
    assert R["END_AT"] * 16 > 16 * 32 * 4 * 1454 * 0.95
    blocks = 512 * 32.832 * 25.38 + 64 * 16.416 * 51.84 + 128 * 32.832 * 2.70
    assert blocks == pytest.approx(32 * 32.832 * (16 * 25.38 + 51.84 + 4 * 2.7))
    assert 32 * 32.832 < 1464 and 16 * 25.38 + 51.84 + 4 * 2.7 < 738
    offsets = [i + i // 8 + 1 for i in range(32)]
    assert 15 * sum(offsets) * 10 == 86400
    delivery = 4 * 16 * 1024 + 2 * 39 * 1024 + 2 * 16384
    assert delivery == 178176
    align = 86400 + delivery
    steering = 128 * 24.192 * 25.92 + 312 * 131.328 * 2.97
    assert math.isclose(32 * 32.832, 8 * 131.328)
    assert 16 * 25.38 + 51.84 + 4 * (2.7 + 2.97) < 738
    assert steering * 1e-6 + align * 0.2916e-6 / 0.4 == pytest.approx(0.39483293184)
    assert 20 * 1056 * 16 * 0.2916 / 0.4 * 1e-6 < 0.25
    fanout = 16 * 192 * 16
    assert fanout * 0.2916e-6 / 0.40 < 0.04
    assert b.area_mm2(m) == pytest.approx(
        {
            "compute": 14 * blocks * 1e-6,
            "fixed": (1 - 16 * 45.43 / 800) * (2.952 * 5.856)
            + 2 * 0.23
            + 22 * 35.424 * 35.64 * 1e-6
            + 16 * 114.048 * 113.94 * 1e-6
            + 1.25
            + 0.67
            + 16 * 8 * 0.738 * 0.024
            + 0.05
            + (area - (2.952 * 5.856))
            + 0.06
            + 0.04
            + steering * 1e-6
            + align * 0.2916e-6 / 0.4,
            "sram": 3.75 * 2**20 * 0.274e-6,
            "links": 14 * 0.06,
            "memory_interface": 2 * 5 / 16 + 0.25,
        }
    )
    assert b.stacked_layers(m) == pytest.approx((2, CAPACITY / 2))
    active = sum(b.area_mm2(m).values()) - (area - (2.952 * 5.856))
    assert active == pytest.approx(16.6943725824)
    assert active + blocks * 1e-6 == pytest.approx(17.18682106368)
    assert active + blocks * 1e-6 < 2.952 * 5.856 < active + 2 * blocks * 1e-6
    assert b.bonded_sites(area) == 3706
    assert [
        R["sites_in_disk"](3000, 2000, 12.5, cross=x, height_um=5904) for x in (False, True)
    ] == [3717, 3708]
    assert b.breakdown(m)["area_mm2"] == pytest.approx(area)
    assert b.cost(m) == pytest.approx(R["etched"]())
    skip_area = 256 * (36.66870 + 66 * 4 * 0.10206 + 8 * 0.2916) / 0.40
    assert 40000 < skip_area < 50000


def test_power() -> None:
    area = 3 * 5.904
    b = load_silicon(PRICES)
    totals = b.breakdown(_machine())
    fanout = 16 * 192 * 16
    align = 264576
    idle = math.ceil(100 * (area * 55 / 400 + 0.73 + 0.38 + 0.20 + 2 * 0.48)) / 100
    transfer = (align + 16 * 1056 * 16 / 2 + fanout) * 0.159318 / 16 / 1000
    ties = 16 * 1092 * (2 * (12 + 0.32) + 3 * 20 * 0.2) * 1e-15 * 1.2**2 * 1e9
    checks = 16 * 32 * 1.1264e-3
    protect = 16 * (38.6184 + 0.325105) / 1000
    remap = 1.02562e-3
    monitors = (4 * (0.0979809 + 0.0480217) + 128 * 0.0301012) / 1000
    drive = (128 * 2.42303 + 312 * 2.29805) / 1000
    fixed = idle + transfer + ties + checks + protect + remap + monitors + drive
    stages = 2 * 16 * 1056 * 40.99004e-6 * 4
    extra = 16 * 1056 * 110 * 0.0928446 * 0.77**2 * 1e-6
    fixed += stages + extra + 256 * 50.83379e-6
    assert idle == 4.71 and transfer == pytest.approx(4.469825808)
    assert fixed == pytest.approx(17.98995576348119, abs=1e-9)
    assert b.static_w == 18.75 and 0.76 < b.static_w - fixed < 0.761
    full = 512 * 6.62679 + 64 * 3.66836 + 128 * 0.159318
    assert math.ceil(100 * full / 8192) == 45
    watts = totals["power_w"]
    assert watts == pytest.approx(
        b.static_w + 114.688 * 0.45 + 8 * (1.6 * 0.9856 + 8.192 * 0.143 + 0.1848 * 1.22)
    )
    stress = watts + 8 * (2.048 * 1.1264 - 1.6 * 0.9856)
    extra_rows = sum(L["opens"](14, True)) * 7.68e-6 / 9.627485
    high = stress + extra_rows
    assert watts == pytest.approx(94.150576)
    assert high == pytest.approx(103.33049)
    assert b.power_cap_w is not None
    assert watts < high < b.power_cap_w < high + 8.192 * 0.45
    assert b.power_cap_w == math.floor(high * math.sqrt((68 - 0.47) / (83.26 - 17))) == 104
    assert high * 200 / 191.44 > 107
    # Full swing per differential pair plus one serial load.
    assert (214.32 + 77) * 0.77**2 / 1000 < 0.9856 - 0.77


def test_streets() -> None:
    process = runpy.run_path(str(EXP / "singulation.py"))
    wafer, cut = process["wafer"], process["cut"]
    fx = process["NX"] * process["PX_UM"]
    fy = process["NY"] * process["PY_UM"] + process["EXTRA_UM"]
    assert (fx, fy) == (24100.0, 29685.0)
    assert fx <= 26000 and fy <= 33000
    assert wafer(0, 0, x0=0, y0=0).count == R["sites_in_disk"](
        3000, 2000, 12.5, cross=True, height_um=5904
    )
    layout = wafer()
    assert (layout.count, layout.complete, layout.partial) == (3706, 78, 33)
    assert layout.clearance_um == pytest.approx(155.0667242)
    target = load_silicon(PRICES).bonded_sites(3.000 * 5.904)
    assert layout.count == target
    assert wafer(200).count < target and target > wafer(across=102.5).count
    assert wafer(150).count == 3697
    assert wafer(margin_um=200, x0=2280, y0=20592).count == 3702
    assert R["etched"](counted=3702) > R["etched"]()
    with pytest.raises(ValueError):
        R["etched"](counted=0)
    with pytest.raises(ValueError):
        wafer(across=4000)
    with pytest.raises(ValueError):
        wafer(102.5005)
    standard = cut()
    assert standard.common_nm == 11500 and standard.rim_nm == 23300 and standard.usable
    assert cut(0, 0).common_nm == 12_500
    assert cut(699).usable and not cut(700).usable
    assert not cut(depth_nm=115_000).usable
    assert not cut(3300, 0, 60_000).usable
    wide = cut(depth_nm=110_000, street_nm=15_000)
    assert wide.usable and wide.common_nm == 14_000
    assert wafer(105, 175, street_nm=15_000, x0=969, y0=26738).count == 3701
    assert R["etched"](street=0.015) == pytest.approx(57.928569)
    with pytest.raises(ValueError):
        cut(street_nm=15_001)


def test_cooler_allowance() -> None:
    # 100 nm on each side, Si/oxide and dielectric boundary on the joint.
    r = 0.200 / 1.36 + 2 * 0.0036 + 1 / 150
    assert r < 0.20
    assert 0.200 / 1.25 + 2 * 0.0036 + 1 / 150 < 0.20
    s = runpy.run_path(str(EXP / "spreading.py"))
    assert s["WAFERS"] == R["WAFERS"]
    assert s["PREFETCH_W"] == pytest.approx(5.54054172672)
    assert s["AREA"] == pytest.approx(R["SIDE"] ** 2)
    w = load_silicon(PRICES).breakdown(_machine())["power_w"]
    nominal = 8 * 1.6 * 0.9856 + s["PREFETCH_W"]
    mem = s["MEMORY_W"] + s["extra"](14) + s["PREFETCH_W"]
    high = w + mem - nominal
    iso = R["uniform"]
    assert iso(w, nominal) < iso(high, mem) < 85
    assert iso(high, mem, far=1) < 85 < iso(high, mem, far=1, inlet=25)
    with pytest.raises(ValueError):
        iso(w, w + 1)
    mesh = s["Mesh"](25, 41)
    q = np.zeros((4, *mesh.shape))
    q[0] = (high - mem) / s["AREA"]
    q[1], q[2] = 0.45 * mem / s["AREA"], 0.55 * mem / s["AREA"]
    temp = s["solve"](mesh, q)
    np.testing.assert_allclose(temp[-1] + 17, iso(high, mem, far=0.55), atol=1e-7)


def test_memory_depth_and_price_controls() -> None:
    at_depth = R["levels_control"]
    for levels, blocks, area, price in (
        (87, 9, 26.345254, 87.609069),
        (96, 9, 26.345254, 87.609069),
        (112, 7, 20.589751, 67.581029),
        (120, 7, 20.589751, 67.581029),
        (128, 6, 17.712, 57.859582),
    ):
        assert at_depth(levels) == pytest.approx((blocks, area, price))
        assert (blocks - 1) * 2 * (levels - 6) < 1456 <= blocks * 2 * (levels - 6)
    for n in (6, 129):
        with pytest.raises(ValueError):
            at_depth(n)
    by_bit = R["product_cost"]
    assert by_bit(R["SIDE"], 2, 0.46, 0.37) == pytest.approx((10206.128947, 80.846176, 77.012648))
    assert by_bit(R["PEER"], 4, 0.82, 0.20) == pytest.approx((11084.997368, 116.978558, 109.768316))
    with pytest.raises(ValueError):
        by_bit(R["SIDE"], 0, 0.46, 0.37)
    peer = R["examples"]()[-1]
    for loss, price in ((0, 7506.95259), (0.01, 7369.29696), (0.05, 6818.67446), (0.1, 6130.39633)):
        assert R["etched"](loss=loss, wafer=price) == pytest.approx(peer)
    assert R["etched"](wafer=R["D1B"], independent=True, extra=2 * R["TSV"], test=0.74) > peer


def test_process_cost() -> None:
    etched = R["etched"]
    current = etched()
    prior, checked, peer = R["examples"]()
    assert (prior, checked, peer) == pytest.approx((70.968736, 112.622182, 68.179121))
    book = load_silicon(PRICES)
    assert R["TSV"] == 285 and R["RDL"] == 576
    assert book.wafer_price == 8000 + R["RDL"]
    assert R["BACK"] == 1146
    assert etched(extra=-1146) == pytest.approx(55.170531)
    assert current == pytest.approx(57.85958228637)
    assert R["D1A"] == 1327 and R["WAFER"] == 5308
    assert R["D1B"] == pytest.approx(6070.545455)
    assert R["OLD_WAFER"] < R["SCALED"] < R["WAFER"] < R["D1B"]
    assert etched(wafer=R["OLD_WAFER"]) == pytest.approx(55.368573)
    assert R["card"](R["PEER"], wafers=4, test=0.20) == pytest.approx(72.285585)
    assert R["card"](R["PRIOR"], wafers=4, test=0.35) == pytest.approx(75.166731)
    for usd in (R["SCALED"], R["WAFER"], R["D1B"], R["OLD_WAFER"], 9346):
        peer_cost = R["card"](R["PEER"], wafers=4, test=0.20, wafer=usd)
        assert etched(wafer=usd, test=0.74) < peer_cost
        assert etched(wafer=usd, loss=0.05) < peer_cost
    for cents in (27, 37, 56, 73, 74, 110):
        assert R["BATCH_TEST"]["card"](cents) == pytest.approx(etched(test=cents / 100))
    assert current < etched(extra=1146) < peer
    assert (
        current < etched(test=0.56) < etched(test=0.74) < etched(test=1.10) < peer < prior < checked
    )
    assert current < R["shared"](current) < R["shared"](peer, R["PEER"])
    assert R["comparison"](independent=True)[2][1:] == pytest.approx(
        (60.495540, 114.465965, 83.911530)
    )
    assert etched(independent=True, defects=0.18) < peer < etched(independent=True, defects=0.45)
    for other in (prior, checked, peer):
        for loss in (0.0, 0.01):
            usd, fraction = R["headroom"](other, loss)
            assert etched(extra=usd, loss=loss) == pytest.approx(other)
            assert etched(loss=fraction) == pytest.approx(other)
            assert etched(wafer=R["WAFER"] + usd / 2, loss=loss) == pytest.approx(other)
    assert etched(wafer=7506) < peer < etched(wafer=7507)
    assert etched(wafer=7200, loss=0.01) < peer < etched(wafer=7200, loss=0.03) < etched(wafer=9346)


def test_grouped_stacks() -> None:
    m = _machine()
    for devices, target in [
        (8, (17.712, 54.642060, 9.627486)),
        (4, (35.140608, 56.637952, 9.410123)),
        (2, (69.995520, 61.204516, 9.107397)),
    ]:
        assert R["stack_count"](m, devices) == pytest.approx(target, abs=1e-6)
    assert m == _machine()
    with pytest.raises(ValueError):
        R["stack_count"](m, 3)


def test_yield_and_prices() -> None:
    for bond, target in [(0.95, 63.123819), (0.97, 60.693646), (0.995, 57.859582)]:
        _, a, b, c = R["comparison"](bond)[2]
        assert a < c < b and a == pytest.approx(target, abs=1e-6)
        assert c > R["comparison"](bond)[1][3] > a
    for wafer, target in [(7110, 66.316249), (8000, 70.492960), (9346, 76.809648)]:
        _, a, b, c = R["comparison"](wafer=wafer)[2]
        assert a == pytest.approx(target) and a < c < b
    assert R["area_control"](ctrl=0.35)[1] == pytest.approx(57.859582)
    assert R["area_control"](extra=0.8)[1] == pytest.approx(58.623265)
    assert R["area_control"](extra=1.26)[1] == pytest.approx(60.141351)


def test_shared_sensing() -> None:
    assert L["geometry"]() == (6694109184, 6178471936, CAPACITY // 16)
    assert L["array_check"]() == (24576, 720, 196608)
    assert L["transfers"]() == (33152, 24576)
    for args in itertools.product(
        range(4), (0, 15, 16, 31), (0, 1, 243, 244, 1219, 1220, 1455), range(32)
    ):
        assert L["inverse"](*L["position"](*args)) == args
    for args2 in ((0, 0, 0, 0, 0, 122, 0), (1, 7, 63, 0, 10, 118, 0), (0, 1, 2, 1, 12, 0, 0)):
        with pytest.raises(ValueError):
            L["inverse"](*args2)
    for j in (1456, -1):
        with pytest.raises(ValueError):
            L["position"](0, 0, j, 0)
    assert L["geometry"]()[0] == 16 * 4 * 2 * 12 * 128 * 2 * 1064 * 8 * 2


def test_spare_taps() -> None:
    assert L["repair_check"]() == (68376, 1094016, 1056)
    # All selectable paths, including a spare at the last index.
    for mat in range(16):
        used = 64 + int(mat < 12)
        available = set(range(used + 1))
        for fault in range(66):
            final = {L["skip"](g, fault) for g in range(used)}
            # First run only links, forcing the otherwise missing lane into use.
            other = 0 if fault >= used else 65
            alternate = {L["skip"](g, other) for g in range(used)}
            assert len(final) == used and final | alternate == available
            assert fault not in final
            with pytest.raises(ValueError):
                L["unskip"](fault, fault)
    for w in range(1036):
        m, g = L["lane"](w)
        for i in (0, 15, 16, 31):
            part = (3, 31, 1455, i, w)
            pos = L["cell"](*part, fault=g)
            assert pos[-1] // 16 == g + 1
            assert L["address"](*pos, fault=g) == part
            assert (pos[-1] ^ i) & 15 == 0 and pos[1] == m // 2
    with pytest.raises(ValueError):
        L["skip"](65, 0)
    with pytest.raises(ValueError):
        L["lane"](1036)


def test_protection() -> None:
    ecc = runpy.run_path(str(EXP / "ecc/check.py"))
    assert ecc["exhaust"]() == (1036, 30, math.comb(1066, 2))
    assert ecc["page_proof"]() == ([8, 12, 16, 20, 24, 25, 25, 25], 496)
    with pytest.raises(ValueError):
        ecc["location"](0, 0, 4, 0, 0, 0)
    assert L["burst_check"]() == (24, 16656, 16576)
    assert L["checkerboard"]() == 1456 * 2 * 16
    for beat, row, wire in itertools.product(
        (0, 1, 15, 16, 31), (0, 243, 244, 1381, 1440, 1455), range(1036)
    ):
        _, _, x, arm, k, z, side, bit = L["cell"](2, 17, row, beat, wire, fault=0)
        phase = (wire // 32 if wire < 1024 else wire) ^ beat ^ row
        u = 2 * (24 * x + 12 * arm + k) + side
        assert (u ^ z ^ bit ^ phase) & 1 == 0


def test_terminal_access() -> None:
    assert 16 * 2 * 256 * 128 == 256 * 4096
    for panels, body, head in [(14, 770841, 839693), (15, 788368, 879840)]:
        for last, pages, overlap in [(False, 34320, body), (True, 32128, head)]:
            assert L["fifo"](last, panels=panels) == (32 * pages, overlap, 0)
            n, busy, conflicts = L["fifo"](last, panels=panels, slip=1)
            assert n == 32 * pages and busy == conflicts > 0


def test_staggered_banks() -> None:
    d = runpy.run_path(str(EXP / "distribution.py"))
    assert d["connections"]() == (16, 39, 3)
    assert 16 * 2 * 8 * 256 * 16 == 256 * 4096
    for panels, head, wrap, overlap, slip, late in [
        (14, False, 1400, 6142647, 6142688, 47),
        (14, True, 1728, 6568052, 6577200, 401),
        (15, False, 1400, 6268934, 6269796, 47),
        (15, True, 1840, 6822896, 6837952, 417),
    ]:
        pages = 32128 if head else 34320
        n = pages * 32 * 8
        for frequent in (False, True):
            assert d["schedule"](head, panels, frequent) == (pages, wrap, 16)
            assert d["banks"](head, panels, frequent) == (
                n,
                overlap,
                0,
                35,
                late,
            )
            assert d["banks"](head, panels, frequent, 1) == (
                n,
                slip,
                slip,
                34,
                late + 1,
            )


def test_peer_and_host_edges() -> None:
    pads = L["pad_map"]()
    assert len(pads) == 33 * 53
    actual = L["staggered"]()
    assert len(actual) == 41 * 73 - 20 == 2973
    assert {v for v in actual.values() if v not in {"P", "G"}} == set(pads.values()) - {"P", "G"}
    assert list(actual.values()).count("P") == 1333 and list(actual.values()).count("G") == 1334
    assert 103.34 < 1333 * 0.2 * 0.63
    for (x, y), name in actual.items():
        if name.startswith("E"):
            other = actual[3000 - x, y]
            assert other.startswith("W")
            assert name[1:] == other[1:3] + ("TX" if other[3:5] == "RX" else "RX") + other[5:]
    assert 4 * 3 + 3 < 26 and 2 * 5.904 + 1 < 18 and 26 * 18 < 4 * 8 * 3 * 5.904
    cfg = R["Config"]()
    assert cfg.link == pytest.approx(16 * 16 * 6 * 0.9 / 8)
    assert cfg.exchange == 14 * (75 + math.ceil(32768 / (cfg.link / 2))) + 96
    assert math.ceil(100 * 14 * 256 * 0.5 / (8 * (cfg.link + 12))) == 122


def test_redistribution() -> None:
    r = runpy.run_path(str(EXP / "rails.py"))
    back, front, bulk, lead = r["estimates"]()
    assert back < r["BACK"] and front < r["FRONT"]
    assert bulk < r["VIA"] and lead < r["LEAD"]
    pads = L["staggered"]()
    assert r["clearance"](pads) == (47, 80)
    assert len(r["taps"](pads)) == 2973
    v = r["vias"]()
    assert Counter(v.values()) == {"P": 3688, "G": 3686, "S": 306}
    assert len(v) == 16 * 8 * 60
    for x, y in v:
        assert (x - 39) % 738 % 12 == 0 and (y - 30) % 1464 % 183 == 0
    for f, z in itertools.product((0.2, 0.8, 1.0), (0, 0.5, 1.0)):
        assert 1 <= r["changed"](1, f, z) <= 1 / f
    with pytest.raises(ValueError):
        r["changed"](1, 0, 0.5)


def test_pad_reservation() -> None:
    r = runpy.run_path(str(EXP / "rails.py"))
    s = r["S"]
    mesh = s["Mesh"](125, 246)
    assert mesh.integrate(mesh.strips) == pytest.approx(1.133568)
    assert mesh.integrate(mesh.memory) == pytest.approx(16 * 8 * 0.738 * 0.159)
    assert mesh.integrate(mesh.banks) == pytest.approx(2.952 * 5.856)
    taps, g = s["links"](mesh, r["vias"](), res=0.13675, keep=0.25)
    assert taps.shape == (7374, 125 * 246)
    np.testing.assert_allclose(np.asarray(taps.sum(axis=1)), 1)
    assert g == pytest.approx(0.25 * 2.44e-8 * 290.15 / 0.13675)
    assert g > math.pi * 0.0025**2 / (2 * 0.01024 / 0.0012 + 4.2)
    with pytest.raises(ValueError):
        s["links"](mesh, r["vias"](), keep=1.1)


def test_branch_scan() -> None:
    """Re-solve directly for every branch, including a change in the limiting site."""
    r = runpy.run_path(str(EXP / "rails.py"))
    # One isolated contact and three sharing a node. Transfer between
    # the two back nodes is weak. The larger group redistributes more.
    c = r["coo_matrix"]([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]).tocsr()
    z = np.zeros((4, 4))
    for i, j, g in ((0, 2, 1.0), (1, 3, 1.0), (0, 1, 0.01), (2, 3, 0.01)):
        z[i, i] += g
        z[j, j] += g
        z[i, j] -= g
        z[j, i] -= g
    load = np.array([[0.0, 0.0], [0.0, 0.0], [1.02, 2.1], [3.0, 1.0]])
    a = np.hstack((c.toarray(), np.zeros((4, 2))))
    system = z + a.T @ a
    amps = a @ np.linalg.solve(system, load)
    lu = r["splu"](r["coo_matrix"](system).tocsc())
    result = r["worst_branch"](amps, c, lu, 1.0)
    assert amps[:, 0].argmax() == 0
    for fraction, peak in zip((1 - 0.2 * r["C4"], 0.8), result, strict=True):
        measured = []
        for i in range(4):
            new = system + (1 / fraction - 1) * np.outer(a[i], a[i])
            measured.append(a[i] @ np.linalg.solve(new, load) / fraction)
        np.testing.assert_allclose(peak, np.max(measured, axis=0))
    assert measured[0][0] < measured[1][0]


def test_rail_losses() -> None:
    r = runpy.run_path(str(EXP / "rails.py"))
    with pytest.raises(ValueError):
        r["grid"]({}, scale=0)
    rows = r["grid"](L["staggered"]())
    a, b, c, d, one, hot, near, raw, refresh = rows
    assert a.watts == pytest.approx(94.150576)
    assert b.watts == pytest.approx(103.330490)
    assert (b.heat_w, b.drop_mv, b.peak_ma, b.via_ma, b.lower_ma, b.whole_ma) == pytest.approx(
        (5.35603, 51.41395, 148.83568, 70.47079, 167.13226, 186.04460), abs=3e-5
    )
    assert a.peak_ma < b.peak_ma < b.lower_ma < b.whole_ma < 200
    assert max(x.via_ma for x in rows) < math.pi * 2.5**2 * 10
    assert a.peak_c < b.peak_c < c.peak_c < near.peak_c < 85 < d.peak_c
    assert hot.copper_c + 0.47 < 85 < hot.peak_c < one.copper_c
    assert max(x.whole_ma for x in rows) < 191.44
    assert max(raw.peak_c, refresh.peak_c) < 82
    cap = load_silicon(PRICES).power_cap_w
    assert cap is not None and b.watts < cap < min(x.limit_w for x in rows)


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
    for row in (0, 1, 727, 728, 1023, 1024, 1381, 1440, 1455):
        seen = set()
        for i in range(row * 2048, (row + 1) * 2048):
            port, plane, pair, rr = R["locate"](i)
            assert rr == row and 0 <= pair < 32
            assert (plane, pair) == ((i // 256) % 4, i // 16 % 16 + 16 * (i // 1024 % 2))
            for bank in (pair, pair + 32):
                assert R["inverse"](port, plane, bank, row) == i
                seen.add((port, plane, bank))
        assert len(seen) == 16 * 4 * 64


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
    assert cfg.bandwidth == 1600 < 16 * 4096 * 16 / (16 * 32 + 120)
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
        assert list(s.restarts.values()) == [
            s.fill[800] + 2 * cfg.burst + cfg.receive + cfg.refresh_time
        ]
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
    assert s.fill[800] + 2 * cfg.burst + cfg.receive + cfg.refresh_time == s.restarts[801]
    assert s.restarts[801] - cfg.refresh_time < s.edges[2] + 140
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
    assert cfg.rotation == 2 and cfg.refresh_time == 4440 < cfg.exchange
    assert R["surplus"]() == 192
    refreshed = set()
    for step, layer, barrier in itertools.product(range(2), range(80), range(2)):
        index = ((step * 80 + layer) * 2 + barrier) * 37
        for slot in range(index, index + 37):
            base = (slot % 11648) * 16 * 16
            _, plane, pair, row = R["locate"](base)
            refreshed.add((plane, pair, row))
    assert len(refreshed) == 4 * 2 * 1456
    d = _machine()

    def trial(**kwargs: Any) -> float:
        c = R["Config"](**kwargs)
        s = R["simulated"](d, c)
        v = R["replay"](s, c)
        return float(v[1])

    good = trial()
    assert R["step"](d)["tpot"] * 1000 < good < 10
    assert good == pytest.approx(9.87607377551, abs=1e-8)
    assert trial(advance=False) == pytest.approx(9.90679377551, abs=1e-8)
    assert trial(reread=True) == good
    assert trial(gap=132, frequent=True, advance=False) > 10
    assert trial(gap=132, frequent=True, hop=100, reread=True) == pytest.approx(9.989726)
    assert good * cfg.rotation < 32
    assert trial(reread=True) < 10 < trial(interleave=False)
    assert trial(tick=202) < 10 < trial(tick=203)
    assert trial(panels=13) > 10
    assert trial(panels=15) == pytest.approx(9.741422, abs=1e-6)
    for panels in (14, 15):
        assert trial(panels=panels, frequent=True) == trial(panels=panels)
    assert trial(slices=2) > 10
    assert trial(panels=15, hop=183) < 10 < trial(panels=15, hop=184)
    assert trial(panels=15, burst=34) < 10
    assert trial(panels=15, clock=1.90) < 10 < trial(panels=15, clock=1.88)
    stress = {"panels": 15, "hop": 100, "gap": 120, "reread": True}
    assert trial(**stress) < 10 < trial(**stress, burst=34)
    assert trial(hop=127) < 10 < trial(hop=128)
    assert trial(score_ops=10) > 10
    assert trial(gap=132) < 10 < trial(burst=33)
    assert trial(gap=146) < 10 < trial(gap=147)


@pytest.mark.parametrize("panels", [14, 15])
@pytest.mark.parametrize("frequent", [False, True])
def test_writeback_window(panels: int, frequent: bool) -> None:
    """Keep command and data gaps at both barriers. Test late append spill separately."""
    ctrl = runpy.run_path(str(EXP / "control/image.py"))
    span, events, _ = ctrl["program"](False, panels, frequent)
    cfg = R["Config"](panels=panels, frequent=frequent)
    stream = R["Stream"](0, cfg)
    stream.layer()
    # The last command before each refresh launches 32 beats.
    # Leave all receive stages and a full burst of quiet time after them.
    reads = [e.time for e in events if e.args[0] == 2]
    refresh = [e.time for e in events if e.args[0] == 3]
    writes = [e.time for e in events if e.args[0] == 4]
    starts = [refresh[0], refresh[cfg.refreshes]]
    for start, read in zip(starts, (reads[800], reads[-1]), strict=True):
        assert start - read == 2 * cfg.burst + cfg.receive
    assert span == stream.clock + cfg.exchange
    assert refresh[-1] + cfg.gap <= writes[0] - cfg.gap - cfg.encode - cfg.delay
    assert writes[0] - cfg.gap - cfg.encode - cfg.delay >= stream.clock
    assert writes[1] - writes[0] == cfg.write_ns == 192
    assert writes[1] + cfg.burst + cfg.delay <= span
    assert cfg.append_bytes == 3456 <= cfg.local
    tight = R["Config"](panels=panels, frequent=frequent, local=3455)
    other = R["Stream"](0, tight)
    other.layer()
    assert other.writeback()[1] == other.clock + tight.exchange
    # Make the exchange short. Late refresh and writes must extend the layer.
    slow = R["Config"](panels=panels, frequent=True, gap=150, reread=True)
    worst = R["Stream"](16, slow)
    worst.layer()
    at, append, done = worst.writeback()
    assert at + slow.refresh_time == append
    assert done == append + 2 * slow.write_ns > worst.clock + slow.exchange


def test_refresh_programs() -> None:
    ctrl = runpy.run_path(str(EXP / "control/image.py"))
    for panels, span, short, long, size, begin, last, overlap, extra in [
        (14, 108049, 15568311, 19735635, 9078, 4640, 6774, 770841, 173696),
        (15, 106461, 15633419, 19739665, 8888, 4568, 6712, 788368, 178816),
    ]:
        words, positions = ctrl["audit"](panels, True)
        assert len(words) == size and positions[0] == (span - 27, 0, 2383)
        assert positions[1][1:] == (begin, last)
        for indices in (
            [*range(2383), *range(begin, last)],
            [*range(2383, begin), *range(last, size)],
        ):
            assert len({i % 8192 for i in indices}) == len(indices)
        assert L["fifo"](False, panels=panels, frequent=True) == (1098240, overlap, 0)
        assert L["opens"](panels, True) == (4014080, extra)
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
            assert len(stamps) >= 11648 + len(times) * 80
            waits = [stamps[i + 11648] - stamps[i] for i in range(len(times) * 80)]
            assert max(waits) == bound
        assert R["Config"](panels=panels, frequent=True).refresh_time == 5880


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
    # Fifteen panels fit the area floor too. Only fourteen meet the stress limit.
    assert len(passing) == 3
    assert passing[0] == pytest.approx((best["cost"], best["tpot_s"], 8, PEAK, 0))
    assert passing[1] == pytest.approx((57.859582, 0.00921113799788, 8, 15 * 8192e9, 0))
    assert passing[2][0] == pytest.approx(59.133368)
    assert passing[2][2:] == (8, 16 * 8192e9, 0)
    assert "power" in str(book.excluded(sizing.vary(m, "peak.fp8", 17 * 8192e9)))


def test_vertical_geometry() -> None:
    z = runpy.run_path(str(EXP / "square.py"))
    available, need, slack, aspect, side = z["stairs"]()
    assert (available, need) == (2280, 2240)
    assert slack > 0.24 and aspect < 94 and side == pytest.approx(0.07)
    assert z["stairs"](feed=0.25)[0] < need
    assert z["assignment"]() == (2240, 24576, 192)
    tracks = z["tracks"]()
    assert tracks == pytest.approx((8, -43, 69, 15.35))
    # Length-aware packing passes, full-height tracks or a 105 nm grid do not.
    assert z["tracks"](horizontal=0.105)[0] < 0
    assert z["tracks"](cross=0.25)[2] < 0


def test_under_array_space() -> None:
    z = runpy.run_path(str(EXP / "square.py"))
    b = z["budget"]
    row = b()
    assert z["TILE_X"] * z["TILE_Y"] == pytest.approx(7265.664)
    assert row.ends == pytest.approx(81.834664)
    assert row.body == pytest.approx(386.3834)
    assert row.slack == pytest.approx(38.8346)
    assert b(sa=0.44).body > row.body > 0 > b(sa=0.76).body
    assert b(feature=15).ends < 0 and b(edge_scale=0.70).ends < 0
    assert b(io=0.98).slack > 0 and b(extra=0.17).body > 0
    assert b(sw=0.2).ends < 0
    with pytest.raises(ValueError):
        b(feature=0)


def test_etch_and_seam_limits() -> None:
    decks = runpy.run_path(str(EXP / "square.py"))["decks"]
    assert decks(1) == (128, 256.0, 40.0, 6)
    assert decks(2, width=60) == pytest.approx((127, 85.333333, 50, 7))
    assert decks(3) == (126, 86.0, 30.0, 7)
    assert decks(3, seam=0) == (128, 86.0, 30.0, 6)
    assert decks(4, seam=160) == (122, 64.0, 30.0, 7)
    assert R["levels_control"](126)[0] == 7
    for args in (
        {"count": 0},
        {"count": 129},
        {"count": 2, "shift": 40},
        {"count": 3, "seam": 5000},
    ):
        with pytest.raises(ValueError):
            decks(**args)


def test_charge_and_time_limits() -> None:
    z = runpy.run_path(str(EXP / "square.py"))
    cs, gap, end, area = z["cup"]()
    assert (cs, gap, end) == pytest.approx((4.748142437, 7, 13))
    leak = 0.02 + area * 2e8
    assert leak == pytest.approx(0.17336)
    assert z["bitline"]() == pytest.approx(20.093770115)
    margin = z["margin"]
    for offset in (40.4, 80.8):
        target = z["required"](leak=leak, offset=offset)
        assert abs(margin(target, leak=leak, offset=offset)) < 1e-10
        assert margin(cs, leak=leak, offset=offset) > 16
    assert margin(z["cup"](folded=False)[0], leak=leak, offset=80.8) < 0
    assert margin(4, leak=leak, offset=80.8) > 0
    assert margin(4, leak=leak, offset=80.8, supply=1000) < 0
    assert margin(4, leak=leak, offset=80.8, bl=z["bitline"](extra=2.0)) < 0
    with pytest.raises(ValueError):
        z["cup"](height=75)
    work = z["wire"]
    assert work(cell=cs) == pytest.approx((37.047985, 7.013314, 50.361714, 42.959849, 93.321563))
    assert work(cell=cs, drive=0.25)[1] < 13
    assert work(cell=cs, drive=0.25)[4] < 120 < work(cw=1.5)[4]
    assert work(select=2)[4] > 120
    assert work(cell=cs, line=2, extra=2)[4] > 120


def test_column_lines() -> None:
    z = runpy.run_path(str(EXP / "columns/bus.py"))
    nominal = z["check"]()
    assert nominal == pytest.approx((214.320388, 0.431791775, 0.00015151627))
    assert z["check"](z["Pair"](tap=6, drive=8000))[1] > 0.3
    assert z["check"](z["Pair"](tap=10, drive=8000))[1] < 0.3
    assert abs(nominal[1] - z["check"](samples=4)[1]) < 2e-6
    trunk = runpy.run_path(str(EXP / "columns/wires.py"))["trunk"]
    for n in (1, 2):
        extra, r, c, via = trunk(156, copies=n)
        assert (extra, r, c, via) == pytest.approx(
            (77.28 + n * 156 * 0.0928446, 8.89556 / n, n * 0.0928446, 24)
        )
        serial = extra + 156 * c
        assert (nominal[0] + serial) * 0.77**2 * 1e-3 < 0.9856 - 0.77
    assert serial == pytest.approx(135.2150304)
    with pytest.raises(ValueError):
        trunk(0)
    with pytest.raises(ValueError):
        trunk(145, copies=3)
    # A heavier array tap and the full trunk exceed this allowance.
    assert (z["Pair"](tap=6).cap + serial) * 0.77**2 * 1e-3 > 0.9856 - 0.77


def test_column_sequence() -> None:
    z = runpy.run_path(str(EXP / "columns/schedule.py"))
    test = z["factory"]()
    assert test["service"] == (64, 64, 2.5, 152.0)
    assert test["raw 8"] == (96, 96, 10.5, 20.0)
    assert z["stress_test"]()["full cold"] < 21
    # A stray overwrite and a missing bus turnaround are both rejected.
    event = z["Event"]
    head = (event(0, 1, 0), event(120, 4, 0, 0))
    with pytest.raises(AssertionError):
        z["timing"]((*head, event(152, 4, 0, 0)), 225, drain=33)
    with pytest.raises(AssertionError):
        z["timing"]((*head, event(160, 1, 0)), 300)
    with pytest.raises(AssertionError):
        z["timing"]((*head, event(152, 3, 0)), 300)
    with pytest.raises(AssertionError):
        z["timing"]((event(0, 1, 0), event(120, 2, 0), event(152, 4, 0)), 240)
    assert z["timing"]((*head, event(152, 4, 0, 1)), 230)[1] == 8
    events, span = z["stream"]()
    assert (len(events), span) == (192842, 8795919)
    assert z["timing"](events, span) == (694568, 640, 2.5, 24)
    dt, p = z["energy"](events, span)
    avg = p.T @ dt / dt.sum()
    assert 0.500 < avg[1] / sum(avg) < 0.501


def test_spatial_limits() -> None:
    s = runpy.run_path(str(EXP / "spreading.py"))
    mesh = s["Mesh"](125, 246)
    q = s["heat"](mesh, 14, dram_fraction=1.0, bias=0.55)
    assert mesh.integrate(q) == pytest.approx(103.33049)
    src = np.concatenate((q, np.zeros_like(q[:1])))
    temp = 17 + s["solve"](mesh, src)
    assert 17 < temp.min() < temp.max() < 85
    assert mesh.integrate(temp[0] - 17) == pytest.approx(103.33049 * 3.8)
    with pytest.raises(ValueError):
        s["solve"](mesh, src, plate=0)
    with pytest.raises(ValueError):
        s["heat"](mesh, 14, bias=-0.05)


def test_screening() -> None:
    interval = 6 * 3 * 5.904 / 50
    march, check = R["probe_budget"](16, 32, 4, 1456)
    assert (march, check) == (2999127040, 13597696)
    assert check < interval * 1e9 < march
    side = math.sqrt(3 * 5.904)
    assert R["screen_seconds"](side, 4) == pytest.approx(9 * interval)
    assert R["fee"](side, 4, interface=0.018) == 0.61
    assert R["fee"](side, 4) == 1.08
    matrix = {k: (a, b, c) for k, a, b, c in R["comparison"]()}
    assert matrix["before test"] == pytest.approx((54.642060, 96.066621, 70.538713))
    assert matrix["all ports"] == pytest.approx((56.989982, 98.446232, 72.896990))
    assert matrix["partition"] == pytest.approx((57.859582, 99.327570, 73.770426))
    assert matrix["four ports"] == pytest.approx((59.859664, 101.354646, 75.779328))
    assert matrix["cold"] == pytest.approx((59.511823, 101.002111, 75.429954))
    assert matrix["two full tests"] == pytest.approx((61.077105, 102.588519, 77.002138))
    assert matrix["flat $10"] == pytest.approx((141.602120, 184.200373, 157.882299))
    _, a, b, c = R["comparison"](0.95)[2]
    assert (a, b, c) == pytest.approx((63.123819, 118.722457, 88.173723))
    assert a < c < b


def test_grouped_screen() -> None:
    sc = R["SCREEN"]
    interval = 6 * 3 * 5.904 / 50
    commands = 4 * (44 * 2 * 32 * 1456 + 16 * 4 * 1036 + 4)
    assert commands == 16_665_616
    for ns in (184, 190, 193, 194, 195, 210, 216, 220, 250):
        a, b, c, d = sc["budget"](8, ns)
        assert a + b + c + d == commands * ns + 308 * 1_397_760
        assert (a + b > 1.75 * interval * 1e9) == (ns >= 207)
        assert c + d <= 0.108 * interval * 1e9
    assert sum(sc["budget"](8, 216)[:2]) == 3_877_945_344
    assert sum(sc["budget"](8, 216)[2:]) == 152_337_792
    interval_ns = 75_000 * 220 + 1_397_760
    assert interval_ns == 17_897_760 and interval_ns < 32_000_000
    assert sum(sc["budget"](8, 220)[:2]) > 1.75 * interval * 1e9
    floor = 1.75 * interval
    actual = 3.96898656 - 0.15339872 + 0.284267328
    assert actual > floor
    seconds = max(floor, actual) + interval + max(0.108 * interval, 0.33219484)
    assert R["grouped_fee"]() == math.ceil(seconds * 3.82 * 321.943 / 218.056) / 100 == 0.37
    bist = (82.070820 + 16 * 1031.199660) * 1e-6 / 0.4 + 4 * (9.936 * 9.99 + 8.64**2) * 1e-6
    bist += 128 * 6.912 * 8.64 * 1e-6
    assert math.ceil(bist * 100) / 100 == 0.05
    sc["validate"]()


def test_retention_screen() -> None:
    sc = runpy.run_path(str(EXP / "screen/screen.py"))
    hold = sc["retention"]
    added, bits, alarms = hold()
    assert added == 64_000_000
    assert bits == 2_981_888 * 32 * 1036 == 98_855_550_976
    assert alarms == 2 * 11_648
    assert hold(16_397_760)[2] == hold(18_000_000)[2] == 0
    assert hold(18_000_002)[2] == alarms
    for invalid in (1_397_758, 32_000_001):
        with pytest.raises(ValueError):
            hold(invalid)
    allowance = 1.75 * 6 * 3 * 5.904 / 50 * 1e9
    for ns in (184, 190, 191, 195, 204, 210, 216, 220, 222):
        total = sum(sc["budget"](8, ns)[:2]) + added
        assert total == 16_400_384 * ns + 240 * 1_397_760 + 64_000_000
        assert (total > allowance) == (ns >= 203)
    assert sum(sc["budget"]()) + added == 4_160_945_600
    assert sum(sc["budget"](8, 216)[:2]) + added == 3_941_945_344


def test_service_rate_screen() -> None:
    # Two templates, queue, command pages and status. No extra SRAM capacity.
    assert 16 * 16 * 4096 == 1 << 20
    assert math.floor(3.75 * 256 * 0.95) > 2 * 256 + 256 + 32 + 2
    assert math.comb(16 * 1036, 2) == 137_373_600
    assert 4 * 16 * 1036 * 2 * 2 == 265_216
    assert 4 * 16 * 11 * 1600 == 1_126_400
    assert 50 * 8 + 8 + 32 * 2 <= 512
    size = 4 * (2 * (1 << 20) + 512)
    assert size == 8_390_656
    interval = 6 * 3 * 5.904 / 50
    allowance = 0.108 * interval
    sc = R["SCREEN"]
    raw = sum(sc["budget"](8, 220)[2:]) / 1e9
    assert raw == 0.15339872
    core = 4 * 1600 / 1e9
    assert math.ceil(size / (allowance - raw - core)) == 110_196_895
    assert math.ceil(size / (allowance - raw - core - 0.004)) == 116_306_860
    charge = sc["extended_budget"]
    assert charge() == (4_291_814_208, 173_793_120, 38)
    assert charge(16) == (2_331_222_848, 173_793_120, 27)
    assert charge(4) == (8_190_632_768, 173_793_120, 60)
    assert charge(rate=128)[1] * 1e-9 < allowance < charge(rate=100)[1] * 1e-9
    assert charge(rate=20) == (4_530_532_608, 576_937_920, 41)
    assert R["etched"](test=0.41) == pytest.approx(58.207423)
    assert charge(access_ns=184)[0] < interval * 1.75e9
    assert charge(access_ns=216)[2] == 38
    assert charge(control_ns=0)[0] > interval * 1.75e9
    assert charge()[1] * 1e-9 < allowance
    with pytest.raises(ValueError):
        charge(rate=0)
    with pytest.raises(ValueError):
        charge(control_ns=-1)


def test_full_rate_groups() -> None:
    trips = (1382 + 16) * 2 * 4 * 4
    assert trips == 44736 and trips * 2048 == 91619328
    assert trips * 512 == 22904832
    assert trips * 2**20 == 46909095936
    assert trips * 512 * 16 * 1036 // 4 == 94917623808
    assert 2**21 + 8192 + 64 * trips == 4968448
    assert 4_000_000 + 6048 * trips + 4968448 * 1000 // 512 == 284_267_328
    assert 22 * 8 * 4 * 15 == 10560 and 22 * 8 * 4 * 5 == 3520
    assert 8 * (1456 - 1382) == 592
    assert R["END_AT"] * 16 <= 1382 * 8 * 256


def test_optional_rewrite() -> None:
    sc = R["SCREEN"]
    assert 4 * (60 * 2 * 32 * 1456 + 16 * 4 * 1036 + 4) == 22_629_392
    assert sum(sc["budget"](extended=True)) + 64_000_000 == 5_584_797_120
    assert sc["extended_budget"](extended=True) == (5_715_665_728, 173_793_120, 46)
    assert R["etched"](test=0.46) == pytest.approx(58.642223)
    assert sc["extended_budget"](rate=20, extended=True)[2] == 49


def test_open_row_writes() -> None:
    sc = R["SCREEN"]
    hits = sc["page_hits"](True)
    assert hits == (5_963_776, 5_963_536)
    assert sum(hits) == 2 * 4 * 4 * 4 * 2 * 1456 * 32 - 240
    charge = sc["extended_budget"]
    assert charge(extended=True, hit_ns=220) == charge(extended=True)
    assert charge(extended=True, hit_ns=100) == (4_284_388_288, 173_793_120, 38)
    assert charge(extended=True, hit_ns=100, close_after_write=True)[2] == 42
    assert charge(extended=True, hit_ns=108)[2] == 38
    assert charge(extended=True, hit_ns=109)[2] == 39
    assert charge(extended=True, hit_ns=120)[2] == 39
    assert R["etched"](test=0.38) == pytest.approx(57.946542)
    for ns in (63, 221):
        with pytest.raises(ValueError):
            charge(extended=True, hit_ns=ns)
    with pytest.raises(ValueError):
        charge(4, extended=True, hit_ns=100)


def test_repair() -> None:
    repair = runpy.run_path(str(EXP / "control/repair.py"))
    assign, verify = repair["assign"], repair["verify"]
    encode, spare = repair["encode"], repair["destination"]
    assert (repair["LIVE"], repair["TOTAL"], repair["SLOTS"]) == (11052, 11648, 16)
    assert (R["ROWS"] - 1440) * 8 * 256 < R["PAGES"] - R["LIMIT"]
    for group in range(11052):
        assert verify(assign([group]), [group]) == {group: spare(group, 0)}
    example = [*range(12), 134, 10799, 10800, 10925]
    expected = {group: spare(group, i) for i, group in enumerate(example)}
    assert verify([encode(g) for g in example], example) == expected
    assert repair["check"](example) == 16
    assert repair["check"]([0, 11051, 11051, 11052, 11647]) == 2
    # Group 1 can only use slot zero. Move group 0 out of the way.
    bad = [0, 1, *[spare(1, i) for i in range(1, 16)]]
    assert verify(assign(bad), bad) == {0: spare(0, 1), 1: spare(1, 0)}
    for case in ([*bad, spare(1, 0)], [-1], [11648], list(range(17))):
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
        (14, 72432, 108022, 137986, 4616, 6750),
        (15, 70912, 106434, 137514, 4544, 6688),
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
    assert z["audit"]() == ({"S": 34944, "P": 13248, "G": 13248}, 9, 7)
    assert z["switched_w"]() == pytest.approx(0.9218506752)
    assert z["path"]() == pytest.approx((45.696, 144.9, 8448))
    assert z["SPAN"] == 20
    assert z["connected"]((1, 2), ties=True)
    assert not z["connected"]((1, 2), ties=False)
    assert not z["connected"]((0, 3), ties=True)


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
    assert paired["budget"](read=100).price == 39
    assert paired["budget"](cold=True).price == 56
    assert 122880 % 8 == 0 and 122880 * 920 // 8 + paired["REFRESH"] < 16_000_000
    assert 65536 * 220 + paired["REFRESH"] < 16_000_000
    logic = (206.438220 + 64 * 4.446900 + 16 * 1031.199660) / 0.40
    logic += 4 * (9.936 * 9.99 + 8.64**2) + 128 * 6.912 * 8.64
    assert logic * 1e-6 == pytest.approx(0.050815346)
    assert math.ceil(logic / 10000) / 100 == 0.06
    with pytest.raises(ValueError):
        paired["budget"](read=63)


def test_diagonal_writes() -> None:
    d = runpy.run_path(str(EXP / "drain.py"))
    writes, ok = d["bank_image"]()
    assert len(writes) == 63 and ok == 0
    assert d["bank_image"](0)[1] == 868
    for wrong in (-1, 2, 17):
        assert d["bank_image"](wrong)[1] > 0
    assert d["transpose"]() == 2048
    for n, peak, live, gather, interval in (
        (14, 3664, 1638, 3600, 8993),
        (15, 3920, 1512, 3856, 9441),
    ):
        layer = d["run"](n)
        assert layer.results == 32 * sum(shape[1] for shape in R["DENSE"]) == 794624
        assert (layer.peak, layer.shared_ticks, layer.min_reuse) == (peak, live, 969)
        assert layer.margin == dict(qkv=8, out=29, gate=24, down=29)
        for hot, pos in itertools.product((False, True), (0, 16)):
            assert d["run"](n, frequent=hot, phase=pos) == layer
        result = d["run"](n, head=True)
        assert result.results == 32 * 16064
        assert result.margin == {"head": 17}
        assert (result.peak, result.shared_ticks, result.min_reuse) == (gather, 0, interval)
    with pytest.raises(ValueError):
        d["run"](14, head=True, phase=16)
