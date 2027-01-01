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
    area = 3.072 * 4.848
    assert 4 * (738 + 18) == 3072 - 2 * 24
    assert 4 * 1200 == 4848 - 2 * 24
    assert (1200 // 2 - 2) // 14 * (18 // 2 - 2) >= (1036 + 36) // 4 == 268
    assert R["footprint"]() == 5744
    assert R["footprint"](fraction=0.86) == 5844
    assert R["footprint"](pitch=4) == 5828
    assert R["footprint"](16 * 1.30 / 37.47) == 5916
    assert R["END_AT"] * 16 > 16 * 32 * 4 * 1454 * 0.95
    blocks = 512 * 32.832 * 25.38 + 64 * 16.416 * 51.84 + 128 * 32.832 * 2.70
    assert blocks == pytest.approx(32 * 32.832 * (16 * 25.38 + 51.84 + 4 * 2.7))
    assert 32 * 32.832 < 1200 and 16 * 25.38 + 51.84 + 4 * 2.7 < 738
    offsets = [i + i // 8 + 1 for i in range(32)]
    assert 15 * sum(offsets) * 10 == 86400
    delivery = 4 * 16 * 1024 + 2 * 39 * 1024 + 2 * 16384
    assert delivery == 178176
    align = 86400 + delivery
    steering = 128 * 24.192 * 25.92 + 312 * 131.328 * 2.97
    assert math.isclose(32 * 32.832, 8 * 131.328)
    assert 16 * 25.38 + 51.84 + 4 * (2.7 + 2.97) < 738
    assert steering * 1e-6 + align * 0.2916e-6 / 0.4 == pytest.approx(0.39483293184)
    assert 20 * 1036 * 16 * 0.2916 / 0.4 * 1e-6 < 0.25
    fanout = 16 * 192 * 16
    assert fanout * 0.2916e-6 / 0.40 < 0.04
    assert b.area_mm2(m) == pytest.approx(
        {
            "compute": 14 * blocks * 1e-6,
            "fixed": (1 - 16 * 45.43 / 800) * (3.024 * 4.800)
            + 2 * 0.23
            + 22 * 35.424 * 35.64 * 1e-6
            + 16 * 114.048 * 113.94 * 1e-6
            + 1.25
            + 0.67
            + 16 * 1.2 * 0.018
            + (area - (3.024 * 4.800))
            + 0.06
            + 0.04
            + steering * 1e-6
            + align * 0.2916e-6 / 0.4,
            "sram": 3.75 * 2**20 * 0.274e-6,
            "links": 14 * 0.06,
            "memory_interface": 2 * 5 / 16 + 0.25,
        }
    )
    assert b.stacked_layers(m) == pytest.approx((4, CAPACITY / 4))
    active = sum(b.area_mm2(m).values()) - (area - (3.024 * 4.800))
    assert active == pytest.approx(14.4695021056)
    assert active < (3.024 * 4.800) < active + blocks * 1e-6
    assert active + blocks * 1e-6 == pytest.approx(14.96195058688)
    assert b.bonded_sites(area) == 4420
    assert [
        R["sites_in_disk"](3072, 2000, 12.5, cross=x, height_um=4848) for x in (False, True)
    ] == [4425, 4432]
    totals = b.breakdown(m)
    assert totals["area_mm2"] == pytest.approx(area)
    assert b.cost(m) == pytest.approx(R["etched"]())


def test_power() -> None:
    area = 3.072 * 4.848
    b = load_silicon(PRICES)
    totals = b.breakdown(_machine())
    fanout = 16 * 192 * 16
    align = 264576
    idle = math.ceil(100 * (area * 55 / 400 + 0.73 + 0.38 + 0.20 + 2 * 0.48)) / 100
    transfer = (align + 16 * 1036 * 16 / 2 + fanout) * 0.159318 / 16 / 1000
    ties = 16 * 1072 * (4 * (3 + 0.08) + 5 * 14 * 0.2) * 1e-15 * 1.2**2 * 1e9
    checks = 16 * 12 * 1.1264e-3
    protect = 16 * (38.6184 + 0.325105) / 1000
    remap = 1.02562e-3
    monitors = (4 * (0.0979809 + 0.0480217) + 128 * 0.0301012) / 1000
    drive = (128 * 2.42303 + 312 * 2.29805) / 1000
    fixed = idle + transfer + ties + checks + protect + remap + monitors + drive
    assert fixed == pytest.approx(11.2863763536, abs=1e-10)
    assert math.ceil(100 * fixed) / 100 == 11.29
    assert b.static_w == 12.13 and 0.843 < b.static_w - fixed < 0.844
    full = 512 * 6.62679 + 64 * 3.66836 + 128 * 0.159318
    assert math.ceil(100 * full / 8192) == 45
    watts = totals["power_w"]
    assert watts == pytest.approx(
        b.static_w + 114.688 * 0.45 + 8 * (1.6 * 0.9856 + 8.192 * 0.143 + 0.1848 * 1.22)
    )
    limit = math.floor(100 * area * 58 / (3.6 + 0.2 + 4 * 0.82 + 58 / 130)) / 100
    high = watts + 8 * (2.048 * 1.1264 - 1.6 * 0.9856)
    assert b.power_cap_w is not None
    assert watts < high < b.power_cap_w < limit == pytest.approx(114.77)
    assert R["temperature"](watts) < R["temperature"](high) < 85
    assert R["temperature"](watts, cooler=7.1) > 85
    assert R["temperature"](watts, inlet=25) < 85 < R["temperature"](watts, inlet=32)
    assert R["temperature"](watts, silicon=420) > 85
    assert R["temperature"](high + 3 * ties) < 85


def test_streets() -> None:
    process = runpy.run_path(str(EXP / "singulation.py"))
    wafer, cut = process["wafer"], process["cut"]
    fx = process["NX"] * process["PX_UM"]
    fy = process["NY"] * process["PY_UM"] + process["EXTRA_UM"]
    assert (fx, fy) == (24676.0, 29265.5)
    assert fx <= 26000 and fy <= 33000
    assert wafer(0, 0, x0=0, y0=0).count == R["sites_in_disk"](
        3072, 2000, 12.5, cross=True, height_um=4848
    )
    layout = wafer()
    assert (layout.count, layout.complete, layout.partial) == (4421, 76, 34)
    assert layout.clearance_um == pytest.approx(204.8372779)
    target = load_silicon(PRICES).bonded_sites(3.072 * 4.848)
    assert layout.count - 1 == target
    assert wafer(200).count < target and target > wafer(across=102.5).count
    assert wafer(150).count == 4408
    assert wafer(margin_um=200).count >= target
    with pytest.raises(ValueError):
        wafer(across=4000)
    with pytest.raises(ValueError):
        wafer(102.5005)
    standard = cut()
    assert standard.common_nm == 11100 and standard.rim_nm == 22900 and standard.usable
    assert cut(0, 0).common_nm == 12_500
    assert cut(349).usable and not cut(350).usable
    assert not cut(depth_nm=111_000).usable
    assert not cut(1050, 0, 60_000).usable
    wide = cut(depth_nm=110_000, street_nm=15_000)
    assert wide.usable and wide.common_nm == 13_600
    assert wafer(105, 200, street_nm=15_000, x0=1410, y0=19500).count == 4415
    assert R["etched"](street=0.015) == pytest.approx(71.042237)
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
    n = math.floor((738 - 2 * 1.75) / 1.75)
    rows = math.floor((1200 - 2 * 1.75) / 1.75)
    frac = n * rows * 16 * 1.75**2 / (3072 * 4848)
    assert (n, rows, 16 * n * rows) == (419, 683, 4578832)
    assert frac > 0.94
    assert 1 / (0.94 / 0.88 + 0.06 / 1.2) < 0.90
    assert 1 / (frac / 0.8 + (1 - frac) / 1.2) <= 0.82
    w = load_silicon(PRICES).breakdown(_machine())["power_w"]
    assert w == pytest.approx(load_silicon(PRICES).static_w + 75.400576)
    peak = w + 8 * (2.048 * 1.1264 - 1.6 * 0.9856)
    warm = peak
    assert R["temperature"](warm, cooler=4.0) < 85 < R["temperature"](warm, cooler=6.0)
    assert R["temperature"](warm, inlet=20) < 85 < R["temperature"](warm, inlet=29)
    assert R["temperature"](warm, silicon=140) < 85 < R["temperature"](warm, silicon=340)
    assert R["temperature"](warm, interface=0.9) < 85 < R["temperature"](warm, interface=1.35)


def test_process_cost() -> None:
    etched = R["etched"]
    current = etched()
    prior, checked, peer = R["examples"]()
    assert (prior, checked, peer) == pytest.approx((101.534079, 112.622182, 97.742969))
    book = load_silicon(PRICES)
    assert R["TSV"] == 285 and R["RDL"] == 576
    assert book.wafer_price == 8000 + R["RDL"]
    assert R["BACK"] == 1716
    assert etched(extra=-1716) == pytest.approx(67.575858)
    assert current == pytest.approx(70.968736)
    assert R["D1A"] == 1327 and R["WAFER"] == pytest.approx(4777.2)
    assert R["D1B"] == pytest.approx(5463.490909)
    assert 4426 < R["SCALED"] < R["WAFER"] < R["D1B"] < R["OLD_WAFER"]
    assert etched(wafer=R["OLD_WAFER"]) == pytest.approx(90.054269)
    assert R["card"](R["PEER"], test=0.22) == pytest.approx(76.719506)
    assert R["card"](R["PRIOR"], test=0.36) == pytest.approx(79.947544)
    for usd in (R["SCALED"], R["WAFER"], R["D1B"], R["OLD_WAFER"], 9346):
        # Keep the rival's lighter test in the matched wafer comparison.
        peer_cost = R["card"](R["PEER"], test=0.22, wafer=usd)
        assert etched(wafer=usd, test=0.53) < peer_cost
        assert etched(wafer=usd, loss=0.05) < peer_cost
    for cents in (25, 35, 53):
        assert R["BATCH_TEST"]["card"](cents) == pytest.approx(etched(test=cents / 100))
    assert current < etched(extra=1716) < peer
    assert current < etched(test=0.53) < etched(test=0.91) < peer < prior < checked
    assert current < R["shared"](current) < R["shared"](peer, R["PEER"])
    assert R["comparison"](independent=True)[2][1:] == pytest.approx(
        (80.764726, 107.777600, 88.938518)
    )
    for other in (prior, checked, peer):
        for loss in (0.0, 0.01):
            usd, fraction = R["headroom"](other, loss)
            assert etched(extra=usd, loss=loss) == pytest.approx(other)
            assert etched(loss=fraction) == pytest.approx(other)
            assert etched(wafer=R["WAFER"] + usd / 4, loss=loss) == pytest.approx(other)
    assert etched(wafer=8162) < peer < etched(wafer=8163)
    assert etched(wafer=8000, loss=0.01) < peer < etched(wafer=8000, loss=0.02) < etched(wafer=9346)


def test_grouped_stacks() -> None:
    m = _machine()
    for devices, target in [
        (8, (14.893056, 67.910005, 9.627486)),
        (4, (29.553408, 70.012722, 9.410123)),
        (2, (58.814208, 74.818128, 9.107397)),
    ]:
        assert R["stack_count"](m, devices) == pytest.approx(target, abs=1e-6)
    assert m == _machine()
    with pytest.raises(ValueError):
        R["stack_count"](m, 3)


def test_yield_and_prices() -> None:
    for bond, target in [(0.95, 84.789517), (0.97, 78.250462), (0.995, 70.968736)]:
        _, a, b, c = R["comparison"](bond)[2]
        assert a < c < b and a == pytest.approx(target, abs=1e-6)
        assert c > R["comparison"](bond)[1][3] > a
    for wafer, target in [(7110, 89.418401), (8000, 96.457239), (9346, 107.102493)]:
        _, a, b, c = R["comparison"](wafer=wafer)[2]
        assert a == pytest.approx(target) and a < c < b
    assert R["area_control"](ctrl=0.35)[1] == pytest.approx(72.187864)
    assert R["area_control"](extra=0.8)[1] == pytest.approx(74.604437)
    assert R["area_control"](extra=1.26)[1] == pytest.approx(76.910097)


def test_shared_sensing() -> None:
    assert L["array_check"]() * 16 * 4 == CAPACITY
    for coords in [
        (1, 0, 0, 2),
        (0, 64, 0, 1),
        (0, 8, 728, 2),
        (1, 65, 727, 0),
        (1, 1, 1, 1040),
        (12, 1, 0, 1024),
    ]:
        with pytest.raises(ValueError):
            L["address"](*coords)
    with pytest.raises(ValueError):
        L["cell"](64, 0, 0, 1)
    assert L["pitch_budget"]() == pytest.approx((0.859636364, 0.81))
    assert L["packing"]() == (33792, 33152, 1616609280)
    assert sum(L["mat_lines"](x) == 1040 for x in range(32)) == 24
    assert L["size"]() == pytest.approx((24 * 1060 + 8 * 1044) * 65 * 736 * 0.021 * 0.024 / 0.921)
    assert L["size"]() < 738 * 1200 < L["size"](cell_area=0.0009)
    assert L["cross_check"]() == pytest.approx(1628484.03033)
    assert L["cross_check"](spare=(8, 16)) < L["cross_check"](spare=(0, 16)) < L["cross_check"]()
    assert 738 * 1200 < L["cross_check"]() < L["cross_check"](uniform=True)
    assert L["density_check"](0.83, 0.59) > L["density_check"](0.83) > 738 * 1200
    assert L["sell"](L["size"]()) == pytest.approx((3.072 * 4.848, R["etched"]()))
    assert L["sell"](L["size"](cell_area=0.001))[1] == pytest.approx(142.834756)
    assert L["opens"]() == (3031040, 173696)
    assert L["opens"](15) == (3031040, 178816)
    raw = load_silicon(PRICES).static_w + 75.400576 + 8 * (2.048 * 1.1264 - 1.6 * 0.9856)
    assert raw + sum(L["opens"](14, True)) * 7.68e-6 / 9.627485 < load_silicon(PRICES).power_cap_w


def test_spare_taps() -> None:
    assert L["repair_check"]() == (16881, 0)
    assert L["repair_check"](guard=0) == (16817, 120)
    with pytest.raises(AssertionError):
        L["repair_check"](guard=-1)


def test_protection() -> None:
    ecc = runpy.run_path(str(EXP / "ecc/check.py"))
    assert ecc["exhaust"]() == (1036, 30, math.comb(1066, 2))
    assert ecc["page_proof"]() == ([8, 12, 16, 20, 24, 25, 25, 25], 496)
    with pytest.raises(ValueError):
        ecc["location"](0, 0, 4, 0, 0, 0)
    assert L["burst_check"]() == (49008, 16320)
    # The second raw background alternates in physical mat coordinates.
    for beat, row, wire in itertools.product(
        range(16), (0, 1, 727, 728, 1023, 1024, 1381, 1440, 1455), range(1036)
    ):
        _, _, line, bit = L["cell"](0, row, beat, wire)
        phase = (wire // 32 if wire < 1024 else wire) ^ beat ^ row
        assert (line ^ bit ^ phase) % 2 == 0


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
    assert len(pads) == 33 * 53 and 33 * 90 <= 3072 and 53 * 90 <= 4848
    assert sum(s == "P" for s in pads.values()) == 721
    assert sum(s == "G" for s in pads.values()) == 722
    assert 87.530576 < 721 * 0.2 * 0.63 < 96.71049
    for (x, y), name in pads.items():
        if name.startswith("E"):
            other = pads[32 - x, y]
            assert (
                other.startswith("W")
                and name[1:] == other[1:3] + ("TX" if other[3:5] == "RX" else "RX") + other[5:]
            )
    assert 4 * 3.072 + 3 < 26 and 2 * 4.848 + 1 < 18
    assert 26 * 18 < 4 * 8 * 3.072 * 4.848
    cfg = R["Config"]()
    assert cfg.link == pytest.approx(16 * 16 * 6 * 0.9 / 8)
    assert cfg.exchange == 14 * (75 + math.ceil(32768 / (cfg.link / 2))) + 96
    assert math.ceil(100 * 14 * 256 * 0.5 / (8 * (cfg.link + 12))) == 122


def test_redistribution() -> None:
    study = runpy.run_path(str(EXP / "rails.py"))
    contacts, vias = L["staggered"](), study["vias"]()
    assert len(contacts) == 43 * 60 - 21
    assert set(contacts.values()) == set(L["pad_map"]().values())
    assert Counter(contacts.values()).most_common(2) == [("G", 1128), ("P", 1125)]
    assert study["clearance"](contacts) == (30.5, 80)
    assert study["clearance"](study["taps"](contacts)) == pytest.approx((5, math.hypot(46, 12)))
    for (x, y), name in contacts.items():
        if name.startswith("E"):
            pair = "TX" if name[3:5] == "RX" else "RX"
            assert contacts[3072 - x, y] == "W" + name[1:3] + pair + name[5:]
    assert Counter(vias.values()) == {"P": 1744, "G": 1744, "S": 306}
    assert study["clearance"](vias)[1] == 12
    assert len(vias) * 12**2 * 1e-6 < 3.024 * 4.80 * (1 - 16 * 45.43 / 800)
    # Independent geometry check against the 100 um peer PHY strips,
    # y=0..113.94 fixed blocks, memory contacts and local SRAM bands.
    for x, y in vias:
        col, dx = divmod(x - 24, 756)
        row, dy = divmod(y - 24, 1200)
        assert 0 <= col < 4 and 0 <= row < 4 and 6 <= dx <= 738 - 6
        assert 114 + 6 <= dy <= 1200 - 6
        assert col != 0 or dx >= 106
        assert col != 3 or dx <= 738 - 106
        left = 91.4 if col >= 2 else 166
        if dy + 6 > 1200 - 1050.624:
            assert dx + 6 <= left - 47.61 or dx - 6 >= left + 480.60 + 47.61


def test_pad_reservation() -> None:
    r = runpy.run_path(str(EXP / "rails.py"))
    vias = r["vias"]().keys()
    mesh = r["S"]["Mesh"](128, 202)
    base = mesh.pad.copy()
    assert mesh.reserve([]) == 0
    np.testing.assert_allclose(mesh.pad, base, atol=1e-9)
    assert mesh.reserve(vias) == 208544
    assert mesh.pad.mean() == pytest.approx(0.94 * (1 - 208544 / 4578832))
    assert np.all(mesh.pad <= base + 1e-9)
    assert mesh.reserve(vias) == 208544
    assert mesh.pad.mean() == pytest.approx(0.897187475)
    arm = r["grid"](L["staggered"](), reserve=True)[-1]
    assert arm.logic_c == pytest.approx(82.77395, abs=0.00002)
    assert arm.logic_c < 85 < arm.logic_c + 8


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
    for name, ohms in zip(("BACK", "FRONT", "VIA", "LEAD"), r["estimates"](), strict=True):
        assert ohms <= r[name]
    # Two parallel branches, 2 and 3 ohms. Check the one-branch
    # formula against a direct calculation with 20% less resistance.
    assert r["changed"](3 / 5, 0.8, 3 / 5) == pytest.approx(3 / 4.6)
    assert r["changed"](1, 0.8, 1) == 1
    with pytest.raises(ValueError):
        r["changed"](1, 0, 1)
    power = r["S"]["MEMORY_W"] + r["S"]["extra"](14)
    half = r["risers"](power / 2)
    assert half == pytest.approx((1.344690, 5.372036, 0.06969447))
    assert r["risers"](power, active=0.5) == pytest.approx((4 * half[0], 4 * half[1], 8 * half[2]))
    assert 4 * half[0] < math.pi * 0.5**2 * 10
    with pytest.raises(ValueError):
        r["grid"]({}, scale=0)
    a, b, c, d = r["grid"](L["staggered"]())
    assert a.watts == pytest.approx(87.530576)
    assert b.watts == pytest.approx(96.710490)
    assert (b.heat_w, b.drop_mv, b.peak_ma, b.via_ma, b.lower_ma, b.whole_ma) == pytest.approx(
        (5.23451, 45.88555, 155.57993, 134.56399, 166.09861, 193.23224), abs=2e-5
    )
    assert a.peak_ma < b.peak_ma < b.lower_ma < b.whole_ma < 200
    assert max(x.via_ma for x in (a, b, c, d)) < math.pi * 2.5**2 * 10
    assert a.peak_c < b.peak_c < c.peak_c < d.peak_c < d.logic_c < 82.96
    assert d.logic_c + 8 > 85
    assert max(x.whole_ma for x in (a, b, c, d)) < 197.76
    assert b.watts < load_silicon(PRICES).power_cap_w < min(x.limit_w for x in (a, b, c, d))
    assert r["grid"](r["before"](), offset=0)[1].peak_ma > 275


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
    # Another panel exceeds the memory outline and adds area.
    assert len(passing) == 3
    assert passing[0] == pytest.approx((best["cost"], best["tpot_s"], 8, PEAK, 0))
    assert passing[1] == pytest.approx((73.081873, 0.00921113799788, 8, 15 * 8192e9, 0))
    assert passing[2][0] == pytest.approx(75.436258)
    assert passing[2][2:] == (8, 16 * 8192e9, 0)
    assert "power" in str(book.excluded(sizing.vary(m, "peak.fp8", 17 * 8192e9)))


def test_capacitor_offsets() -> None:
    p = runpy.run_path(str(EXP / "square.py"))
    spacing = p["spacing"]
    # Include both column parities and the two nearest rows on either side.
    for sx, sy, d in itertools.product((20, 21, 24), (23, 24), (0, 5, 6, 7)):
        points = [(sx * i, sy * j + (-1) ** i * d) for i in range(6) for j in range(-2, 3)]
        assert spacing(sx, sy, d) == pytest.approx(
            min(math.dist(x, y) for x, y in itertools.combinations(points, 2))
        )
    assert spacing() == 24
    assert spacing(shift=5) < 24 and spacing(shift=7) < 24
    assert spacing(bit=20) < 24 and spacing(word=23) < 24
    with pytest.raises(ValueError):
        spacing(shift=13)


def test_under_array_space() -> None:
    p = runpy.run_path(str(EXP / "square.py"))
    for x in range(L["NX"]):
        t = p["budget"](x=x)
        assert t.folds == 3 and t.remaining > 11
        assert p["budget"](x=x, duplicate=True).remaining < 0
        assert p["budget"](node=13, x=x).remaining < 0
        assert p["budget"](lines=130, x=x).remaining < 0
    assert p["budget"](x=15, swell=1.1).remaining < 0
    for cols in (1044, 1060):
        for depth, limit in ((2, 84), (3, 126)):
            assert p["pickup"](cols, pitch_nm=limit, depth=depth) == (cols, 736)
            assert p["pickup"](cols, pitch_nm=limit + 1, depth=depth) is None
    assert p["tracks"](pitch_nm=112) == (49, 3249)
    assert min(p["tracks"](pitch_nm=192)) < 0
    with pytest.raises(ValueError):
        p["budget"](node=26)


def test_charge_and_time_limits() -> None:
    p = runpy.run_path(str(EXP / "square.py"))
    assert p["margin"](p["CS"], p["BL"], hold_ms=0) == pytest.approx(5.57)
    c, gap, area = p["pillar"]()
    assert c == pytest.approx(3.9379467) and gap == 3
    assert p["pillar"](diameter=14)[1] == 0
    assert p["cylinder"](c) == pytest.approx(5.536346)
    leak = 1 + area * 2e-7 * 1e15
    for ms in (16, 20, 32):
        for offset in (p["OFFSET"], 2 * p["OFFSET"]):
            bl = p["ceiling"](c, ms, leak, offset)
            assert p["required"](ms, leak, bl, offset) == pytest.approx(c)
            for u, expected in ((bl - 0.1, True), (bl + 0.1, False)):
                mv = p["margin"](c, u, hold_ms=ms, leak_fa=leak, offset=offset)
                assert (mv > 0) == expected
    assert p["margin"](c, p["CBL"], leak_fa=leak, offset=80.8) == pytest.approx(3.1080382)
    assert p["margin"](c, p["CBL"] + 1, leak_fa=leak, offset=80.8) < 0
    assert p["margin"](p["pillar"](height=660)[0], p["CBL"], hold_ms=16, leak_fa=leak) < 0
    wire = p["wire"]
    assert wire() == pytest.approx(13.908844)
    assert wire(resistance=3, capacitance=1.5) + p["write"](c, 0.5) < 120
    assert wire(resistance=6, capacitance=1.5) > 120


def test_cylindrical_limits() -> None:
    study = runpy.run_path(str(EXP / "square.py"))
    flat = study["pillar"]()[0]
    radial = study["radial"]
    assert radial(flat, bulk_k=math.inf) == pytest.approx(flat)
    assert radial(flat, bulk_k=65) == pytest.approx(study["cylinder"](flat))
    with pytest.raises(ValueError):
        radial(flat, bulk_k=64)
    narrow = study["narrow"]
    c, gap, leak, mv = narrow()
    assert flat < c < study["cylinder"](flat) and gap == 3
    assert leak > 1.14 and 4 < mv < 4.6
    assert narrow(bulk_k=math.inf, offset=40.4)[3] > 0
    for opts in (
        {"bulk_k": math.inf},
        {"bulk_k": 120},
        {"eot": 0.32},
        {"multiplier": 1.1},
        {"supply_mv": 1000},
    ):
        assert narrow(**opts)[3] < 0
    enlarged = narrow(diameter=11.5, supply_mv=1000)
    assert enlarged[1] == 2.5 and enlarged[3] > 0


def test_spatial_limits() -> None:
    study = runpy.run_path(str(EXP / "spreading.py"))
    study["verify"]()
    mesh = study["Mesh"](112, 160)
    q, solve = study["heat"], study["solve"]
    book = load_silicon(PRICES)
    w = book.breakdown(_machine())["power_w"]
    assert w == pytest.approx(87.530576)
    # Three resolutions and a local band control, including supply heat.
    assert math.floor(96.71049 * math.sqrt(68 / (83.13 - 17))) == 98
    assert book.power_cap_w == math.floor(96.71049 * 200 / 197.76) == 97
    assert book.power_cap_w < math.floor(w * 68 / (72.73 - 17) * 100) / 100 == 106.80
    with pytest.raises(ValueError, match="intersects"):
        q(mesh, 14, holes=[(170, 48)])
    nominal = q(mesh, 14, stress=False)
    stress = q(mesh, 14)
    assert mesh.integrate(nominal) == pytest.approx(w)
    assert mesh.integrate(stress) == pytest.approx(
        w + 8 * (2.048 * 1.1264 - 1.6 * 0.9856) + study["extra"](14)
    )
    assert 17 + solve(mesh, nominal, k=0.120).max() == pytest.approx(70.5813, abs=0.001)
    peak = 17 + solve(mesh, nominal, k=0.120, filled=0.88).max()
    assert peak == pytest.approx(72.7289, abs=0.001)
    assert w < book.power_cap_w < 68 * w / (peak - 17)
    assert 17 + solve(mesh, stress, k=0.120).max() < 85
    assert 17 + solve(mesh, stress, k=0.120, logic=0.015, memory=0.010).max() < 85
    bad = solve(mesh, stress, k=0.120, filled=0.88)
    # With no redistribution losses, 25 C is marginal. With those losses
    # the local-band case is already over 85 C at 25 C (test_rail_losses).
    assert bad.max() + 25 < 85 < bad.max() + 26
    assert solve(mesh, stress, k=0.120, filled=0.88, logic=0.040, memory=0.010).max() + 17 < 85
    local = q(mesh, 14, move=False)
    assert mesh.integrate(stress) == pytest.approx(mesh.integrate(local))
    assert solve(mesh, local, k=0.120, filled=0.88).max() > bad.max()
    for unsupported in (15, 16):
        with pytest.raises(ValueError):
            q(mesh, unsupported)
    cut = runpy.run_path(str(EXP / "singulation.py"))["cut"]
    assert not cut(depth_nm=130_000).usable
    assert cut(depth_nm=130_000, street_nm=15_000).usable


def test_screening() -> None:
    interval = 6 * 3.072 * 4.848 / 50
    march, check = R["probe_budget"](16, 32, 4, 1456)
    assert (march, check) == (2999127040, 13597696)
    assert check < interval * 1e9 < march
    side = math.sqrt(3.072 * 4.848)
    assert R["screen_seconds"](side, 4) == pytest.approx(9 * interval)
    assert R["fee"](side, 4, interface=0.018) == 0.52
    assert R["fee"](side, 4) == 0.91
    matrix = {k: (a, b, c) for k, a, b, c in R["comparison"]()}
    assert matrix["before test"] == pytest.approx((67.910005, 90.470760, 74.791876))
    assert matrix["all ports"] == pytest.approx((70.094813, 92.674104, 76.982365))
    assert matrix["partition"] == pytest.approx((70.968736, 93.555442, 77.858560))
    assert matrix["four ports"] == pytest.approx((72.978760, 95.582518, 79.873809))
    assert matrix["cold"] == pytest.approx((72.541798, 95.141849, 79.435712))
    assert matrix["flat $10"] == pytest.approx((155.302321, 178.604512, 162.411416))
    _, a, b, c = R["comparison"](0.95)[2]
    assert (a, b, c) == pytest.approx((84.789517, 111.776471, 93.021147))
    assert a < c < b


def test_grouped_screen() -> None:
    sc = R["SCREEN"]
    interval = 6 * 3.072 * 4.848 / 50
    commands = 4 * (44 * 2 * 32 * 1456 + 16 * 4 * 1036 + 4)
    assert commands == 16_665_616
    for ns in (184, 190, 193, 194, 195, 210, 216, 220, 250):
        a, b, c, d = sc["budget"](8, ns)
        assert a + b + c + d == commands * ns + 308 * 1_397_760
        assert a + b > 1.75 * interval * 1e9
        assert c + d <= 0.108 * interval * 1e9
    assert sum(sc["budget"](8, 216)[:2]) == 3_877_945_344
    assert sum(sc["budget"](8, 216)[2:]) == 152_337_792
    interval_ns = 75_000 * 220 + 1_397_760
    assert interval_ns == 17_897_760 and interval_ns < 32_000_000
    assert sum(sc["budget"](8, 220)[:2]) > 1.75 * interval * 1e9
    floor = 1.75 * interval
    actual = 3.96898656 - 0.15339872 + 0.284267328
    assert actual > floor
    seconds = max(floor, actual) + interval + max(0.108 * interval, 0.17379312)
    assert R["grouped_fee"]() == math.ceil(seconds * 3.82 * 321.943 / 218.056) / 100 == 0.35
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
    allowance = 1.75 * 6 * 3.072 * 4.848 / 50 * 1e9
    for ns in (184, 190, 191, 195, 204, 210, 216, 220, 222):
        total = sum(sc["budget"](8, ns)[:2]) + added
        assert total == 16_400_384 * ns + 240 * 1_397_760 + 64_000_000
        assert total > allowance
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
    interval = 6 * 3.072 * 4.848 / 50
    allowance = 0.108 * interval
    sc = R["SCREEN"]
    raw = sum(sc["budget"](8, 220)[2:]) / 1e9
    assert raw == 0.15339872
    core = 4 * 1600 / 1e9
    assert math.ceil(size / (allowance - raw - core)) == 211_837_719
    assert math.ceil(size / (allowance - raw - core - 0.004)) == 235_633_771
    charge = sc["extended_budget"]
    assert charge() == (4_291_814_208, 173_793_120, 36)
    assert charge(16) == (2_331_222_848, 173_793_120, 25)
    assert charge(4) == (8_190_632_768, 173_793_120, 58)
    assert charge(rate=256)[1] * 1e-9 < allowance < charge(rate=128)[1] * 1e-9
    assert charge(rate=20) == (4_530_532_608, 576_937_920, 39)
    assert R["etched"](test=0.39) == pytest.approx(71.318306)
    assert charge(access_ns=184)[0] > interval * 1.75e9
    assert charge(access_ns=216)[2] == 36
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
    assert sc["extended_budget"](extended=True) == (5_715_665_728, 173_793_120, 44)
    assert R["etched"](test=0.44) == pytest.approx(71.755267)
    assert sc["extended_budget"](rate=20, extended=True)[2] == 47


def test_open_row_writes() -> None:
    sc = R["SCREEN"]
    hits = sc["page_hits"](True)
    assert hits == (5_963_776, 5_963_536)
    assert sum(hits) == 2 * 4 * 4 * 4 * 2 * 1456 * 32 - 240
    charge = sc["extended_budget"]
    assert charge(extended=True, hit_ns=220) == charge(extended=True)
    assert charge(extended=True, hit_ns=100) == (4_284_388_288, 173_793_120, 36)
    assert charge(extended=True, hit_ns=100, close_after_write=True)[2] == 40
    assert charge(extended=True, hit_ns=109)[2] == 36
    assert charge(extended=True, hit_ns=110)[2] == 37
    assert charge(extended=True, hit_ns=120)[2] == 37
    assert R["etched"](test=0.38) == pytest.approx(71.230913)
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
    assert z["audit"]() == ({"S": 34304, "P": 12864, "G": 12864}, 81, 31)
    assert z["switched_w"]() == pytest.approx(0.6500745216)
    assert z["SPAN"] == 14
    assert z["connected"]((1, 2, 1, 2), ties=True)
    assert not z["connected"]((1, 2, 1, 2), ties=False)
    assert not z["connected"]((0, 3, 0, 0), ties=True)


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
    assert paired["budget"](read=100).price == 36
    assert paired["budget"](cold=True).price == 53
    assert 122880 % 8 == 0 and 122880 * 920 // 8 + paired["REFRESH"] < 16_000_000
    assert 65536 * 220 + paired["REFRESH"] < 16_000_000
    logic = (206.044560 + 64 * 4.446900 + 16 * 1031.199660) / 0.40
    logic += 4 * (9.936 * 9.99 + 8.64**2) + 128 * 6.912 * 8.64
    assert logic * 1e-6 == pytest.approx(0.050814362)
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
