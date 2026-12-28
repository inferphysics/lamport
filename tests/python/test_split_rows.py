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
PEAK = 28 * 32 * 64 * 2 * 2e9
CAPACITY = 120 * 20 * 4 * 1232 * 2048


def _machine() -> dict[str, Any]:
    return machine.load(EXP / "machine.yaml").data


def test_rebuild_from_stock() -> None:
    original = machine.load(ROOT / "machines/fractile-like.yaml").data
    for key, value in {
        "level.node.devices": 1,
        "level.card.devices": 4,
        "tier.sram.capacity_bytes": 6 * 2**20,
        "tier.sram.read_bytes_per_s": 6e12,
        "tier.stacked_dram.capacity_bytes": CAPACITY,
        "tier.stacked_dram.read_bytes_per_s": 120 * 512 * 0.5e9 / 8 * 0.9,
        "tier.host.read_bytes_per_s": 12e9,
        "level.card.bytes_per_s": 11 * 14e9 * 0.9,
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


def test_tiles_and_cost() -> None:
    m = _machine()
    book = load_silicon(PRICES)
    # Allow all 36 mm2 for a 16 Gb part. Round the bank height up.
    assert math.ceil(36e6 * 1232 * 2048 / 2**31 / 1.3 / (48 * 9)) == 76
    assert (20 * 48 + 55) * 3 == 3045 >= 20 * 2 * 76 == 3040
    assert (55 - 12) * (152 - 2) - 2 * (3 * 1024 + 128) == 50
    assert R["side_mm"](1.3) == pytest.approx(9.135)
    assert book.stacked_layers(m) == pytest.approx((4, CAPACITY / 4))
    assert book.area_mm2(m) == pytest.approx(
        {
            "compute": 28 * 32 * 64 * 44 / (4 * 128 * 128),
            "fixed": 2 * (800 / 16 - 45.43) + 2 * 1.25 + 3.67,
            "sram": 6 * 2**20 * 0.274e-6,
            "links": 12 * 0.63,
            "memory_interface": 2 * 10.04,
        }
    )
    paths = {p["id"]: p["read_bytes_per_s"] for p in m["device"]["paths"]}
    assert paths["stack"] == 3456e9 < 60 * 1024 * 0.5e9 / 8
    assert paths["sram"] >= 28 * 64 * 2e9
    assert paths["host_link"] == 12e9
    assert R["TILE"] == 28 * 64
    assert R["PEAK"] == PEAK
    assert R["LINK"] == pytest.approx(11 * 12.6)
    assert R["RATE"] * R["PORTS"] * 1e9 == pytest.approx(paths["stack"])
    area = 9.135**2
    assert sum(book.area_mm2(m).values()) < area
    assert book.breakdown(m)["area_mm2"] == pytest.approx(area)
    assert book.bonded_sites(area) == 688
    assert book.static_w == math.ceil(area * 55 / 4) / 100
    assert book.cost(m) == pytest.approx(R["card"](area))
    assert R["card"](R["side_mm"](1.25) ** 2) < 409.32 < R["card"](R["side_mm"](1.225) ** 2)


def test_page_pairs_and_boundaries() -> None:
    assert R["PAGES"] * 4096 == CAPACITY
    for page in (-1, R["PAGES"]):
        with pytest.raises(ValueError):
            R["locate"](page)
    for group in (0, 1, 3, 4, 5, 6, 4927):
        for i in range(1200):
            page = group * 1200 + i
            pair, side, die, bank, row = R["locate"](page)
            assert (pair, side) == (page % 60, page // 60 % 2)
            assert (row, die, bank) == (group // 4, group % 4, i // 120)
            for b in (bank, bank + 10):
                assert R["inverse"](pair, side, die, b, row) == page


def test_interleaved_heads() -> None:
    page = R["kv_page"]
    assert {
        page(0, r, h, 16 * t) for r, h, t in itertools.product(range(32), range(2), range(256))
    } == set(range(16384))
    for layer, t in itertools.product(range(80), range(8)):
        # The rest of the windows add the same offset to every port.
        pages = [page(layer, r, h, 16 * t) for r, h in itertools.product(range(32), range(2))]
        assert len({p % 120 for p in pages}) == 64
        assert min(pages) >= layer * 16384 and max(pages) < layer * 16384 + 512
    for r, h in itertools.product(range(32), range(2)):
        assert page(79, r, h, 4080) == page(79, r, h, 4095)
        assert page(79, r, h, 4095) // 128 == 80 * 128 - 4 + r // 8
    with pytest.raises(ValueError):
        page(0, 0, 0, 4096)
    # Every local input row can fetch its two pages at once.
    start = R["PAYLOAD"] - 2 * R["TABLE"]
    assert all(i % 120 != (i + 1) % 120 for i in range(start, start + R["TABLE"], 2))


def test_port_service() -> None:
    writes = R["writes"]
    assert writes(4095, 120) == pytest.approx((1, 2560, 100 + 4096 / 28.8))
    assert writes(4095, 120, skew=False) == pytest.approx((3, 2560, 300 + 3 * 4096 / 28.8))
    assert writes(4095, 60) == pytest.approx((2, 4160, 100 + 8192 / 57.6))
    for ports in (60, 120):
        for start in (0, 1199, 1200, 16384, 79 * 16384):
            queues = [list(range(start + i, start + 16384, ports)) for i in range(ports)]
            expected = max(
                100 * len({p // 1200 for p in q}) + 4096 * len(q) / (3456 / ports) for q in queues
            )
            assert R["burst"](start, 16384, ports, 100) == pytest.approx(expected)


def test_finite_queue() -> None:
    matrix = R["matrix"]
    with pytest.raises(ValueError):
        matrix(0, 64, 63, 1, 0, 32)
    # Single tile, including one straddling two row stripes.
    expect = 100 + 4096 / 32 + (64 + 7 + 31 + 63) / 2 + 5
    for base in (0, 1190):
        assert matrix(base, 64, 1792, 1, 100, 32) == pytest.approx(expect)
    for depth in (1, 2, 3):
        t = matrix(0, 2048, 1792, depth, 100, 32)
        assert t >= (2048 * 1792 / 120) / 32
        assert t >= (2048 + 101) / 2
        if depth > 1:
            assert t <= matrix(0, 2048, 1792, depth - 1, 100, 32)


def test_attention() -> None:
    attention = R["attention"]
    with pytest.raises(ValueError):
        attention(0, 100, 32, buffers=3)
    with pytest.raises(ValueError):
        attention(1, 100, 32)
    for i in (0, 1, 2, 78, 79):
        start = i * 16384
        ns = attention(start, 100, 32)
        assert ns >= R["burst"](start, 16384, 120, 100, 32) + 228
        assert ns + 228 == pytest.approx(attention(start, 100, 32, reread=True))
        assert ns < attention(start, 100, 32, buffers=4)
        assert ns < attention(start, 100, 32, vec_ops=12)


def test_whole_page_plan() -> None:
    m = _machine()
    packed = R["step"](m, packed=True)
    tables = 2 * 128256 * 8192 // 4
    weights = 2 * 8192 + 8192 * (10240 + 8192 + 3 * 28672) // 4
    kv = 32 * 4096 * 2 * 2 * 128
    used = 80 * (weights + kv) + tables
    assert R["TABLE"] * 8192 == tables
    assert sum(R["WEIGHTS"]) * 4096 == weights
    assert R["KV"] * 4096 == kv
    assert packed["capacity_used"] == {"host": 0, "sram": 0, "stacked_dram": used}
    available = packed["capacity_limit"]["stacked_dram"] / 4096
    assert R["PAYLOAD"] == used // 4096
    assert available - used / 4096 == 704
    assert R["scale_count"]() == 80 * (1280 + 1024 + 7168 + 3584 + 2 + 4096) + 2 * 64 * 251
    assert available - R["PAYLOAD"] - math.ceil(2 * R["scale_count"]() / 4096) == 18
    assert R["locate"](int(available))[-1] == 1170
    assert R["scratch"](3) == (4813312, 5943296, 5390848)
    assert max(R["scratch"](4)) < packed["capacity_limit"]["sram"] < max(R["scratch"](5))
    assert R["step"](m)["tpot"] <= packed["tpot"] < 0.010


def test_queue_path_matters() -> None:
    packed = R["step"](_machine(), packed=True)
    private = R["trial"](packed, 3, 100, 32)
    shared = R["trial"](packed, 3, 100, 32, True)
    assert packed["tpot"] * 1000 <= private < 10 < shared


def test_full_grid() -> None:
    m = _machine()
    book = load_silicon(PRICES)
    report = json.loads((EXP / "sizing.json").read_text(encoding="utf-8"))
    assert book.sha256 == report["prices_sha256"]
    assert report["params"] == ["level.card.devices", "peak.bf16"]
    peaks = [panels * 32 * 64 * 2 * 2e9 for panels in (20, 22, 24, 26, 28, 30, 32, 36, 40)]
    assert report["grids"] == [[2, 4], peaks]
    (result,) = report["results"]
    best = result["best"]
    assert result["tpot_target_s"] == pytest.approx(0.01)
    assert best["values"] == [4, PEAK]
    assert best["excluded"] is None and best["split"]["tp"] == 4
    passing = []
    for n, peak in itertools.product((2, 4), peaks):
        d = sizing.vary(m, "level.card.devices", n)
        d = sizing.vary(d, "peak.bf16", peak)
        assert book.excluded(d) is None
        s = R["step"](d)
        if s["tpot"] <= 0.01:
            passing.append((book.cost(d), s["tpot"], n, peak, s["capacity_used"]["host"]))
    assert min(passing) == pytest.approx((best["cost"], best["tpot_s"], 4, PEAK, 0))
