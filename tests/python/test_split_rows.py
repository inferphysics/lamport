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
PEAK = 8 * 128 * 100 * 2 * 1.05e9
CAPACITY = 110 * 28 * 3 * 1280 * 2048


def _machine() -> dict[str, Any]:
    return machine.load(EXP / "machine.yaml").data


def test_rebuild_from_stock() -> None:
    original = machine.load(ROOT / "machines/fractile-like.yaml").data
    for key, value in {
        "level.node.devices": 1,
        "level.card.devices": 4,
        "tier.sram.capacity_bytes": 8 * 2**20,
        "tier.sram.read_bytes_per_s": 6e12,
        "tier.stacked_dram.capacity_bytes": CAPACITY,
        "tier.stacked_dram.read_bytes_per_s": 110 * 512 * 0.5e9 / 8 * 0.9,
        "tier.host.read_bytes_per_s": 12e9,
        "level.card.bytes_per_s": 18 * 14e9 * 0.9,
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
    assert math.ceil(36e6 * 2.5 / 2048 / 1.3 / (48 * 9)) == 79
    assert (14 * 48 + 36) * 5 == 3540 >= 11 * 4 * 79 == 3476
    # Leave 6 pitches at either side, one at each end, then pair the sites.
    assert (36 - 12) * (316 - 2) - 2 * (3 * 1024 + 128) == 1136
    assert R["side_mm"](1.3) == pytest.approx(10.62)
    assert book.stacked_layers(m) == pytest.approx((3, CAPACITY / 3))
    assert book.area_mm2(m) == pytest.approx(
        {
            "compute": PEAK * 318.84e-15,
            "fixed": 2 * (800 / 16 - 45.43),
            "sram": 8 * 2**20 * 0.274e-6,
            "links": 19 * 0.63,
            "memory_interface": 2 * 10.04,
        }
    )
    paths = {p["id"]: p["read_bytes_per_s"] for p in m["device"]["paths"]}
    assert paths["stack"] == 3168e9 < 55 * 1024 * 0.5e9 / 8
    assert paths["sram"] >= 8 * (128 + 100) * 2 * 1.05e9
    assert paths["host_link"] == 12e9
    assert R["TILE"] == 32 * 100 == 50 * 64
    assert R["PEAK"] == PEAK
    assert R["LINK"] == pytest.approx(18 * 12.6)
    assert R["RATE"] * R["PORTS"] * 1e9 == pytest.approx(paths["stack"])
    area = 10.62**2
    assert sum(book.area_mm2(m).values()) < area
    assert book.breakdown(m)["area_mm2"] == pytest.approx(area)
    assert book.bonded_sites(area) == 504
    assert book.static_w == math.ceil(area * 55 / 4) / 100
    assert book.cost(m) == pytest.approx(R["card"](area))
    assert R["card"](R["side_mm"](1.275) ** 2) < 438.13 < R["card"](R["side_mm"](1.25) ** 2)


def test_page_pairs_and_boundaries() -> None:
    assert R["PAGES"] * 4096 == CAPACITY
    for page in (-1, R["PAGES"]):
        with pytest.raises(ValueError):
            R["locate"](page)
    for group in (0, 1, 2, 5, 6, 3839):
        for i in range(1540):
            page = group * 1540 + i
            pair, side, die, bank, row = R["locate"](page)
            assert (pair, side) == (page % 55, page // 55 % 2)
            assert (row, die, bank) == (group // 3, group % 3, 14 * (i // 770) + (i // 110) % 7)
            for b in (bank, bank + 7):
                assert R["inverse"](pair, side, die, b, row) == page


def test_port_service() -> None:
    for ports, peak in ((55, 298), (110, 149)):
        for i in (0, 1, 5, 7, 23, 32, 79):
            start = i * 16384
            pages, _, ns = R["scatter"](512, ports, 100, start)
            assert pages == peak
            assert R["burst"](start, 16384, ports, 100) == pytest.approx(ns)
    assert R["scatter"](2, 55, 100) == pytest.approx((2, 7168, 200 + 4096 / 28.8))
    assert R["scatter"](2, 110, 100) == pytest.approx((1, 3584, 100 + 4096 / 28.8))
    for layer in range(80):
        assert len({(layer * 16384 + i * 512 + 511) % 110 for i in range(32)}) == 32


def test_finite_queue() -> None:
    matrix = R["matrix"]
    with pytest.raises(ValueError):
        matrix(0, 64, 63, 1, 0, 32)
    # Check a single group and one straddling two stripes.
    expect = (math.ceil((100 + 4096 / 32) * 1.05) + 64 + 7 + 31 + 99) / 1.05
    for base in (0, 1530):
        assert matrix(base, 64, 3200, 1, 100, 32) == pytest.approx(expect)
    for depth in (1, 2, 3):
        t = matrix(0, 2048, 3200, depth, 100, 32)
        assert t >= (2048 * 3200 / 110) / 32
        assert t >= (2048 + 137) / 1.05
        if depth > 1:
            assert t <= matrix(0, 2048, 3200, depth - 1, 100, 32)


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
    assert R["locate"](int(available))[-1] == 1216
    assert R["scratch"](3) == 7413888 < R["scratch"](4)
    assert R["scratch"](4) < packed["capacity_limit"]["sram"] < R["scratch"](5)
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
    peaks = [8 * 128 * cols * 2 * 1.05e9 for cols in (96, 98, 100, 102, 104, 108, 112, 120, 128)]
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
