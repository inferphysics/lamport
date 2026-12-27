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
PEAK = 8 * 128 * 112 * 2 * 1.05e9
CAPACITY = 110 * 28 * 3 * 1280 * 2048


def _machine() -> dict[str, Any]:
    return machine.load(EXP / "machine.yaml").data


def test_rebuild_from_stock() -> None:
    original = machine.load(ROOT / "machines/fractile-like.yaml").data
    for key, value in {
        "level.node.devices": 1,
        "level.card.devices": 4,
        "tier.sram.capacity_bytes": 16 * 2**20,
        "tier.sram.read_bytes_per_s": 6e12,
        "tier.stacked_dram.capacity_bytes": CAPACITY,
        "tier.stacked_dram.read_bytes_per_s": 110 * 1e12 / 32,
        "level.card.bytes_per_s": 8 * 14e9,
        "level.node.bytes_per_s": 5 * 14e9,
        "peak.bf16": PEAK,
    }.items():
        original = sizing.vary(original, key, value)
    del original["device"]["compute"]["peak_flops_per_s"]["fp8"]
    m = _machine()
    for key in ("source", "description", "name"):
        original[key] = m[key]
    assert original == m


def test_tiles_and_cost() -> None:
    m = _machine()
    book = load_silicon(PRICES)
    assert math.ceil(37.47e6 * 2.5 / 2048 / (58 * 9)) == 88
    assert (7 * 58 + 1) * 10 == ((88 + 4) * 4 + 2) * 11 == 4070
    assert 7 * 58 * 4 - 3 * 512 == 88
    assert R["side_mm"](0) == pytest.approx(12.21)
    assert book.stacked_layers(m) == pytest.approx((3, CAPACITY / 3))
    assert book.area_mm2(m) == pytest.approx(
        {
            "compute": PEAK * 318.84e-15,
            "fixed": 4 * (800 / 16 - 45.43),
            "sram": 16 * 2**20 * 0.274e-6,
            "links": (2 * 8 + 5) * 0.63,
            "memory_interface": 3 * 10.04 + 5,
        }
    )
    paths = {p["id"]: p["read_bytes_per_s"] for p in m["device"]["paths"]}
    assert paths["stack"] == 3437.5e9 < 55 * 1024 * 0.5e9 / 8
    assert paths["sram"] >= 8 * (128 + 112) * 2 * 1.05e9
    assert paths["host_link"] <= 5 * 14e9
    area = 12.21**2
    assert sum(book.area_mm2(m).values()) < area
    assert book.breakdown(m)["area_mm2"] == pytest.approx(area)
    assert book.bonded_sites(area) == 376
    assert book.static_w == math.ceil(area * 55 / 4) / 100
    assert book.cost(m) == pytest.approx(R["card"](area))
    assert R["card"](R["side_mm"](0.01) ** 2) < 545.53 < R["card"](R["side_mm"](0.02) ** 2)


def test_page_pairs_and_boundaries() -> None:
    assert R["PAGES"] * 4096 == CAPACITY
    for page in (-1, R["PAGES"]):
        with pytest.raises(ValueError):
            R["locate"](page)
    for group in (0, 1, 2, 5, 6, 7679):
        for i in range(770):
            page = group * 770 + i
            pair, side, die, bank, row = R["locate"](page)
            assert (pair, side) == (page % 55, page // 55 % 2)
            assert (row, die, bank) == (group // 6, group // 2 % 3, 14 * (group % 2) + i // 110)
            for b in (bank, bank + 7):
                assert R["inverse"](pair, side, die, b, row) == page


def test_port_service() -> None:
    # A 32-request layer visits seven distinct starting phases.
    pitch = R["PITCH"]
    assert 770 // math.gcd(770, pitch) == 7
    for ports, peak in ((55, 298), (110, 149)):
        for i in range(7):
            start = i * pitch
            pages, _, ns = R["scatter"](512, ports, 100, start)
            assert pages == peak
            assert R["burst"](start, 16384, ports, 100) == pytest.approx(ns)
    assert R["scatter"](2, 55, 100) == pytest.approx((2, 3584, 331.072))
    assert R["scatter"](2, 110, 100) == pytest.approx((1, 1792, 231.072))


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
    assert available - used / 4096 - 80 * (R["PITCH"] - R["KV"]) == 224
    assert packed["tpot"] == pytest.approx(R["step"](m)["tpot"])
    assert R["budget"](packed, 110, 110) < 10 < R["budget"](packed, 110, 115)


def test_full_grid() -> None:
    m = _machine()
    book = load_silicon(PRICES)
    report = json.loads((EXP / "sizing.json").read_text(encoding="utf-8"))
    assert book.sha256 == report["prices_sha256"]
    assert report["params"] == ["level.card.devices", "peak.bf16"]
    peaks = [8 * 128 * cols * 2 * 1.05e9 for cols in range(96, 129, 8)]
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
