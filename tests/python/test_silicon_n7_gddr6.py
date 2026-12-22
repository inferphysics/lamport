"""Reprice complete x32 GDDR6 devices and replay the challenge 8 grid."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "silicon/n7-gddr6.yaml"
GRID = ROOT / "experiments/hackathon/ch8_n7_gddr6_sizing.json"
MODEL = ROOT / "models/llama-3.1-70b/config.json"


def _design(parts: int, devices: int = 8, rows: int = 64, lanes: int = 8) -> dict[str, Any]:
    data = machine.load(ROOT / "machines/l40sx8-pcie.yaml").data
    # Two arrays per cluster, two FLOPs per MAC. The template's tier name
    # is hbm but the kind (and hence the silicon charge) must be gddr.
    peak = 8 * 2 * rows * 64 * 2 * 1.05e9
    for path, value in (
        ("level.pcie.devices", devices),
        ("tier.hbm.capacity_bytes", parts * 2**30),
        ("tier.hbm.read_bytes_per_s", parts * 32 * 14e9 / 8),
        ("peak.bf16", peak),
        ("level.pcie.bytes_per_s", 7 * lanes * 112e9 / 8),
    ):
        data = sizing.vary(data, path, value)
    return data


def _step(data: dict[str, Any]) -> dict[str, Any]:
    cm = _core.CostModel.from_machine_json(str(MODEL), json.dumps(data))
    request = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    state = json.dumps({"contexts": [4096.0] * 32})
    best = json.loads(cm.search(request, state, data["device_count"], [1], "engine"))["best"]
    assert best["step"]["feasible"] and best["step"]["realisable_engine"]
    return dict(best["step"])


def test_discrete_parts_and_full_rate_power() -> None:
    data, book = _design(28), load_silicon(BOOK)
    tier = next(t for t in data["device"]["tiers"] if t["name"] == "hbm")
    assert tier["kind"] == "gddr" and tier["capacity_bytes"] == 28 * 2 * 2**28 * 16 / 8
    assert book.compute_format == "bf16" and book.excluded(data) is None
    p = book.breakdown(data)
    assert p["chiplets"] == 1 and p["memory"] == 28 * (10.50 + 18) / 2
    assert p["area_memory_interface_mm2"] == pytest.approx(28 / 2 * (80 / 5))
    assert p["area_links_mm2"] == pytest.approx(7 * 8 * 0.63)
    buffers_and_control = 8 * (1.25 + 15.78 + 6.60 + 3.67 + (800 / 16 - 45.43))
    area = buffers_and_control + 224 + 137.6256 * 0.31884 + 56 * 0.63
    assert p["area_mm2"] == pytest.approx(area)
    assert book.static_w == math.ceil(area * (55 / 400) * 100) / 100
    # Compare rounded rates to the original powers and throughputs.
    logic = 137.6256 * (3.13 + 0.38 + 0.73 + 5.09 + 0.48) / 15.36
    watts = book.static_w + logic + 28 * 32 * 14 * 6.5e-3 + 56 * 0.690
    assert p["power_w"] == pytest.approx(watts, abs=0.06)
    assert p["power_w"] < 350
    sites = math.pi * (147**2 / area - 294 / math.sqrt(2 * area))
    assert p["die"] == pytest.approx(9500 * (1 + 0.09 * area / 1000) ** 10 / sites)
    assert p["package"] == pytest.approx(area * (4 * 0.005 + 0.005) / 0.99, abs=area * 1e-6)
    assert p["total"] == pytest.approx(p["die"] + p["package"] + p["memory"])


def test_exhaustive_grid_and_no_free_compute() -> None:
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    book = load_silicon(BOOK)
    assert grid["prices_sha256"] == book.sha256
    result = grid["results"][0]
    best = result["best"]
    assert result["tpot_target_s"] == pytest.approx(0.010)
    assert best["split"]["tp"] == 8
    assert grid["grid_size"] == 24
    # Replay even the points skipped by the sizer.
    passing = []
    for devices, rows, lanes in itertools.product((1, 2, 4, 8), (32, 48, 64), (4, 8)):
        data = _design(28, devices, rows, lanes)
        step = _step(data)
        if step["tpot"] <= 0.010 and book.excluded(data) is None:
            passing.append((devices, rows, lanes))
            assert book.cost(data) == pytest.approx(best["cost"])
            assert step["tpot"] == pytest.approx(best["tpot_s"], rel=1e-9)
    assert passing == [(8, 64, 8)]
    reduced = _design(28)
    for path in ("peak.fp8", "peak.fp16"):
        reduced = sizing.vary(reduced, path, 137.6256e12)
    step = _step(reduced)
    assert step["capacity_used"] == {"host": 0, "hbm": 11_504_713_728}
    assert step["tpot"] == pytest.approx(best["tpot_s"], rel=1e-9)


def test_bandwidth_margin_with_fully_priced_wider_board() -> None:
    # Derate the performance model only. Keep all components, their area,
    # yield loss, static power and full-rate I/O in the cost model.
    book = load_silicon(BOOK)
    assert _step(_design(26))["tpot"] > 0.010
    for parts in (28, 32):
        data = _design(parts)
        area = book.breakdown(data)["area_mm2"]
        priced = replace(book, static_w=math.ceil(area * (55 / 400) * 100) / 100)
        assert priced.excluded(data) is None
        assert priced.cost(data) == pytest.approx(4624.78 if parts == 28 else 5213.71, abs=0.01)
        for fraction in (0.90, 0.85):
            derated = sizing.vary(data, "tier.hbm.read_bytes_per_s", parts * 56e9 * fraction)
            derated = sizing.vary(derated, "level.pcie.bytes_per_s", 784e9 * fraction)
            step = _step(derated)
            assert step["capacity_used"]["host"] == 0
            assert (step["tpot"] <= 0.010) == (parts == 32 and fraction == 0.90)
