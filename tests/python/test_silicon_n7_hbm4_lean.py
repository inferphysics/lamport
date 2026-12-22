"""Reconcile the lean four-stack design with DRAM geometry, package yield and a resident plan.

Adapted from test_silicon_n7_hbm4.py in #266 (a88132100). Only the fixed area,
the winning array count and the grid differ.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "silicon/n7-hbm4-lean.yaml"
GRID = ROOT / "experiments/hackathon/ch8_n7_hbm4_lean_sizing.json"
MODEL = ROOT / "models/llama-3.1-70b/config.json"
# 32 channels, two pseudochannels, two stack IDs, 16 banks, three valid
# high row prefixes and 12 low row bits. Each column command accesses 32 B.
STACK = 32 * 2 * 2 * 16 * (3 * 4096) * (32 * 32)
BANDWIDTH = 4 * 2048 * 11.7e9 / 8
ARRAY = 128 * 128 * 2 * 1.05e9
ARRAYS = 23


def _device(capacity: float, bandwidth: float, peak: float) -> dict[str, Any]:
    dev = machine.load(ROOT / "machines/h100-host.yaml").data
    dev = sizing.vary(dev, "tier.hbm.capacity_bytes", capacity)
    dev = sizing.vary(dev, "tier.hbm.read_bytes_per_s", bandwidth)
    return sizing.vary(dev, "peak.bf16", peak)


def test_hbm4_lean_four_stacks_and_residual_fixed_area() -> None:
    assert STACK == 24 * 2**30
    assert BANDWIDTH == 11_980_800_000_000
    book = load_silicon(BOOK)
    device = _device(4 * STACK, BANDWIDTH, ARRAYS * ARRAY)
    assert device["device_count"] == 1 and book.excluded(device) is None
    cost = book.breakdown(device)
    assert cost["chiplets"] == 1
    assert cost["area_links_mm2"] == cost["area_sram_mm2"] == 0
    # ATLAS full-chip non-core residual, as in #252. No per-cluster allowance.
    fixed = 800 - 16 * 45.43
    area = fixed + 12.21 * BANDWIDTH / 1e12 + 318.84 * ARRAYS * ARRAY / 1e15
    assert cost["area_fixed_mm2"] == pytest.approx(fixed)
    assert cost["area_mm2"] == pytest.approx(area)
    assert area / 26 < 33
    idle = math.ceil(area * 55 / 400 * 100) / 100
    watts = idle + (ARRAYS * ARRAY * 0.204 + 8 * BANDWIDTH * 0.9) / 1e12
    assert cost["power_w"] == pytest.approx(watts)
    assert book.power_cap_w == 1000
    assert watts + idle + 8 * BANDWIDTH * (5 - 0.9) / 1e12 < 1000


def test_hbm4_lean_cost_including_failed_attachments() -> None:
    cost = load_silicon(BOOK).breakdown(_device(4 * STACK, BANDWIDTH, ARRAYS * ARRAY))
    logic = cost["area_mm2"]
    gross = math.pi * 147**2 / logic - math.pi * 294 / math.sqrt(2 * logic)
    good_die = 9500 / gross * (1 + 0.09 * logic / 100 / 10) ** 10
    memory = 4 * STACK * 15.28 / 1e9
    assert cost["memory"] == pytest.approx(memory)
    assert cost["die"] == pytest.approx(good_die)
    # Chiplet Actuary, Eq. 4, chip last. Pay for bumps on every die.
    top = logic + 4 * 12.8 * 11
    interposer = 1.1 * top
    site = (math.sqrt(interposer) + 0.2) ** 2
    sites = math.pi * 145**2 / site - math.pi * 290 / math.sqrt(2 * site)
    good_si = 0.97 * (1 + 0.06 * interposer / 100 / 6) ** -6
    known_good = (1937 / sites + 0.005 * interposer) / good_si
    assembly = (known_good + good_die + memory + 0.01 * top) / 0.95**5
    total = (assembly + 4 * interposer * 0.005) / 0.99
    # Price rounded up to cents on the fixed side, 0.0001 USD/mm2 on the logic side.
    assert total <= cost["total"] < total + 0.01 + 0.0001 * logic


def _resident(capacity: float, bandwidth: float, peak: float) -> dict[str, Any]:
    dev = _device(capacity, bandwidth, peak)
    # Remove any advantage from the template's unused FP8 and FP16 peaks.
    for fmt in ("fp8", "fp16"):
        dev = sizing.vary(dev, f"peak.{fmt}", peak)
    cm = _core.CostModel.from_machine_json(str(MODEL), json.dumps(dev))
    plan = {
        "weight_format": "fp8",
        "kv_format": "fp8",
        "act_format": "bf16",
        "compute_format": "bf16",
        "tp": 1,
        "default_placement": {"hbm": 1.0},
        "placement": {"kv": {"hbm": 1.0}},
    }
    state = json.dumps({"contexts": [4096] * 32})
    return dict(json.loads(cm.step(json.dumps(plan), state)))


def test_hbm4_lean_replay_the_grid_without_host_or_nvme() -> None:
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    book = load_silicon(BOOK)
    assert book.sha256 == grid["prices_sha256"]
    assert grid["params"] == ["tier.hbm.capacity_bytes", "tier.hbm.read_bytes_per_s", "peak.bf16"]
    assert grid["grid_size"] == grid["evaluated"] == len(grid["points"]) == 3
    assert grid["grids"] == [[4 * STACK], [BANDWIDTH], [n * ARRAY for n in (22, 23, 24)]]
    result = grid["results"][0]
    assert result["tpot_target_s"] == 0.010
    for point in grid["points"]:
        values = point["values"]
        cost = book.breakdown(_device(*values))
        assert point["cost"] == pytest.approx(cost["total"])
        step = _resident(*values)
        assert step["realisable_engine"] and step["feasible"]
        used = step["capacity_used"]
        assert used["host"] == used["nvme"] == 0
        assert used["hbm"] == 92_028_534_784
        # One embedding at BF16 instead of FP8 would consume all the remaining margin.
        assert 0 < step["capacity_limit"]["hbm"] - used["hbm"] < 128256 * 8192
        assert step["tpot"] == pytest.approx(point["tpot_s"], rel=1e-9)
        # 22 arrays miss the target. 23 is the cheapest of the two that meet it.
        assert (step["tpot"] <= 0.010) == (values[2] >= ARRAYS * ARRAY)
    assert result["best"]["values"] == [4 * STACK, BANDWIDTH, ARRAYS * ARRAY]
    # Decimal GB cannot substitute for GiB here. The time alone would look fine.
    assert not _resident(96e9, BANDWIDTH, ARRAYS * ARRAY)["feasible"]
