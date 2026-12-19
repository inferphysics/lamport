"""Reconcile Challenge 8's 25 GB price with geometry, stack yield and actual placement."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "silicon/n7-wow-25gb.yaml"
GRID = ROOT / "experiments/hackathon/ch8_n7_wow_25gb_sizing.json"


def _figures(node: dict[str, Any], path: str = "") -> dict[str, str]:
    if "source" in node:
        return {path: str(node["source"]["confidence"])}
    fields: dict[str, str] = {}
    for key, val in node.items():
        if isinstance(val, dict):
            fields.update(_figures(val, f"{path}.{key}".lstrip(".")))
    return fields


def _device() -> dict[str, Any]:
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    best = grid["results"][0]["best"]
    device = machine.load(ROOT / "machines/fractile-like.yaml").data
    for param, value in zip(grid["params"], best["values"], strict=True):
        device = sizing.vary(device, param, value)
    return device


def test_wow_stack_and_logic_are_charged_once() -> None:
    template = ROOT / "silicon/illustrative-n3.yaml"
    figures = _figures(yaml.safe_load(BOOK.read_text(encoding="utf-8")))
    assert figures.keys() == _figures(yaml.safe_load(template.read_text(encoding="utf-8"))).keys()
    assert len(figures) == 26
    assert [k for k, v in figures.items() if v == "assumed"] == ["memory.stacked_dram"]

    book = load_silicon(BOOK)
    device = _device()
    parts = book.breakdown(device)
    assert parts["chiplets"] == 1
    assert book.compute_format == "bf16"
    assert device["device"]["compute"]["peak_flops_per_s"] == {"bf16": 500e12, "fp8": 1e15}
    assert book.excluded(device) is None

    # ATLAS Table 3. Use the printed per-core GB and TB/s, rounded down
    # relative to the raw bank and pin counts, for all 80 channels.
    clusters, channels = 10, 10 * 8
    tiers = {t["name"]: t for t in device["device"]["tiers"]}
    paths = {p["id"]: p for p in device["device"]["paths"]}
    gb = channels * 5 / 16
    assert tiers["sram"]["capacity_bytes"] == clusters * 4e6
    assert tiers["stacked_dram"]["capacity_bytes"] == gb * 1e9
    assert paths["stack"]["read_bytes_per_s"] == channels * 1e12 / 16
    area = parts["area_mm2"]
    assert area == pytest.approx(254.58)
    assert area >= 800 * channels / (16 * 16)
    assert book.static_w == math.ceil(100 * area * 55 / 400) / 100
    assert parts["power_w"] + book.static_w < 1000

    # AccelStack Eqs. 7, 13. Its artifact includes scribe and edge loss.
    # The paper uses a single DRAM yield for systematic defects across layers.
    pitch = math.sqrt(area) + 0.2
    n = math.floor(math.pi * ((145 / pitch) ** 2 - 290 / (math.sqrt(2) * pitch)))
    assert n == 213
    logic = (1 + 0.09 * area / 1000) ** -10
    dram = 0.975 * (1 + 0.058 * area / 1000) ** -10
    assert parts["yield"] == pytest.approx(logic)
    cost = (9500 + 4 * (3275.23 + 1000)) / (n * logic * dram * 0.95**4)
    # Replace only the incremental cost, including the loss of good logic.
    increment = cost / 0.99 - parts["die"]
    assert parts["memory"] == pytest.approx(gb * math.ceil(100 * increment / gb) / 100)
    assert increment <= parts["memory"] < increment + 0.01 * gb


def test_wow_winner_serves_fp8_without_spilling() -> None:
    book = load_silicon(BOOK)
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    assert grid["prices_sha256"] == book.sha256
    assert grid["evaluated"] == grid["grid_size"] == 6
    result = grid["results"][0]
    assert result["tpot_target_s"] == pytest.approx(0.010)
    best = result["best"]
    assert all(p["tpot_s"] > 0.010 for p in grid["points"] if p["cost"] < best["cost"])
    device = _device()
    assert device["device_count"] == 4
    assert book.cost(device) == pytest.approx(best["cost"])
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    cm = _core.CostModel.from_machine_json(model, json.dumps(device))
    request = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": None})
    state = json.dumps({"contexts": [4096.0] * 32})
    step = json.loads(cm.search(request, state, 4, [1], "engine"))["best"]["step"]
    assert step["feasible"] and step["realisable_engine"]
    assert step["capacity_used"]["host"] == 0
    assert step["tpot"] <= 0.010
    assert step["tpot"] == pytest.approx(best["tpot_s"], rel=1e-9)
