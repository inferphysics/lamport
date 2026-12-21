"""Reconcile a bank-level WoW design with its priced geometry and TP8 plan."""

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
BOOK = ROOT / "silicon/n7-banks.yaml"
GRID = ROOT / "experiments/hackathon/ch8_n7_banks_sizing.json"


def _winner() -> tuple[dict[str, Any], dict[str, Any]]:
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    device = machine.load(ROOT / "machines/fractile-like.yaml").data
    best = grid["results"][0]["best"]
    for param, value in zip(grid["params"], best["values"], strict=True):
        device = sizing.vary(device, param, value)
    return device, grid


def _sources(data: dict[str, Any], path: str = "") -> dict[str, str]:
    if "source" in data:
        return {path: str(data["source"]["confidence"])}
    result: dict[str, str] = {}
    for key, value in data.items():
        if isinstance(value, dict):
            result.update(_sources(value, f"{path}.{key}".lstrip(".")))
    return result


def test_bank_geometry_and_charges() -> None:
    template = ROOT / "silicon/illustrative-n3.yaml"
    sources = _sources(yaml.safe_load(BOOK.read_text(encoding="utf-8")))
    assert sources.keys() == _sources(yaml.safe_load(template.read_text(encoding="utf-8"))).keys()
    assert len(sources) == 26
    assert [k for k, v in sources.items() if v == "assumed"] == ["memory.stacked_dram"]

    device, _ = _winner()
    book = load_silicon(BOOK)
    parts = book.breakdown(device)
    assert parts["chiplets"] == 1 and book.excluded(device) is None
    tiers = {t["name"]: t for t in device["device"]["tiers"]}
    paths = {p["id"]: p for p in device["device"]["paths"]}
    # ATLAS Table 3. The row size recovers 2.5 MiB per physical bank,
    # 320 MiB per reference logical bank and 5 GiB per reference core.
    bank = 1280 * 2048
    assert 16 * 4 * 32 * bank == 5 * 2**30
    channels, layers, banks = 2 * 14, 7, 3 * 8
    capacity = channels * layers * banks * bank
    assert tiers["stacked_dram"]["capacity_bytes"] == capacity
    assert tiers["sram"]["capacity_bytes"] == 2 * 4e6
    assert paths["stack"]["read_bytes_per_s"] == channels * 1e12 / 16
    assert paths["stack"]["read_bytes_per_s"] <= channels * 1024 * 0.5e9 / 8
    assert [level["bytes_per_s"] for level in device["topology"]] == [12 * 14e9, 2 * 14e9]
    assert book.compute_format == "bf16"
    assert device["device"]["compute"]["peak_flops_per_s"]["bf16"] == 2 * 2 * 120**2 * 2e9

    area = parts["area_mm2"]
    assert area == pytest.approx(65.632368)
    assert area >= 800 * channels * banks / 8192
    assert book.static_w == math.ceil(100 * area * 55 / 400) / 100
    assert parts["power_w"] + book.static_w < 1000

    # AccelStack Eqs. 7 and 13, one systematic DRAM yield factor.
    pitch = math.sqrt(area) + 0.2
    sites = math.floor(math.pi * ((145 / pitch) ** 2 - 290 / (math.sqrt(2) * pitch)))
    assert sites == 880
    logic = (1 + 0.09 * area / 1000) ** -10
    dram = 0.975 * (1 + 0.058 * area / 1000) ** -10
    stack = (9500 + layers * (3275.23 + 1000)) / (sites * logic * dram * 0.95**layers)
    # Attach yield acts on each input once. Lamport bills bare logic separately.
    gb = capacity / 1e9
    price = math.ceil(100 * (stack / 0.99 - parts["die"]) / gb) / 100
    assert parts["memory"] == pytest.approx(gb * price)
    substrate_and_c4 = area * (4 * 0.005 + 0.005)
    assert parts["package"] == pytest.approx(substrate_and_c4 / 0.99, abs=area * 1e-6)
    exact = (stack + substrate_and_c4) / 0.99
    assert exact <= parts["total"] < exact + gb * 0.01 + area * 1e-6


def test_tp8_also_works_with_reduced_unpriced_rates() -> None:
    device, grid = _winner()
    book = load_silicon(BOOK)
    assert grid["prices_sha256"] == book.sha256
    assert grid["evaluated"] == grid["grid_size"] == 8
    result = grid["results"][0]
    assert result["tpot_target_s"] == pytest.approx(0.010)
    best = result["best"]
    assert device["device_count"] == best["split"]["tp"] == 8
    assert book.cost(device) == pytest.approx(best["cost"])
    assert all(
        p["tpot_s"] is None or p["tpot_s"] > 0.010
        for p in grid["points"]
        if p["cost"] < best["cost"]
    )

    # The sizer rejects varying parameters for which silicon-v1 has no charge.
    # Check the scored plan, then replay with both unused headline rates cut.
    reduced = sizing.vary(device, "peak.fp8", 115.2e12)
    reduced = sizing.vary(reduced, "tier.sram.read_bytes_per_s", 4e12)
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    request = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    state = json.dumps({"contexts": [4096.0] * 32})
    for case in (device, reduced):
        cm = _core.CostModel.from_machine_json(model, json.dumps(case))
        step = json.loads(cm.search(request, state, 8, [1], "engine"))["best"]["step"]
        assert step["feasible"] and step["realisable_engine"]
        assert step["capacity_used"]["host"] == 0
        # The canonical placement (decision 0017) keeps a little more KV out of stacked DRAM
        # than the solver's arbitrary choice did, at the same TPOT.
        assert step["capacity_used"]["stacked_dram"] == pytest.approx(11_497_113_735.6, rel=1e-12)
        assert step["tpot"] <= 0.010
        assert step["tpot"] == pytest.approx(best["tpot_s"], rel=1e-9)
