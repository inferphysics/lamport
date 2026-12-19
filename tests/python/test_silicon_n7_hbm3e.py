"""Reconcile the zero-assumed 7 nm CoWoS-S HBM3E design with its geometry and TP2 plan."""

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
BOOK = ROOT / "silicon/n7-hbm3e.yaml"
GRID = ROOT / "experiments/hackathon/ch8_n7_hbm3e_sizing.json"


def _winner() -> tuple[dict[str, Any], dict[str, Any]]:
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    device = machine.load(ROOT / "machines/h100x8-nvlink.yaml").data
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


def test_zero_assumed_sources_and_hbm3e_geometry() -> None:
    raw = yaml.safe_load(BOOK.read_text(encoding="utf-8"))
    sources = _sources(raw)
    assert len(sources) == 20
    assert [k for k, v in sources.items() if v == "assumed"] == []

    device, _ = _winner()
    book = load_silicon(BOOK)
    parts = book.breakdown(device)
    assert parts["chiplets"] == 1 and book.excluded(device) is None

    tiers = {t["name"]: t for t in device["device"]["tiers"]}
    paths = {p["id"]: p for p in device["device"]["paths"]}

    # Five 8-Hi 24 GB HBM3E stacks per device at Micron's 9.2 Gbps (1.1776 TB/s per stack).
    stacks = 5
    assert tiers["hbm"]["capacity_bytes"] == stacks * 24e9
    assert paths["hbm"]["read_bytes_per_s"] == pytest.approx(stacks * 9.2e9 * 1024 / 8)
    assert [level["bytes_per_s"] for level in device["topology"]] == [12 * 14e9]
    assert book.compute_format == "bf16"
    assert device["device"]["compute"]["peak_flops_per_s"]["bf16"] == 428e12

    # Exact die area, TPUv4i-normalised idle power density (#176 ruling), and Chiplet Actuary /
    # AccelStack CoWoS-S 2.5D silicon interposer recurring cost (incl. 6-die KGD scrap).
    expected_area = 73.12 + 428e12 * 318.84 / 1e15 + 5.888 * 12.21 + 0.168 * 45.0
    area = parts["area_mm2"]
    assert area == pytest.approx(expected_area, rel=1e-9)
    assert area < 858.0
    assert book.static_w == math.ceil(100 * area * 55 / 400) / 100
    assert parts["power_w"] < 1000.0
    assert parts["memory"] == pytest.approx(120.0 * 8.33)

    # Recompute exact AccelStack CoWoS / Chiplet Actuary [SI] + [OS] recurring cost.
    a_hbm = stacks * 11.0 * 11.0  # JEDEC JESD238 11x11 mm HBM3E package footprint
    a_tot = area + a_hbm
    a_int = 1.1 * a_tot
    scribe = 0.2
    a_eff = a_int + 2.0 * scribe * math.sqrt(a_int) + scribe**2
    d_int = 300.0 - 2.0 * 5.0
    n_int = math.pi * (d_int / 2.0) ** 2 / a_eff - math.pi * d_int / math.sqrt(2.0 * a_eff)
    y1 = 0.97 * (1.0 + (0.06 / 100.0) * a_int / 6.0) ** (-6.0)
    y2 = 0.95 ** (1 + stacks)
    y3 = 0.99
    c_int = 1937.0 / n_int + a_int * 0.005
    r_pkg = 1.1 * ((c_int / a_int) / (y1 * y2 * y3) + (4.0 * 0.005) / y3) + 0.01 / (y2 * y3)
    hbm_pkg_fixed = a_hbm * r_pkg + parts["memory"] * (1.0 / (y2 * y3) - 1.0)
    logic_pkg_per_mm2 = r_pkg + (parts["die"] / area) * (1.0 / (y2 * y3) - 1.0)
    exact_cowos_pkg = (
        c_int / (y1 * y2 * y3)
        + (4.0 * a_int * 0.005) / y3
        + a_tot * 0.01 / (y2 * y3)
        + (parts["die"] + parts["memory"]) * (1.0 / (y2 * y3) - 1.0)
    )
    assert book.package_fixed == math.ceil(100 * hbm_pkg_fixed) / 100
    assert book.package_per_mm2 == math.ceil(10000 * logic_pkg_per_mm2) / 10000
    assert parts["package"] == pytest.approx(475.02 + 0.2480 * area)
    assert parts["package"] >= exact_cowos_pkg
    assert parts["package"] - exact_cowos_pkg < 0.05


def test_tp2_grid_optimum_and_no_uncharged_fp8_flops() -> None:
    device, grid = _winner()
    book = load_silicon(BOOK)
    assert grid["prices_sha256"] == book.sha256
    assert grid["grid_size"] == 9
    result = grid["results"][0]
    assert result["tpot_target_s"] == pytest.approx(0.010)
    best = result["best"]
    assert device["device_count"] == best["split"]["tp"] == 2
    assert best["split"]["dp"] == 1 and best["split"]["pp"] == 1
    assert book.cost(device) == pytest.approx(best["cost"])
    assert all(
        p["tpot_s"] is None or p["tpot_s"] > 0.010
        for p in grid["points"]
        if p["cost"] < best["cost"]
    )

    # Confirm the scored plan uses zero uncharged FP8/FP16 FLOPS and zero host spill.
    reduced = sizing.vary(device, "peak.fp8", 428e12)
    reduced = sizing.vary(reduced, "peak.fp16", 428e12)
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    request = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    state = json.dumps({"contexts": [4096.0] * 32})
    for case in (device, reduced):
        cm = _core.CostModel.from_machine_json(model, json.dumps(case))
        step = json.loads(cm.search(request, state, 2, [1], "engine"))["best"]["step"]
        assert step["feasible"] and step["realisable_engine"]
        assert step["capacity_used"]["host"] == 0
        assert step["capacity_used"]["hbm"] <= 0.9 * 120e9
        assert step["tpot"] <= 0.010
        assert step["tpot"] == pytest.approx(best["tpot_s"], rel=1e-9)
