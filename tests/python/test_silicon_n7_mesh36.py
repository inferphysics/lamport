"""Independent checks on the 36-channel bonded TP8 example for Challenge 8."""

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
PRICES = ROOT / "silicon/n7-mesh36.yaml"
GRID = ROOT / "experiments/hackathon/ch8_n7_mesh36_sizing.json"
MIB = 2**20


def _winner() -> tuple[dict[str, Any], dict[str, Any]]:
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    best = grid["results"][0]["best"]
    m = machine.load(ROOT / "machines/fractile-like.yaml").data
    for param, v in zip(grid["params"], best["values"], strict=True):
        m = sizing.vary(m, param, v)
    return m, best


def _sources(node: dict[str, Any], prefix: str = "") -> dict[str, str]:
    if "source" in node:
        return {prefix: node["source"]["confidence"]}
    out: dict[str, str] = {}
    for name, value in node.items():
        if isinstance(value, dict):
            out.update(_sources(value, f"{prefix}.{name}".lstrip(".")))
    return out


def test_mesh36_grid_and_coverage() -> None:
    prev = ROOT / "silicon/n7-wbond.yaml"
    sources = _sources(yaml.safe_load(PRICES.read_text(encoding="utf-8")))
    assert sources.keys() == _sources(yaml.safe_load(prev.read_text(encoding="utf-8"))).keys()
    assert not [k for k, v in sources.items() if v == "assumed"]
    grid = json.loads(GRID.read_text(encoding="utf-8"))
    book = load_silicon(PRICES)
    m, best = _winner()
    assert grid["prices_sha256"] == book.sha256
    assert book.excluded(m) is None and best["excluded"] is None
    assert grid["results"][0]["tpot_target_s"] == pytest.approx(0.010)
    assert book.cost(m) == pytest.approx(best["cost"])
    assert all(
        p["tpot_s"] is None or p["tpot_s"] > 0.010
        for p in grid["points"]
        if p["cost"] < best["cost"]
    )


def test_mesh36_bank_and_logic_floorplans() -> None:
    m, _ = _winner()
    book = load_silicon(PRICES)
    parts = book.breakdown(m)
    assert m["device_count"] == 8 and parts["chiplets"] == 1
    tiers = {t["name"]: t["capacity_bytes"] for t in m["device"]["tiers"]}
    paths = {p["id"]: p["read_bytes_per_s"] for p in m["device"]["paths"]}

    # ATLAS Table 3. Spread the four physical rows across four whole layers.
    channels, columns, layers = 3 * 12, 32, 4
    bank = 1280 * 2048
    assert tiers["stacked_dram"] == channels * columns * layers * bank
    layer = channels * columns * bank
    assert book.stacked_layers(m) == pytest.approx((layers, layer))
    assert paths["stack"] == channels * (1e12 / 16) <= channels * 1024 * 0.5e9 / 8
    footprint = channels * columns * 800 / 8192
    assert parts["area_mm2"] == pytest.approx(footprint)

    peak = 3 * 2 * 100**2 * 2 * 1.05e9
    assert m["device"]["compute"]["peak_flops_per_s"]["bf16"] == peak
    assert tiers["sram"] == 3 * 24 * MIB
    assert [lv["bytes_per_s"] for lv in m["topology"]] == [12 * 14e9, 5 * 14e9]
    # Two neighbors plus host and expansion. Pay for the idle port as well.
    assert paths["host_link"] <= 5 * 14e9
    assert book.area_mm2(m) == pytest.approx(
        {
            "fixed": 3 * (800 / 16 - 45.43),
            "compute": 318.84 * peak / 1e15,
            "sram": 0.274 * tiers["sram"] / 1e6,
            "memory_interface": 3 * 5,
            "links": (12 + 12 + 5 + 5) * 0.63,
        }
    )
    assert sum(book.area_mm2(m).values()) <= footprint
    assert book.static_w == math.ceil(100 * footprint * 55 / 400) / 100


def test_mesh36_stack_and_single_substrate() -> None:
    m, best = _winner()
    book = load_silicon(PRICES)
    parts = book.breakdown(m)
    area = parts["area_mm2"]
    pitch = math.sqrt(area) + 0.2
    sites = math.floor(math.pi * ((145 / pitch) ** 2 - 290 / (math.sqrt(2) * pitch)))
    assert sites == book.bonded_sites(area) <= book.dies_per_wafer(area)
    logic = (1 + 0.09 * area / 1000) ** -10
    dram = 0.975 * (1 + 0.058 * area / 1000) ** -10

    # One test per stack, before attach yield, outside the per-site wafer bill.
    raw = (9500 + 4 * (3275.23 + 1000)) / sites + 10
    stack = raw / (logic * dram * 0.95**4 * 0.99)
    assert parts["die"] + parts["memory"] == pytest.approx(stack)
    # AccelStack OS: one stack per substrate, unit factor, C4 on the die area.
    package = area * (4 * 0.005 + 0.005) / 0.99
    assert package <= parts["package"] < package + 1e-6 * area
    assert 8 * (stack + package) <= best["cost"] < 8 * (stack + package + 1e-6 * area)


def _step(m: dict[str, Any], context: int) -> dict[str, Any]:
    model = str(ROOT / "models/llama-3.1-70b/config.json")
    cm = _core.CostModel.from_machine_json(model, json.dumps(m))
    req = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    state = json.dumps({"contexts": [float(context)] * 32})
    best = json.loads(cm.search(req, state, 8, [1], "engine"))["best"]
    plan, step = best["plan"], best["step"]
    assert (plan["tp"], plan["dp"], plan["pp"]) == (8, 1, 1)
    assert plan["compute_format"] == "bf16"
    assert plan["weight_format"] == plan["kv_format"] == "fp8"
    assert step["feasible"] and step["realisable_engine"]
    assert step["capacity_used"]["host"] == 0 and step["tpot"] <= 0.010
    return dict(step)


def test_mesh36_resident_and_derated() -> None:
    m, best = _winner()
    step = _step(m, 4096)
    assert step["tpot"] == pytest.approx(best["tpot_s"])
    assert _step(m, 4160)["capacity_used"]["stacked_dram"] > step["capacity_used"]["stacked_dram"]

    # Replay outside the scored grid. Cut the unpriced headline rates, then
    # reserve another 10% of both DRAM and ring bandwidth for overheads.
    reduced = sizing.vary(m, "peak.fp8", 126e12)
    reduced = sizing.vary(reduced, "tier.sram.read_bytes_per_s", 3e12)
    reduced = sizing.vary(reduced, "tier.stacked_dram.read_bytes_per_s", 0.9 * 2.25e12)
    reduced = sizing.vary(reduced, "level.card.bytes_per_s", 0.9 * 168e9)
    _step(reduced, 4096)
