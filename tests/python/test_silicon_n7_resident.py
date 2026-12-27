"""Challenge 8. Check the physical pages, price and operating envelope independently."""

from __future__ import annotations

import json
import math
from itertools import product
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "silicon/n7-resident.yaml"
OUTPUT = ROOT / "experiments/hackathon/ch8_n7_resident_sizing.json"
MIB = 2**20
BANK = 1280 * 2048  # ATLAS table 3, physical bank
LAYERS = 4
PAGE = 4096
BANK_PAGES = BANK // PAGE
SHORT = 34
LONG = 36
COMMON = SHORT * LAYERS * BANK_PAGES
BANKS = 2 * (14 * LONG + 2 * SHORT)


def _address(page: int) -> tuple[int, int, int, int, int]:
    """A possible page map. Stripe over 32 channels then use the 28 longer tails."""
    within_pair, cluster = divmod(page, 2)
    if within_pair < COMMON * 16:
        local, channel = divmod(within_pair, 16)
    else:
        offset, channel = divmod(within_pair - COMMON * 16, 14)
        local = COMMON + offset
    depth = LONG if channel < 14 else SHORT
    row_pair, tile = divmod(local, depth * LAYERS)
    bank, layer = divmod(tile, LAYERS)
    return cluster, channel, layer, bank, 2 * row_pair


def test_all_stripes_fit_without_aliasing() -> None:
    # All 2,928,640 pages must have distinct physical destinations. An inverse
    # over the full input set proves injectivity without storing a page table.
    pages = BANKS * LAYERS * BANK // PAGE
    assert pages * PAGE == 11440 * MIB
    for page in range(pages):
        cluster, channel, layer, bank, row = _address(page)
        width = LONG if channel < 14 else SHORT
        assert cluster in (0, 1) and 0 <= channel < 16
        assert 0 <= layer < LAYERS and 0 <= bank < width
        assert row % 2 == 0 and 0 <= row < 1279
        local = (row // 2 * width + bank) * LAYERS + layer
        if local < COMMON:
            stripe = local * 16 + channel
        else:
            assert channel < 14
            stripe = COMMON * 16 + (local - COMMON) * 14 + channel
        assert 2 * stripe + cluster == page


def _read() -> tuple[dict[str, Any], dict[str, Any]]:
    grid = json.loads(OUTPUT.read_text(encoding="utf-8"))
    (result,) = grid["results"]
    assert result["tpot_target_s"] == pytest.approx(0.010)
    assert grid["prices_sha256"] == load_silicon(BOOK).sha256
    best = result["best"]
    assert not best["excluded"] and not grid["warnings"]
    m = machine.load(ROOT / "machines/fractile-like.yaml").data
    for param, value in zip(grid["params"], best["values"], strict=True):
        m = sizing.vary(m, param, value)
    return m, best


def test_grid_and_minimum() -> None:
    """Validate the recorded search independently of the displayed dollar rounding."""
    _, best = _read()
    grid = json.loads(OUTPUT.read_text(encoding="utf-8"))
    sides = (96, 104, 112, 116, 120, 124, 128)
    axes: dict[str, list[float]] = {
        "level.node.devices": [1],
        "level.card.devices": [2, 4, 8],
        "tier.sram.capacity_bytes": [112 * MIB],
        "tier.stacked_dram.capacity_bytes": [BANKS * LAYERS * BANK],
        "tier.stacked_dram.read_bytes_per_s": [28 * 1e12 / 16],
        "level.card.bytes_per_s": [10 * 14e9],
        "level.node.bytes_per_s": [5 * 14e9],
        "peak.bf16": [4 * side**2 * 2 * 1.05e9 for side in sides],
    }
    assert grid["params"] == list(axes) and grid["grids"] == list(axes.values())
    all_points = set(product(*axes.values()))
    visited = {tuple(p["values"]) for p in grid["points"]}
    assert grid["grid_size"] == len(all_points) == 21
    assert visited <= all_points and len(visited) == grid["evaluated"] == len(grid["points"])
    assert best in grid["points"] and grid["currency"] == "USD"
    for point in grid["points"]:
        if point["cost"] < best["cost"] and not point["excluded"]:
            assert point["tpot_s"] is None or point["tpot_s"] > 0.010


def _labels(node: dict[str, Any], prefix: str = "") -> dict[str, str]:
    if "source" in node:
        assert node["source"]["ref"]
        if "range" in node:
            lo, hi = node["range"]
            value = node.get("value", node.get("price"))
            assert value == pytest.approx((lo + hi) / 2)
        return {prefix: node["source"]["confidence"]}
    labels = {}
    for name, part in node.items():
        if isinstance(part, dict):
            labels.update(_labels(part, f"{prefix}.{name}"))
    return labels


def _cost(area: float) -> float:
    """Compute eight single-stack package costs without Lamport's pricing functions."""
    pitch = math.sqrt(area) + 0.2
    sites = math.floor(math.pi * ((145 / pitch) ** 2 - 290 / (math.sqrt(2) * pitch)))
    litho = (1 + area * 0.09 / 1000) ** -10
    dram = 0.975 * (1 + area * 0.058 / 1000) ** -10
    # AccelStack Eq. 13 uses one systematic DRAM factor and four bond factors.
    unyielded = (9500 + LAYERS * (3275.23 + 1000)) / sites + 10
    stack = unyielded / (litho * dram * 0.95**LAYERS * 0.99)
    return 8 * (stack + 0.025253 * area)


def test_area_yield_and_cost() -> None:
    m, best = _read()
    prices = load_silicon(BOOK)
    previous = ROOT / "silicon/n7-mesh36.yaml"
    labels = _labels(yaml.safe_load(BOOK.read_text(encoding="utf-8")))
    assert labels.keys() == _labels(yaml.safe_load(previous.read_text(encoding="utf-8"))).keys()
    assert len(labels) == 36 and "assumed" not in labels.values()
    assert list(labels.values()).count("estimate") == 25
    assert m["device_count"] == 8 and prices.excluded(m) is None
    assert prices.stacked_layers(m) == pytest.approx((4, BANKS * BANK))
    tiers = {x["name"]: x["capacity_bytes"] for x in m["device"]["tiers"]}
    assert tiers["sram"] == 112 * MIB and tiers["stacked_dram"] == BANKS * LAYERS * BANK
    paths = {x["id"]: x["read_bytes_per_s"] for x in m["device"]["paths"]}
    assert paths["stack"] == 28 * 1e12 / 16
    assert paths["host_link"] <= 5 * 14e9
    assert [x["bytes_per_s"] for x in m["topology"]] == [10 * 14e9, 5 * 14e9]
    peak = 4 * 120**2 * 2 * 1.05e9
    assert m["device"]["compute"]["peak_flops_per_s"]["bf16"] == peak
    logic = {
        "fixed": 2 * (800 / 16 - 45.43),
        "compute": peak * 318.84 / 1e15,
        "sram": 112 * MIB * 0.274 / 1e6,
        "memory_interface": 2 * 5,
        "links": 2 * (10 + 5) * 0.63,
    }
    assert prices.area_mm2(m) == pytest.approx(logic)
    floor = BANKS * 800 / 8192
    parts = prices.breakdown(m)
    assert sum(logic.values()) < floor == pytest.approx(parts["area_mm2"])
    assert parts["chiplets"] == 1 and prices.bonded_sites(floor) == 509
    assert prices.static_w == math.ceil(100 * floor * 55 / 400) / 100
    assert _cost(floor) == pytest.approx(best["cost"])
    assert prices.cost(m) == pytest.approx(best["cost"])
    assert _cost(floor) < _cost(1152 * 800 / 8192)  # matched #377


def test_rectangular_bank_tiling() -> None:
    """One cell per bank on one layer. The other cluster is rotated 180 degrees."""
    occupied = set()
    for cluster, channel in product(range(2), range(16)):
        depth = LONG if channel < 14 else SHORT
        for bank in range(depth):
            lane, offset = divmod(bank, depth // 2)
            # Thirteen vertical 2 x 18 strips per cluster. On the end row
            # pair, the two short channels and the last long one span 52.
            if channel < 13:
                x, y = 2 * channel + lane, 2 + offset
            else:
                start = {14: 0, 15: 17, 13: 34}[channel]
                x, y = start + offset, lane
            if cluster:
                x, y = 51 - x, 21 - y
            assert (x, y) not in occupied
            occupied.add((x, y))
    assert len(occupied) == BANKS
    assert occupied == set(product(range(52), range(22)))
    # Extra DRAM footprint alone can exhaust the saving, even with spare logic area.
    _, ref = _mesh36()
    reference = ref["cost"]
    assert _cost((BANKS + 8) * 800 / 8192) == pytest.approx(reference)
    assert _cost((BANKS + 12) * 800 / 8192) == pytest.approx(777.24, abs=0.005)
    assert _cost(BANKS * 800 / 8192) < reference < _cost((BANKS + 12) * 800 / 8192)


def _mesh36() -> tuple[dict[str, Any], dict[str, Any]]:
    ref_grid = OUTPUT.with_name("ch8_n7_mesh36_sizing.json")
    reference = json.loads(ref_grid.read_text(encoding="utf-8"))
    ref_prices = load_silicon(BOOK.with_name("n7-mesh36.yaml"))
    assert reference["prices_sha256"] == ref_prices.sha256
    ref_m = machine.load(ROOT / "machines/fractile-like.yaml").data
    ref = reference["results"][0]["best"]
    for name, value in zip(reference["params"], ref["values"], strict=True):
        ref_m = sizing.vary(ref_m, name, value)
    return ref_m, ref


def test_area_sensitivity_against_mesh36() -> None:
    """Apply the same unpriced-logic scenarios to both designs, including a reversal."""
    m, _ = _read()
    ours = load_silicon(BOOK).area_mm2(m)
    ref_m, ref = _mesh36()
    ref_prices = load_silicon(BOOK.with_name("n7-mesh36.yaml"))
    theirs = ref_prices.area_mm2(ref_m)
    assert _cost(1152 * 800 / 8192) == pytest.approx(ref["cost"])
    # In each scenario price max(memory floor, logic). Do not add die
    # overhead twice when replacing the per-cluster share by the whole block.
    cases = (
        (1.0, False, (769.49, 775.47)),
        (1.1, False, (826.68, 844.76)),
        (1.0, True, (1249.78, 1228.59)),
    )
    for multiplier, full_fixed, expected in cases:
        costs = []
        for blocks, banks in ((ours, BANKS), (theirs, 1152)):
            area = sum(blocks.values()) * multiplier
            if full_fixed:
                area += 800 - 16 * 45.43 - blocks["fixed"]
            costs.append(_cost(max(banks * 800 / 8192, area)))
        assert costs == pytest.approx(expected, abs=0.005)
        assert (costs[0] > costs[1]) == full_fixed


def _step(m: dict[str, Any], context: int) -> dict[str, Any]:
    config = ROOT / "models/llama-3.1-70b/config.json"
    cm = _core.CostModel.from_machine_json(str(config), json.dumps(m))
    formats = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    state = json.dumps({"contexts": [float(context)] * 32})
    best = json.loads(cm.search(formats, state, 8, [1], "engine"))["best"]
    pl, step = best["plan"], best["step"]
    assert (pl["tp"], pl["dp"], pl["pp"]) == (8, 1, 1)
    assert step["feasible"] and step["realisable_engine"]
    return dict(step)


def test_capacity_cliff_and_extra_banks() -> None:
    m, best = _read()
    step = _step(m, 4096)
    assert step["tpot"] == pytest.approx(best["tpot_s"])
    assert step["tpot"] <= 0.010 and step["capacity_used"]["host"] == 0
    # Each extra position across 32 sequences adds 0.625 MiB per device.
    assert _step(m, 4100)["capacity_used"]["host"] == 0
    assert _step(m, 4101)["capacity_used"]["host"] > 0
    # With one fewer long channel per cluster, use the 26-channel tail
    # rate. Passing the time threshold alone does not imply residence.
    smaller = sizing.vary(m, "tier.stacked_dram.capacity_bytes", (BANKS - 4) * LAYERS * BANK)
    smaller = sizing.vary(smaller, "tier.stacked_dram.read_bytes_per_s", 26 * 1e12 / 16)
    spill = _step(smaller, 4096)
    assert spill["tpot"] < 0.010 and spill["capacity_used"]["host"] == 131_334_144
    assert sum(step["capacity_used"].values()) > 0.95 * (112 * MIB + (BANKS - 4) * LAYERS * BANK)
    assert _cost((BANKS - 4) * 800 / 8192) < best["cost"]
    # Turn one short channel into a long one on each controller, still
    # charging the full controllers and keeping the conservative 28-port rate.
    wider = sizing.vary(m, "tier.stacked_dram.capacity_bytes", (BANKS + 4) * LAYERS * BANK)
    extra = _step(wider, 4160)
    assert extra["capacity_used"]["host"] == 0 and extra["tpot"] < 0.010
    assert load_silicon(BOOK).cost(wider) == pytest.approx(_cost((BANKS + 4) * 800 / 8192))


def test_less_bandwidth_with_conservative_peaks() -> None:
    m, _ = _read()
    m = sizing.vary(m, "peak.fp8", 120.96e12)
    m = sizing.vary(m, "tier.sram.read_bytes_per_s", 2e12)
    for ratio in (0.90, 0.85):
        reduced = sizing.vary(m, "tier.stacked_dram.read_bytes_per_s", ratio * 1.75e12)
        reduced = sizing.vary(reduced, "level.card.bytes_per_s", ratio * 140e9)
        step = _step(reduced, 4096)
        assert step["capacity_used"]["host"] == 0
        assert (step["tpot"] <= 0.010) == (ratio == 0.90)


def test_whole_page_capacity() -> None:
    """Pool full pages across tiers. The actual placement has stricter constraints."""
    m, _ = _read()
    available = sum(
        int(tier["capacity_bytes"]) * 95 // (100 * PAGE)
        for tier in m["device"]["tiers"]
        if tier["name"] in ("stacked_dram", "sram")
    )
    assert available == 2_809_446
    for context, remaining in ((4096, 678), (4100, 38), (4101, -122)):
        used = _step(m, context)["capacity_used"]
        # Recover the integer byte count before rounding up to pages. The
        # solver's fractional allocations sum to within a few ulps of it.
        required = 10_971 * MIB + 3 * MIB // 4 + (context - 4096) * 5 * MIB // 8
        assert sum(used.values()) == pytest.approx(required, abs=1e-4, rel=0)
        assert available - math.ceil(required / PAGE) == remaining
        assert (used["host"] == 0) == (remaining >= 0)


def test_compute_and_bandwidth_together() -> None:
    """The two equal-cost points have different margins under combined derating."""
    m, best = _read()
    larger = sizing.vary(m, "peak.bf16", 4 * 124**2 * 2 * 1.05e9)
    prices = load_silicon(BOOK)
    grid = json.loads(OUTPUT.read_text(encoding="utf-8"))
    values = [*best["values"][:-1], 129.1584e12]
    (other,) = [p for p in grid["points"] if p["values"] == values]
    assert not other["excluded"] and other["cost"] == best["cost"]
    assert prices.cost(larger) == pytest.approx(best["cost"])
    assert _step(larger, 4096)["tpot"] == pytest.approx(other["tpot_s"])
    for design, spare in ((m, 2.933), (larger, 0.319)):
        logic = sum(prices.area_mm2(design).values())
        assert BANKS * 800 / 8192 - logic == pytest.approx(spare, abs=0.0005)

    reference, _ = _mesh36()
    cases = (
        (m, (9.847, 10.025, 10.337)),
        (larger, (9.841, 9.844, 9.850)),
        (reference, (9.351, 9.536, 9.836)),
    )
    for design, expected in cases:
        peak = design["device"]["compute"]["peak_flops_per_s"]["bf16"]
        paths = {p["id"]: p["read_bytes_per_s"] for p in design["device"]["paths"]}
        ring = design["topology"][0]["bytes_per_s"]
        reduced = sizing.vary(design, "peak.fp8", peak)
        reduced = sizing.vary(reduced, "tier.sram.read_bytes_per_s", 3e12)
        reduced = sizing.vary(reduced, "tier.stacked_dram.read_bytes_per_s", 0.9 * paths["stack"])
        reduced = sizing.vary(reduced, "level.card.bytes_per_s", 0.9 * ring)
        for efficiency, ms in zip((0.70, 0.68, 0.65), expected, strict=True):
            reduced["device"]["compute"]["efficiency"]["decode"] = efficiency
            step = _step(reduced, 4096)
            assert step["capacity_used"]["host"] == 0
            assert 1000 * step["tpot"] == pytest.approx(ms, abs=0.0005)
            assert (step["tpot"] <= 0.010) == (ms <= 10)
