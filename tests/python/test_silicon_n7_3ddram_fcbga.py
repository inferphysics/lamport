"""Verification of ``silicon/n7-3ddram-fcbga.yaml`` and Challenge 8 cheapest-chip sizing result."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
ILLUSTRATIVE = ROOT / "silicon" / "illustrative-n3.yaml"
SOURCED = ROOT / "silicon" / "n7-3ddram-fcbga.yaml"
SIZING = ROOT / "experiments" / "hackathon" / "ch8_n7_3ddram_fcbga_sizing.json"
FRACTILE = ROOT / "machines" / "fractile-like.yaml"
MODEL = ROOT / "models" / "llama-3.1-70b"


def _score_mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "score_ch8_n7_3ddram_fcbga", ROOT / "experiments" / "hackathon" / "score.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score_ch8_n7_3ddram_fcbga"] = mod
    spec.loader.exec_module(mod)
    return mod


def _leaf_confidences(node: Any, prefix: str = "") -> dict[str, str]:
    if isinstance(node, dict):
        if "source" in node and isinstance(node["source"], dict):
            return {prefix: str(node["source"]["confidence"])}
        out: dict[str, str] = {}
        for k, v in node.items():
            out.update(_leaf_confidences(v, f"{prefix}.{k}" if prefix else str(k)))
        return out
    return {}


def _winning_machine() -> dict[str, Any]:
    doc = json.loads(SIZING.read_text(encoding="utf-8"))
    best = doc["results"][0]["best"]
    m = machine.load(FRACTILE).data
    for p, v in zip(doc["params"], best["values"], strict=True):
        m = sizing.vary(m, p, v)
    return m


def test_n7_3ddram_fcbga_loads_strictly_and_preserves_all_parameters() -> None:
    book = load_silicon(SOURCED)
    assert book.compute_format == "bf16"
    assert book.currency == "USD"
    ill_raw = yaml.safe_load(ILLUSTRATIVE.read_text(encoding="utf-8"))
    src_raw = yaml.safe_load(SOURCED.read_text(encoding="utf-8"))
    figures = _leaf_confidences(src_raw)
    assert figures.keys() == _leaf_confidences(ill_raw).keys()
    assert len(figures) == 26
    assert [k for k, v in figures.items() if v == "assumed"] == ["memory.stacked_dram"]
    mod = _score_mod()
    assert mod._count_ranges(src_raw) == 3
    assert mod._range_ends(src_raw) == []


def test_n7_3ddram_fcbga_is_monotone_and_checks_machines() -> None:
    book = load_silicon(SOURCED)
    m = machine.load(FRACTILE).data
    book.check(m)
    book.check(machine.load(ROOT / "machines" / "b200x8-nvlink.yaml").data)
    c0 = book.per_device(m)
    for param, v in [
        ("tier.sram.capacity_bytes", 512e6),
        ("tier.stacked_dram.capacity_bytes", 64e9),
        ("tier.stacked_dram.read_bytes_per_s", 32e12),
        ("peak.bf16", 1000e12),
        ("level.card.bytes_per_s", 400e9),
    ]:
        assert book.per_device(sizing.vary(m, param, v)) > c0, param


def test_n7_3ddram_fcbga_wow_geometry_yield_and_cost_consistency() -> None:
    book = load_silicon(SOURCED)
    m = _winning_machine()
    bd = book.breakdown(m)
    assert bd["chiplets"] == 1.0
    assert book.excluded(m) is None

    # ATLAS Table 3 geometry: 256 channels on 800 mm2 x 4 DRAM dies (0.025 GB/mm2/layer,
    # 0.0625 TB/s/channel). Use 26 vertical channels across 6 matched DRAM layers and
    # 4 clusters (ceil(26 / 8)) of 4 MB SRAM and 4.57 mm2 non-core residual each.
    clusters, channels, layers = 4, 26, 6
    gb = channels * (20.0 / 256.0) * layers
    bw_tb = channels * (16.0 / 256.0)
    tiers = {t["name"]: t for t in m["device"]["tiers"]}
    paths = {p["id"]: p for p in m["device"]["paths"]}
    assert tiers["sram"]["capacity_bytes"] == clusters * 4e6
    assert tiers["stacked_dram"]["capacity_bytes"] == pytest.approx(gb * 1e9)
    assert paths["stack"]["read_bytes_per_s"] == pytest.approx(bw_tb * 1e12)
    assert m["device"]["compute"]["peak_flops_per_s"]["bf16"] == 116e12
    assert [lv["bytes_per_s"] for lv in m["topology"]] == [200e9, 100e9]

    assert book.fixed_mm2 == pytest.approx(clusters * (800.0 - 16 * 45.43) / 16)
    area = bd["area_mm2"]
    min_dram_and_io_area = 800.0 * channels / 256.0
    assert area == pytest.approx(81.27444)
    assert area >= min_dram_and_io_area
    assert book.static_w == math.ceil(100 * area * 55.0 / 400.0) / 100.0
    assert book.j_per_flop == pytest.approx(0.204e-12, rel=1e-9)
    assert bd["power_w"] < 1000.0

    # AccelStack ICCAD 2025 Eqs. 7 & 13 (5 mm edge exclusion, 0.2 mm scribe lane,
    # 1 logic wafer + 6 DRAM wafers + 6 WoW bonding steps, single systematic DRAM yield term).
    pitch = math.sqrt(area) + 0.2
    n_sites = math.floor(math.pi * ((145.0 / pitch) ** 2 - 290.0 / (math.sqrt(2) * pitch)))
    assert n_sites == 707
    y_logic = (1.0 + 0.09 * area / 1000.0) ** -10
    y_dram = 0.975 * (1.0 + 0.058 * area / 1000.0) ** -10
    assert bd["yield"] == pytest.approx(y_logic)
    stack_cost = (9500.0 + layers * (3275.23 + 1000.0)) / (
        n_sites * y_logic * y_dram * (0.95**layers)
    )
    increment = stack_cost / 0.99 - bd["die"]
    assert bd["memory"] == pytest.approx(gb * math.ceil(100 * increment / gb) / 100)
    assert increment <= bd["memory"] < increment + 0.01 * gb


def test_ch8_n7_3ddram_fcbga_sizing_scores_and_uses_zero_host_memory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = _score_mod().chip(SIZING, SOURCED)
    assert rc == 0
    out = capsys.readouterr().out
    assert "cost 717 USD at TPOT 9.71 ms" in out
    assert "1 of 26 silicon figures assumed" in out
    assert "3 published as a range, taken at the midpoint" in out
    assert "| 8 cheapest chip |" in out

    doc = json.loads(SIZING.read_text(encoding="utf-8"))
    book = load_silicon(SOURCED)
    assert doc["prices_sha256"] == book.sha256
    assert doc["evaluated"] == doc["grid_size"] == 8
    result = doc["results"][0]
    assert result["tpot_target_s"] == pytest.approx(0.010)
    best = result["best"]
    assert best["excluded"] is None
    assert best["tpot_s"] <= 0.010
    assert all(
        p["tpot_s"] is None or p["tpot_s"] > 0.010
        for p in doc["points"]
        if p["cost"] < best["cost"]
    )

    m = _winning_machine()
    assert m["device_count"] == 8
    assert book.cost(m) == pytest.approx(best["cost"], rel=1e-9)

    # Verify with compute_format="bf16" so peak.fp8 is never consulted.
    cm = _core.CostModel.from_machine_json(str(MODEL / "config.json"), json.dumps(m))
    plan_req = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": "bf16"})
    state = json.dumps({"contexts": [4096.0] * 32})
    res = json.loads(cm.search(plan_req, state, int(m["device_count"]), [1], "engine"))
    step = res["best"]["step"]
    assert step["feasible"] is True
    assert step["realisable_engine"] is True
    assert step["capacity_used"]["host"] == 0.0
    assert step["tpot"] <= 0.010
    assert step["tpot"] == pytest.approx(best["tpot_s"], rel=1e-9)
