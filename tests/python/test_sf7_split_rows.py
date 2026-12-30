"""SF7 five-plane split-rows card (local improver candidate): cost, grid, controls."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import machine
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/sf7_split_rows"
PRICES = ROOT / "silicon/sf7-split-rows.yaml"
COST = 165.40414068799214
TPOT_S = 0.009471100589569164


def _machine() -> dict[str, Any]:
    return machine.load(EXP / "machine.yaml").data


def _confidences(node: Any, out: list[str]) -> None:
    if isinstance(node, dict):
        src = node.get("source")
        if isinstance(src, dict) and "confidence" in src:
            out.append(str(src["confidence"]))
        for v in node.values():
            _confidences(v, out)
    elif isinstance(node, list):
        for v in node:
            _confidences(v, out)


def _variant_cost(tmp_path: Path, *subs: tuple[str, str]) -> float:
    text = PRICES.read_text(encoding="utf-8")
    for old, new in subs:
        assert text.count(old) == 1
        text = text.replace(old, new)
    path = tmp_path / "variant.yaml"
    path.write_text(text, encoding="utf-8")
    return load_silicon(path).cost(_machine())


def test_wafer_price_is_the_sf7_midpoint() -> None:
    raw = yaml.safe_load(PRICES.read_text(encoding="utf-8"))
    price = raw["wafer"]["price"]
    assert price["value"] == 8000
    assert price["range"] == [7000, 9000]
    assert price["value"] == sum(price["range"]) / 2
    assert "siliconanalysts.com/data/wafer-pricing" in price["source"]["ref"]
    edge = raw["wafer_bonded"]["edge_loss_mm"]
    assert edge["value"] == 2  # Bensalem trim-before-bonding point, via #455
    assert raw["wafer_bonded"]["max_layers"]["value"] == 5
    scribe = raw["wafer_bonded"]["scribe_mm"]
    assert scribe["value"] == 0.0125
    assert scribe["range"] == [0.010, 0.015]
    assert scribe["value"] == sum(scribe["range"]) / 2
    conf: list[str] = []
    _confidences(raw, conf)
    assert len(conf) == 36
    assert conf.count("assumed") == 0


def test_card_cost_and_breakdown() -> None:
    book = load_silicon(PRICES)
    m = _machine()
    assert m["name"] == "sf7-split-rows"
    assert m["device_count"] == 8
    assert book.cost(m) == pytest.approx(COST)
    breakdown = book.breakdown(m)
    assert breakdown["area_mm2"] == pytest.approx(26.6256)
    assert breakdown["power_w"] == pytest.approx(107.736464)
    assert breakdown["power_w"] < 113.87  # modeled cap, 17 C inlet
    assert breakdown["total"] * 8 == pytest.approx(COST)
    assert book.excluded(m) is None


def test_sizing_grid_winner() -> None:
    report = json.loads((EXP / "sizing.json").read_text(encoding="utf-8"))
    assert report["prices_sha256"] == load_silicon(PRICES).sha256
    assert report["params"] == ["level.card.devices", "peak.fp8"]
    assert report["grid_size"] == 32
    peaks = [v * 1e12 for v in (81.92, 90.112, 98.304, 106.496, 114.688, 122.88, 131.072, 139.264)]
    assert report["grids"][0] == [1, 2, 4, 8]
    assert report["grids"][1] == pytest.approx(peaks)
    (result,) = report["results"]
    best = result["best"]
    assert result["tpot_target_s"] == pytest.approx(0.01)
    assert best["values"] == [8, 114.688e12]
    assert best["cost"] == pytest.approx(COST)
    assert best["tpot_s"] == pytest.approx(TPOT_S)
    assert best["tpot_s"] < 0.01
    assert best["split"]["tp"] == 8
    assert best["excluded"] is None
    # Binding steps: fewer devices and less compute both miss the target.
    steps = {(s["param"], s["direction"]): s for s in result["steps"]}
    assert steps[("level.card.devices", "down")]["binding"]
    assert steps[("peak.fp8", "down")]["binding"]
    assert steps[("peak.fp8", "down")]["tpot_s"] > 0.01


def test_sensitivity_controls(tmp_path: Path) -> None:
    # Common 95% bond-yield control (AccelStack), as #455 reports.
    assert _variant_cost(tmp_path, ("value: 0.995", "value: 0.95")) == pytest.approx(
        207.06956809601763
    )
    # Doubled logic defect density.
    assert _variant_cost(tmp_path, ("value: 0.09", "value: 0.18")) == pytest.approx(
        169.27107901618498
    )
    # Wafer price moves the card by about $3.64 per $1,000 at this geometry.
    dearer = _variant_cost(
        tmp_path, ("value: 8000", "value: 9000"), ("range: [7000, 9000]", "range: [8000, 10000]")
    )
    assert dearer == pytest.approx(169.042193345845)
    assert math.isclose(dearer - COST, 3.63805265785286, rel_tol=1e-9)
    # Edge-loss controls: 3 mm DISCO trim and the 1.5 mm Arnaud end,
    # shown for sensitivity; the submitted figure is the 2 mm point.
    assert _variant_cost(
        tmp_path, ("edge_loss_mm:\n    value: 2", "edge_loss_mm:\n    value: 3")
    ) == pytest.approx(167.54333375808125)
    assert _variant_cost(
        tmp_path, ("edge_loss_mm:\n    value: 2", "edge_loss_mm:\n    value: 1.5")
    ) == pytest.approx(164.573865683563)
