"""Verification tests for silicon/n7-hbm4-cowos-r-hbm525.yaml (Challenge 8)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import yaml
from lamport import _core, machine, silicon

ROOT = Path(__file__).resolve().parents[2]
SILICON_PATH = ROOT / "silicon" / "n7-hbm4-cowos-r-hbm525.yaml"
SIZING_PATH = ROOT / "experiments" / "hackathon" / "ch8_n7_hbm4_cowos_r_hbm525_sizing.json"
TEMPLATE_PATH = ROOT / "machines" / "h100-host.yaml"
MODEL_CFG = ROOT / "models" / "llama-3.1-70b" / "config.json"

ARRAY_TFLOPS = 34.4064e12
GRID_PEAKS = (22 * ARRAY_TFLOPS, 23 * ARRAY_TFLOPS, 24 * ARRAY_TFLOPS)
CAP_BYTES = 96 * 2**30
BW_BYTES_S = 4 * 2048 * 10.1e9 / 8  # 10,342.4 decimal GB/s (10.1 Gb/s per pin)
HBM_FOOTPRINT_MM2 = 4 * 12.8 * 11.0  # 563.2 mm2 (Mirae Asset Samsung HBM4)


def _resident_replay(cap_bytes: int, bw_bytes_s: float, peak_bf16: float) -> dict[str, Any]:
    """Replay one grid point strictly on-HBM with every compute format capped at peak_bf16."""
    m = copy.deepcopy(machine.load(TEMPLATE_PATH).data)
    for tier in m["device"]["tiers"]:
        if tier["name"] == "hbm":
            tier["capacity_bytes"] = cap_bytes
    for path in m["device"]["paths"]:
        if path["id"] == "hbm":
            path["read_bytes_per_s"] = bw_bytes_s
    peaks = m["device"]["compute"]["peak_flops_per_s"]
    for fmt in list(peaks):
        peaks[fmt] = min(float(peaks[fmt]), peak_bf16)
    peaks["bf16"] = peak_bf16

    cm = _core.CostModel.from_machine_json(str(MODEL_CFG), json.dumps(m), "{}")
    plan = json.dumps(
        {
            "tp": 1,
            "pp": 1,
            "dp": 1,
            "expert_parallel": False,
            "weight_format": "fp8",
            "kv_format": "fp8",
            "act_format": "bf16",
            "default_placement": {"hbm": 1.0},
            "placement": {"kv": {"hbm": 1.0}},
        }
    )
    state = json.dumps(
        {
            "contexts": [4096.0] * 32,
            "prefill_tokens": 0,
            "prefill_context": 0,
        }
    )
    return dict(json.loads(cm.step(plan, state)))


def test_silicon_file_has_zero_assumed_figures() -> None:
    raw = yaml.safe_load(SILICON_PATH.read_text(encoding="utf-8"))
    book = silicon.load_silicon(SILICON_PATH)
    assert book.currency == "USD"

    confidences: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            src = node.get("source")
            if isinstance(src, dict) and "confidence" in src:
                confidences.append(str(src["confidence"]))
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(raw)
    assert len(confidences) == 15
    assert confidences.count("assumed") == 0


def test_cowos_r_package_bill_and_rounding() -> None:
    raw = yaml.safe_load(SILICON_PATH.read_text(encoding="utf-8"))
    peak = 23 * ARRAY_TFLOPS

    a_logic = 73.12 + (peak / 1e15) * 318.84 + (BW_BYTES_S / 1e12) * 10.0
    assert math.isclose(a_logic, 428.857141248, rel_tol=1e-9)

    d_eff_w = 300.0 - 2 * 3.0
    dpw_l = math.pi * (d_eff_w / 2) ** 2 / a_logic - math.pi * d_eff_w / math.sqrt(2 * a_logic)
    y_l = (1.0 + (a_logic / 100.0) * 0.09 / 10.0) ** (-10.0)
    c_logic = 9500.0 / (dpw_l * y_l)
    c_hbm = 96.0 * 13.89

    # Chiplet Actuary class FO + AccelStack [FO] wafer_yield = 0.97
    a_top = a_logic + HBM_FOOTPRINT_MM2
    a_rdl = 1.2 * a_top
    s_rdl = a_rdl + 2 * 0.2 * math.sqrt(a_rdl) + 0.2**2
    d_eff_p = 300.0 - 2 * 5.0
    n_rdl = math.pi * (d_eff_p / 2) ** 2 / s_rdl - math.pi * d_eff_p / math.sqrt(2 * s_rdl)
    y1 = (1.0 + (0.05 / 100.0) * a_rdl / 3.0) ** (-3.0) * 0.97
    y2 = 0.98**5
    y3 = 0.99

    c_rdl = (1200.0 / n_rdl + a_rdl * 0.005) / (y1 * y2 * y3)
    c_sub = (a_rdl * 4.0 * 0.005) / y3
    c_ubump = (a_top * 0.01) / (y2 * y3)
    rate_area = (c_rdl + c_sub + c_ubump) / a_top

    scrap_mult = 1.0 / (y2 * y3) - 1.0
    per_device_exact = HBM_FOOTPRINT_MM2 * rate_area + c_hbm * scrap_mult
    per_mm2_exact = rate_area + (c_logic * scrap_mult) / a_logic
    static_w_exact = 55.0 / 400.0 * a_logic

    # File values are conservative ceiling rounds of the exact equations.
    per_device = float(raw["packaging"]["per_device"]["price"])
    per_mm2 = float(raw["packaging"]["per_mm2"]["price"])
    static_w = float(raw["power"]["static_w"]["value"])
    assert per_device >= per_device_exact and per_device - per_device_exact < 0.01
    assert per_mm2 >= per_mm2_exact and per_mm2 - per_mm2_exact < 0.0001
    assert static_w >= static_w_exact and static_w - static_w_exact < 0.01

    total_exact = c_logic + c_hbm + c_rdl + c_sub + c_ubump + (c_logic + c_hbm) * scrap_mult
    total_file = c_logic + c_hbm + per_device + per_mm2 * a_logic
    assert total_file >= total_exact
    assert total_file - total_exact < 0.10
    assert math.isclose(total_file, 1724.91, abs_tol=0.05)


def test_sizing_artifact_and_resident_all_hbm_replay() -> None:
    book = silicon.load_silicon(SILICON_PATH)
    doc = json.loads(SIZING_PATH.read_text(encoding="utf-8"))
    assert doc["prices_sha256"] == book.sha256

    best = doc["results"][0]["best"]
    assert best is not None
    assert best.get("excluded") is None
    assert best["tpot_s"] <= 0.010
    assert math.isclose(best["cost"], 1724.91, abs_tol=0.10)

    # Replay every grid point strictly on HBM (zero host/NVMe spill, no uncharged FP8 peak).
    for peak in GRID_PEAKS:
        r = _resident_replay(CAP_BYTES, BW_BYTES_S, peak)
        assert r["feasible"]
        tier_bytes = r.get("tier_bytes", {})
        assert tier_bytes.get("host", 0.0) == 0.0
        assert tier_bytes.get("nvme", 0.0) == 0.0
        if math.isclose(peak, 22 * ARRAY_TFLOPS):
            assert r["cycle"] > 0.010
        elif math.isclose(peak, 23 * ARRAY_TFLOPS):
            assert math.isclose(r["cycle"], best["tpot_s"], rel_tol=1e-6)
            assert r["cycle"] < 0.010
        else:
            assert r["cycle"] < best["tpot_s"]
