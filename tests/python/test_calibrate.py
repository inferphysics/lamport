"""Vendor calibration kit end to end: template -> measurements -> fit -> calibrated plan."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from lamport import planner
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
MACHINE = ROOT / "machines" / "h100-host.yaml"


def test_kit_fit_and_calibrated_plan(tmp_path: Path) -> None:
    kit = tmp_path / "kit.yaml"
    assert main(["calibrate", "kit", str(MACHINE), "-o", str(kit)]) == 0
    m = yaml.safe_load(kit.read_text(encoding="utf-8"))
    assert m["machine"] == "h100-host"
    # Fill in measurements: HBM measured at 2.5 TB/s (below the datasheet's 3.35).
    m["bandwidth"] = [{"tier": "hbm", "bytes": b, "seconds": b / 2.5e12} for b in (1e9, 4e9, 8e9)]
    m["layers"] = [
        {
            "kind": "decode",
            "flops": f,
            "peak_flops_per_s": 989.5e12,
            "seconds": 6e-6 + f / (989.5e12 * 0.6),
        }
        for f in (1e11, 1e12, 4e12)
    ]
    m["steps"] = [
        {"batch": b, "seconds": 0.005 + 3e-4 + 4e-6 * b, "predicted_device_seconds": 0.005}
        for b in (1, 4, 16)
    ]
    m["collectives"] = []
    filled = tmp_path / "measured.yaml"
    filled.write_text(yaml.safe_dump(m), encoding="utf-8")
    calib = tmp_path / "h100-host.calib.yaml"
    assert main(["calibrate", "fit", str(filled), "-o", str(calib)]) == 0
    c = yaml.safe_load(calib.read_text(encoding="utf-8"))
    assert c["tier_read_bytes_per_s"]["hbm"]["value"] == pytest.approx(2.5e12)
    assert c["efficiency"]["decode"]["value"] == pytest.approx(0.6)

    model = ROOT / "models" / "llama-3.1-8b"
    base = planner.plan(model, MACHINE, concurrency=1, context=1024)
    cal = planner.plan(model, MACHINE, concurrency=1, context=1024, calibration=calib)
    assert base is not None and cal is not None
    assert base["ir"]["provenance"]["calibration"] == "uncalibrated"
    assert len(cal["ir"]["provenance"]["calibration"]) == 64
    # Memory-bound decode: 3.35 -> 2.5 TB/s makes it slower by roughly that ratio.
    ratio = cal["ir"]["prediction"]["tpot_s"] / base["ir"]["prediction"]["tpot_s"]
    assert 1.2 < ratio < 1.4, ratio
    json.dumps(cal)  # serialisable


def test_calibration_for_another_machine_is_rejected(tmp_path: Path) -> None:
    calib = tmp_path / "x.calib.yaml"
    calib.write_text(
        "schema: calib-v1\nmachine: other\ndata_sha256: x\nenvironment: ''\n"
        "tier_read_bytes_per_s: {}\nefficiency: {}\noverhead_layer_s: null\nc0_s: null\n"
        "c1_s: null\nalpha_s: {}\nbeta_bytes_per_s: {}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="calibration is for"):
        planner.plan(
            ROOT / "models" / "llama-3.1-8b",
            MACHINE,
            concurrency=1,
            context=1024,
            calibration=calib,
        )
