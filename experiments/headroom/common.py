"""Shared loading and provenance for the headroom experiment."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import lamport
from lamport import machine as rust_machine
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import Calib

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "headroom"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(name: str) -> tuple[layers.ModelLayers, dict[str, str]]:
    path = ROOT / "models" / name / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    return layers.from_config(name, cfg), {"model": name, "config_sha256": sha256(path)}


def load_machine(name: str) -> tuple[dict[str, Any], dict[str, str]]:
    path = ROOT / "machines" / f"{name}.yaml"
    check = rust_machine.check(path)
    if not check.ok:  # trust check E gates every use of a machine
        raise ValueError(f"{name} fails validation: {[str(i) for i in check.issues]}")
    return ref_machine.load(path), {"machine": name, "machine_sha256": check.machine.sha256}


def scale_out(machine: dict[str, Any], level: dict[str, Any], name: str) -> dict[str, Any]:
    """A derived machine with one more topology level (an experiment-only assumption)."""
    m = copy.deepcopy(machine)
    m["topology"].append(level)
    m["device_count"] *= level["devices"]
    m["name"] = name
    return m


def provenance(calib: Calib, **inputs: Any) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    return {
        "lamport_version": lamport.__version__,
        "git_commit": commit,
        "calibration": {
            k: (dict(v) if isinstance(v, dict) else v) for k, v in asdict(calib).items()
        },
        **inputs,
    }
