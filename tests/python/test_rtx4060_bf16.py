"""The single-card RTX 4060 BF16 profile must replay without PyTorch, hardware or network."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "experiments" / "rtx4060_bf16"
CARD = ROOT / "machines" / "rtx4060-bf16-1.yaml"


def test_event_times_rebuild_the_machine() -> None:
    report = machine.check(CARD)
    assert report.ok and report.unsourced == 0
    raw = json.loads((HERE / "timings.json").read_text(encoding="utf-8"))
    data = report.machine.data
    assert data["device_count"] == data["topology"][0]["devices"] == 1
    (tier,) = data["device"]["tiers"]
    assert tier["kind"] == "gddr" and tier["kv_formats"] == ["bf16"]
    assert tier["capacity_bytes"] == raw["memory_bytes"]
    # Independent bus limit from the reported clock in kHz and DDR width in bits.
    bus = 2 * raw["memory_clock_khz"] * 1000 * raw["memory_bus_bits"] / 8
    assert 0 < data["device"]["paths"][0]["read_bytes_per_s"] < bus
    assert not data["capabilities"]["decode_from_host"]
    subprocess.run([sys.executable, str(HERE / "check.py")], check=True)


@pytest.mark.parametrize(("model", "fits"), [("gemma-3-1b", True), ("gemma-3-4b", False)])
def test_resident_fit(model: str, fits: bool) -> None:
    cm = _core.CostModel(str(ROOT / "models" / model / "config.json"), str(CARD))
    plan = json.dumps({"tp": 1, "weight_format": "bf16", "kv_format": "bf16", "act_format": "bf16"})
    state = json.dumps({"contexts": [2048]})
    step = json.loads(cm.step(plan, state))
    assert step["feasible"] is fits
    assert (step["capacity_used"]["vram"] <= step["capacity_limit"]["vram"]) is fits
    assert (cm.step_time(plan, state) is not None) is fits
