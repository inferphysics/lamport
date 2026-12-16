"""Trillium slice, collective and usable HBM checks.

https://docs.cloud.google.com/tpu/docs/v6e
See experiments/trillium/check.py for comparisons with end-to-end generation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
TRILLIUM = ROOT / "machines" / "tpu-v6e-1.yaml"
FULL_HOST = ROOT / "machines" / "tpu-v6e-8.yaml"
GIB = 1 << 30


def test_slice_and_peak() -> None:
    report = machine.check(TRILLIUM)
    assert report.ok, [str(i) for i in report.issues]
    assert report.unsourced == 0
    assert report.weakest_confidence == "assumed"
    data = report.machine.data
    assert data["device_count"] == data["topology"][0]["devices"] == 1
    assert data["topology"][0]["bytes_per_s"] == 0
    assert data["device"]["tiers"][0]["capacity_bytes"] == 31.25 * GIB

    # A second published quantity checks both units and per-chip scope.
    # The chip figure is rounded, so allow 0.1% against Google's full-pod peak.
    bf16 = data["device"]["compute"]["peak_flops_per_s"]["bf16"]
    assert 256 * bf16 == pytest.approx(234.9e15, rel=0.001)


def test_full_host() -> None:
    report = machine.check(FULL_HOST)
    assert report.ok, [str(i) for i in report.issues]
    assert report.unsourced == 0
    assert report.weakest_confidence == "assumed"
    data = report.machine.data
    assert data["device_count"] == data["topology"][0]["devices"] == 8
    assert data["device"] == machine.load(TRILLIUM).data["device"]
    assert data["vendor_totals"]["tiers"]["hbm"]["capacity_bytes"] == 250 * GIB


def _decode(model: str, tp: int) -> dict[str, Any]:
    config = ROOT / "models" / model / "config.json"
    plan = {
        "tp": tp,
        "weight_format": "bf16",
        "kv_format": "bf16",
        "act_format": "bf16",
        "default_placement": {"hbm": 1.0},
        "placement": {"kv": {"hbm": 1.0}},
    }
    cm = _core.CostModel(str(config), str(FULL_HOST))
    result: dict[str, Any] = json.loads(cm.step(json.dumps(plan), '{"contexts": [4096]}'))
    return result


def test_large_model_needs_the_full_slice() -> None:
    half = _decode("llama-3.1-70b", 4)
    full = _decode("llama-3.1-70b", 8)
    assert not half["feasible"] and full["feasible"]
    assert half["capacity_used"]["hbm"] > half["capacity_limit"]["hbm"]
    assert full["capacity_used"]["hbm"] < full["capacity_limit"]["hbm"]


@pytest.mark.parametrize(("tp", "gb_s"), [(2, 100), (4, 200), (8, 200)])
def test_ici_cost_reaches_the_layer(tp: int, gb_s: int) -> None:
    # At B=1 the one-shot path wins for this 4096-element BF16 activation.
    # A pair uses one link. Larger groups hit the two-link corner cap.
    step = _decode("llama-3.1-8b", tp)
    assert step["feasible"]
    one_shot = 1e-6 + (tp - 1) * 4096 * 2 / (gb_s * 1e9)
    assert step["layers"][0]["t_sync"] == pytest.approx(2 * one_shot, rel=1e-9)


@pytest.mark.parametrize(
    ("reserve", "k_tokens"),
    [(0.0, 64), (0.1, 52)],
    ids=["no-extra-reserve", "ten-percent-engine-reserve"],
)
def test_usable_hbm_changes_a_real_plan(reserve: float, k_tokens: int) -> None:
    """Two long contexts can fit in physical HBM but exceed user-allocatable HBM."""
    config = ROOT / "models" / "llama-3.1-8b" / "config.json"
    calibration = json.dumps({"reserve_fraction": {"hbm": reserve}})
    cm = _core.CostModel(str(config), str(TRILLIUM), calibration)
    plan = json.dumps(
        {
            "tp": 1,
            "pp": 1,
            "dp": 1,
            "weight_format": "bf16",
            "kv_format": "bf16",
            "act_format": "bf16",
            "default_placement": {"hbm": 1.0},
            "placement": {"kv": {"hbm": 1.0}},
        }
    )

    def two_sessions(tokens: int) -> dict[str, Any]:
        state = {"contexts": [tokens, tokens], "prefill_tokens": 0, "prefill_context": 0}
        result: dict[str, Any] = json.loads(cm.step(plan, json.dumps(state)))
        return result

    small = two_sessions(k_tokens * 1024)
    large = two_sessions((k_tokens + 2) * 1024)
    assert small["feasible"]
    assert not large["feasible"]
    usable = 31.25 * GIB * (1 - reserve)
    physical = 32 * GIB * (1 - reserve)
    assert large["capacity_limit"]["hbm"] == usable
    assert usable < large["capacity_used"]["hbm"] < physical
    # 32 layers x 8 KV heads x 128 elements x K and V x two bytes per element.
    expected_delta = 2 * 2048 * 32 * 8 * 128 * 2 * 2
    assert large["capacity_used"]["hbm"] - small["capacity_used"]["hbm"] == expected_delta
