"""Whole-chip units and a resident-only capacity boundary on an EC2 inf2.xlarge."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "machines" / "inf2-xlarge.yaml"


def test_one_inf2_chip_aggregates_two_neuroncores_once() -> None:
    check = machine.check(PROFILE)
    assert check.ok and check.unsourced == 0
    m = check.machine.data
    assert m["device_count"] == 1
    (node,) = m["topology"]
    assert node["devices"] == 1 and node["bytes_per_s"] == node["hop_ns"] == 0
    assert not m["capabilities"]["decode_from_host"]
    device = m["device"]
    (path,) = device["paths"]
    (tier,) = device["tiers"]
    assert tier["kind"] == "hbm" and tier["path"] == path["id"]
    assert tier["capacity_bytes"] == 32 * 2**30
    assert path["read_bytes_per_s"] == 820 * 2**30
    assert device["compute"]["peak_flops_per_s"] == {"bf16": 190e12, "fp16": 190e12}


@pytest.mark.parametrize("fmt", ["bf16", "fp16"])
def test_inf2_resident_kv_limit(fmt: str) -> None:
    """Llama 3.1 8B has 32 layers and eight KV heads of width 128."""
    config = ROOT / "models" / "llama-3.1-8b" / "config.json"
    cm = _core.CostModel(str(config), str(PROFILE))
    plan = json.dumps(
        {
            "tp": 1,
            "weight_format": fmt,
            "kv_format": fmt,
            "act_format": fmt,
            "default_placement": {"hbm": 1.0},
            "placement": {"kv": {"hbm": 1.0}},
        }
    )

    def run(n: int) -> tuple[bool, float]:
        state = json.dumps({"contexts": [8192] * n})
        step = json.loads(cm.step(plan, state))
        return step["feasible"], step["capacity_used"]["hbm"]

    fits, before = run(13)
    fits_next, after = run(14)
    # With the default reserve, 13 fit. The next request needs another GiB.
    assert fits and not fits_next
    assert after - before == 2 * 32 * 8 * 128 * 2 * 8192
