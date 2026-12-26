"""Expert dispatch per MoE layer (#358): calibrated per-slot and per-active-expert costs, in the
Rust core and the reference model alike, and nothing for dense models or by default."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import Calib, CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
MACHINE = ROOT / "machines" / "tenstorrent-p300x2.yaml"
MOE = "gemma-4-26b-a4b"  # 30 layers, each with 128 routed experts, top 8
SLOT, ACTIVE = 1e-6, 2e-6


def _cfg(name: str) -> Path:
    return ROOT / "models" / name / "config.json"


def _rust(name: str, calib: dict[str, float]) -> float:
    cm = _core.CostModel(str(_cfg(name)), str(MACHINE), json.dumps(calib), None, None)
    r: dict[str, Any] = json.loads(cm.step(json.dumps({"tp": 4}), json.dumps(
        {"contexts": [2048.0]}), False))  # fmt: skip
    return float(r["tpot"]) * float(r["tokens_per_step"])


def _reference(name: str, calib: Calib) -> float:
    model = layers.from_config(name, json.loads(_cfg(name).read_text(encoding="utf-8")))
    cm = CostModel(model, ref_machine.load(MACHINE), calib)
    r = cm.step(Plan(tp=4), State(contexts=np.full(1, 2048.0)))
    return r.tpot * r.tokens_per_step


def test_a_slot_cost_adds_slots_times_moe_layers() -> None:
    # With tensor parallelism every device holds all 128 expert slots of each of the 30 layers.
    base = _rust(MOE, {})
    assert _rust(MOE, {"expert_slot_s": SLOT}) - base == pytest.approx(30 * 128 * SLOT, rel=1e-9)


def test_the_reference_model_agrees() -> None:
    for calib in ({"expert_slot_s": SLOT}, {"expert_active_s": ACTIVE},
                  {"expert_slot_s": SLOT, "expert_active_s": ACTIVE}):  # fmt: skip
        rust = _rust(MOE, calib) - _rust(MOE, {})
        ref_calib = Calib(expert_slot_s=calib.get("expert_slot_s", 0.0),
                          expert_active_s=calib.get("expert_active_s", 0.0))  # fmt: skip
        ref = _reference(MOE, ref_calib) - _reference(MOE, Calib())
        assert rust > 0
        assert rust == pytest.approx(ref, rel=1e-6)


def test_an_active_expert_cost_counts_the_routed_experts() -> None:
    # One request routes to 8 experts per layer, all on the one TP device group.
    delta = _rust(MOE, {"expert_active_s": ACTIVE}) - _rust(MOE, {})
    assert delta == pytest.approx(30 * 8 * ACTIVE, rel=0.05)


def test_dense_models_and_the_default_are_unchanged() -> None:
    both = {"expert_slot_s": SLOT, "expert_active_s": ACTIVE}
    assert _rust("llama-3.1-8b", both) == _rust("llama-3.1-8b", {})
    assert Calib().expert_slot_s == Calib().expert_active_s == 0.0
    assert _rust(MOE, {}) == _rust(MOE, {"expert_slot_s": 0.0, "expert_active_s": 0.0})
