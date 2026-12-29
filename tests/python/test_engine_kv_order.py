"""Decision 0017 orders even the layers that tie on both integer tier choices."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from lamport import _core
from lamport.reference import layers, machine
from lamport.reference.costmodel import CostModel, Plan, State
from lamport.reference.placement import solve

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("length", [4096, 4132])
def test_engine_kv_spills_later(length: int) -> None:
    cfg = ROOT / "models/llama-3.1-8b/config.json"
    hw = ROOT / "machines/sn40l-16.yaml"
    model = layers.from_config("llama-3.1-8b", json.loads(cfg.read_text(encoding="utf-8")))
    plan = Plan(tp=16)
    state = State(contexts=np.array([float(length)]))
    ref = solve(CostModel(model, machine.load(hw)), plan, state, "engine")
    out = _core.CostModel(str(cfg), str(hw)).place(plan.to_json(), state.to_json(), "engine")
    assert ref is not None and out is not None
    rust = json.loads(out)
    assert rust["objective_s"] == pytest.approx(ref.objective_s, rel=1e-9)
    # Here even the small SRAM fraction at 4132 saves more read cost than its extra
    # path costs. Putting the split after a DDR-only layer would invert the premium.
    got = rust["plan"]["layer_placement"]
    want = ref.plan.layer_placement
    assert set(got) == {str(i) for i in want}
    for i, row in want.items():
        assert got[str(i)]["kv"] == pytest.approx(row["kv"], abs=1e-9)
    ddr = [want[i]["kv"].get("ddr", 0.0) for i in sorted(want)]
    assert any(0.0 < f < 1.0 for f in ddr)
    assert ddr == sorted(ddr)
