"""Rust-backed step for the simulators: same inputs and outputs as the reference
``CostModel.step``, verified equal by ``tests/python/test_rust_parity.py`` and the golden
vectors."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

from lamport import _core
from lamport.reference.costmodel import Calib, LayerCost, Plan, State, StepResult


def _plan_json(plan: Plan) -> str:
    # Built field by field: dataclasses.asdict deep-copies and dominated the simulator's time.
    return json.dumps({
        "tp": plan.tp, "pp": plan.pp, "dp": plan.dp, "expert_parallel": plan.expert_parallel,
        "stage_layers": None if plan.stage_layers is None else list(plan.stage_layers),
        "weight_format": plan.weight_format, "kv_format": plan.kv_format,
        "act_format": plan.act_format, "compute_format": plan.compute_format,
        "placement": {k: dict(v) for k, v in plan.placement.items()},
        "default_placement": None if plan.default_placement is None
        else dict(plan.default_placement),
        "expert_tiers": None if plan.expert_tiers is None else list(plan.expert_tiers),
        "groups_in_flight": plan.groups_in_flight,
        "layer_placement": {str(k): {c: dict(f) for c, f in v.items()}
                            for k, v in plan.layer_placement.items()},
    })  # fmt: skip


def _state_json(state: State) -> str:
    return json.dumps({
        "contexts": [float(x) for x in state.contexts],
        "prefill_tokens": int(state.prefill_tokens),
        "prefill_context": int(state.prefill_context),
        "spec_k": int(state.spec_k),
        "acceptance": list(state.acceptance),
        "expert_popularity": None if state.expert_popularity is None
        else [float(x) for x in state.expert_popularity],
    })  # fmt: skip


class RustStepper:
    """``step(plan, state, hal)`` on the Rust core."""

    def __init__(self, config: Path, machine: Path, calib: Calib | None = None):
        c = dataclasses.asdict(calib or Calib())
        c["reserve_fraction"] = dict(c["reserve_fraction"])
        self._cm = _core.CostModel(str(config), str(machine), json.dumps(c))

    def cycle(self, plan: Plan, state: State, hal: bool = False) -> float:
        """The step's pipeline cycle only (what the simulator needs per step)."""
        return float(self._cm.cycle(_plan_json(plan), _state_json(state), hal))

    def step(self, plan: Plan, state: State, hal: bool = False) -> StepResult:
        r = json.loads(self._cm.step(_plan_json(plan), _state_json(state), hal))
        return StepResult(
            feasible=r["feasible"],
            tokens_per_step=r["tokens_per_step"],
            t_cpu=r["t_cpu"],
            stage_times=r["stage_times"],
            cycle=r["cycle"],
            tpot=r["tpot"],
            throughput=r["throughput"],
            t_draft=r["t_draft"],
            layers=[LayerCost(**lc) for lc in r["layers"]],
            capacity_used=r["capacity_used"],
            capacity_limit=r["capacity_limit"],
            realisable_engine=r["realisable_engine"],
        )
