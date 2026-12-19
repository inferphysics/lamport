"""Plan analysis (``analysis.rs``): streaming bounds and unloaded TTFT equal the NumPy reference
on randomised plans; the breakdown adds up to the critical stage's time."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
from lamport import _core
from lamport.reference import bounds, layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import CostModel, Plan, State
from test_rust_parity import ROOT, _case

N_CASES = 400
TARGET = 0.05


def _ref_state(s: dict[str, Any]) -> State:
    s = dict(s)
    pop = s.pop("expert_popularity", None)
    return State(
        contexts=np.array(s.pop("contexts")),
        acceptance=tuple(s.pop("acceptance", ())),
        expert_popularity=np.array(pop) if pop is not None else None,
        **s,
    )


@pytest.mark.parametrize("seed", range(N_CASES))
def test_analysis_matches_reference(seed: int) -> None:
    c = _case(np.random.default_rng(1000 + seed))
    c["state"].pop("prefill_tokens", None)
    c["state"].pop("prefill_context", None)
    machine = ROOT / "machines" / f"{c['machine']}.yaml"
    config = ROOT / "models" / c["model"] / "config.json"
    rs = _core.CostModel(str(config), str(machine), "{}", None)
    try:
        a = json.loads(rs.analyse(json.dumps(c["plan"]), json.dumps(c["state"]), c["hal"], TARGET))
    except ValueError:
        pytest.skip("plan invalid for this model or machine")
    cm = CostModel(layers.from_config(c["model"], c["cfg"]), ref_machine.load(machine))
    p = dict(c["plan"])
    p["layer_placement"] = {int(k): v for k, v in p.get("layer_placement", {}).items()}
    plan = Plan(**p)
    state = _ref_state(c["state"])
    ref = {x.path: x for x in bounds.streaming_bounds(cm, plan, state, TARGET, c["hal"])}
    assert {x["path"] for x in a["streaming"]} == set(ref)
    for x in a["streaming"]:
        r = ref[x["path"]]
        assert x["overlap_bytes"] == pytest.approx(r.overlap_bytes, rel=1e-9, abs=1e-6)
        assert x["serial_bytes"] == pytest.approx(r.serial_bytes, rel=1e-9, abs=1e-6)
        assert x["serial_bytes"] <= x["overlap_bytes"] * (1 + 1e-12) + 1e-6
    prompt, total, done = a["ttft_prompt_tokens"], 0.0, 0
    while done < prompt:
        chunk = min(2048, prompt - done)
        st = State(contexts=np.array([1.0]), prefill_tokens=chunk, prefill_context=done)
        total += cm.step(plan, st, hal=c["hal"]).cycle
        done += chunk
    assert a["ttft_unloaded_s"] == pytest.approx(total, rel=1e-9)
    # The breakdown adds up to the critical stage's time.
    step = cm.step(plan, state, hal=c["hal"])
    b = a["breakdown"]
    parts = sum(
        b[k]
        for k in (
            "memory_bound_s", "compute_bound_s", "sync_s", "cold_expert_s", "overhead_s",
            "head_s", "encoder_s", "draft_s",
        )
    )  # fmt: skip
    assert parts == pytest.approx(step.stage_times[b["critical_stage"]], rel=1e-9)
    assert sum(b["bottlenecks"].values()) == len(step.layers)
    goodput = step.throughput if step.tpot <= TARGET else 0.0
    assert a["goodput_tok_s"] == pytest.approx(goodput, rel=1e-9)
