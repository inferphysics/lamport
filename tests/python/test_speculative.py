"""Speculative decoding (#271): inputs, drafters (MTP layers or a draft model), the drafter's
memory, placement parity with the reference, and no change without speculation."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core, speculative
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import CostModel, Plan, State
from lamport.reference.placement import solve

ROOT = Path(__file__).resolve().parents[2]


def cfg(name: str) -> Path:
    return ROOT / "models" / name / "config.json"


def mach(name: str) -> Path:
    return ROOT / "machines" / f"{name}.yaml"


def ref_model(name: str, draft: str | None = None) -> layers.ModelLayers:
    m = layers.from_config(name, json.loads(cfg(name).read_text(encoding="utf-8")))
    if draft is not None:
        m = dataclasses.replace(m, draft=ref_model(draft))
    return m


def rust(name: str, machine: str, draft: str | None = None) -> Any:
    return _core.CostModel(str(cfg(name)), str(mach(machine)), "{}", None,
                           None if draft is None else str(cfg(draft)))  # fmt: skip


# ---- inputs ---------------------------------------------------------------------------------


def test_parse_repeats_one_rate_and_checks_inputs() -> None:
    s = speculative.parse(3, "0.8", None)
    assert s is not None
    assert s.acceptance == (0.8, 0.8, 0.8)
    assert s.tokens_per_step() == pytest.approx(1 + 0.8 + 0.64 + 0.512)
    assert speculative.parse(0, None, None) is None
    for k, a, d in [(2, None, None), (2, "0.8,0.7,0.6", None), (1, "1.2", None),
                    (0, "0.8", None), (0, None, "x"), (-1, None, None)]:  # fmt: skip
        with pytest.raises(ValueError):
            speculative.parse(k, a, d)


# ---- drafters -------------------------------------------------------------------------------


def test_a_model_without_mtp_layers_needs_a_draft_model() -> None:
    state = json.dumps({"contexts": [4096.0], "spec_k": 2, "acceptance": [0.8, 0.8]})
    with pytest.raises(ValueError, match="drafter"):
        rust("llama-3.1-70b", "h100x8-nvlink").step(json.dumps({"tp": 8}), state, False)
    with pytest.raises(ValueError, match="drafter"):
        CostModel(ref_model("llama-3.1-70b"), ref_machine.load(mach("h100x8-nvlink"))).step(
            Plan(tp=8), State(contexts=np.full(1, 4096.0), spec_k=2, acceptance=(0.8, 0.8))
        )


def test_a_draft_model_must_share_the_vocabulary() -> None:
    with pytest.raises(ValueError, match="vocabulary"):
        rust("llama-3.1-70b", "h100x8-nvlink", draft="qwen3-0.6b-base")


def test_without_speculation_a_draft_model_changes_nothing() -> None:
    plan, state = json.dumps({"tp": 8}), json.dumps({"contexts": [4096.0] * 8})
    a = json.loads(rust("llama-3.1-70b", "h100x8-nvlink").step(plan, state, False))
    b = json.loads(rust("llama-3.1-70b", "h100x8-nvlink", "llama-3.1-8b").step(plan, state, False))
    assert a == b


def test_speculation_trades_draft_passes_for_tokens_per_step() -> None:
    """An 8B draft for a 70B model at acceptance 0.8 roughly triples single-user speed on a
    memory-bound machine, and the step pays k draft passes."""
    plan = json.dumps({"tp": 8})
    cm = rust("llama-3.1-70b", "h100x8-nvlink", "llama-3.1-8b")
    plain = json.loads(cm.step(plan, json.dumps({"contexts": [2048.0]}), False))
    spec = json.loads(cm.step(plan, json.dumps(
        {"contexts": [2048.0], "spec_k": 4, "acceptance": [0.8] * 4}), False))  # fmt: skip
    assert spec["tokens_per_step"] == pytest.approx(1 + 0.8 + 0.64 + 0.512 + 0.4096)
    assert spec["t_draft"] > 0
    assert spec["cycle"] > plain["cycle"]
    assert 2.0 < plain["tpot"] / spec["tpot"] < spec["tokens_per_step"]


def test_a_prefill_chunk_beside_speculating_decodes_takes_the_steps_wall_time() -> None:
    """#327: a mixed step's prefill chunk takes the step's wall time, not its time per accepted
    token. Speculation adds draft and verify work to the step, so prefilling beside
    speculating decodes is no faster than beside plain ones; before, it came out about
    ``tokens_per_step`` times faster."""
    from lamport import disagg  # noqa: PLC0415

    plan = {"tp": 8}
    cm = rust("llama-3.1-70b", "h100x8-nvlink", "llama-3.1-8b")
    plain = {"contexts": [2048.0] * 8}
    spec = {**plain, "spec_k": 4, "acceptance": [0.8] * 4}
    t_plain, n_plain = disagg.prefill_time(cm, plan, 4096, 512, plain)
    t_spec, n_spec = disagg.prefill_time(cm, plan, 4096, 512, spec)
    assert n_spec == n_plain == 8
    assert t_spec >= t_plain
    step = json.loads(cm.step(json.dumps(plan), json.dumps(
        {**spec, "prefill_tokens": 512, "prefill_context": 0}), False))  # fmt: skip
    assert disagg.prefill_time(cm, plan, 512, 512, spec)[0] == pytest.approx(
        step["tpot"] * step["tokens_per_step"], rel=1e-12
    )
    # Without decodes beside it, a prefill-only step is unchanged.
    assert disagg.prefill_time(cm, plan, 4096, 512)[0] == pytest.approx(
        disagg.prefill_time(rust("llama-3.1-70b", "h100x8-nvlink"), plan, 4096, 512)[0]
    )


# ---- memory ---------------------------------------------------------------------------------


def test_the_drafter_takes_memory_on_the_last_stage() -> None:
    """Llama-3.1-8B at TP4 fits 4x RTX 4090 in the GPU tier alone; a 70B draft (same
    vocabulary) does not, in the reference and in the Rust core."""
    gpu = json.loads(_core.load_machine(str(mach("rtx4090x4")))[0])["device"]["tiers"][0]["name"]
    plan = Plan(tp=4, default_placement={gpu: 1.0})
    st0 = State(contexts=np.full(4, 4096.0))
    st1 = dataclasses.replace(st0, spec_k=1, acceptance=(0.5,))
    ref = CostModel(ref_model("llama-3.1-8b", draft="llama-3.1-70b"),
                    ref_machine.load(mach("rtx4090x4")))  # fmt: skip
    assert ref.step(plan, st0).feasible
    big = ref.step(plan, st1)
    assert not big.feasible
    assert big.capacity_used[gpu] > ref.step(plan, st0).capacity_used[gpu] + 30e9
    cm = rust("llama-3.1-8b", "rtx4090x4", "llama-3.1-70b")
    assert json.loads(cm.step(plan.to_json(), st0.to_json(), False))["feasible"]
    assert not json.loads(cm.step(plan.to_json(), st1.to_json(), False))["feasible"]


def test_mtp_layers_take_memory_when_speculating() -> None:
    plan = Plan(tp=16, default_placement={"hbm": 0.6, "ddr": 0.4})
    st0 = State(contexts=np.full(4, 8192.0))
    st1 = dataclasses.replace(st0, spec_k=1, acceptance=(0.8,))
    cm = CostModel(ref_model("deepseek-v3"), ref_machine.load(mach("sn40l-16")))
    a, b = cm.step(plan, st0).capacity_used, cm.step(plan, st1).capacity_used
    assert sum(b.values()) > sum(a.values())


# ---- placement ------------------------------------------------------------------------------

PLACE_CASES = [
    # A tied draft shares token weights, but needs the full position table on both ranks.
    ("gpt2", "distilgpt2", "a100x8-nvlink", Plan(tp=2),
     State(contexts=np.full(2, 128.0), spec_k=1, acceptance=(1.0,))),
    # Shape check with identical target/draft: each LM head is larger than its embedding.
    ("gpt-j-6b", "gpt-j-6b", "a100x8-nvlink", Plan(tp=2),
     State(contexts=np.full(2, 128.0), spec_k=1, acceptance=(1.0,))),
    # 70B with an 8B draft on one H100 with host memory: weights spill, the draft competes.
    ("llama-3.1-70b", "llama-3.1-8b", "h100-host", Plan(weight_format="fp8"),
     State(contexts=np.full(4, 4096.0), spec_k=3, acceptance=(0.8, 0.7, 0.6))),
    # SN40L: the first tier (SRAM) can't hold the draft; the solver must choose HBM or DDR.
    ("llama-3.1-70b", "llama-3.1-8b", "sn40l-16", Plan(tp=16),
     State(contexts=np.full(1, 2048.0), spec_k=4, acceptance=(0.8,) * 4)),
    # MTP drafter on a MoE model.
    ("deepseek-v3", None, "sn40l-16", Plan(tp=16, weight_format="fp8", compute_format="bf16"),
     State(contexts=np.full(1, 4608.0), spec_k=1, acceptance=(0.85,))),
]  # fmt: skip


@pytest.mark.parametrize("mode", ["hal", "engine"])
@pytest.mark.parametrize(("model", "draft", "machine", "plan", "state"), PLACE_CASES)
def test_rust_places_the_drafter_as_the_reference_does(
    model: str, draft: str | None, machine: str, plan: Plan, state: State, mode: str
) -> None:
    cm = CostModel(ref_model(model, draft), ref_machine.load(mach(machine)))
    ref = solve(cm, plan, state, mode)  # type: ignore[arg-type]
    out = rust(model, machine, draft).place(plan.to_json(), state.to_json(), mode)
    if ref is None:
        assert out is None
        return
    assert out is not None
    got: dict[str, Any] = json.loads(out)
    assert got["objective_s"] == pytest.approx(ref.objective_s, rel=2e-6)
    assert got["step"]["tpot"] == pytest.approx(ref.step.tpot, rel=2e-6)
    assert "draft" in got["plan"]["placement"]
    assert got["step"]["feasible"] and ref.step.feasible
    # The solver can choose different tiers for the same bytes.
    used = sum(got["step"]["capacity_used"].values())
    assert used == pytest.approx(sum(ref.step.capacity_used.values()), rel=1e-9, abs=0.5)
    # The solver's draft term is a lower bound on the evaluated draft time.
    assert ref.objective_s + ref.step.t_cpu <= ref.step.cycle * (1 + 1e-9)


def test_sn40l_draft_goes_to_hbm_not_sram() -> None:
    out = rust("llama-3.1-70b", "sn40l-16", "llama-3.1-8b").place(
        Plan(tp=16).to_json(),
        State(contexts=np.full(1, 2048.0), spec_k=4, acceptance=(0.8,) * 4).to_json(),
        "engine",
    )
    assert out is not None
    draft = json.loads(out)["plan"]["placement"]["draft"]
    assert "sram" not in draft


# ---- CLI ------------------------------------------------------------------------------------


def test_plan_records_speculation_in_the_ir(tmp_path: Path) -> None:
    from lamport import planner  # noqa: PLC0415

    spec = speculative.parse(2, "0.8,0.6", cfg("llama-3.1-8b"))
    r = planner.plan(ROOT / "models" / "llama-3.1-70b", mach("h100x8-nvlink"),
                     concurrency=4, context=4096, speculative=spec)  # fmt: skip
    assert r is not None
    s = r["ir"]["speculative"]
    assert s["draft_tokens"] == 2
    assert s["acceptance"] == [0.8, 0.6]
    assert s["tokens_per_step"] == pytest.approx(1 + 0.8 + 0.48)
    assert s["drafter"] != "mtp"
    assert s["draft_config_sha256"]
    plain = planner.plan(ROOT / "models" / "llama-3.1-70b", mach("h100x8-nvlink"),
                         concurrency=4, context=4096)  # fmt: skip
    assert plain is not None
    assert "speculative" not in plain["ir"]
