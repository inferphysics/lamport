"""Each engine profile against the independent oracle past the committed tables (engine profiles
R2c for vLLM, R4 for SGLang).

``tests/fixtures/legality/<engine>-<version>.json`` covers 1-64 devices. Here the oracle
(``tools/legality_oracle.py``, read from each model's config without Lamport's inventory or
profiles) is computed on the fly, and the Rust profile (``_core.CostModel.engine_refusals``) must
give the same verdict on every split of every device count from 65 to 128 and of composite counts
up to 1024.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from lamport import _core
from lamport.reference.costmodel import Plan

ROOT = Path(__file__).resolve().parents[2]
MACHINE = str(ROOT / "machines/h100x8-nvlink.yaml")
DEVICES = [*range(65, 129), 144, 192, 256, 384, 512, 768, 1024]
MODELS = sorted(p.parent.name for p in (ROOT / "models").glob("*/config.json"))


def _oracle() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "legality_oracle", ROOT / "tools/legality_oracle.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["legality_oracle"] = mod
    spec.loader.exec_module(mod)
    return mod


ORACLE = _oracle()


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
@pytest.mark.parametrize("model", MODELS)
def test_profile_matches_oracle_to_1024_devices(model: str, engine: str) -> None:
    config = ROOT / "models" / model / "config.json"
    read, refuse = (
        (ORACLE.facts, ORACLE.refusals)
        if engine == "vllm"
        else (ORACLE.sglang_facts, ORACLE.sglang_refusals)
    )
    f = read(json.loads(config.read_text(encoding="utf-8")))
    native = _core.CostModel(str(config), MACHINE)
    mismatches = []
    for n in DEVICES:
        for tp, dp, pp, ep in ORACLE.domain(f, n):
            oracle = refuse(f, tp, dp, pp, ep)
            plan = Plan(tp=tp, dp=dp, pp=pp, expert_parallel=ep).to_json()
            rust = json.loads(native.engine_refusals(engine, plan))
            if bool(oracle) != bool(rust):
                mismatches.append((n, tp, dp, pp, ep, oracle, rust))
    assert not mismatches, mismatches[:5]


def test_refusal_messages_name_rule_and_source() -> None:
    native = _core.CostModel(str(ROOT / "models/deepseek-v3/config.json"), MACHINE)
    msgs = json.loads(native.engine_refusals("vllm", Plan(tp=32).to_json()))
    assert any("vllm@0.34.0" in m and "fp8_row" in m and "fp8_utils.py" in m for m in msgs), msgs
    assert json.loads(native.engine_refusals("vllm", Plan(tp=8).to_json())) == []


def test_sglang_refusal_messages_name_rule_and_source() -> None:
    native = _core.CostModel(str(ROOT / "models/gpt-oss-120b/config.json"), MACHINE)
    plan = Plan(tp=1, dp=7, expert_parallel=True).to_json()
    msgs = json.loads(native.engine_refusals("sglang", plan))
    assert any("sglang@1.0.0" in m and "moe_experts" in m and "layer.py" in m for m in msgs), msgs


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_qwen2_moe_expert_cap_uses_engine_tp(engine: str) -> None:
    native = _core.CostModel(str(ROOT / "models/qwen2-57b-a14b-instruct/config.json"), MACHINE)

    def hits_cap(plan: Plan) -> bool:
        msgs = json.loads(native.engine_refusals(engine, plan.to_json()))
        return any("qwen2_moe_tp_le_experts" in m and "qwen2_moe.py" in m for m in msgs)

    # Other rules can also reject these plans, so check the expert cap specifically.
    assert not hits_cap(Plan(tp=64))
    assert hits_cap(Plan(tp=128))
    assert hits_cap(Plan(tp=1, dp=128, expert_parallel=True)) == (engine == "sglang")
