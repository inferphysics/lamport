"""Independent query tiles and times for the mixed decode term in the shared cost model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core
from lamport.reference import layers, machine
from lamport.reference.costmodel import Calib, CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
NODE = ROOT / "machines/h100x8-nvlink.yaml"
RATE = 989.5e12 * 0.6
PLAN = {"weight_format": "fp8", "kv_format": "fp8"}


def model(name: str) -> Path:
    return ROOT / "models" / name / "config.json"


def step(
    name: str,
    contexts: list[float],
    tokens: int,
    tp: int,
    *,
    profile: str | None = "vllm",
    engine: str | None = None,
) -> dict[str, Any]:
    calibration = json.dumps({"prefill_profile": profile}) if profile else "{}"
    core = _core.CostModel(str(model(name)), str(NODE), calibration)
    state = State(contexts=np.array(contexts), prefill_tokens=tokens, source_engine=engine)
    result: dict[str, Any] = json.loads(core.step(json.dumps({"tp": tp, **PLAN}), state.to_json()))
    assert result["feasible"]
    return result


@pytest.mark.parametrize(("profile", "rows"), [("vllm", 128), ("vllm_marlin", 32)])
@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("tokens", [0, 1, 2, 31, 32, 33, 127, 128, 129, 1024])
def test_increment_is_per_query_head_and_visible_position(
    tp: int, tokens: int, profile: str, rows: int
) -> None:
    # Distinct from both model sizes in the earlier sweeps. Change one of two contexts.
    a, b = [512.0, 1024.0], [512.0, 2048.0]
    x, y = (step("llama-3.1-8b", ctx, tokens, tp, profile=profile) for ctx in (a, b))
    # The packed profile shares 128 rows among 32 / 8 = 4 query heads.
    work = 4 * 128 * min(max(1, tokens), rows)
    delta = 32 * 1024 * work / (tp * RATE)
    for left, right in zip(x["layers"], y["layers"], strict=True):
        assert right["t_comp"] - left["t_comp"] == pytest.approx(delta, abs=1e-14)


@pytest.mark.parametrize(("profile", "rows"), [("vllm", 192), ("vllm_marlin", 24)])
@pytest.mark.parametrize("tokens", [23, 24, 25, 128, 191, 192, 193, 1024])
def test_only_global_attention_grows_past_a_window(tokens: int, profile: str, rows: int) -> None:
    x, y = (step("gpt-oss-20b", [512.0, c], tokens, 2, profile=profile) for c in [1024.0, 2048.0])
    delta = [b["t_comp"] - a["t_comp"] for a, b in zip(x["layers"], y["layers"], strict=True)]
    assert delta[0::2] == pytest.approx([0.0] * 12)
    assert delta[1::2] == pytest.approx([64 * 1024 * 4 * 64 * min(rows, tokens) / (2 * RATE)] * 12)


@pytest.mark.parametrize("contexts", [[1.0], [512.0, 512.0], [128.0, 2048.0]])
def test_reference_memory_and_profile_scope(contexts: list[float]) -> None:
    name = "llama-3.1-8b"
    bare = step(name, contexts, 1024, 2, profile=None)
    active = step(name, contexts, 1024, 2, profile="vllm_marlin")
    assert step(name, contexts, 1024, 2, engine="other") == bare
    assert active["capacity_used"] == bare["capacity_used"]
    for a, b in zip(active["layers"], bare["layers"], strict=True):
        assert a["t_read"] == b["t_read"]
        assert a["t_sync"] == b["t_sync"]
        if contexts == [1.0]:
            assert a["t_comp"] == b["t_comp"]
    spec = layers.from_config(name, json.loads(model(name).read_text()))
    ref = CostModel(spec, machine.load(NODE), Calib(prefill_profile="vllm_marlin"))
    expected = ref.step(
        Plan(tp=2, weight_format="fp8", kv_format="fp8"),
        State(contexts=np.array(contexts), prefill_tokens=1024),
    )
    assert active["tpot"] == pytest.approx(expected.tpot, rel=1e-10)
    assert [r["t_comp"] for r in active["layers"]] == pytest.approx(
        [v.t_comp for v in expected.layers], rel=1e-10
    )
