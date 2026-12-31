"""Check serialized attention in the replay without relying on timing targets."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core, simulate
from lamport.reference import layers, machine
from lamport.reference.costmodel import CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("model", ["llama-3.1-70b", "gpt-oss-120b"])
@pytest.mark.parametrize("hardware", ["h100x8-nvlink", "mi325x8-xgmi"])
@pytest.mark.parametrize("prompt", [0, 1, 923, 7900])
def test_split_attention(model: str, hardware: str, prompt: int) -> None:
    cfg = ROOT / "models" / model / "config.json"
    board = ROOT / "machines" / f"{hardware}.yaml"
    rust = _core.CostModel(str(cfg), str(board), "{}", None)
    ref = CostModel(layers.from_config(model, json.loads(cfg.read_text())), machine.load(board))
    raw: dict[str, Any] = {
        "default_placement": {"hbm": 1.0},
        "weight_format": "fp8" if model.startswith("llama") else "bf16",
        "kv_format": "fp8",
        "tp": 4,
    }
    if model.startswith("gpt"):
        raw["expert_format"] = "mxfp4"
    plan = Plan(**raw)
    encoded = json.dumps(raw)
    state = State(
        contexts=np.linspace(2048.0, 8192.0, 64),
        prefill_tokens=prompt,
        prefill_context=0 if not prompt else 128,
    )
    changed = replace(state, separate_attention=True)
    assert "separate_attention" not in json.loads(state.to_json())
    old = json.loads(rust.step(encoded, state.to_json()))
    new = json.loads(rust.step(encoded, changed.to_json()))
    assert new["feasible"] and old["feasible"]
    assert old["capacity_used"] == new["capacity_used"]
    assert old["tpot"] <= new["tpot"]
    if prompt == 0:
        assert old == new
    if prompt == 923 and model.startswith("llama"):
        assert old["tpot"] < new["tpot"]
    expected = ref.step(plan, changed)
    assert new["tpot"] == pytest.approx(expected.tpot, rel=1e-9)
    for original, split, target in zip(old["layers"], new["layers"], expected.layers, strict=True):
        for field in ("t_read", "t_comp", "t_cold", "t_sync"):
            assert original[field] == split[field]
        assert split["t_layer"] == pytest.approx(target.t_layer, rel=1e-9)
        assert split["t_layer"] >= original["t_layer"]
        extra = split["t_layer"] - original["t_layer"]
        assert extra <= min(split["t_read"], split["t_comp"]) + 1e-14


def test_original_positional_engine() -> None:
    legacy = State(np.ones(1), 4, 0, 0.0, 0, (), None, "vllm")
    data = json.loads(legacy.to_json())
    assert data["source_engine"] == "vllm"
    assert "separate_attention" not in data


def test_stage_flag_is_local_to_prefill_and_the_cache_key() -> None:
    observed: list[dict[str, Any]] = []

    def measure(plan: str, state: str) -> float:
        data = json.loads(state)
        observed.append(data)
        return 2.0 if data.get("separate_attention") else 1.0

    step = simulate.cached(measure)
    for enabled in (False, True, False):
        inst = simulate.Instance("colocated", "{}", 1, 16, separate_attention=enabled)
        inst.running.append(simulate.Req(0.0, 8, 4))
        pre, pieces = simulate._batch(inst, 0.0)
        assert pieces and pre.get("separate_attention", False) is enabled
        assert step("{}", json.dumps(pre)) == (2.0 if enabled else 1.0)
        inst.running[0].prefilled = 8
        decoding, pieces = simulate._batch(inst, 0.0)
        assert not pieces and "separate_attention" not in decoding
    assert len(observed) == 2
