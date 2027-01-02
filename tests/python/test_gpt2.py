"""Learned positions are input storage, independent of vocabulary sharding and logits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from lamport import _core, model
from lamport.reference import bounds, layers, machine
from lamport.reference import model as reference
from lamport.reference.costmodel import CostModel, Plan, State
from lamport.reference.placement import solve

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "models/gpt2/config.json"
CARD = ROOT / "machines/t4-fp16-1.yaml"
FP16 = Plan(weight_format="fp16", kv_format="fp16", act_format="fp16", compute_format="fp16")


@pytest.mark.parametrize("tied", [False, True])
def test_gpt2_distinct_input_and_output_tables(tmp_path: Path, tied: bool) -> None:
    cfg = {
        "model_type": "gpt2",
        "hidden_size": 96,
        "num_hidden_layers": 3,
        "num_attention_heads": 3,
        "max_position_embeddings": 257,
        "n_inner": 160,
        "vocab_size": 500,
        "tie_word_embeddings": tied,
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    summary = model.from_hf_config(path).summary
    assert summary == reference.summary(cfg)
    classes = summary["params_by_class"]
    assert classes["embedding"] == 500 * 96
    assert classes["position_embedding"] == 257 * 96
    assert "embedding_proj" not in classes
    assert classes.get("lm_head", 0) == (0 if tied else 500 * 96)
    assert classes["mlp"] == 3 * (2 * 160 * 96 + 160 + 96)
    assert classes["norm"] == (4 * 3 + 2) * 96
    assert summary["kv_elements_per_token"] == 3 * 2 * 96
    inv = layers.from_config("custom", cfg)
    assert not inv.embedding_norm
    positions = [
        (i, t.params, t.shard)
        for i, layer in enumerate(inv.layers)
        for t in layer.tensors
        if t.cls == "position_embedding"
    ]
    assert positions == [(0, 257 * 96, "replicate")]
    assert inv.layers[0].lora[-2:] == ((96, 160, "col"), (160, 96, "row"))
    assert bounds.totals(inv).weight_params == summary["total_params"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_positions": 0, "n_ctx": 0},
        {"n_positions": True, "n_ctx": True},
        {"n_ctx": 512},
        {"max_position_embeddings": 2048},
        {"n_inner": 0},
        {"n_head": 13},
        {"hidden_size": 384},
        {"rotary_dim": 64},
        {"attention_bias": False},
        {"lm_head_bias": True},
        {"architectures": ["GPT2ForSequenceClassification"]},
        {"add_cross_attention": True},
        {"scale_attn_by_inverse_layer_idx": True},
        {"reorder_and_upcast_attn": True},
    ],
)
def test_gpt2_shape_checks(tmp_path: Path, overrides: dict[str, object]) -> None:
    cfg = json.loads(CONFIG.read_bytes())
    cfg.update(overrides)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError):
        model.from_hf_config(path)
    with pytest.raises(ValueError):
        reference.summary(cfg)
    with pytest.raises(ValueError):
        layers.from_config("custom", cfg)


def test_positions_affect_capacity_without_expanding_logits(tmp_path: Path) -> None:
    state = State(contexts=np.array([257.0]))
    seen = []
    for p in (512, 1024):
        cfg = json.loads(CONFIG.read_bytes())
        cfg.update(n_ctx=p, n_positions=p)
        path = tmp_path / "config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        native = _core.CostModel(str(path), str(CARD))
        ref = CostModel(layers.from_config("custom", cfg), machine.load(CARD))
        step = json.loads(native.step(FP16.to_json(), state.to_json()))
        target = ref.step(FP16, state)
        assert step["feasible"] and target.feasible
        assert step["capacity_used"] == pytest.approx(target.capacity_used, rel=1e-9, abs=0)
        assert step["cycle"] == pytest.approx(target.cycle, rel=1e-9, abs=0)
        for mode in ("hal", "engine"):
            result = native.place(FP16.to_json(), state.to_json(), mode)
            expected = solve(ref, FP16, state, mode)
            assert result is not None and expected is not None
            placed = json.loads(result)
            assert placed["objective_s"] == pytest.approx(expected.objective_s, rel=1e-9, abs=0)
            assert placed["step"]["capacity_used"] == pytest.approx(step["capacity_used"])
        seen.append(step)
    assert seen[1]["capacity_used"]["vram"] - seen[0]["capacity_used"]["vram"] == 512 * 768 * 2
    assert seen[1]["cycle"] == seen[0]["cycle"]


# All eight completed single-T4 FP16 runs (batch 1, 256 prompt, 64 generated tokens) from
# optimum-benchmark/llm-perf-leaderboard commit 94a9713e
# (perf-df-pytorch-cuda-unquantized-1xT4.csv).
# Columns: (record, model_dir, attn, prefill_mean_ms, per_token_mean_ms).
T4_PUBLISHED_FP16 = [
    (551, "distilgpt2", "sdpa", 6.241722, 4.336491),
    (553, "distilgpt2", "eager", 7.594159, 5.500374),
    (558, "gpt2-large", "eager", 28.891306, 26.345283),
    (610, "gpt2", "eager", 11.510860, 10.005894),
    (1127, "gpt2", "eager", 11.835462, 9.880451),
    (1130, "gpt2", "sdpa", 9.146531, 7.583486),
    (1187, "gpt2-large", "sdpa", 21.691037, 19.556060),
    (1239, "gpt2", "sdpa", 8.841720, 7.677877),
]


def test_gpt2_t4_published_latency_bounds() -> None:
    """Offline check of all eight pinned T4 FP16 leaderboard runs: weight-stream bound <= model <=
    measured, for both prefill and per-token decode, with Rust/reference parity."""
    t4_bw = 267.9e9  # machines/t4-fp16-1.yaml read_bytes_per_s
    prompt, generated = 256, 64
    cached: dict[str, tuple[float, float, float]] = {}
    for _, name, _, measured_prefill, measured_decode in T4_PUBLISHED_FP16:
        if name not in cached:
            cfg_path = ROOT / "models" / name / "config.json"
            cfg = json.loads(cfg_path.read_bytes())
            summary = model.from_hf_config(cfg_path).summary
            stream_ms = 1000.0 * 2.0 * summary["active_matmul_params"] / t4_bw
            native = _core.CostModel(str(cfg_path), str(CARD))
            ref = CostModel(layers.from_config(name, cfg), machine.load(CARD))

            def step_ms(
                state: State,
                native_cm: _core.CostModel = native,
                ref_cm: CostModel = ref,
            ) -> float:
                got = json.loads(native_cm.step(FP16.to_json(), state.to_json()))
                exp = ref_cm.step(FP16, state)
                assert got["feasible"] and exp.feasible
                assert got["cycle"] == pytest.approx(exp.cycle, rel=1e-9, abs=0)
                return 1000.0 * float(got["cycle"])

            prefill_ms = step_ms(State(contexts=np.array([]), prefill_tokens=prompt))
            decode_ms = float(
                np.mean(
                    [
                        step_ms(State(contexts=np.array([float(prompt + j)])))
                        for j in range(1, generated)
                    ]
                )
            )
            cached[name] = (stream_ms, prefill_ms, decode_ms)
        stream_ms, prefill_ms, decode_ms = cached[name]
        assert 0 < stream_ms <= prefill_ms <= measured_prefill
        assert 0 < stream_ms <= decode_ms <= measured_decode
