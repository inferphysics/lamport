"""GPT-NeoX checkpoint semantics, tensor parallelism and published decode latencies."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core, detect, machine, model, planner
from lamport.reference import layers
from lamport.reference import model as reference
from lamport.reference.costmodel import CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
A100 = ROOT / "machines" / "a100x8-nvlink.yaml"


def _config(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((MODELS / name / "config.json").read_text(encoding="utf-8"))
    return data


@pytest.mark.parametrize(
    "change",
    [
        {"architectures": ["GPTNeoXForSequenceClassification"]},
        {"architectures": ["GPTNeoXForCausalLM", None]},
        {"num_attention_heads": 0},
        {"num_key_value_heads": 4},
        {"num_key_value_heads": 64.0},
        {"num_attention_heads": 1, "num_key_value_heads": True},
        {"head_dim": 96.0},
        {"head_dim": 128},
        {"hidden_size": 6143},
        {"intermediate_size": False},
        {"rotary_pct": 1.25},
        {"rotary_pct": 0.1},  # int(96 * 0.1) is odd
        {"rope_parameters": {"partial_rotary_factor": -0.5}},
        {"use_parallel_residual": 1},
        {"attention_bias": "false"},
        {"qkv_bias": False},
        {"mlp_bias": False},
        {"layer_types": ["sliding_attention"] * 44, "sliding_window": 512},
        {"num_nextn_predict_layers": 1},
    ],
)
def test_neox_refuses_inconsistent_layouts(tmp_path: Path, change: dict[str, Any]) -> None:
    c = {**_config("gpt-neox-20b"), **change}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError):
        model.from_hf_config(path)
    with pytest.raises(ValueError):
        reference.summary(c)
    with pytest.raises(ValueError):
        layers.from_config("bad", c)


@pytest.mark.parametrize("tp", [1, 4])
@pytest.mark.parametrize("biased", [False, True])
def test_neox_rank_storage_and_step(tmp_path: Path, tp: int, biased: bool) -> None:
    # A non-gated MLP need not be 4h. A tied output table still runs on every token.
    c = dict(
        _config("pythia-2.8b"),
        intermediate_size=6144,
        tie_word_embeddings=True,
        attention_bias=biased,
        use_parallel_residual=False,
        rotary_pct=0.5,
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    parsed = model.from_hf_config(path)
    assert parsed.summary == reference.summary(c)
    assert parsed.spec["outer_norm_vectors"] == 2
    assert parsed.spec["groups"][0]["norm_bias"] is True
    assert parsed.spec["groups"][0]["neox"] == {"rotary_dim": 40, "parallel_residual": False}
    h, n, width, v = 2560, 32, 6144, 50304
    # QKV, attention output and the two MLP matrices. Only QKV and up biases shard.
    split = v * h + n * (4 * h * h + 2 * h * width + width + (3 * h if biased else 0))
    replicated = n * (4 * h + h + (h if biased else 0)) + 2 * h
    assert parsed.summary["total_params"] == split + replicated
    state = State(contexts=np.array([16.0, 32.0]))
    kv = (16 + 32) * n * 2 * h
    rust = _core.CostModel(str(path), str(A100))
    ref = CostModel(layers.from_config("toy", c), machine.load(A100).data)
    for count in (0, 3):
        plan = Plan(tp=tp, lora={"adapters": count, "rank": 8} if count else None)
        actual = json.loads(rust.step(plan.to_json(), state.to_json()))
        oracle = ref.step(plan, state)
        # One input factor for the fused QKV, one each for the other three linears.
        adapters = count * 8 * n * (4 * h + (4 * h + 2 * width) // tp)
        expected = 2 * (replicated + (split + kv) // tp + adapters)
        assert actual["feasible"] and oracle.feasible
        assert actual["capacity_used"]["hbm"] == oracle.capacity_used["hbm"] == expected
        assert actual["tpot"] == pytest.approx(oracle.tpot, rel=1e-9, abs=0)


def test_neox_lora_does_not_launch_split_qkv() -> None:
    result = planner.plan(
        MODELS / "pythia-2.8b",
        A100,
        concurrency=1,
        context=512,
        devices=1,
        mode="engine",
        engines=["vllm", "sglang"],
        lora={"adapters": 1, "rank": 8},
    )
    assert result is not None
    for engine in ("vllm", "sglang"):
        launch = result["launch"][engine]
        assert not launch["realisable"]
        assert any("query_key_value" in reason for reason in launch["unrealised"])
        assert "--lora-target-modules" not in launch["args"]


# Jin, Yu and Chen, ClusterFusion++, https://arxiv.org/pdf/2604.23553v1#page=6
# Appendix B, Tables 4 and 7, entire HF baseline columns in their original units.
# See models/README.md for the benchmark scripts, tokenizer check and assumptions.
OUTPUTS = (16, 32, 64, 128, 256, 512, 1024, 2048)
HF_MS = (5.69, 5.70, 5.84, 5.76, 5.82, 5.98, 6.23, 6.60)
HF_SECONDS = (0.156, 0.323, 0.657, 1.338, 2.718, 5.562, 11.453, 24.065)


@pytest.mark.parametrize("name", ["pythia-2.8b", "pythia-6.9b"])
def test_pythia_published_decode_latency(name: str) -> None:
    gpu = detect.Gpu(0, "NVIDIA GeForce RTX 5090", 32768, 5, 16)
    doc = detect.machine([gpu], [[False]], name="rtx5090", measured_on_host=False)
    path = MODELS / name / "config.json"
    cm = _core.CostModel.from_machine_json(str(path), json.dumps(doc))
    plan = Plan(weight_format="fp16", kv_format="fp16", act_format="fp16").to_json()
    # Both scripts time n-1 forwards. Prefill supplied token 1, so decoding starts
    # at prompt + 1, as in simulate.py. No prefill, startup or tokenizer time.
    prompt = 5
    limit = _config(name)["max_position_embeddings"]
    weights = model.from_hf_config(path).summary["active_matmul_params"]
    min_ms = 1000 * (2 * weights) / doc["device"]["paths"][0]["read_bytes_per_s"]
    steps: list[float] = []
    for length, ms, seconds in zip(OUTPUTS, HF_MS, HF_SECONDS, strict=True):
        count = length - 1
        observed = ms if name == "pythia-2.8b" else 1000 * seconds / count
        if prompt + count > limit:
            print(f"{name} {length}: published {observed:.4f} ms, outside {limit}-token context")
            continue
        for pos in range(len(steps) + 1, count + 1):
            elapsed = cm.step_time(plan, json.dumps({"contexts": [prompt + pos]}))
            assert elapsed is not None and math.isfinite(elapsed)
            steps.append(1000 * elapsed)
        predicted = math.fsum(steps) / count
        # One full FP16 pass over active weights per token at peak GDDR bandwidth.
        # A units/scale check, with no accuracy target fitted to the observations.
        assert min_ms <= min(observed, predicted)
        print(
            f"{name} {length}: published {observed:.4f} ms, Lamport {predicted:.4f} ms, "
            f"error {predicted / observed - 1:+.1%}"
        )
    assert len(steps) == 1023
    assert steps[-1] > steps[0]
