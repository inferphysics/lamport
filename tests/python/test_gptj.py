"""EleutherAI GPT-J 6B. Full MHA, partial RoPE, parallel residual and biased head."""

import json
from pathlib import Path

import numpy as np
import pytest
from lamport import _core, model
from lamport.reference import layers, machine
from lamport.reference import model as reference
from lamport.reference.costmodel import CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "models/gpt-j-6b/config.json"


def test_gptj_inventory() -> None:
    c = json.loads(CONFIG.read_bytes())
    h, v, n = 4096, 50_400, 28
    result = model.from_hf_config(CONFIG).summary
    assert result == reference.summary(c)
    assert result["total_params"] == 6_050_882_784
    assert result["active_matmul_params"] == 5_844_206_816
    assert result["kv_elements_per_token"] == 2 * h * n
    assert result["params_by_class"] == {
        "embedding": v * h,
        "lm_head": v * (h + 1),
        "norm": 2 * (n + 1) * h,
        "attn_qkv": 3 * h * h * n,
        "attn_out": h * h * n,
        "mlp": (8 * h * h + 5 * h) * n,
    }
    inv = layers.from_config("gptj", c)
    assert not inv.embedding_norm and not inv.tied
    assert inv.vocab_params == v * (2 * h + 1)
    first, second = inv.layers[:2]
    assert (first.norm_streams, second.norm_streams) == (2, 4)
    assert first.kv_heads == 16
    assert len(first.lora) == 6
    assert first.lora[-2:] == ((h, 4 * h, "col"), (4 * h, h, "row"))
    assert c == json.loads(CONFIG.read_bytes())


def test_gptj_aliases_and_intermediate_override(tmp_path: Path) -> None:
    c = json.loads(CONFIG.read_bytes())
    c["hidden_size"] = c.pop("n_embd")
    c["num_hidden_layers"] = c.pop("n_layer")
    c["num_attention_heads"] = c["n_head"]
    c["n_inner"] = 12_288
    del c["tie_word_embeddings"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    summary = model.from_hf_config(path).summary
    assert summary == reference.summary(c)
    assert summary["total_params"] == 6_050_882_784 - 28 * (2 * 4096 + 1) * 4096
    assert layers.from_config("gptj", c).layers[0].dense_width == 12_288


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("n_embd", 4097),
        ("n_head", 0),
        ("n_layer", True),
        ("hidden_size", 1024),
        ("n_inner", 0),
        ("intermediate_size", 2048),
        ("num_key_value_heads", 4),
        ("rotary_dim", 65),
        ("rotary_dim", 258),
        ("qkv_bias", True),
        ("attention_bias", True),
        ("mlp_bias", False),
        ("tie_word_embeddings", True),
        ("lm_head_bias", False),
        ("architectures", ["GPTJForSequenceClassification"]),
        ("quantization_config", {"bits": 4}),
        ("sliding_window", 32),
    ],
)
def test_gptj_rejects_inconsistent_shapes(tmp_path: Path, field: str, value: object) -> None:
    c = json.loads(CONFIG.read_bytes())
    c[field] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError):
        model.from_hf_config(path)
    with pytest.raises(ValueError):
        reference.summary(c)
    with pytest.raises(ValueError):
        layers.from_config("gptj", c)


def test_gptj_tensor_and_pipeline_parallel_decode() -> None:
    gpu = ROOT / "machines/a100x8-nvlink.yaml"
    inv = layers.from_config("gptj", json.loads(CONFIG.read_bytes()))
    plan = Plan(tp=4, pp=2, lora={"adapters": 3, "rank": 16})
    state = State(contexts=np.array([17.0, 57.0, 131.0]))
    ref = CostModel(inv, machine.load(gpu)).step(plan, state)
    native = _core.CostModel(str(CONFIG), str(gpu))
    rust = json.loads(native.step(plan.to_json(), state.to_json()))
    assert ref.feasible and rust["feasible"]
    assert rust["stage_times"] == pytest.approx(ref.stage_times, rel=1e-9, abs=0)
    assert rust["capacity_used"] == pytest.approx(ref.capacity_used, rel=1e-9, abs=0)


@pytest.mark.parametrize(
    ("gpu", "fmt", "bandwidth", "observed"),
    [("a100", "fp16", 2039e9, (12.5, 481.0)), ("h100", "fp8", 3350e9, (7.1, 102.0))],
)
def test_gptj_published_ttft(
    gpu: str, fmt: str, bandwidth: float, observed: tuple[float, float]
) -> None:
    """TensorRT-LLM 0.5.0, SXM 80 GB, TP1, ISL 128. Source and caveats in models/README.md."""
    path = ROOT / f"machines/{gpu}x8-nvlink.yaml"
    native = _core.CostModel(str(CONFIG), str(path))
    inv = layers.from_config("gptj", json.loads(CONFIG.read_bytes()))
    cm = CostModel(inv, machine.load(path))
    plan = Plan(weight_format=fmt, compute_format=fmt, act_format="fp16", kv_format="fp16")
    # One read of the dense decoder matrices and unquantized output, at peak bandwidth.
    floor_ms = (
        1000 * (28 * 12 * 4096**2 * (2 if fmt == "fp16" else 1) + 2 * 50_400 * 4096) / bandwidth
    )
    for b, ms in zip((1, 64), observed, strict=True):
        state = State(contexts=np.array([]), prefill_tokens=128 * b, source_engine="trtllm")
        ref = cm.sampled_step(plan, state, b)
        rust = json.loads(native.sampled_step(plan.to_json(), state.to_json(), b))
        assert ref.feasible and rust["feasible"]
        assert rust["cycle"] == pytest.approx(ref.cycle, rel=1e-9, abs=0)
        assert rust["capacity_used"] == pytest.approx(ref.capacity_used, rel=1e-9, abs=0)
        estimated = 1000 * rust["cycle"]
        assert floor_ms <= min(ms, estimated) and np.isfinite(estimated)
        print(
            f"{gpu} B={b} TTFT: published {ms:g} ms, estimate {estimated:.3f} ms, "
            f"gap {estimated / ms - 1:+.2%}"
        )
