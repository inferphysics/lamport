"""OPT. Cross-check checkpoint sizes, sharding and the SmoothQuant FP16 context runs."""

import json
from pathlib import Path

import numpy as np
import pytest
from lamport import _core, model
from lamport.reference import bounds, layers, machine
from lamport.reference import model as reference
from lamport.reference.costmodel import CostModel, Plan, State
from lamport.reference.placement import layer_terms

ROOT = Path(__file__).resolve().parents[2]
SMALL = ROOT / "models/opt-350m/config.json"
GPU = ROOT / "machines/a100x8-nvlink.yaml"


@pytest.mark.parametrize(
    ("name", "h", "word", "n", "params"),
    [
        ("opt-350m", 1024, 512, 24, 331_196_416),
        ("opt-13b", 5120, 5120, 40, 12_853_473_280),
        ("opt-30b", 7168, 7168, 48, 29_974_540_288),
    ],
)
def test_opt_checkpoint(name: str, h: int, word: int, n: int, params: int) -> None:
    path = ROOT / "models" / name / "config.json"
    config = json.loads(path.read_bytes())
    summary = model.from_hf_config(path).summary
    assert summary == reference.summary(config)
    assert summary["total_params"] == params
    assert summary["kv_elements_per_token"] == 2 * n * h
    expected = {
        "embedding": 50_272 * word,
        "position_embedding": 2050 * h,
        "attn_qkv": n * (3 * h**2 + 3 * h),
        "attn_out": n * (h**2 + h),
        "mlp": n * (8 * h**2 + 5 * h),
        "norm": (4 * n + (0 if name == "opt-350m" else 2)) * h,
    }
    if word != h:
        expected["embedding_proj"] = 2 * h * word
    assert summary["params_by_class"] == expected
    # The tied LM head is active. Positions and affine norms are not matmuls.
    active = params - expected["position_embedding"] - expected["norm"]
    assert summary["active_matmul_params"] == active
    inv = layers.from_config(name, config)
    assert inv.tied and inv.word_width == inv.head_width == word
    assert inv.layers[0].kv_heads == config["num_attention_heads"]
    assert len(inv.layers[0].lora) == 6
    assert inv.layers[0].lora[-2:] == ((h, 4 * h, "col"), (4 * h, h, "row"))
    totals = bounds.totals(inv)
    assert totals.weight_params == params
    assert totals.active_matmul_params == active
    assert totals.dense_read_params == params - expected["position_embedding"]
    assert config == json.loads(path.read_bytes())


def test_opt_optional_fields(tmp_path: Path) -> None:
    c = json.loads(SMALL.read_bytes())
    c.update(num_hidden_layers=1, ffn_dim=2304, enable_bias=False, tie_word_embeddings=False)
    del c["do_layer_norm_before"]
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    s = model.from_hf_config(path).summary
    assert s == reference.summary(c)
    counts = s["params_by_class"]
    assert counts["norm"] == 6 * 1024
    assert counts["embedding"] == counts["lm_head"] == 50_272 * 512
    assert counts["mlp"] == 2 * 2304 * 1024
    assert counts["attn_qkv"] + counts["attn_out"] == 4 * 1024**2
    assert bounds.totals(layers.from_config("opt", c)).weight_params == s["total_params"]

    del c["word_embed_proj_dim"]
    c["_remove_final_layer_norm"] = True
    path.write_text(json.dumps(c), encoding="utf-8")
    s = model.from_hf_config(path).summary
    assert s == reference.summary(c)
    assert s["params_by_class"]["norm"] == 4 * 1024
    assert s["params_by_class"]["lm_head"] == 50_272 * 1024
    assert "embedding_proj" not in s["params_by_class"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("architectures", ["OPTForSequenceClassification"]),
        ("num_attention_heads", 15),
        ("num_key_value_heads", 8),
        ("ffn_dim", 0),
        ("intermediate_size", 2048),
        ("word_embed_proj_dim", True),
        ("word_embed_proj_dim", 0),
        ("max_position_embeddings", 2**32 - 2),
        ("max_position_embeddings", None),
        ("enable_bias", "false"),
        ("do_layer_norm_before", 1),
        ("_remove_final_layer_norm", []),
        ("layer_norm_elementwise_affine", False),
        ("mlp_bias", False),
        ("lm_head_bias", True),
        ("quantization_config", {"bits": 4}),
    ],
)
def test_invalid_opt(tmp_path: Path, field: str, value: object) -> None:
    c = json.loads(SMALL.read_bytes())
    c[field] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError):
        model.from_hf_config(path)
    with pytest.raises(ValueError):
        reference.summary(c)
    with pytest.raises(ValueError):
        layers.from_config("opt", c)


@pytest.mark.parametrize(("tp", "pp"), [(1, 1), (4, 1), (2, 2)])
def test_opt_positions_are_replicated_lookups(tmp_path: Path, tp: int, pp: int) -> None:
    c = json.loads(SMALL.read_bytes())
    path = tmp_path / "config.json"
    plan = Plan(tp=tp, pp=pp, weight_format="fp16", kv_format="fp16")
    state = State(contexts=np.array([9.0, 77.0, 133.0]))
    used, cycles = [], []
    for rows in (2048, 4096):
        c["max_position_embeddings"] = rows
        path.write_text(json.dumps(c), encoding="utf-8")
        inv = layers.from_config("opt", c)
        cm = CostModel(inv, machine.load(GPU))
        terms = layer_terms(cm, inv.layers[0], plan, state)
        assert terms.stored["weights"] - terms.read["weights"] == (rows + 2) * 1024 * 2
        ref = cm.step(plan, state)
        rust = json.loads(
            _core.CostModel(str(path), str(GPU)).step(plan.to_json(), state.to_json())
        )
        assert ref.feasible and rust["feasible"]
        assert rust["capacity_used"] == pytest.approx(ref.capacity_used, rel=1e-9, abs=0)
        assert rust["stage_times"] == pytest.approx(ref.stage_times, rel=1e-9, abs=0)
        used.append(rust["capacity_used"]["hbm"])
        cycles.append(rust["cycle"])
    # Adding rows to the first stage costs capacity on each rank, never a full-table read.
    assert used[1] - used[0] == 2048 * 1024 * 2
    assert cycles[1] == cycles[0]


@pytest.mark.parametrize(
    ("name", "observed"),
    [("opt-13b", (152.6, 296.3)), ("opt-30b", (343.0, 659.9))],
)
def test_opt_published_prefill(name: str, observed: tuple[float, float]) -> None:
    """SmoothQuant Table 10, PyTorch FP16. See models/README.md for the timing boundary."""
    path = ROOT / "models" / name / "config.json"
    native = _core.CostModel(str(path), str(GPU))
    inv = layers.from_config(name, json.loads(path.read_bytes()))
    cm = CostModel(inv, machine.load(GPU))
    plan = Plan(weight_format="fp16", act_format="fp16", compute_format="fp16", kv_format="fp16")
    batch = 4
    for length, ms in zip((256, 512), observed, strict=True):
        state = State(contexts=np.array([]), prefill_tokens=batch * length, source_engine="pytorch")
        ref = cm.sampled_step(plan, state, batch)
        rust = json.loads(native.sampled_step(plan.to_json(), state.to_json(), batch))
        assert ref.feasible and rust["feasible"]
        assert rust["cycle"] == pytest.approx(ref.cycle, rel=1e-9, abs=0)
        estimate = 1000 * rust["cycle"]
        # Necessary FP16 work at peak, excluding attention scores, biases and the LM head.
        flops = 2 * batch * length * len(inv.layers) * 12 * inv.hidden**2
        assert flops / 312e12 * 1000 <= min(ms, estimate)
        assert 0.5 < estimate / ms < 2.0  # Guard against a factor-of-two regression.
        print(
            f"{name} B=4 L={length} published {ms:g} ms, estimate {estimate:.3f} ms, "
            f"gap {estimate / ms - 1:+.2%}"
        )
