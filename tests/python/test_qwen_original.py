"""First-generation Qwen, including a generation-rate check on a single A100."""

import json
import math
from pathlib import Path

import pytest
from lamport import _core, model
from lamport.reference import layers
from lamport.reference import model as reference

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "models/qwen-7b-chat/config.json"


def test_qwen_tensor_shapes_and_bytes() -> None:
    c = json.loads(CONFIG.read_bytes())
    original = dict(c)
    spec = model.from_hf_config(CONFIG)
    assert spec.spec["source"]["model_type"] == "qwen"
    summary = spec.summary
    h, branch, vocab = 4096, 11008, 151936
    assert summary["params_by_class"] == {
        "embedding": h * vocab,
        "lm_head": h * vocab,
        "attn_qkv": 32 * (3 * h * h + 3 * h),
        "attn_out": 32 * h * h,
        "mlp": 32 * 3 * h * branch,
        "norm": (2 * 32 + 1) * h,
    }
    assert summary["total_params"] * 2 == 15_442_649_088
    assert reference.summary(c) == summary
    ref = layers.from_config("qwen-7b-chat", c)
    assert ("MLP intermediate", branch, False, False) in ref.tp_units
    targets = layers.lora_targets(c, "qwen", linear=False, moe=False, mlp=True)
    assert targets[-3:] == ((h, branch, "col"), (h, branch, "col"), (branch, h, "row"))
    assert c == original


def test_qwen_width_convention_is_local(tmp_path: Path) -> None:
    # Same raw width, different meaning. Make the two vocabularies explicitly untied.
    c = dict(
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=3,
        kv_channels=16,
        intermediate_size=80,
        vocab_size=128,
        tie_word_embeddings=False,
    )
    path = tmp_path / "config.json"
    for family, width in (("qwen", 40), ("qwen2", 80)):
        cfg = dict(c, model_type=family)
        path.write_text(json.dumps(cfg), encoding="utf-8")
        got = model.from_hf_config(path).summary
        assert got == reference.summary(cfg)
        assert got["params_by_class"]["mlp"] == 2 * 3 * 48 * width


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("architectures", ["OtherModel"]),
        ("visual", {}),
        ("audio", {}),
        ("quantization_config", {"bits": 4}),
        ("no_bias", False),
        ("qkv_bias", False),
        ("tie_word_embeddings", True),
        ("kv_channels", None),
        ("kv_channels", True),
        ("kv_channels", 64),
        ("head_dim", 64),
        ("num_key_value_heads", 8),
        ("intermediate_size", 22017),
        ("mlp_bias", True),
        ("num_experts", 4),
        ("layer_types", []),
        ("use_cache_quantization", True),
    ],
)
def test_qwen_incompatible_variants(tmp_path: Path, key: str, value: object) -> None:
    c = json.loads(CONFIG.read_bytes())
    c[key] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError):
        model.from_hf_config(path)
    with pytest.raises(ValueError):
        reference.summary(c)
    with pytest.raises(ValueError):
        layers.from_config("qwen", c)


def test_qwen_generation_rate_check() -> None:
    """Compare whole generations to both BF16 FlashAttention 2 entries in the model card.

    One prompt token is documented at 8192 and assumed at 2048. See models/README.md.
    https://huggingface.co/Qwen/Qwen-7B-Chat/blob/93a65d34827a3cc269b727e67004743b723e2f83/README.md#L186-L200
    """
    cm = _core.CostModel(str(CONFIG), str(ROOT / "machines/a100x8-nvlink.yaml"))
    plan = json.dumps({"tp": 1, "pp": 1, "dp": 1, "weight_format": "bf16", "kv_format": "bf16"})
    rates = {2048: 40.93, 8192: 36.14}
    first = json.loads(cm.sampled_step(plan, json.dumps({"contexts": [], "prefill_tokens": 1}), 1))
    assert first["feasible"] and 0 < first["cycle"] < math.inf
    # A conditional floor for one pass over the dense matrices and LM head per
    # decode step at peak HBM bandwidth. Exclude the input lookup, biases and norms.
    weights = 32 * (4 * 4096**2 + 3 * 4096 * 11008) + 4096 * 151936
    stream = 2 * weights / 2039e9
    decode = 0.0
    print("new_tokens  published_ms/token  estimate_ms/token  decode_ms/step  signed_gap")
    for context in range(2, max(rates) + 1):
        step = json.loads(cm.step(plan, json.dumps({"contexts": [context]})))
        assert step["feasible"] and 0 < step["cycle"] < math.inf
        decode += step["cycle"]
        if context in rates:
            n = context  # One prefill produces token 1, then n - 1 decode steps.
            predicted = first["cycle"] + decode
            observed = n / rates[n]
            assert (n - 1) * stream <= min(observed, decode)
            print(
                f"{n:10} {1000 / rates[n]:19.4f} {1000 * predicted / n:18.4f} "
                f"{1000 * decode / (n - 1):15.4f} {predicted / observed - 1:+11.2%}"
            )
