"""BLOOM checkpoints and a fixed-work comparison with eight A100s."""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core, model
from lamport.reference import layers, machine
from lamport.reference import model as reference
from lamport.reference.costmodel import CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "models/bloom-176b/config.json"
GPU = ROOT / "machines/a100x8-nvlink.yaml"


@pytest.mark.parametrize(
    ("name", "h", "n", "heads", "elements"),
    [
        ("bloom-560m", 1024, 24, 16, 559_214_592),
        ("bloom-7b1", 4096, 30, 32, 7_069_016_064),
        ("bloom-176b", 14336, 70, 112, 176_247_271_424),
    ],
)
def test_bloom_checkpoints(name: str, h: int, n: int, heads: int, elements: int) -> None:
    path = ROOT / "models" / name / "config.json"
    config = json.loads(path.read_bytes())
    vocab = 250_880
    spec = model.from_hf_config(path)
    assert spec.spec["source"]["model_type"] == "bloom"
    assert spec.summary["total_params"] == elements
    assert spec.summary["kv_elements_per_token"] == n * 2 * h
    assert spec.summary["params_by_class"] == {
        "embedding": h * vocab,
        "attn_qkv": n * (3 * h * h + 3 * h),
        "attn_out": n * (h * h + h),
        "norm": 4 * (n + 1) * h,
        "mlp": n * (8 * h * h + 5 * h),
    }
    assert reference.summary(config) == spec.summary
    inventory = layers.from_config(name, config)
    assert inventory.tied and len(inventory.layers) == n
    block = inventory.layers[0]
    assert block.kv_heads == heads
    assert [t.params for t in block.tensors if t.cls == "norm"] == [4 * h]
    assert len(block.lora) == 6
    assert block.lora[-2:] == ((h, 4 * h, "col"), (4 * h, h, "row"))
    assert config == json.loads(path.read_bytes())


def test_bloom_aliases_and_separate_head(tmp_path: Path) -> None:
    c = json.loads(CONFIG.read_bytes())
    c["hidden_size"] = c.pop("n_embed")
    c["num_hidden_layers"] = c.pop("n_layer")
    c["n_head"] = c["num_attention_heads"]
    c["tie_word_embeddings"] = False
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    s = model.from_hf_config(path).summary
    shared = model.from_hf_config(CONFIG).summary
    assert s == reference.summary(c)
    assert s["total_params"] - shared["total_params"] == 250_880 * 14_336
    assert s["active_matmul_params"] == shared["active_matmul_params"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("n_layer", 0),
        ("n_layer", True),
        ("n_head", 111),
        ("hidden_size", 1024),
        ("num_hidden_layers", 35),
        ("num_attention_heads", 113),
        ("num_key_value_heads", 8),
        ("head_dim", 64),
        ("n_inner", 28_672),
        ("intermediate_size", 28_672),
        ("architectures", ["BloomForSequenceClassification"]),
        ("qkv_bias", False),
        ("attention_bias", False),
        ("mlp_bias", False),
        ("layer_types", []),
        ("sliding_window", 32),
        ("quantization_config", {"bits": 4}),
        ("n_embed", 1_073_741_872),
    ],
)
def test_bloom_bad_dimensions_and_variants(tmp_path: Path, key: str, value: object) -> None:
    c = json.loads(CONFIG.read_bytes())
    c[key] = value
    path = tmp_path / "config.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    with pytest.raises(ValueError):
        model.from_hf_config(path)
    with pytest.raises(ValueError):
        reference.summary(c)
    with pytest.raises(ValueError):
        layers.from_config("bloom", c)


def test_bloom_sharded_decode() -> None:
    """Compare independent inventories with LoRA on the ungated MLP."""
    path = ROOT / "models/bloom-7b1/config.json"
    cfg = json.loads(path.read_bytes())
    cm = CostModel(layers.from_config("bloom-7b1", cfg), machine.load(GPU))
    opts: dict[str, Any] = {
        "tp": 4,
        "weight_format": "fp16",
        "kv_format": "fp16",
        "lora": {"adapters": 3, "rank": 16},
    }
    contexts = [19, 129, 521]
    ref = cm.step(Plan(**opts), State(contexts=np.array(contexts)))
    rust = json.loads(
        _core.CostModel(str(path), str(GPU)).step(
            json.dumps(opts), json.dumps({"contexts": contexts})
        )
    )
    assert ref.feasible and rust["feasible"]
    assert rust["cycle"] == pytest.approx(ref.cycle, rel=1e-9, abs=0)
    assert rust["stage_times"] == pytest.approx(ref.stage_times, rel=1e-9, abs=0)
    assert rust["capacity_used"] == pytest.approx(ref.capacity_used, rel=1e-9, abs=0)


def test_bloom_published_generation_times() -> None:
    """One prefill and 99 decode steps. Compare all non-OOM ds-inference FP16 runs.

    https://huggingface.co/blog/bloom-inference-pytorch-scripts
    The table divides elapsed time by all generated tokens across the batch.
    The prompts pad to 7 tokens for batch one, 9 for every larger batch.
    See models/README.md for the timing boundary and tokenizer revision.
    """
    cm = _core.CostModel(str(CONFIG), str(GPU))
    plan = json.dumps({"tp": 8, "pp": 1, "dp": 1, "weight_format": "fp16", "kv_format": "fp16"})
    # One dense pass at peak HBM bandwidth, excluding biases, normalization and KV.
    matrices = 70 * 12 * 14_336**2 + 250_880 * 14_336
    floor_s = 2 * matrices / (8 * 2039e9)
    published = {1: 44.02, 8: 5.70, 16: 3.01, 32: 1.68, 64: 1.00, 128: 0.69}
    print("batch   observed_ms/token   model_ms/token   observed_ms/round   model_ms/round   gap")
    for batch, ms in published.items():
        prompt = 7 if batch == 1 else 9
        prefill = json.dumps({"contexts": [], "prefill_tokens": prompt * batch})
        first = json.loads(cm.sampled_step(plan, prefill, batch))
        assert first["feasible"] and 0 < first["cycle"] < math.inf
        elapsed = first["cycle"]
        for i in range(1, 100):
            state = json.dumps({"contexts": [prompt + i] * batch})
            step = json.loads(cm.step(plan, state))
            assert step["feasible"] and floor_s <= step["cycle"] < math.inf
            elapsed += step["cycle"]
        observed = 100 * batch * ms / 1000
        assert observed >= 99 * floor_s
        estimate_ms = 1000 * elapsed / (100 * batch)
        print(
            f"{batch:5} {ms:19.2f} {estimate_ms:16.3f} {batch * ms:19.2f} "
            f"{batch * estimate_ms:16.3f} {elapsed / observed - 1:+7.2%}"
        )
