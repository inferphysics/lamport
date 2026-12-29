"""Phi-3 family (`phi3`): exact checkpoint counts and a published-latency check.

Configs are pinned in ``models/README.md``. Each checkpoint index stores BF16 weights, so the
exact parameter count is its ``total_size`` divided by two:

- microsoft/phi-4 at 2db69c1c3e91a05d2c64a3185acfbaf36f744e25: 29,319,014,400 bytes
- microsoft/Phi-4-mini-instruct at cfbefacb99257ffa30c83adab238a50856ac3083: 7,672,043,520
- microsoft/Phi-3-mini-4k-instruct at f39ac1d28e925b323eae81227eaba4464caced4e: 7,642,159,104
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from lamport import frameworks, legal, machine, model
from lamport.reference import model as ref_model
from lamport.reference.layers import spans

ROOT = Path(__file__).resolve().parents[2]

# name, checkpoint total_size (bytes), tied, window, KV elements per token
CHECKPOINTS = [
    ("phi-4", 29_319_014_400, False, None, 40 * 2 * 10 * 128),
    ("phi-4-mini-instruct", 7_672_043_520, True, 262_144, 32 * 2 * 8 * 128),
    ("phi-3-mini-4k-instruct", 7_642_159_104, False, 2047, 32 * 2 * 32 * 96),
]


def config(name: str) -> dict[str, Any]:
    path = ROOT / "models" / name / "config.json"
    parsed: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return parsed


@pytest.mark.parametrize(("name", "total_size", "tied", "window", "kv"), CHECKPOINTS)
def test_phi3_exact_checkpoint_count(
    name: str, total_size: int, tied: bool, window: int | None, kv: int
) -> None:
    path = ROOT / "models" / name / "config.json"
    rust = model.from_hf_config(path)
    ref = ref_model.summary(config(name))
    assert rust.summary == ref
    assert rust.summary["total_params"] == total_size // 2
    assert rust.summary["kv_elements_per_token"] == kv
    assert rust.spec["tied_embeddings"] is tied
    layers = config(name)["num_hidden_layers"]
    assert spans(config(name), "phi3") == [(window, None)] * layers
    assert [g.get("window") for g in rust.spec["groups"]] == [window]


def test_phi3_partial_rotary_and_remote_code() -> None:
    base = config("phi-4-mini-instruct")
    plain = ref_model.summary(base)
    # partial_rotary_factor rotates part of each head; shapes and KV are unchanged.
    for factor in (0.5, 1.0):
        changed = dict(base, partial_rotary_factor=factor)
        assert ref_model.summary(changed) == plain
    # The pinned auto_map names the standard Phi-3 classes and is read as data, never run.
    assert base["auto_map"]["AutoModelForCausalLM"] == "modeling_phi3.Phi3ForCausalLM"
    for bad in (
        {"auto_map": {"AutoModelForCausalLM": "evil.Model"}},
        {"auto_map": {"AutoConfig": "configuration_phi3.Phi3Config", "AutoModel": "x.Y"}},
        {"attention_bias": True},
        {"mlp_bias": True},
        {"lm_head_bias": True},
        {"hidden_act": "gelu"},
        {"partial_rotary_factor": 1.5},
        {"full_attn_mod": 4},
        {"architectures": ["SomethingElseForCausalLM"]},
    ):
        changed = copy.deepcopy(base)
        changed.update(bad)
        with pytest.raises(ValueError):
            ref_model.summary(changed)


def test_phi3_frameworks_export_uses_fused_names() -> None:
    spec = model.from_hf_config(ROOT / "models/phi-4-mini-instruct/config.json").spec
    mach = machine.load(ROOT / "machines/h100x8-nvlink.yaml").data
    plan = {
        "split": {
            "tp": 2,
            "dp": 1,
            "pp": 1,
            "expert_parallel": False,
            "stages": [{"layers": {"start": 0, "end": 32}, "devices": {"start": 0, "end": 2}}],
        },
        "placement": [],
        "lm_head": {},
        "embedding": {},
        "provenance": {"model": "phi-4-mini-instruct"},
    }
    doc = frameworks.export(plan, spec, mach, "jax-shardy")
    names = {p["name"] for p in doc["params"]}
    assert "model.layers.{i}.self_attn.qkv_proj.weight" in names
    assert "model.layers.{i}.self_attn.o_proj.weight" in names
    assert "model.layers.{i}.mlp.gate_up_proj.weight" in names
    assert "model.layers.{i}.mlp.down_proj.weight" in names
    assert not any("q_proj" in n or "gate_proj" in n for n in names)
    assert any("qkv_proj is replicated" in note for note in doc["notes"])
    assert any("gate_up_proj is replicated" in note for note in doc["notes"])


def test_phi3_legality() -> None:
    doc = legal.legality(
        str(ROOT / "models/phi-4-mini-instruct/config.json"), ["vllm", "sglang"], 8
    )
    for engine in ("vllm", "sglang"):
        splits = {
            (s["split"]["tp"], s["split"]["dp"], s["split"]["pp"]): s
            for s in doc["engines"][engine]["splits"]
        }
        assert splits[(1, 8, 1)]["refusals"] == []
        assert splits[(8, 1, 1)]["refusals"] == []


def test_phi4_mini_published_latency() -> None:
    """torchao's serving tutorial: unquantized Phi-4-mini-instruct in vLLM on an H100,
    ``vllm bench latency --input-len 256 --output-len 256 --batch-size 1`` took 1.64 s
    (the FP8 row, 1.41 s, is not the comparison). https://docs.pytorch.org/ao/0.15/serving.html

    Lamport's uncalibrated single-device BF16 estimate is printed with its signed gap; nothing
    is fitted to the published number. The tutorial does not state the vLLM or driver version,
    so this is a scale check, not an accuracy claim."""
    from lamport import _core  # noqa: PLC0415

    path = ROOT / "models/phi-4-mini-instruct/config.json"
    cm = _core.CostModel(str(path), str(ROOT / "machines/h100x8-nvlink.yaml"))
    plan = json.dumps({"tp": 1, "weight_format": "bf16", "kv_format": "bf16"})
    prompt, output, observed = 256, 256, 1.64
    first = json.loads(
        cm.sampled_step(plan, json.dumps({"contexts": [], "prefill_tokens": prompt}), 1)
    )
    assert first["feasible"]
    decode = 0.0
    for offset in range(1, output):
        step = json.loads(cm.step(plan, json.dumps({"contexts": [prompt + offset]})))
        assert step["feasible"]
        decode += step["cycle"]
    estimate = first["cycle"] + decode
    # One full BF16 matrix stream per post-first token at the H100's peak HBM bandwidth.
    stream = 2 * model.from_hf_config(path).summary["active_matmul_params"] / 3.35e12
    floor = (output - 1) * stream
    print(
        f"Phi-4-mini H100 batch=1 in={prompt} out={output}: floor={floor:.3f}s "
        f"model={estimate:.3f}s published={observed:.2f}s gap={estimate / observed - 1:+.1%}"
    )
    assert 0 < floor <= decode < estimate
    assert floor <= observed
    assert observed / 4 < estimate < observed * 2
