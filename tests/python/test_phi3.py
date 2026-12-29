"""Phi-3 family (`phi3`): exact checkpoint counts and a published-latency check.

Configs are pinned in ``models/README.md``. Each checkpoint index stores BF16 weights, so the
exact parameter count is its ``total_size`` divided by two:

- microsoft/phi-4 at 2db69c1c3e91a05d2c64a3185acfbaf36f744e25: 29,319,014,400 bytes
- microsoft/Phi-4-mini-instruct at cfbefacb99257ffa30c83adab238a50856ac3083: 7,672,043,520
- microsoft/Phi-3-mini-4k-instruct at f39ac1d28e925b323eae81227eaba4464caced4e: 7,642,159,104
- microsoft/Phi-3-medium-4k-instruct at 48d87cd5e0523b430d77e93becd3655cd6897230:
  27,920,476,160
- microsoft/Phi-3.5-mini-instruct at 2fe192450127e6a83f7441aef6e3ca586c338b77: 7,642,159,104
  (Phi-3-mini-4k's shapes; a 262,144-token window and longrope scaling instead)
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
    ("phi-3-medium-4k-instruct", 27_920_476_160, False, 2047, 40 * 2 * 10 * 128),
    ("phi-3.5-mini-instruct", 7_642_159_104, False, 262_144, 32 * 2 * 32 * 96),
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


@pytest.mark.parametrize("name", [c[0] for c in CHECKPOINTS])
def test_phi3_legality(name: str) -> None:
    doc = legal.legality(str(ROOT / "models" / name / "config.json"), ["vllm", "sglang"], 8)
    for engine in ("vllm", "sglang"):
        splits = {
            (s["split"]["tp"], s["split"]["dp"], s["split"]["pp"]): s
            for s in doc["engines"][engine]["splits"]
        }
        assert splits[(1, 8, 1)]["refusals"] == [], (name, engine)
        # Phi-4 and Phi-3-medium have 10 KV heads, which neither divide nor are divided
        # by tp=8, so both engines refuse that split; the other checkpoints accept it.
        refusals = splits[(8, 1, 1)]["refusals"]
        if config(name)["num_key_value_heads"] == 10:
            assert [r["rule"] for r in refusals] == ["kv_heads"], (name, engine, refusals)
        else:
            assert refusals == [], (name, engine)


def _generation_seconds(cm: Any, batch: int, prompt: int, output: int = 256) -> float:
    """One prefill of ``batch`` prompts, then ``output - 1`` decode steps at their contexts."""
    plan = json.dumps({"tp": 1, "weight_format": "bf16", "kv_format": "bf16"})
    first = json.loads(
        cm.sampled_step(plan, json.dumps({"contexts": [], "prefill_tokens": batch * prompt}), batch)
    )
    assert first["feasible"]
    decode = 0.0
    for offset in range(1, output):
        step = json.loads(cm.step(plan, json.dumps({"contexts": [prompt + offset] * batch})))
        assert step["feasible"]
        decode += step["cycle"]
    return float(first["cycle"]) + decode


def test_phi4_mini_published_latency() -> None:
    """torchao's serving tutorial: unquantized Phi-4-mini-instruct in vLLM on an H100,
    ``vllm bench latency --input-len 256 --output-len 256`` took 1.64 s at batch 1 and
    3.1 s at batch 128 (the FP8 rows, 1.41 s / 2.72 s, are not the comparison).
    https://docs.pytorch.org/ao/0.15/serving.html

    Both points are estimated uncalibrated and with Lamport's shipped public H100 vLLM
    calibration, which was fitted on other models (no Phi point is in its corpus), so
    nothing here is fitted to the published numbers. The tutorial does not state the vLLM
    or driver version, so this is a scale check, not an accuracy claim: the calibrated
    estimate still sits 37% (batch 1) and 20% (batch 128) below the published latency."""
    from lamport import _core  # noqa: PLC0415

    path = ROOT / "models/phi-4-mini-instruct/config.json"
    machine_path = str(ROOT / "machines/h100x8-nvlink.yaml")
    calib = str(ROOT / "calibrations/public/h100x8-nvlink.vllm.calib.yaml")
    models = {
        "uncalibrated": _core.CostModel(str(path), machine_path),
        "calibrated": _core.CostModel(str(path), machine_path, "{}", calib),
    }
    # One full BF16 matrix stream per post-first token at the H100's peak HBM bandwidth.
    stream = 2 * model.from_hf_config(path).summary["active_matmul_params"] / 3.35e12
    for batch, observed in ((1, 1.64), (128, 3.1)):
        estimates = {k: _generation_seconds(cm, batch, 256) for k, cm in models.items()}
        floor = 255 * stream
        print(
            f"Phi-4-mini H100 batch={batch} in=256 out=256: floor={floor:.3f}s "
            + " ".join(f"{k}={v:.3f}s gap={v / observed - 1:+.1%}" for k, v in estimates.items())
            + f" published={observed:.2f}s"
        )
        assert floor <= observed
        # The shipped calibration must move the estimate towards the measurement without
        # overshooting it; both stay the same order of magnitude.
        assert estimates["uncalibrated"] < estimates["calibrated"] < observed
        assert observed / 4 < estimates["uncalibrated"]


# Microsoft's ONNX Runtime FP16 CUDA table for Phi-3-mini-4k-instruct on one A100 80 GB
# (Standard_ND96amsr_A100_v4): average throughput of the first 256 tokens generated.
# https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-onnx/blob/
# 5f5f794c1c23c9d5ee142af85df02a6cc52d6945/README.md#cuda
# (batch, prompt, tokens/s); the 4,096-prompt rows are omitted because generation would
# run past the model's 4,096-token context.
ONNX_PHI3_MINI_A100 = [
    (1, 16, 124.74), (1, 64, 123.38), (1, 256, 116.17), (1, 1024, 103.27),
    (1, 2048, 92.11),
    (4, 16, 507.16), (4, 64, 492.15), (4, 256, 446.25), (4, 1024, 338.82),
    (4, 2048, 262.85),
    (16, 16, 1648.33), (16, 64, 1533.04), (16, 256, 1206.64), (16, 1024, 672.45),
    (16, 2048, 437.28),
]  # fmt: skip


def test_phi3_mini_onnx_published_latency() -> None:
    """The implied duration is ``batch * 256 / tokens-per-second``; it does not separate
    prefill from decode, so the estimate is one prefill plus 255 decode steps. Lamport's
    uncalibrated single-device estimate (BF16 shapes for the FP16 checkpoint, one device
    from ``a100x8-nvlink``) is short at every point, by 43-59%: the table's engine
    overhead is not in the datasheet model, and nothing is fitted to close the gap."""
    from lamport import _core  # noqa: PLC0415

    cm = _core.CostModel(
        str(ROOT / "models/phi-3-mini-4k-instruct/config.json"),
        str(ROOT / "machines/a100x8-nvlink.yaml"),
    )
    by_batch: dict[int, list[float]] = {}
    for batch, prompt, tps in ONNX_PHI3_MINI_A100:
        observed = batch * 256 / tps
        estimate = _generation_seconds(cm, batch, prompt)
        print(
            f"Phi-3-mini A100 batch={batch} prompt={prompt}: model={estimate:.3f}s "
            f"published={observed:.3f}s gap={estimate / observed - 1:+.1%}"
        )
        assert observed / 4 < estimate < observed
        by_batch.setdefault(batch, []).append(estimate)
    # Longer prompts cost more at every batch size, in the model as in the table.
    for estimates in by_batch.values():
        assert estimates == sorted(estimates)


@pytest.mark.parametrize("tp", [1, 2])
def test_phi3_window_boundary_parity(tp: int) -> None:
    """Rust and the NumPy reference agree across Phi-3-mini's 2,047-token window edge,
    where the attention span stops growing with context."""
    import numpy as np  # noqa: PLC0415
    from lamport import _core  # noqa: PLC0415
    from lamport.reference import layers  # noqa: PLC0415
    from lamport.reference import machine as ref_machine  # noqa: PLC0415
    from lamport.reference.costmodel import CostModel, Plan, State  # noqa: PLC0415

    name = "phi-3-mini-4k-instruct"
    path = ROOT / "models" / name / "config.json"
    machine_path = ROOT / "machines/h100x8-nvlink.yaml"
    ref = CostModel(layers.from_config(name, config(name)), ref_machine.load(machine_path))
    rust = _core.CostModel(str(path), str(machine_path))
    plan = {"tp": tp, "weight_format": "bf16", "kv_format": "bf16"}
    cycles = []
    for ctx in (2046, 2047, 2048, 3072):
        want = ref.step(Plan(**plan), State(contexts=np.array([float(ctx)])))  # type: ignore[arg-type]
        got = json.loads(rust.step(json.dumps(plan), json.dumps({"contexts": [ctx]})))
        assert want.feasible and got["feasible"]
        assert got["cycle"] == pytest.approx(want.cycle, rel=1e-9, abs=0)
        cycles.append(got["cycle"])
    # Past the window the span is capped, so a longer context costs no more attention.
    assert cycles[0] <= cycles[1]
    assert cycles[2] == pytest.approx(cycles[3], rel=1e-9, abs=0)
