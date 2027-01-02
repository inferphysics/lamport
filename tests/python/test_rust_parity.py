"""Randomised parity: the Rust cost model (``lamport._core.step``) equals the NumPy reference on
generated plans and states, beyond the fixed golden vectors (cost-model.md §13)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import _core
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
MODELS = [
    "llama-3.1-8b", "llama-3.1-70b", "qwen3-30b-a3b", "deepseek-v3", "mistral-7b-v0.1",
    "ministral-3-14b", "ministral-3-3b", "devstral-2-123b",
    "gpt-oss-20b", "deepseek-v3.2", "llama-4-scout", "qwen3-next-80b-a3b", "qwen3.5-27b",
    "qwen3.5-35b-a3b", "gemma-2-9b", "gemma-3-4b", "gemma-4-31b", "gemma-4-26b-a4b",
    "nemotron-nano-9b-v2", "glm-4.5", "glm-4.5-air", "glm-4.7-flash",
    "nemotron-3-nano-30b-a3b", "kimi-linear-48b-a3b-instruct",
    "nemotron-3-nano-30b-a3b", "deepseek-v4-flash", "deepseek-v4-pro",
    "olmo-2-0425-1b-instruct", "olmo-2-0325-32b-instruct", "minimax-m2", "minimax-m2.5",
    "phi-3-mini-4k-instruct", "phi-4-mini-instruct", "gpt2",
]  # fmt: skip
MACHINES = sorted(p.stem for p in (ROOT / "machines").glob("*.yaml"))
N_CASES = 150
EK = {
    "qwen3-30b-a3b": (128, 8),
    "deepseek-v3": (256, 8),
    "gpt-oss-20b": (32, 4),
    "deepseek-v3.2": (256, 8),
    "llama-4-scout": (16, 1),
    "gemma-4-26b-a4b": (128, 8),
    "qwen3-next-80b-a3b": (512, 10),
    "qwen3.5-35b-a3b": (256, 8),
    "glm-4.5": (160, 8),
    "glm-4.5-air": (128, 8),
    "glm-4.7-flash": (64, 4),
    "kimi-linear-48b-a3b-instruct": (256, 8),
    "deepseek-v4-flash": (256, 6),
    "deepseek-v4-pro": (384, 6),
    "minimax-m2": (256, 8),
    "minimax-m2.5": (256, 8),
}


def _divisors(n: int) -> list[int]:
    return [d for d in range(1, n + 1) if n % d == 0]


def _fractions(rng: np.random.Generator, tiers: list[str]) -> dict[str, float]:
    k = int(rng.integers(1, len(tiers) + 1))
    chosen = list(rng.choice(tiers, size=k, replace=False))
    w = rng.dirichlet(np.ones(k))
    return {str(t): float(x) for t, x in zip(chosen, w, strict=True)}


def _case(rng: np.random.Generator) -> dict[str, Any]:
    model = str(rng.choice(MODELS))
    machine = str(rng.choice(MACHINES))
    m = ref_machine.load(ROOT / "machines" / f"{machine}.yaml")
    cfg = json.loads((ROOT / "models" / model / "config.json").read_text(encoding="utf-8"))
    moe = model in EK
    n = int(rng.choice(_divisors(m["device_count"])))
    tp = int(rng.choice(_divisors(n)))
    rest = n // tp
    dp = int(rng.choice(_divisors(rest))) if moe else 1
    pp = rest // dp
    tiers = [t["name"] for t in m["device"]["tiers"]]
    fmts = sorted(m["device"]["compute"]["peak_flops_per_s"])
    plan: dict[str, Any] = {
        "tp": tp, "dp": dp, "pp": pp,
        "expert_parallel": bool(moe and rng.random() < 0.5),
        "weight_format": str(rng.choice(fmts)),
        "kv_format": str(rng.choice(["bf16", "fp8"])),
        "groups_in_flight": int(rng.choice([g for g in (1, 2, 4) if g <= pp])),
        "default_placement": _fractions(rng, tiers),
        "placement": {"kv": _fractions(rng, tiers), "lm_head": _fractions(rng, tiers)},
    }  # fmt: skip
    if rng.random() < 0.3:
        plan["state_format"] = str(rng.choice(["bf16", "fp32"]))
    if rng.random() < 0.3:
        plan["lora"] = {"adapters": int(rng.integers(1, 65)),
                        "rank": int(rng.choice([8, 16, 64, 256]))}  # fmt: skip
    if moe:
        plan["placement"]["expert"] = _fractions(rng, tiers)
        if rng.random() < 0.3:
            plan["expert_format"] = str(rng.choice(["mxfp4", "fp8", "bf16"]))
    if rng.random() < 0.3:
        tc = cfg.get("text_config", cfg)
        n_layers = tc["num_hidden_layers"] if "num_hidden_layers" in tc else tc["n_layer"]
        plan["layer_placement"] = {
            str(int(i)): {"mlp": _fractions(rng, tiers), "kv": _fractions(rng, tiers)}
            for i in rng.choice(n_layers, size=3, replace=False)
        }
    b = int(rng.integers(1, 65))
    state: dict[str, Any] = {"contexts": [float(x) for x in rng.integers(1, 65536, size=b)]}
    if rng.random() < 0.3:
        state["prefill_tokens"] = int(rng.integers(1, 4096))
        state["prefill_context"] = int(rng.integers(0, 32768))
    if "vision_config" in cfg and rng.random() < 0.6:
        state["prefill_images"] = float(rng.integers(1, 5))
    if model in ("deepseek-v3", "glm-4.5", "glm-4.5-air", "glm-4.7-flash",
                 "deepseek-v4-flash", "deepseek-v4-pro") and rng.random() < 0.5:  # fmt: skip
        state["spec_k"] = 1
        state["acceptance"] = [float(rng.uniform(0.5, 0.95))]
    if moe and rng.random() < 0.5:
        e, k = EK[model]
        w = 1.0 / np.arange(1, e + 1) ** rng.uniform(0.2, 1.4)
        p = np.minimum(k * w / w.sum(), 1.0)
        state["expert_popularity"] = [float(x) for x in p * k / p.sum()]
    return {"model": model, "machine": machine, "cfg": cfg, "plan": plan, "state": state,
            "hal": bool(rng.random() < 0.5)}  # fmt: skip


def _reference(c: dict[str, Any]) -> dict[str, Any] | str:
    cm = CostModel(
        layers.from_config(c["model"], c["cfg"]),
        ref_machine.load(c.get("machine_path") or ROOT / "machines" / f"{c['machine']}.yaml"),
    )
    p = dict(c["plan"])
    p["layer_placement"] = {int(k): v for k, v in p.get("layer_placement", {}).items()}
    s = dict(c["state"])
    pop = s.pop("expert_popularity", None)
    state = State(
        contexts=np.array(s.pop("contexts")),
        acceptance=tuple(s.pop("acceptance", ())),
        expert_popularity=np.array(pop) if pop is not None else None,
        **s,
    )
    try:
        r = cm.step(Plan(**p), state, hal=c["hal"])
    except ValueError as e:
        return f"error: {e}"
    return {
        "feasible": r.feasible, "realisable_engine": r.realisable_engine, "cycle": r.cycle,
        "tpot": r.tpot, "throughput": r.throughput, "t_draft": r.t_draft, "t_encoder": r.t_encoder,
        "stage_times": r.stage_times, "capacity_used": r.capacity_used,
        "layers": [(lc.t_read, lc.t_comp, lc.t_sync, lc.t_cold, lc.t_layer, lc.bottleneck)
                   for lc in r.layers],
    }  # fmt: skip


def _rust(c: dict[str, Any]) -> dict[str, Any] | str:
    try:
        out: dict[str, Any] = json.loads(
            _core.step(
                str(c.get("config_path") or ROOT / "models" / c["model"] / "config.json"),
                str(c.get("machine_path") or ROOT / "machines" / f"{c['machine']}.yaml"),
                json.dumps(c["plan"]),
                json.dumps(c["state"]),
                "{}",
                c["hal"],
            )
        )
    except ValueError as e:
        return f"error: {e}"
    keys = ("t_read", "t_comp", "t_sync", "t_cold", "t_layer", "bottleneck")
    out["layers"] = [tuple(lc[k] for k in keys) for lc in out["layers"]]
    return out


def _close(a: Any, b: Any, where: str) -> None:
    if isinstance(b, dict):
        for k in b:
            _close(a[k], b[k], f"{where}.{k}")
    elif isinstance(b, list | tuple):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _close(x, y, f"{where}[{i}]")
    elif isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-300), where
    else:
        assert a == b, where


@pytest.mark.parametrize("seed", range(N_CASES))
def test_rust_equals_reference(seed: int) -> None:
    c = _case(np.random.default_rng(1000 + seed))
    ref, rust = _reference(c), _rust(c)
    if isinstance(ref, str) or isinstance(rust, str):
        # Both must reject the same inputs (messages may differ).
        assert isinstance(ref, str) and isinstance(rust, str), (ref, rust)
        return
    _close(rust, ref, f"seed {seed}")


def test_granite_mixed_batch_parity() -> None:
    name = "granite-3.1-8b-instruct"
    path = ROOT / "models" / name / "config.json"
    case = {
        "model": name,
        "cfg": json.loads(path.read_text(encoding="utf-8")),
        "machine": "a100x8-nvlink",
        "plan": {"tp": 4, "weight_format": "bf16", "kv_format": "bf16"},
        "state": {"contexts": [127, 128, 129, 4096], "prefill_tokens": 256},
        "hal": False,
    }
    ref, rust = _reference(case), _rust(case)
    assert not isinstance(ref, str) and not isinstance(rust, str), (ref, rust)
    assert ref["feasible"]
    _close(rust, ref, name)


def _redundant_case(rng: np.random.Generator) -> dict[str, Any] | None:
    """An EP plan with redundant experts and skewed routing (balanced expert placement)."""
    model = str(rng.choice(["qwen3-30b-a3b", "deepseek-v3", "gpt-oss-20b"]))
    machine = str(rng.choice(["h100x8-nvlink", "sn40l-16", "corsair-2card-bridged"]))
    m = ref_machine.load(ROOT / "machines" / f"{machine}.yaml")
    cfg = json.loads((ROOT / "models" / model / "config.json").read_text(encoding="utf-8"))
    e, k = EK[model]
    n = m["device_count"]
    ep = int(rng.choice([d for d in _divisors(n) if d > 1 and e % d == 0]))
    tp = int(rng.choice(_divisors(ep)))
    tiers = [t["name"] for t in m["device"]["tiers"]]
    w = 1.0 / np.arange(1, e + 1) ** rng.uniform(0.0, 1.4)
    p = np.minimum(k * w / w.sum(), 1.0)
    rng.shuffle(p)
    plan: dict[str, Any] = {
        "tp": tp, "dp": ep // tp, "pp": n // ep, "expert_parallel": True,
        "weight_format": sorted(m["device"]["compute"]["peak_flops_per_s"])[0],
        "redundant_experts": int(ep * rng.integers(1, 4)),
        "default_placement": _fractions(rng, tiers),
    }  # fmt: skip
    b = int(rng.integers(1, 65))
    state = {
        "contexts": [float(x) for x in rng.integers(1, 32768, size=b)],
        "expert_popularity": [float(x) for x in p * k / p.sum()],
    }
    return {"model": model, "machine": machine, "cfg": cfg, "plan": plan, "state": state,
            "hal": bool(rng.random() < 0.5)}  # fmt: skip


@pytest.mark.parametrize("seed", range(40))
def test_redundant_experts_parity(seed: int) -> None:
    c = _redundant_case(np.random.default_rng(5000 + seed))
    assert c is not None
    ref, rust = _reference(c), _rust(c)
    if isinstance(ref, str) or isinstance(rust, str):
        assert isinstance(ref, str) and isinstance(rust, str), (ref, rust)
        return
    _close(rust, ref, "step")


ALTERNATING = {
    "model_type": "qwen2", "hidden_size": 2048, "vocab_size": 32000, "num_hidden_layers": 8,
    "num_attention_heads": 16, "num_key_value_heads": 4, "intermediate_size": 5632,
    "sliding_window": 1024, "layer_types": ["sliding_attention", "full_attention"] * 4,
}  # fmt: skip


@pytest.mark.parametrize("prefill_context", [0, 600, 1500])
@pytest.mark.parametrize("model", ["mistral-7b-v0.1", "alternating"])
def test_windowed_parity(tmp_path: Path, model: str, prefill_context: int) -> None:
    """Sliding windows: contexts and prefill chunks below, across and beyond the window (all
    three cases of the prefill integral), with mixed windowed/full layers."""
    if model == "alternating":
        cfg, path = ALTERNATING, tmp_path / "config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        scale = 1.0
    else:
        path = ROOT / "models" / model / "config.json"
        cfg = json.loads(path.read_text(encoding="utf-8"))
        scale = 4.0  # window 4096 vs 1024
    for machine, plan in [
        ("h100x8-nvlink", {"tp": 2, "pp": 2, "groups_in_flight": 2}),
        ("h100-host", {"default_placement": {"hbm": 0.7, "host": 0.3}}),
    ]:
        c = {
            "model": model, "machine": machine, "cfg": cfg, "plan": plan, "hal": False,
            "config_path": str(path),
            "state": {"contexts": [x * scale for x in (100.0, 900.0, 3000.0, 20000.0)],
                      "prefill_tokens": int(800 * scale),
                      "prefill_context": int(prefill_context * scale)},
        }  # fmt: skip
        ref, rust = _reference(c), _rust(c)
        assert not isinstance(ref, str) and not isinstance(rust, str), (ref, rust)
        _close(rust, ref, f"{model} {machine}")


@pytest.mark.parametrize("prefill_context", [0, 1500, 3000])
def test_sparse_attention_parity(prefill_context: int) -> None:
    """DeepSeek Sparse Attention: contexts below and above the 2,048-token top-k, prefill
    chunks inside, across and beyond it, MTP speculative decode, on a machine that fits."""
    path = ROOT / "models" / "deepseek-v3.2" / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    for plan in ({"tp": 16, "weight_format": "bf16"},
                 {"tp": 8, "pp": 2, "groups_in_flight": 2, "weight_format": "bf16"}):  # fmt: skip
        c = {
            "model": "deepseek-v3.2", "machine": "sn40l-16", "cfg": cfg, "plan": plan,
            "hal": False,
            "state": {"contexts": [100.0, 1900.0, 2500.0, 40000.0], "prefill_tokens": 1000,
                      "prefill_context": prefill_context, "spec_k": 1, "acceptance": [0.8]},
        }  # fmt: skip
        ref, rust = _reference(c), _rust(c)
        assert not isinstance(ref, str) and not isinstance(rust, str), (ref, rust)
        _close(rust, ref, f"dsa {plan}")


CHUNKED = {
    "model_type": "llama4_text", "hidden_size": 2048, "vocab_size": 32000,
    "num_hidden_layers": 8, "num_attention_heads": 16, "num_key_value_heads": 4,
    "head_dim": 128, "intermediate_size": 1024, "intermediate_size_mlp": 4096,
    "num_local_experts": 8, "num_experts_per_tok": 1, "interleave_moe_layer_step": 2,
    "attention_chunk_size": 1024,
}  # fmt: skip


@pytest.mark.parametrize("prefill_context", [0, 1000, 2048, 3500])
@pytest.mark.parametrize("model", ["llama-4-scout", "chunked"])
def test_chunked_attention_parity(tmp_path: Path, model: str, prefill_context: int) -> None:
    """Chunked attention (Llama 4): contexts inside a chunk, at and past chunk boundaries, and
    prefill chunks that start at, stay inside and span several chunks; global layers mixed in."""
    if model == "chunked":
        cfg, path = CHUNKED, tmp_path / "config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        scale, machine, plan = 1.0, "h100x8-nvlink", {"tp": 2, "pp": 2, "groups_in_flight": 2}
    else:
        path = ROOT / "models" / model / "config.json"
        cfg = json.loads(path.read_text(encoding="utf-8"))
        scale, machine, plan = 8.0, "h100x8-nvlink", {"tp": 4, "dp": 2, "expert_parallel": True}
    c = {
        "model": model, "machine": machine, "cfg": cfg, "plan": plan, "hal": False,
        "config_path": str(path),
        "state": {"contexts": [x * scale for x in (100.0, 1024.0, 1500.0, 2048.0, 9000.0)],
                  "prefill_tokens": int(2600 * scale),
                  "prefill_context": int(prefill_context * scale)},
    }  # fmt: skip
    ref, rust = _reference(c), _rust(c)
    assert not isinstance(ref, str) and not isinstance(rust, str), (ref, rust)
    _close(rust, ref, f"{model} {plan}")


HYBRID = {
    "model_type": "qwen3_next", "hidden_size": 1024, "vocab_size": 32000,
    "num_hidden_layers": 8, "num_attention_heads": 8, "num_key_value_heads": 2,
    "head_dim": 128, "intermediate_size": 2048, "num_experts": 16, "num_experts_per_tok": 2,
    "moe_intermediate_size": 256, "shared_expert_intermediate_size": 256,
    "decoder_sparse_step": 2, "full_attention_interval": 4, "linear_num_key_heads": 4,
    "linear_num_value_heads": 8, "linear_key_head_dim": 64, "linear_value_head_dim": 64,
    "linear_conv_kernel_dim": 4,
}  # fmt: skip


@pytest.mark.parametrize("state_format", [None, "fp32"])
@pytest.mark.parametrize("model", ["qwen3-next-80b-a3b", "hybrid"])
def test_recurrent_state_parity(tmp_path: Path, model: str, state_format: str | None) -> None:
    """Gated DeltaNet: per-request state read, written and stored with full-attention layers
    mixed in, dense and MoE layers, a prefill in progress, MTP speculative decode, TP, PP and
    DP splits, and the state format."""
    if model == "hybrid":
        cfg, path = HYBRID, tmp_path / "config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
    else:
        path = ROOT / "models" / model / "config.json"
        cfg = json.loads(path.read_text(encoding="utf-8"))
    for split in ({"tp": 4, "dp": 2, "expert_parallel": True}, {"tp": 2, "pp": 4,
                  "groups_in_flight": 2}, {"tp": 8}):  # fmt: skip
        plan = {**split, "state_format": state_format} if state_format else split
        c = {
            "model": model, "machine": "h100x8-nvlink", "cfg": cfg, "plan": plan, "hal": False,
            "config_path": str(path),
            "state": {"contexts": [100.0, 3000.0, 20000.0, 40000.0, 900.0],
                      "prefill_tokens": 2000, "prefill_context": 500, "spec_k": 1,
                      "acceptance": [0.7]},
        }  # fmt: skip
        ref, rust = _reference(c), _rust(c)
        assert not isinstance(ref, str) and not isinstance(rust, str), (ref, rust)
        _close(rust, ref, f"{model} {plan}")


@pytest.mark.parametrize("images", [0.0, 1.0, 3.0])
@pytest.mark.parametrize("machine", ["h100x8-nvlink", "corsair-2card-bridged"])
def test_vision_encoder_parity(images: float, machine: str) -> None:
    """Gemma 3 4B: encoder weights counted with the embedding, encoder time on the first stage."""
    cfg = json.loads((ROOT / "models" / "gemma-3-4b" / "config.json").read_text(encoding="utf-8"))
    tiers = [
        t["name"]
        for t in ref_machine.load(ROOT / "machines" / f"{machine}.yaml")["device"]["tiers"]
    ]
    c = {"model": "gemma-3-4b", "machine": machine, "cfg": cfg, "hal": True,
         "plan": {"tp": 2, "dp": 1, "pp": 2, "weight_format": "bf16", "kv_format": "bf16",
                  "default_placement": {tiers[-1]: 1.0}},
         "state": {"contexts": [4096.0] * 4, "prefill_tokens": 2048, "prefill_context": 0,
                   "prefill_images": images}}  # fmt: skip
    ref, rust = _reference(c), _rust(c)
    assert isinstance(ref, dict) and isinstance(rust, dict), (ref, rust)
    _close(rust, ref, "step")
    assert (ref["t_encoder"] > 0) == (images > 0)


@pytest.mark.parametrize("mixed", [False, True])
def test_qwen2_moe_parity(tmp_path: Path, mixed: bool) -> None:
    """Check the gated shared expert, including EP and a hybrid dense/sparse schedule."""
    name = "qwen2-57b-a14b-instruct"
    path = ROOT / "models" / name / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if mixed:
        cfg.update(
            decoder_sparse_step=2,
            mlp_only_layers=[1],
            qkv_bias=False,
            use_sliding_window=True,
            sliding_window=512,
            layer_types=["sliding_attention", "full_attention"] * 14,
        )
        path = tmp_path / "config.json"
        path.write_text(json.dumps(cfg), encoding="utf-8")
        layers_ = layers.from_config(name, cfg).layers
        assert [i for i, layer in enumerate(layers_) if layer.moe] == list(range(3, 28, 2))
    for plan in ({"tp": 2}, {"tp": 2, "dp": 2, "expert_parallel": True}):
        case = {
            "model": name,
            "machine": "a100x8-nvlink",
            "cfg": cfg,
            "plan": plan,
            "hal": False,
            "config_path": str(path),
            "state": {
                "contexts": [1.0, 6144.0, 30720.0],
                "prefill_tokens": 256,
                "prefill_context": 512,
            },
        }
        ref, rust = _reference(case), _rust(case)
        assert isinstance(ref, dict) and isinstance(rust, dict), (ref, rust)
        assert ref["feasible"] and rust["feasible"]
        _close(rust, ref, f"qwen2_moe mixed={mixed} {plan}")


@pytest.mark.parametrize("state_format", [None, "fp32"])
@pytest.mark.parametrize("model", ["qwen3.5-27b", "qwen3.5-35b-a3b", "qwen3.5-397b-a17b"])
def test_qwen35_parity(model: str, state_format: str | None) -> None:
    """Qwen3.5 dense (27B, dense MTP + LoRA on full-attention layers) and MoE (35B-A3B, 397B-A17B,
    MoE MTP + EP): Rust matches the NumPy reference to 1e-9 across TP/DP/PP and state formats."""
    path = ROOT / "models" / model / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    is_moe = "35b" in model or "397b" in model
    splits: list[dict[str, Any]] = (
        [{"tp": 8, "weight_format": "fp8"},
         {"tp": 4, "dp": 2, "expert_parallel": True, "weight_format": "fp8"}]
        if is_moe
        else [{"tp": 2, "pp": 2, "groups_in_flight": 2, "lora": {"adapters": 4, "rank": 16}},
              {"tp": 4}]
    )  # fmt: skip
    for split in splits:
        plan = {**split, "state_format": state_format} if state_format else split
        c = {
            "model": model, "machine": "h100x8-nvlink", "cfg": cfg, "plan": plan, "hal": False,
            "config_path": str(path),
            "state": {"contexts": [256.0, 4096.0, 16384.0], "prefill_tokens": 1024,
                      "prefill_context": 512, "spec_k": 1, "acceptance": [0.75]},
        }  # fmt: skip
        ref, rust = _reference(c), _rust(c)
        assert isinstance(ref, dict) and isinstance(rust, dict), (ref, rust)
        _close(rust, ref, f"{model} {plan}")


@pytest.mark.parametrize("model", ["gemma-4-31b", "gemma-4-26b-a4b", "gemma-4-12b"])
def test_gemma4_parity(model: str) -> None:
    """Gemma 4 (#136): sliding layers at head_dim 256 and full layers at global_head_dim 512 with
    their own KV heads, QK norm, and on 26B-A4B the dense MLP beside routed experts with the
    scaled router. Rust matches the NumPy reference to 1e-9 across TP, PP, EP and LoRA, with
    contexts on both sides of the 1,024-token window."""
    path = ROOT / "models" / model / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    splits: list[dict[str, Any]] = (
        [{"tp": 4, "weight_format": "fp8"},
         {"tp": 2, "dp": 4, "expert_parallel": True, "weight_format": "fp8"}]
        if "a4b" in model
        else [{"tp": 2, "pp": 2, "groups_in_flight": 2, "lora": {"adapters": 4, "rank": 16}},
              {"tp": 8}, {"tp": 4, "weight_format": "fp8"}]
    )  # fmt: skip
    for plan in splits:
        c = {
            "model": model, "machine": "h100x8-nvlink", "cfg": cfg, "plan": plan, "hal": False,
            "config_path": str(path),
            "state": {"contexts": [256.0, 4096.0, 65536.0], "prefill_tokens": 2048,
                      "prefill_context": 512},
        }  # fmt: skip
        ref, rust = _reference(c), _rust(c)
        assert isinstance(ref, dict) and isinstance(rust, dict), (ref, rust)
        _close(rust, ref, f"{model} {plan}")


def test_equal_read_limits_name_the_same_bottleneck(tmp_path: Path) -> None:
    """A path read by two tiers ties exactly with the shared node it passes (GB200's BlueField
    PCIe): the times are summed per tier on the path and once on the node, so they differ in the
    last bit. Rust and the reference must still name the same bottleneck (the path, found first)."""
    text = (ROOT / "machines" / "gb200-nvl72.yaml").read_text(encoding="utf-8")
    second = """    - name: nvme2
      kind: nvme
      path: pcie_storage
      capacity_bytes: 480GB
      uses: [scratch]
      source: {ref: "test: a second tier on the same path", confidence: assumed}
  compute:"""
    assert text.count("\n  compute:") == 1
    machine = tmp_path / "gb200-two-tiers.yaml"
    machine.write_text(text.replace("\n  compute:", "\n" + second, 1), encoding="utf-8")
    cfg = json.loads((ROOT / "models/llama-3.1-8b/config.json").read_text(encoding="utf-8"))
    rng = np.random.default_rng(7)
    named = set()
    for _ in range(40):
        w = float(rng.uniform(0.05, 0.95))
        b = int(rng.integers(1, 65))
        c: dict[str, Any] = {
            "model": "llama-3.1-8b", "machine": "gb200-nvl72", "machine_path": machine,
            "cfg": cfg, "hal": False,
            "plan": {"tp": 1, "dp": 1, "pp": 1, "weight_format": "bf16", "kv_format": "bf16",
                     "default_placement": {"nvme": w, "nvme2": 1.0 - w},
                     "placement": {"kv": {"hbm": 1.0}, "lm_head": {"hbm": 1.0}}},
            "state": {"contexts": [float(x) for x in rng.integers(1, 32768, size=b)]},
        }  # fmt: skip
        ref, rust = _reference(c), _rust(c)
        assert not isinstance(ref, str), ref
        assert not isinstance(rust, str), rust
        _close(rust, ref, "tie")
        named |= {lc[5] for lc in ref["layers"]}
    assert "read:pcie_storage" in named, named


@pytest.mark.parametrize(
    ("model", "fmt", "tp", "decodes", "prefill", "prompts"),
    [
        ("llama-3.1-70b", "fp8", 1, 8, 0, 0),
        ("llama-3.1-70b", "nvfp4", 2, 0, 8192, 1),
        ("llama-3.1-70b", "mxfp4", 4, 3, 1024, 2),
        ("gpt-oss-120b", "bf16", 2, 3, 4096, 1),
    ],
)
def test_sampled_step_parity(
    model: str, fmt: str, tp: int, decodes: int, prefill: int, prompts: int
) -> None:
    cfg = ROOT / "models" / model / "config.json"
    machine = ROOT / "machines" / "b200x8-nvlink.yaml"
    ref = CostModel(
        layers.from_config(model, json.loads(cfg.read_text(encoding="utf-8"))),
        ref_machine.load(machine),
    )
    plan = Plan(
        tp=tp,
        weight_format=fmt,
        expert_format="mxfp4" if model == "gpt-oss-120b" else None,
        default_placement={"hbm": 1.0},
    )
    state = State(contexts=np.full(decodes, 1024.0), prefill_tokens=prefill)
    expected = ref.sampled_step(plan, state, prompts)
    cm = _core.CostModel(str(cfg), str(machine))
    st = json.dumps({"contexts": state.contexts.tolist(), "prefill_tokens": prefill})
    got = json.loads(cm.sampled_step(plan.to_json(), st, prompts))
    assert got["feasible"] == expected.feasible
    _close(got["cycle"], expected.cycle, "sampled cycle")
    _close(got["capacity_used"], expected.capacity_used, "vocabulary tables")
    assert got["layers"] == json.loads(cm.step(plan.to_json(), st))["layers"]


@pytest.mark.parametrize("spec_k", [0, 1])
def test_ernie45_parity(spec_k: int) -> None:
    """ERNIE 4.5 MoE: a dense first layer, shared experts, EP, and the dense MTP drafter with no
    shared-head norm."""
    name = "ernie-4.5-21b-a3b"
    cfg = json.loads((ROOT / "models" / name / "config.json").read_text(encoding="utf-8"))
    ref_layers = layers.from_config(name, cfg)
    assert [i for i, layer in enumerate(ref_layers.layers) if layer.moe] == list(range(1, 28))
    assert len(ref_layers.mtp_layers) == 1 and ref_layers.mtp_layers[0].moe is None
    for plan in ({"tp": 2}, {"tp": 2, "dp": 2, "expert_parallel": True}):
        state: dict[str, Any] = {
            "contexts": [1.0, 6144.0, 30720.0],
            "prefill_tokens": 256,
            "prefill_context": 512,
        }
        if spec_k:
            state.update(spec_k=1, acceptance=[0.7])
        case = {"model": name, "machine": "mi300x8-xgmi", "cfg": cfg, "plan": plan,
                "hal": False, "state": state}  # fmt: skip
        ref, rust = _reference(case), _rust(case)
        assert isinstance(ref, dict) and isinstance(rust, dict), (ref, rust)
        assert ref["feasible"] and rust["feasible"]
        assert (ref["t_draft"] > 0) == bool(spec_k)
        _close(rust, ref, f"ernie4_5_moe spec_k={spec_k} {plan}")
