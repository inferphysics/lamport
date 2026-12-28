"""Serial vLLM activation traffic outside the layer roofline, shared by pd and replay."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lamport import _core, public


def enabled(engines: Sequence[str], calibration: str | Path | None) -> bool:
    """One known vLLM engine, without an end-to-end prefill fit."""
    if engines and set(engines) != {"vllm"}:
        return False
    if calibration is not None:
        doc = json.loads(_core.load_calibration(str(calibration))[0])
        if "prefill" in doc["efficiency"]:
            return False
        # A public profile can identify the engine even without a launch request.
        # Never infer it from a user-chosen filename.
        env = doc.get("environment") or ""
        if env.startswith("public calibration: "):
            label, _, _ = env.removeprefix("public calibration: ").rpartition("; ")
            return label.split(" (")[0] == "vllm" and ";" not in label
    return bool(engines)


def seconds(volume_bytes: float, nominal_bw: float) -> float:
    # Median of independent A100/H100 Vidur slopes (0.54063). For the measurement
    # and 7B cross-check see experiments/public_calibration/activation_bandwidth.py.
    return volume_bytes / (nominal_bw * 0.54)


def volume(cfg: Mapping[str, Any], plan: Mapping[str, Any], *, marlin: bool = False) -> float:
    """Logical bytes per uncached prompt token on one TP rank. No weights or KV history."""
    kind, tp = cfg.get("model_type"), plan.get("tp")
    weight, kv_format = plan.get("weight_format"), plan.get("kv_format")
    if (
        plan.get("dp") != 1
        or plan.get("pp") != 1
        or plan.get("expert_parallel")
        or plan.get("act_format") != "bf16"
        or kv_format not in {"bf16", "fp8"}
        or kind not in {"llama", "gpt_oss"}
        or not isinstance(tp, int)
        or tp < 1
    ):
        return 0.0
    h = int(cfg.get("hidden_size") or 0)
    layers = int(cfg.get("num_hidden_layers") or 0)
    heads = int(cfg.get("num_attention_heads") or 0)
    kv_heads = int(cfg.get("num_key_value_heads") or heads)
    wide = int(cfg.get("intermediate_size") or 0)
    if min(h, layers, heads, kv_heads, wide) < 1 or heads % tp or wide % tp:
        return 0.0
    dim = int(cfg.get("head_dim") or h // heads)
    q = heads // tp * dim
    kv = max(1, kv_heads // tp) * dim
    intermediate = wide // tp

    # First RMSNorm reads and writes h. The remaining norms, including the final one,
    # also read and write the residual. Q and K rotate in place. Scatter K and V to KV.
    norms = (2 + 8 * layers) * h * 2
    per_layer = 4.0 * (q + kv) + 2 * kv * (2 + (1 if kv_format == "fp8" else 2))
    if kind == "llama":
        quant = {"fp8": 1.0, "nvfp4": 0.5 + 1 / 16, "mxfp4": 0.5 + 1 / 32}
        if weight not in quant or cfg.get("hidden_act") != "silu":
            return 0.0
        # SiLU-and-multiply consumes two branches and writes one. Quantize the inputs
        # to QKV, output, gate/up and down once each, including FP4 block scales.
        per_layer += 6 * intermediate
        per_layer += (2 + quant[weight]) * (2 * h + q + intermediate)
    elif weight != "bf16" or plan.get("expert_format") != "mxfp4":
        return 0.0
    elif marlin:
        # Don't infer these buffers for fused or unknown MoE backends.
        top = int(cfg["num_experts_per_tok"])
        per_layer += 6 * top * intermediate + 2 * (top + 1) * h
    return float(norms + layers * per_layer)


@dataclass(frozen=True)
class Profile:
    """Machine-level inputs. The plan supplies the actual split and precision."""

    config: dict[str, Any]
    nominal_bw: float

    def token_s(self, plan: Mapping[str, Any]) -> float:
        # The planner does not know the launched vLLM image or expert kernel.
        return seconds(volume(self.config, plan), self.nominal_bw)


def profile(
    model: Path, machine: dict[str, Any], engines: Sequence[str], calibration: str | None
) -> Profile | None:
    if machine["cost_kind"] != "layerwise" or not enabled(engines, calibration):
        return None
    try:
        tier = public._fast_tier(machine)
    except ValueError:
        return None
    if tier.get("kind") not in {"hbm", "gddr"}:
        return None
    return Profile(json.loads(model.read_text(encoding="utf-8")), public._nominal_bw(machine, tier))
