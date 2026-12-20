"""Golden vectors for the cost model (cost-model.md §13): the Rust core must reproduce these
reference outputs within 1e-9 relative. ``UPDATE_GOLDEN=1 pytest`` regenerates the file; the
test fails if the reference drifts from the committed vectors."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.costmodel import CostModel, Plan, State

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "golden" / "costmodel-v1.json"


def zipf(e: int, k: int, s: float) -> list[float]:
    w = 1.0 / np.arange(1, e + 1) ** s
    p = np.minimum(k * w / w.sum(), 1.0)
    return list(p * k / p.sum())


CASES: list[dict[str, Any]] = [
    {"id": "dense-h100-b1", "model": "llama-3.1-8b", "machine": "h100-host",
     "plan": {}, "state": {"contexts": [1024.0]}},
    {"id": "dense-h100-spill", "model": "llama-3.1-8b", "machine": "h100-host",
     "plan": {"default_placement": {"hbm": 0.7, "host": 0.3},
              "placement": {"kv": {"hbm": 0.5, "host": 0.5}}},
     "state": {"contexts": [4096.0, 8192.0, 2048.0, 30000.0]}},
    {"id": "dense-tp8-nvlink", "model": "llama-3.1-70b", "machine": "h100x8-nvlink",
     "plan": {"tp": 8}, "state": {"contexts": [4096.0] * 16}},
    {"id": "dense-pp-groups", "model": "llama-3.1-70b", "machine": "h100x8-nvlink",
     "plan": {"tp": 2, "pp": 4, "groups_in_flight": 2, "stage_layers": [24, 20, 20, 16]},
     "state": {"contexts": [2048.0] * 8}},
    {"id": "dense-prefill-chunk", "model": "llama-3.1-8b", "machine": "h100-host",
     "plan": {}, "state": {"contexts": [4096.0] * 4, "prefill_tokens": 2048,
                           "prefill_context": 6144}},
    {"id": "moe-ep-skew", "model": "qwen3-30b-a3b", "machine": "h100x8-nvlink",
     "plan": {"tp": 2, "dp": 4, "expert_parallel": True},
     "state": {"contexts": [4096.0] * 32, "popularity": [128, 8, 0.8]}},
    {"id": "moe-tp-uniform", "model": "qwen3-30b-a3b", "machine": "h100-host",
     "plan": {"placement": {"expert": {"hbm": 0.8, "host": 0.2}}},
     "state": {"contexts": [1024.0] * 8}},
    {"id": "moe-cold-hal", "model": "qwen3-30b-a3b", "machine": "h100-host",
     "plan": {"expert_tiers": ["hbm"] * 96 + ["host"] * 32}, "hal": True,
     "state": {"contexts": [1024.0] * 4, "popularity": [128, 8, 1.1]}},
    {"id": "mla-mtp-spec", "model": "deepseek-v3", "machine": "sn40l-16",
     "plan": {"tp": 16, "default_placement": {"hbm": 0.6, "ddr": 0.4}},
     "state": {"contexts": [8192.0] * 4, "spec_k": 1, "acceptance": [0.8]}},
    {"id": "imc-corsair", "model": "llama-3.1-8b", "machine": "corsair-2card-bridged",
     "plan": {"tp": 16, "weight_format": "mxint4", "compute_format": "mxint4",
              "kv_format": "fp8", "default_placement": {"sram": 0.5, "lpddr": 0.5},
              "placement": {"kv": {"lpddr": 1.0}}},
     "state": {"contexts": [4096.0] * 8}},
    {"id": "dataflow-sn40l", "model": "llama-3.1-70b", "machine": "sn40l-8",
     "plan": {"tp": 8, "default_placement": {"sram": 0.02, "hbm": 0.98}},
     "state": {"contexts": [8192.0] * 8}},
    {"id": "shape-buckets-corsair", "model": "llama-3.1-8b", "machine": "corsair-2card-bridged",
     "machine_overrides": {"capabilities": {"shape_buckets": [
         {"batch": 1, "seq": 4096}, {"batch": 8, "seq": 4096}, {"batch": 8, "seq": 16384},
         {"batch": 32, "seq": 8192}]}},
     "plan": {"tp": 16, "weight_format": "mxint4", "compute_format": "mxint4",
              "kv_format": "fp8", "default_placement": {"sram": 0.5, "lpddr": 0.5},
              "placement": {"kv": {"lpddr": 1.0}}},
     "state": {"contexts": [3000.0, 5000.0, 1200.0]}},
    {"id": "dense-draft-spec", "model": "llama-3.1-70b", "draft": "llama-3.1-8b",
     "machine": "sn40l-16",
     "plan": {"tp": 16, "default_placement": {"hbm": 0.9, "ddr": 0.1},
              "placement": {"draft": {"hbm": 1.0}}},
     "state": {"contexts": [4096.0, 1024.0, 8192.0, 2048.0], "spec_k": 3,
               "acceptance": [0.8, 0.7, 0.6]}},
    {"id": "dense-draft-default", "model": "llama-3.1-70b", "draft": "llama-3.1-8b",
     "machine": "h100x8-nvlink", "plan": {"tp": 4, "pp": 2, "stage_layers": [44, 36]},
     "state": {"contexts": [4096.0] * 8, "spec_k": 2, "acceptance": [0.75]* 2}},
    {"id": "mla-mtp-draft-placement", "model": "deepseek-v3", "machine": "sn40l-16",
     "plan": {"tp": 16, "default_placement": {"hbm": 0.6, "ddr": 0.4},
              "placement": {"draft": {"ddr": 1.0}}},
     "state": {"contexts": [8192.0] * 4, "spec_k": 2, "acceptance": [0.85, 0.7]}},
    {"id": "per-layer-placement", "model": "llama-3.1-8b", "machine": "fractile-like",
     "plan": {"tp": 4, "pp": 2, "weight_format": "fp8", "kv_format": "fp8",
              "compute_format": "fp8", "default_placement": {"stacked_dram": 1.0},
              "layer_placement": {"0": {"mlp": {"sram": 1.0}}, "1": {"kv": {"sram": 1.0}}}},
     "state": {"contexts": [16384.0] * 2}},
]  # fmt: skip


def run(case: dict[str, Any]) -> dict[str, Any]:
    cfg = json.loads((ROOT / "models" / case["model"] / "config.json").read_text("utf-8"))
    model = layers.from_config(case["model"], cfg)
    if "draft" in case:
        dcfg = json.loads((ROOT / "models" / case["draft"] / "config.json").read_text("utf-8"))
        model = dataclasses.replace(model, draft=layers.from_config(case["draft"], dcfg))
    m = ref_machine.load(ROOT / "machines" / f"{case['machine']}.yaml")
    for key, val in case.get("machine_overrides", {}).items():
        m[key] = {**(m.get(key) or {}), **val}
    cm = CostModel(model, m)
    p = dict(case["plan"])
    if "layer_placement" in p:
        p["layer_placement"] = {int(k): v for k, v in p["layer_placement"].items()}
    if "stage_layers" in p:
        p["stage_layers"] = tuple(p["stage_layers"])
    plan = Plan(**p)
    s = dict(case["state"])
    pop = s.pop("popularity", None)
    state = State(
        contexts=np.array(s.pop("contexts"), dtype=np.float64),
        acceptance=tuple(s.pop("acceptance", ())),
        expert_popularity=np.array(zipf(*pop)) if pop else None,
        **s,
    )
    r = cm.step(plan, state, hal=case.get("hal", False))
    return {
        "feasible": r.feasible,
        "realisable_engine": r.realisable_engine,
        "tokens_per_step": r.tokens_per_step,
        "t_cpu": r.t_cpu,
        "stage_times": r.stage_times,
        "cycle": r.cycle,
        "tpot": r.tpot,
        "throughput": r.throughput,
        "t_draft": r.t_draft,
        "layers": [dataclasses.asdict(lc) for lc in r.layers],
        "capacity_used": r.capacity_used,
        "padding_waste": r.padding_waste,
    }


def test_golden_vectors_are_current() -> None:
    doc: dict[str, Any] = {
        "schema": "golden-costmodel-v1",
        "note": "Reference outputs; the Rust core must match within 1e-9 relative.",
        "cases": [{**c, "expected": run(c)} for c in CASES],
    }
    text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    if os.environ.get("UPDATE_GOLDEN"):
        GOLDEN.write_text(text, encoding="utf-8")
    on_disk = json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else None
    assert on_disk is not None, "run UPDATE_GOLDEN=1 pytest tests/python/test_golden.py"
    for got, want in zip(doc["cases"], on_disk["cases"], strict=True):
        assert got["id"] == want["id"]
        _close(got["expected"], want["expected"], got["id"])


def _close(a: Any, b: Any, where: str) -> None:
    if isinstance(a, dict):
        assert set(a) == set(b), where
        for k in a:
            _close(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _close(x, y, f"{where}[{i}]")
    elif isinstance(a, float) and not isinstance(a, bool):
        assert a == pytest.approx(b, rel=1e-12, abs=1e-300), where
    else:
        assert a == b, where
