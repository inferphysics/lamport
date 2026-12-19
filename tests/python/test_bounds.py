"""Bounds: totals agree with the Rust summary; bound <= prediction for every plan tried (§13)."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lamport import model as rust_model
from lamport._gpt_oss_routing import ROUTING
from lamport.reference import layers
from lamport.reference import machine as ref_machine
from lamport.reference.bounds import (
    Formats,
    kv_bytes_per_request,
    latency_bound,
    streaming_bounds,
    throughput_bound,
    totals,
)
from lamport.reference.costmodel import CostModel, Plan, State, fill_fastest_first

ROOT = Path(__file__).resolve().parents[2]


def load(name: str) -> layers.ModelLayers:
    cfg = json.loads((ROOT / "models" / name / "config.json").read_text(encoding="utf-8"))
    return layers.from_config(name, cfg)


def mach(name: str) -> dict[str, Any]:
    return ref_machine.load(ROOT / "machines" / f"{name}.yaml")


@pytest.mark.parametrize(
    "name",
    [
        "llama-3.1-8b",
        "qwen3-30b-a3b",
        "deepseek-v3",
        "mistral-7b-v0.1",
        "gpt-oss-120b",
        "deepseek-v3.2",
        "llama-4-maverick",
        "qwen3-next-80b-a3b",
        "qwen3.5-4b",
        "qwen3.5-27b",
        "qwen3.5-35b-a3b",
        "qwen3.5-397b-a17b",
        "gemma-2-27b",
        "gemma-3-27b",
        "glm-4.5",
        "glm-4.5-air",
        "glm-4.7",
        "glm-4.7-flash",
    ],
)
def test_totals_match_rust_summary(name: str) -> None:
    t = totals(load(name))
    s = rust_model.from_hf_config(ROOT / "models" / name / "config.json").summary
    assert t.weight_params == s["total_params"]
    assert t.active_matmul_params == s["active_matmul_params"]
    assert t.kv_elements_per_token == s["kv_elements_per_token"]


def test_pcie_streaming_example_from_the_design() -> None:
    """cost-model.md §8: ~1 GB per step at 20 ms over PCIe; 4 GiB of KV at 32k for Llama-8B."""
    m = load("llama-3.1-8b")
    cm = CostModel(m, mach("h100-host"))
    xs = {x.path: x for x in streaming_bounds(cm, Plan(), State(contexts=np.ones(1)), 0.020)}
    assert 0.8e9 < xs["pcie"].overlap_bytes < 1.0e9
    assert xs["pcie"].serial_bytes <= xs["pcie"].overlap_bytes
    assert kv_bytes_per_request(m, 32768, "bf16") == 4 * 2**30


CASES = [
    ("llama-3.1-8b", "h100-host", [Plan()]),
    ("llama-3.1-70b", "h100x8-nvlink",
     [Plan(tp=8), Plan(tp=4, pp=2), Plan(tp=2, pp=4, groups_in_flight=2)]),
    ("qwen3-30b-a3b", "h100x8-nvlink", [Plan(tp=8), Plan(tp=2, dp=4, expert_parallel=True)]),
    ("llama-3.1-70b", "corsair-2card-bridged", [
        Plan(tp=16, weight_format="mxint4", compute_format="mxint4", kv_format="fp8"),
        Plan(tp=8, pp=2, weight_format="mxint4", compute_format="mxint4", kv_format="fp8"),
    ]),
    ("llama-3.1-8b", "sn40l-16", [Plan(tp=16), Plan(tp=8, pp=2)]),
    # Sliding window (4096): the 8192-token cases are beyond it.
    ("mistral-7b-v0.1", "h100-host", [Plan()]),
    ("mistral-7b-v0.1", "h100x8-nvlink", [Plan(tp=8), Plan(tp=4, pp=2)]),
    ("gpt-oss-120b", "h200x8-nvlink",
     [Plan(tp=8, weight_format="mxfp4", software_dequant=0.48, marlin_moe=True)]),
    ("gpt-oss-120b", "mi325x8-xgmi", [
        Plan(tp=4, expert_format="mxfp4", expert_alignment=a,
             software_dequant=0.38, triton_moe=True)
        for a in (128, 256)
    ]),
    ("gpt-oss-120b", "h100x8-nvlink", [
        Plan(tp=8), Plan(tp=2, dp=4, expert_parallel=True),
        Plan(tp=8, weight_format="mxfp4", software_dequant=0.48, marlin_moe=True,
             phase_routing=ROUTING),
    ]),
    # Sparse attention: the 4096 and 8192 cases read only the top-2048 tokens' latent KV.
    ("deepseek-v3.2", "sn40l-16", [Plan(tp=16), Plan(tp=8, pp=2)]),
    # Chunked attention (8192): the 8192-token cases sit at a chunk boundary, the cheapest point.
    ("llama-4-scout", "h100x8-nvlink", [Plan(tp=8), Plan(tp=4, dp=2, expert_parallel=True)]),
    # Gated DeltaNet: per-request recurrent state on 36 of 48 layers, in BF16 and FP32.
    ("qwen3-next-80b-a3b", "h100x8-nvlink",
     [Plan(tp=8), Plan(tp=4, dp=2, expert_parallel=True), Plan(tp=8, state_format="fp32")]),
    # Qwen3.5 dense and MoE hybrid Gated DeltaNet: BF16 and FP32 state.
    ("qwen3.5-27b", "h100x8-nvlink", [Plan(tp=4), Plan(tp=4, state_format="fp32")]),
    ("qwen3.5-35b-a3b", "h100x8-nvlink",
     [Plan(tp=8), Plan(tp=4, dp=2, expert_parallel=True, state_format="fp32")]),
    # GLM-4 MoE (GQA + QKV bias + QK norm + MoE + MTP) and GLM-4 MoE Lite (MLA + MoE + MTP).
    ("glm-4.5-air", "h100x8-nvlink", [Plan(tp=8), Plan(tp=4, dp=2, expert_parallel=True)]),
    ("glm-4.7", "b200x8-nvlink",
     [Plan(tp=8), Plan(tp=2, weight_format="nvfp4", kv_format="bf16")]),
    ("glm-4.7-flash", "b200x8-nvlink",
     [Plan(tp=1), Plan(tp=4), Plan(tp=2, dp=2, expert_parallel=True)]),
]  # fmt: skip


@pytest.mark.parametrize(("name", "machine_name", "plans"), CASES)
def test_bounds_never_exceed_predictions(name: str, machine_name: str, plans: list[Plan]) -> None:
    m, mc = load(name), mach(machine_name)
    cm = CostModel(m, mc)
    for plan, (b, c) in itertools.product(plans, [(1, 1024), (8, 4096), (32, 8192)]):
        st = State(contexts=np.full(b, float(c)))
        p = fill_fastest_first(m, mc, plan, st)
        r = cm.step(p, st)
        if not r.feasible:
            continue
        fmts = Formats(p.weight_format, p.kv_format, p.compute_format or "bf16", p.states_format)
        lb = latency_bound(m, mc, b, c, fmts=fmts)
        assert lb.seconds_per_token <= r.tpot, (plan, b, c)
        tb = throughput_bound(m, mc, c, fmts=fmts)
        assert r.throughput <= tb.tokens_per_s, (plan, b, c)
