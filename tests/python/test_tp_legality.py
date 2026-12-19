"""Split legality (#163): the reference refuses the TP values vLLM refuses."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport.cli import main
from lamport.reference import layers, machine
from lamport.reference.costmodel import CostModel, Plan
from lamport.reference.layers import tp_admits
from lamport.reference.search import SplitSpace, candidates

ROOT = Path(__file__).resolve().parents[2]
MODELS = sorted(p.parent.name for p in (ROOT / "models").glob("*/config.json"))


def _cm(model: str) -> CostModel:
    cfg = json.loads((ROOT / "models" / model / "config.json").read_text(encoding="utf-8"))
    m = machine.load(ROOT / "machines" / "h100x8-nvlink.yaml")
    return CostModel(layers.from_config(model, cfg), m)


def _tps(model: str, devices: int) -> set[int]:
    return {p.tp for p in candidates(_cm(model), Plan(), SplitSpace(devices), 64)}


@pytest.mark.parametrize("model", MODELS)
def test_every_candidate_splits_every_unit_whole(model: str) -> None:
    cm = _cm(model)
    assert cm.model.tp_units
    for devices in range(1, 65):
        for p in candidates(cm, Plan(), SplitSpace(devices), 64):
            assert all(tp_admits(u, p.tp, p.expert_parallel) for u in cm.model.tp_units), p


@pytest.mark.parametrize(
    ("model", "tp"),
    [
        ("qwen3.5-27b", 3),  # 4 KV heads; layer 0 is linear attention
        ("qwen3.5-27b", 16),  # 24 query heads
        ("qwen3-next-80b-a3b", 32),  # 16 query heads
        ("gemma-3-1b", 8),  # 4 query heads
        ("deepseek-v3", 3),  # MLA: 128 query heads
        ("kimi-k2", 6),  # MLA: 64 query heads
        ("llama-3.1-70b", 24),  # 64 query heads
        ("qwen3-30b-a3b", 12),  # 32 query heads
        ("nemotron-nano-9b-v2", 16),  # 8 Mamba-2 groups / 40 query heads
        ("glm-4.5", 3),  # 8 KV heads
        ("glm-4.5", 64),  # 96 query heads
        ("glm-4.5-air", 64),  # 96 query heads
        ("glm-4.7-flash", 8),  # MLA: 20 query heads
        ("glm-4.7-flash", 5),  # shared-expert intermediate 1536
        ("nemotron-3-nano-30b-a3b", 16),  # 8 Mamba-2 groups
        ("nemotron-3-nano-30b-a3b", 128),  # 64 Mamba-2 heads, 1,856-wide experts
    ],
)
def test_known_refusals(model: str, tp: int) -> None:
    assert tp not in _tps(model, tp)


@pytest.mark.parametrize(
    ("model", "tp"),
    [
        ("llama-3.1-70b", 8),
        ("llama-3.1-70b", 64),
        ("deepseek-v3", 16),
        ("qwen3.5-27b", 4),
        ("gemma-3-1b", 4),
        ("nemotron-nano-9b-v2", 8),
        ("nemotron-3-nano-30b-a3b", 8),
    ],
)
def test_legal_splits_stay(model: str, tp: int) -> None:
    assert tp in _tps(model, tp)


def test_plan_no_longer_picks_tp3(tmp_path: Path) -> None:
    """The reported case: 3 devices, Qwen3.5-27B, vLLM. TP3 was planned and marked realisable."""
    out = tmp_path / "plan.json"
    rc = main([
        "plan", "--model", str(ROOT / "models" / "qwen3.5-27b"),
        "--machine", str(ROOT / "machines" / "h100x8-nvlink.yaml"), "--devices", "3",
        "--concurrency", "64", "--context", "4096", "--engine", "vllm", "-o", str(out),
    ])  # fmt: skip
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8"))["split"]["tp"] != 3
    launch = json.loads(out.with_suffix(".vllm.json").read_text(encoding="utf-8"))
    assert launch["realisable"]


def test_gpt_oss_on_seven_devices_is_realisable(tmp_path: Path) -> None:
    """gpt-oss-120b on 7 devices used to plan one EP engine with DP 7, which vLLM refuses
    (2880 % 7); planning for vLLM now picks a split vLLM accepts."""
    out = tmp_path / "plan.json"
    rc = main([
        "plan", "--model", str(ROOT / "models" / "gpt-oss-120b"),
        "--machine", str(ROOT / "machines" / "h100x8-nvlink.yaml"), "--devices", "7",
        "--concurrency", "64", "--context", "4096", "--engine", "vllm", "-o", str(out),
    ])  # fmt: skip
    assert rc == 0
    launch = json.loads(out.with_suffix(".vllm.json").read_text(encoding="utf-8"))
    assert launch["realisable"], launch["unrealised"]


@pytest.mark.parametrize(("groups", "bc"), [(1, "replicate"), (8, "heads")])
def test_mamba2_bc_replicates_with_one_group(groups: int, bc: str) -> None:
    """With one group vLLM replicates B and C on every TP shard; with several it splits them."""
    c = {
        "hidden_size": 64, "mamba_num_heads": 16, "mamba_head_dim": 8, "n_groups": groups,
        "ssm_state_size": 4, "conv_kernel": 4, "use_conv_bias": True,
    }  # fmt: skip
    h, nh, inner, gn, k = 64, 16, 128, groups * 4, 5
    tensors, heads, _ = layers._mamba2(c)
    assert heads == nh
    assert [(t.cls, t.params, t.shard) for t in tensors] == [
        ("attn_qkv", h * (2 * inner + nh), "heads"),
        ("attn_qkv", h * 2 * gn, bc),
        ("norm", inner * k + 3 * nh + inner, "heads"),
        ("norm", 2 * gn * k, bc),
        ("attn_out", inner * h, "heads"),
    ]


def test_glm47_flash_on_eight_devices_skips_tp8(tmp_path: Path) -> None:
    """GLM-4.7-Flash has 20 MLA query heads: TP8 is illegal on an 8-GPU host; planning for vLLM
    and SGLang picks a realisable split with TP <= 4."""
    out = tmp_path / "plan.json"
    rc = main([
        "plan", "--model", str(ROOT / "models" / "glm-4.7-flash"),
        "--machine", str(ROOT / "machines" / "h100x8-nvlink.yaml"), "--devices", "8",
        "--concurrency", "64", "--context", "4096", "--engine", "vllm", "--engine", "sglang",
        "-o", str(out),
    ])  # fmt: skip
    assert rc == 0
    assert json.loads(out.read_text(encoding="utf-8"))["split"]["tp"] != 8
    for engine in ("vllm", "sglang"):
        launch = json.loads(out.with_suffix(f".{engine}.json").read_text(encoding="utf-8"))
        assert launch["realisable"], (engine, launch["unrealised"])
