"""LoRA adapters (C1, #9): preallocated slots per layer, sharded as vLLM shards them, their reads
and FLOPs per step, the room left for KV, and the engine flags."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, planner, serve
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100 = str(ROOT / "machines" / "h100x8-nvlink.yaml")


def _step(model: str, plan: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(_core.step(
        str(ROOT / "models" / model / "config.json"), H100, json.dumps(plan), json.dumps(state),
        "{}", False,
    ))  # fmt: skip
    return out


def test_slot_bytes_match_the_adapter_size() -> None:
    """Llama 3.1 8B, rank 64 on every attention and MLP linear: 167,772,160 parameters per
    adapter (r x (in + out) summed over q, k, v, o, gate, up, down and 32 layers)."""
    h, kv, inter, layers, r = 4096, 1024, 14336, 32, 64
    per_rank = 4 * h + (h + h) + 2 * kv + 3 * h + 3 * inter  # q, k, v, o in/out; MLP
    assert r * per_rank * layers == 167_772_160
    state = {"contexts": [4096.0] * 8}
    base = {"tp": 1, "weight_format": "bf16", "kv_format": "bf16"}
    with_l = _step("llama-3.1-8b", {**base, "lora": {"adapters": 16, "rank": r}}, state)
    without = _step("llama-3.1-8b", base, state)
    extra = with_l["capacity_used"]["hbm"] - without["capacity_used"]["hbm"]
    assert extra == pytest.approx(16 * 167_772_160 * 2, rel=1e-12)
    # TP=2: A stays whole and B splits for column-parallel targets; the reverse for row-parallel.
    tp2 = {**base, "tp": 2}
    lora_tp2 = _step("llama-3.1-8b", {**tp2, "lora": {"adapters": 16, "rank": r}}, state)
    split = (lora_tp2["capacity_used"]["hbm"]
             - _step("llama-3.1-8b", tp2, state)["capacity_used"]["hbm"])  # fmt: skip
    per_dev = 4 * h + (h + h) / 2 + 2 * kv / 2 + 3 * h + 3 * inter / 2
    assert split == pytest.approx(16 * r * per_dev * layers * 2, rel=1e-12)


def test_reads_and_flops_grow_with_adapters_in_the_batch() -> None:
    plan = {"tp": 1, "weight_format": "bf16", "kv_format": "bf16"}
    lora = {**plan, "lora": {"adapters": 64, "rank": 64}}
    t = {b: (_step("llama-3.1-8b", plan, {"contexts": [2048.0] * b})["cycle"],
             _step("llama-3.1-8b", lora, {"contexts": [2048.0] * b})["cycle"])
         for b in (1, 8, 64)}  # fmt: skip
    assert all(with_l > base for base, with_l in t.values())
    # One adapter read per request in the batch: the LoRA overhead grows with the batch.
    assert (t[64][1] - t[64][0]) > (t[8][1] - t[8][0]) > (t[1][1] - t[1][0])
    with pytest.raises(ValueError, match="lora"):
        _step("llama-3.1-8b", {**plan, "lora": {"adapters": 0, "rank": 8}}, {"contexts": [1.0]})


def test_plan_reports_the_room_left_for_kv() -> None:
    """The issue's done-criterion: with N adapters loaded the plan reports the KV room left,
    smaller by exactly the adapters' bytes on the same split."""
    kw: dict[str, Any] = {"concurrency": 16, "context": 4096, "devices": 1, "mode": "engine"}
    model = ROOT / "models" / "llama-3.1-8b"
    r0 = planner.plan(model, H100, **kw)
    r = planner.plan(model, H100, lora={"adapters": 16, "rank": 64}, **kw)
    assert r is not None and r0 is not None
    room, room0 = r["ir"]["analysis"]["kv_room"], r0["ir"]["analysis"]["kv_room"]
    assert room["lora_bytes"] == pytest.approx(16 * 167_772_160 * 2)
    assert room0["lora_bytes"] == 0 and room["weights_bytes"] == pytest.approx(
        room0["weights_bytes"]
    )
    assert room0["kv_room_bytes"] - room["kv_room_bytes"] == pytest.approx(room["lora_bytes"])
    assert r["ir"]["lora"] == {"adapters": 16, "rank": 64}


def test_engine_flags_and_allow_list() -> None:
    r = planner.plan(ROOT / "models" / "qwen3-30b-a3b", H100, concurrency=32, context=2048,
                     mode="engine", engines=["vllm", "sglang"],
                     lora={"adapters": 8, "rank": 16})  # fmt: skip
    assert r is not None
    for name, launch in r["launch"].items():
        serve.validate(launch)
        args = launch["args"]
        i = args.index("--lora-target-modules")
        # A MoE model: attention only, on both engines.
        assert args[i + 1 : i + 5] == ["q_proj", "k_proj", "v_proj", "o_proj"]
        assert "gate_proj" not in args
        slots = "--max-loras" if name == "vllm" else "--max-loras-per-batch"
        assert args[args.index(slots) + 1] == "8"
    odd = planner.plan(ROOT / "models" / "llama-3.1-8b", H100, concurrency=8, context=2048,
                       devices=1, mode="engine", engines=["vllm", "sglang"],
                       lora={"adapters": 4, "rank": 48})  # fmt: skip
    assert odd is not None
    assert not odd["launch"]["vllm"]["realisable"]  # vLLM's ranks are 1, 8, 16, 32, 64, ...
    assert odd["launch"]["sglang"]["realisable"]
    bad = json.loads(json.dumps(r["launch"]["vllm"]))
    i = bad["args"].index("--lora-target-modules")
    bad["args"].insert(i + 1, "lm_head")
    with pytest.raises(serve.LaunchError, match="lora-target-modules"):
        serve.validate(bad)


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "p.json"
    common = ["plan", "--model", str(ROOT / "models" / "llama-3.1-8b"), "--machine", H100,
              "--concurrency", "8", "--context", "2048", "--devices", "1",
              "-o", str(out)]  # fmt: skip
    assert main([*common, "--max-loras", "4", "--max-lora-rank", "16"]) == 0
    assert "LoRA 4 x rank 16" in capsys.readouterr().out
    assert main([*common, "--max-loras", "4"]) != 0
    assert "together" in capsys.readouterr().err
