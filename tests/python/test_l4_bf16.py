"""Check the public L4 profile without a GPU, network or model weights."""

from __future__ import annotations

import json
import runpy
from pathlib import Path

import pytest
from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
L4 = ROOT / "machines/l4-bf16-1.yaml"
HERE = ROOT / "experiments/l4_bf16"
REPLAY = runpy.run_path(str(HERE / "replay.py"))


def test_l4_offline_replay(capsys: pytest.CaptureFixture[str]) -> None:
    report = machine.check(L4)
    assert report.ok and not report.unsourced
    doc = report.machine.data
    assert doc["device_count"] == 1
    assert not doc["capabilities"]["decode_from_host"]
    assert doc["device"]["tiers"][0]["kv_formats"] == ["bf16"]
    REPLAY["main"]()
    text = capsys.readouterr().out
    assert "SGLang batch 1" in text and "decode M=256" in text


def test_l4_rates_are_independent_of_serving_and_unused_shapes() -> None:
    doc = machine.load(L4).data
    data = json.loads((HERE / "observations.json").read_bytes())
    assert [len(rates) for _, rates in data.pop("stretches")] == [6, 9, 2]
    assert sum(n for _, n, _, _ in data.pop("clients")) == 464
    data.pop("decode_us")
    data["sum_ms"].pop("256")
    data["causal_us"].pop("8192")
    data["gemm_us"] = {m: data["gemm_us"][m] for m in ("64", "1024")}
    REPLAY["verify"](doc, data)
    data["causal_us"]["2048"] *= 2
    with pytest.raises(ValueError, match="efficiencies"):
        REPLAY["verify"](doc, data)


def test_l4_rejects_sparse_peak_and_wrong_units() -> None:
    doc = machine.load(L4).data
    data = json.loads((HERE / "observations.json").read_bytes())
    data["sum_ms"]["1024"] *= 1000
    with pytest.raises(ValueError, match="bandwidth"):
        REPLAY["verify"](doc, data)
    data["sum_ms"]["1024"] /= 1000
    doc["device"]["compute"]["peak_flops_per_s"]["bf16"] = 242e12
    with pytest.raises(ValueError, match="dense"):
        REPLAY["verify"](doc, data)


def test_l4_weights_and_kv_compete_for_one_pool() -> None:
    def fits(model: str, contexts: list[int]) -> bool:
        cfg = ROOT / "models" / model / "config.json"
        cm = _core.CostModel(str(cfg), str(L4))
        result = cm.step(REPLAY["PLAN"], json.dumps({"contexts": contexts}))
        return bool(json.loads(result)["feasible"])

    assert fits("qwen3-4b", [32768])
    assert not fits("qwen3-4b", [32768] * 4)
    assert not fits("qwen3-14b", [2048])
