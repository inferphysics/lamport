"""OLMo 3 attention spans and an offline single-client check on one MI300X."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import mean

import pytest
from lamport import _core, model
from lamport.reference.layers import spans

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "models/olmo-3-7b-instruct/config.json"
MACHINE = ROOT / "machines/mi300x8-xgmi.yaml"
PLAN = json.dumps({"tp": 1, "pp": 1, "dp": 1, "weight_format": "bf16", "kv_format": "bf16"})


def test_olmo3_default_and_explicit_windows(tmp_path: Path) -> None:
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    path = tmp_path / "config.json"
    cfg["num_hidden_layers"] = 5
    del cfg["layer_types"], cfg["sliding_window"]

    def check(expected: list[int | None]) -> None:
        path.write_text(json.dumps(cfg), encoding="utf-8")
        groups = model.from_hf_config(path).spec["groups"]
        assert [g.get("window") for g in groups for _ in range(g["start"], g["end"])] == expected
        assert spans(cfg, "olmo3") == [(w, None) for w in expected]

    check([4096, 4096, 4096, None, 4096])
    cfg["layer_types"] = ["full_attention"] * 4 + ["sliding_attention"]
    cfg["sliding_window"] = 512
    check([None, None, None, None, 512])
    cfg["layer_types"].pop()
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="layer_types"):
        model.from_hf_config(path)
    with pytest.raises(ValueError, match="layer_types"):
        spans(cfg, "olmo3")


def test_olmo3_kv_growth_across_window() -> None:
    cm = _core.CostModel(str(CONFIG), str(MACHINE))

    def hbm(context: int) -> float:
        step = json.loads(cm.step(PLAN, json.dumps({"contexts": [context]})))
        return float(step["capacity_used"]["hbm"])

    # Two BF16 vectors per layer and token. Above the window only eight layers keep growing.
    kv_bytes = 2 * 4096 * 2
    assert hbm(4096) - hbm(4080) == 16 * 32 * kv_bytes
    assert hbm(16000) - hbm(4096) == (16000 - 4096) * 8 * kv_bytes


def test_olmo3_published_tpot() -> None:
    """Mean TPOT, vLLM 0.36.0rc1.dev355+gbbeefbde4, default backend. See models/README.md.

    https://github.com/SRKRZ23/kvquant/blob/50e2eabc634affa0e839606e5b21890469bf5401/bench/mi300x-2026-12/49_census_dev355/49_olmo3.base.auto_c1.json
    """
    # Four equal-length requests. Reconstruct the published mean from their latencies and TTFT.
    seconds = [2.3048033719996965, 2.2680998420000833, 2.2696797170001446, 2.2703984649997437]
    prompt, output = 16000, 128
    observed_ms = (mean(seconds) * 1000 - 739.7440599997935) / (output - 1)
    assert observed_ms == pytest.approx(12.114183377953728)

    # Prefill produced token one. Average the remaining 127 steps at their actual contexts.
    cm = _core.CostModel(str(CONFIG), str(MACHINE))
    steps = []
    for offset in range(1, output):
        step = cm.step_time(PLAN, json.dumps({"contexts": [prompt + offset]}))
        assert step is not None
        steps.append(step)
    predicted_ms = mean(steps) * 1000
    # Streaming each active BF16 matrix once at peak HBM bandwidth is an optimistic floor.
    floor_ms = 2 * model.from_hf_config(CONFIG).summary["active_matmul_params"] / 5.3e12 * 1000
    assert 0 < floor_ms <= min(predicted_ms, observed_ms)
    print(
        f"OLMo 3 7B MI300X mean TPOT: predicted {predicted_ms:.4f} ms, "
        f"published {observed_ms:.4f} ms, gap {predicted_ms / observed_ms - 1:+.1%}"
    )
