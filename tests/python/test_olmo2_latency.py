"""Offline comparison with a pinned SGLang FA3 H200 benchmark for OLMo-2-0425-1B-Instruct.

Source (commit aba6252ff461de9ad8ecb581dc63c84b37adca05):
https://github.com/gujialiang123/end2end-optimization/blob/aba6252ff461de9ad8ecb581dc63c84b37adca05/results/lfm_fusion/e2e/olmo2_olmo/A_low_batch_decode/e2e_runs.json

Environment (plan.json in same folder):
NVIDIA H200 (TP=1, BF16), SGLang commit 17f7a1da1a, FlashAttention-3, CUDA graphs enabled,
8 prompts, mean input length 100, mean output length 256 (6 baseline reps).
"""

from __future__ import annotations

import json
from pathlib import Path

from lamport import _core

ROOT = Path(__file__).resolve().parents[2]
# Median of 6 baseline ok reps in e2e_runs.json (range: TPOT 1.4759-1.4780 ms).
PUBLISHED_TPOT_MS = 1.4773
PUBLISHED_TTFT_MS = 13.7327
PUBLISHED_OUTPUT_TPS = 653.4346
CONCURRENCY = 8
PROMPT_TOKENS = 100
OUTPUT_TOKENS = 256


def test_olmo2_1b_h200_sglang_scale_check() -> None:
    config = ROOT / "models" / "olmo-2-0425-1b-instruct" / "config.json"
    machine = ROOT / "machines" / "h200x8-nvlink.yaml"
    cm = _core.CostModel(str(config), str(machine), "{}", None)
    plan = json.dumps({"tp": 1, "pp": 1, "dp": 1, "weight_format": "bf16", "kv_format": "bf16"})

    # Idealized single-device BF16 weight-stream floor: active matmul bytes / 4,800 GB/s HBM3e.
    _, summary_json = _core.model_spec(str(config))
    spec = json.loads(summary_json)
    active_bytes = 2 * spec["active_matmul_params"]
    weight_floor_ms = active_bytes / 4.8e12 * 1e3

    # Compare predicted decode step at batch=8 against the pinned median TPOT.
    contexts = [PROMPT_TOKENS + OUTPUT_TOKENS // 2] * CONCURRENCY
    step_s = cm.step_time(plan, json.dumps({"contexts": contexts}))
    assert step_s is not None and step_s > 0
    pred_ms = step_s * 1e3

    print(
        f"OLMo-2-1B H200 b=8: floor={weight_floor_ms:.3f} ms "
        f"pred={pred_ms:.3f} ms published_tpot={PUBLISHED_TPOT_MS:.3f} ms "
        f"published_ttft={PUBLISHED_TTFT_MS:.3f} ms "
        f"published_tps={PUBLISHED_OUTPUT_TPS:.2f}"
    )

    assert weight_floor_ms < pred_ms < PUBLISHED_TPOT_MS * 2.0
    assert weight_floor_ms < PUBLISHED_TPOT_MS
