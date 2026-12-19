"""Offline comparison with Microsoft's batch-one CUDA FP16 rates for Phi-3 Mini 4K.

Run with pytest -s to see durations. The ONNX Runtime table does not specify whether
prefill is timed. Show both conventions without treating reciprocal throughput as TPOT.
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

from lamport import _core

ROOT = Path(__file__).resolve().parents[2]
# ORT FP16 CUDA, 1x A100 80 GB. Omit 4096 since 4096 + 256 exceeds the model context.
# https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-onnx/blob/5f5f794c1c23c9d5ee142af85df02a6cc52d6945/README.md#cuda
RATES = [(16, 124.74), (64, 123.38), (256, 116.17), (1024, 103.27), (2048, 92.11)]
OUTPUT = 256


def test_phi3_mini_generation_time() -> None:
    config = ROOT / "models" / "phi-3-mini-4k" / "config.json"
    machine = ROOT / "machines" / "a100x8-nvlink.yaml"
    cm = _core.CostModel(str(config), str(machine), "{}", None)
    plan = json.dumps({"tp": 1, "pp": 1, "dp": 1, "weight_format": "fp16", "kv_format": "fp16"})
    durations: list[tuple[float, float, float]] = []
    for prompt, rate in RATES:
        state = json.dumps({"contexts": [prompt]})
        analysis = json.loads(cm.analyse(plan, state))
        assert analysis["ttft_prompt_tokens"] == prompt
        steps = []
        for context in range(prompt, prompt + OUTPUT):
            step = cm.step_time(plan, json.dumps({"contexts": [context]}))
            assert step is not None and step > 0
            steps.append(step)
        # Prefill emits the first token. The next step sees prompt + 1 tokens.
        total = analysis["ttft_unloaded_s"] + sum(steps[1:])
        implied, decoded = OUTPUT / rate, sum(steps)
        durations.append((implied, total, decoded))
        print(
            f"{prompt=:4d} ORT implied={implied:.5f}s "
            f"prefill + 255={total:.5f}s ({total / implied - 1:+.1%}) "
            f"256 decode={decoded:.5f}s ({decoded / implied - 1:+.1%})"
        )
    # Check ordering against the external series without fixing an engine-specific error band.
    for (ref_a, total_a, decode_a), (ref_b, total_b, decode_b) in pairwise(durations):
        assert (total_b - total_a) * (ref_b - ref_a) > 0
        assert (decode_b - decode_a) * (ref_b - ref_a) > 0
