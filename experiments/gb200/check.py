"""Compare uncalibrated Lamport decode steps on GB200 NVL72 to published InferenceMAX runs.

Run from the repository root with ``python experiments/gb200/check.py``.
No downloads or GB200 hardware required.

Published references (SemiAnalysis InferenceMAX public API, checked 2026-12-17, all
disaggregated pure-decode, non-speculative runs ``spec_method=none``):
- DeepSeek-R1-0528 FP8 on GB200 NVL72 (dynamo-sglang, 2026-02-09):
  https://github.com/SemiAnalysisAI/InferenceX/actions/runs/21831958748/attempts/2
  Records 94286/94285 (TP8), 94168/94167/94169 (DP32+EP32), 94126/94127 (DP48+EP48).
- gpt-oss-120b BF16+MXFP4 on GB200 NVL72 (dynamo-trt, 2026-01-07):
  https://github.com/SemiAnalysisAI/InferenceX/actions/runs/20786863188/attempts/3
  Records 92909/92908 (TP4) and 92793 (TP8).

Notes:
- InferenceMAX draws input and output lengths uniformly in [0.8L, L] with ``--ignore-eos``, so
  the mean decode context is ``0.9 * isl + 0.9 * osl / 2`` (matching
  ``experiments/public_calibration/fetch_inferencemax.py`` and ``python/lamport/public.py``).
- Because these rows are disaggregated decode (``disagg=True``), decode workers execute pure
  decode steps without mixed prefill chunks.
- DeepSeek-R1-0528 uses the shipped ``deepseek-v3`` architecture config (FP8 weights, BF16 MLA KV
  cache); ``decode_dp_attention=True`` with ``num_decode_gpu=N`` and ``decode_ep=N`` maps to
  ``tp=1, dp=N, expert_parallel=True``. (InferenceMAX also publishes a TP4 FP8 run, record 94102,
  which needs 168.9 GB/GPU and fits in real 189,471 MiB CUDA-visible HBM3e but exceeds Lamport's
  10% reserve on the conservative decimal 186 GB spec ceiling of 167.4 GB.)
- gpt-oss-120b uses BF16 dense weights, MXFP4 routed experts, and BF16 KV cache.
- Predictions are strictly uncalibrated (nominal 8 TB/s HBM3e, default compute efficiencies,
  measured 792 ns NVLink 5 remote-store hop latency, default 0.5 ms c0 and 5 us/layer); nothing
  was tuned to these published numbers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from lamport import _core

ROOT = Path(__file__).resolve().parents[2]
MACHINE = ROOT / "machines" / "gb200-nvl72.yaml"


@dataclass(frozen=True)
class Case:
    label: str
    record_id: str
    model: str
    tp: int
    dp: int
    expert_parallel: bool
    weight_format: str
    kv_format: str
    expert_format: str | None
    isl: int
    osl: int
    concurrency: int
    published_tpot_ms: float


CASES: tuple[Case, ...] = (
    Case(
        "DeepSeek-R1 FP8 TP8 C=4 (8k/1k)",
        "94286",
        "deepseek-v3",
        tp=8,
        dp=1,
        expert_parallel=False,
        weight_format="fp8",
        kv_format="bf16",
        expert_format=None,
        isl=8192,
        osl=1024,
        concurrency=4,
        published_tpot_ms=9.986,
    ),
    Case(
        "DeepSeek-R1 FP8 TP8 C=8 (8k/1k)",
        "94285",
        "deepseek-v3",
        tp=8,
        dp=1,
        expert_parallel=False,
        weight_format="fp8",
        kv_format="bf16",
        expert_format=None,
        isl=8192,
        osl=1024,
        concurrency=8,
        published_tpot_ms=11.792,
    ),
    Case(
        "DeepSeek-R1 FP8 DP32+EP32 C=1024 (1k/1k)",
        "94168",
        "deepseek-v3",
        tp=1,
        dp=32,
        expert_parallel=True,
        weight_format="fp8",
        kv_format="bf16",
        expert_format=None,
        isl=1024,
        osl=1024,
        concurrency=1024,
        published_tpot_ms=17.898,
    ),
    Case(
        "DeepSeek-R1 FP8 DP32+EP32 C=2048 (1k/1k)",
        "94167",
        "deepseek-v3",
        tp=1,
        dp=32,
        expert_parallel=True,
        weight_format="fp8",
        kv_format="bf16",
        expert_format=None,
        isl=1024,
        osl=1024,
        concurrency=2048,
        published_tpot_ms=20.895,
    ),
    Case(
        "DeepSeek-R1 FP8 DP32+EP32 C=4096 (1k/1k)",
        "94169",
        "deepseek-v3",
        tp=1,
        dp=32,
        expert_parallel=True,
        weight_format="fp8",
        kv_format="bf16",
        expert_format=None,
        isl=1024,
        osl=1024,
        concurrency=4096,
        published_tpot_ms=26.640,
    ),
    Case(
        "DeepSeek-R1 FP8 DP48+EP48 C=1024 (1k/1k)",
        "94126",
        "deepseek-v3",
        tp=1,
        dp=48,
        expert_parallel=True,
        weight_format="fp8",
        kv_format="bf16",
        expert_format=None,
        isl=1024,
        osl=1024,
        concurrency=1024,
        published_tpot_ms=16.238,
    ),
    Case(
        "DeepSeek-R1 FP8 DP48+EP48 C=2048 (1k/1k)",
        "94127",
        "deepseek-v3",
        tp=1,
        dp=48,
        expert_parallel=True,
        weight_format="fp8",
        kv_format="bf16",
        expert_format=None,
        isl=1024,
        osl=1024,
        concurrency=2048,
        published_tpot_ms=18.360,
    ),
    Case(
        "gpt-oss-120b MXFP4 TP4 C=1 (1k/1k)",
        "92909",
        "gpt-oss-120b",
        tp=4,
        dp=1,
        expert_parallel=False,
        weight_format="bf16",
        kv_format="bf16",
        expert_format="mxfp4",
        isl=1024,
        osl=1024,
        concurrency=1,
        published_tpot_ms=1.902,
    ),
    Case(
        "gpt-oss-120b MXFP4 TP4 C=16 (1k/1k)",
        "92908",
        "gpt-oss-120b",
        tp=4,
        dp=1,
        expert_parallel=False,
        weight_format="bf16",
        kv_format="bf16",
        expert_format="mxfp4",
        isl=1024,
        osl=1024,
        concurrency=16,
        published_tpot_ms=2.890,
    ),
    Case(
        "gpt-oss-120b MXFP4 TP8 C=1 (8k/1k)",
        "92793",
        "gpt-oss-120b",
        tp=8,
        dp=1,
        expert_parallel=False,
        weight_format="bf16",
        kv_format="bf16",
        expert_format="mxfp4",
        isl=8192,
        osl=1024,
        concurrency=1,
        published_tpot_ms=1.868,
    ),
)


def predict_tpot_ms(case: Case) -> float:
    """Uncalibrated pure-decode TPOT (ms) on GB200 NVL72 at the mean decode context."""
    config = ROOT / "models" / case.model / "config.json"
    cm = _core.CostModel(str(config), str(MACHINE))
    plan_dict: dict[str, object] = {
        "tp": case.tp,
        "dp": case.dp,
        "pp": 1,
        "expert_parallel": case.expert_parallel,
        "weight_format": case.weight_format,
        "kv_format": case.kv_format,
        "act_format": "bf16",
        "default_placement": {"hbm": 1.0},
        "placement": {"kv": {"hbm": 1.0}},
    }
    if case.expert_format is not None:
        plan_dict["expert_format"] = case.expert_format
    mean_ctx = round(0.9 * case.isl) + round(0.9 * case.osl) / 2.0
    state = json.dumps({"contexts": [mean_ctx] * case.concurrency})
    step = json.loads(cm.step(json.dumps(plan_dict), state))
    if not step["feasible"]:
        raise ValueError(f"{case.label} (record {case.record_id}) is infeasible on gb200-nvl72")
    return 1000.0 * float(step["tpot"])


def main() -> None:
    print("GB200 NVL72 (uncalibrated) vs published SemiAnalysis InferenceMAX disaggregated decode")
    for case in CASES:
        pred_ms = predict_tpot_ms(case)
        err = pred_ms / case.published_tpot_ms - 1.0
        print(
            f"{case.label:<42} pred {pred_ms:7.3f} ms  "
            f"obs {case.published_tpot_ms:7.3f} ms  err {err:+6.1%}  (id={case.record_id})"
        )


if __name__ == "__main__":
    main()
