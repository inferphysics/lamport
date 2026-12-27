"""Offline uncalibrated trust check for ``machines/trn2-48xlarge.yaml``.

Compares Lamport's uncalibrated predictions against two non-speculative vLLM 0.32.0
baseline measurements published in ``aws-neuron/aws-neuron-sdk`` at commit
``2a542fa56a19918e31c6a2648e0e2dd3eb76d1a5``:

1. Llama-3.1-8B-Instruct, BF16, trn2.48xlarge, TP=8 logical NeuronCores (= 2 chips under LNC=2),
   max-concurrency=2, ShareGPT (median 147 prompt tokens, up to 256 output):
   median_tpot_ms = 7.14 ms, output_throughput = 275.3 tok/s.
2. gpt-oss-120b, BF16 (``--hf-overrides '{"quantization_config": {}}'``), trn2.48xlarge,
   TP=16 logical NeuronCores (= 4 chips under LNC=2), max-concurrency=1, ShareGPT
   (median 205 prompt tokens, up to 256 output):
   median_tpot_ms = 5.92 ms, output_throughput = 153.7 tok/s.

Run from the repository root with ``uv run python experiments/trn2/check.py``.
Errors below are diagnostics only, never fitting targets.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean

from lamport import _core

ROOT = Path(__file__).resolve().parents[2]
MACHINE = ROOT / "machines" / "trn2-48xlarge.yaml"

# (label, model_dir, tp_chips, concurrency, prompt_tokens, output_tokens, published_tpot_ms, tps)
BASELINES = [
    ("Llama-3.1-8B BF16 TP8-NC (2 chips)", "llama-3.1-8b", 2, 2, 147, 256, 7.14, 275.3),
    ("gpt-oss-120b BF16 TP16-NC (4 chips)", "gpt-oss-120b", 4, 1, 205, 256, 5.92, 153.7),
]


def main() -> int:
    print(f"Machine: {MACHINE.name} (uncalibrated, LNC=2 -> 4 logical cores/chip)")
    hdr = f"{'Run':<36} {'Pub TPOT':>9} {'Pred ms':>9} {'Gap':>8} {'Pub tok/s':>10} {'Floor ms':>9}"
    print(hdr)
    print("-" * len(hdr))
    for label, model_dir, tp_chips, conc, isl, osl, pub_ms, pub_tps in BASELINES:
        cfg = ROOT / "models" / model_dir / "config.json"
        cm = _core.CostModel(str(cfg), str(MACHINE), "{}", None)
        plan = json.dumps(
            {
                "tp": tp_chips,
                "pp": 1,
                "dp": 1,
                "weight_format": "bf16",
                "kv_format": "bf16",
                "act_format": "bf16",
                "default_placement": {"hbm": 1.0},
                "placement": {"kv": {"hbm": 1.0}},
            }
        )
        # First output token comes from prefill; each remaining output reads prior KV.
        seconds: list[float] = []
        for length in range(isl, isl + osl - 1):
            step = json.loads(cm.step(plan, json.dumps({"contexts": [length] * conc})))
            if not step["feasible"] or not step["realisable_engine"]:
                raise RuntimeError(
                    f"{label} infeasible at ctx={length}: "
                    f"feasible={step['feasible']}, realisable={step['realisable_engine']}"
                )
            seconds.append(step["tpot"])
        pred_ms = fmean(seconds) * 1e3
        gap = pred_ms / pub_ms - 1.0
        _, summary_json = _core.model_spec(str(cfg))
        active_params = json.loads(summary_json)["active_matmul_params"]
        floor_ms = (2.0 * active_params) / (tp_chips * 2.9e12) * 1e3
        print(
            f"{label:<36} {pub_ms:8.2f}  {pred_ms:8.2f}  {gap:+7.1%} "
            f"{pub_tps:9.1f}  {floor_ms:8.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
