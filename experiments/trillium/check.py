"""Compare uncalibrated Lamport decode steps to published Trillium generation times.

Run from the repository root with `uv run python experiments/trillium/check.py`.
All measurements come from the two case studies below. No downloads or TPU required.

v6e-8, Qwen3-30B-A3B, vLLM TorchTPU 0.32.0. The model revision matches models/README.md.
https://github.com/cx18121/afd-tpu-serving/blob/01c60a90c23227e52ab74faac05ff8f7d4eaa313/BASELINE.md#L68-L157
https://github.com/cx18121/afd-tpu-serving/tree/01c60a90c23227e52ab74faac05ff8f7d4eaa313/results/colocated
Use both layouts at max_concurrency=1. Each observation is mean_tpot_ms in
<layout>/colocated_c1_r{1,2}.json, 200 successful requests per repeat. Each request
has 1024 prompt tokens and 256 outputs, so TPOT = (latency - TTFT) / 255.
At higher concurrency the client limit does not tell us the active decode batch.

v6e-1, Llama-3.1-8B-Instruct, TorchTPU. A padded 512-token prompt, 128 greedy outputs.
https://github.com/PacktPublishing/High-Performance-Machine-Learning/tree/b68acf0c9a1be24462214d1e239ad8496b666721/chapter11
See the Colab notebook and results/colab_tpu_v6e1{_repeats_2026-11-16,_2026-11-15}.json.
The primary statistic is v6e-1_llama8b_bf16.tpot_b1_ms.median over three repeats of
(time for 128 outputs - time for one) / 127. The earlier single run is shown separately.

These are served or generated tokens. The model uses BF16 throughout, one resident
request, uniform expert popularity and default overheads. Engine scheduling, routing,
padding and host work can differ. Errors below are diagnostics, never fitting targets.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import fmean

from lamport import _core

ROOT = Path(__file__).resolve().parents[2]


def predict(model: str, tp: int, dp: int, contexts: range, *, ep: bool) -> float:
    """Mean milliseconds per token, with the KV length before each decode step."""
    config = ROOT / "models" / model / "config.json"
    machine = ROOT / "machines" / f"tpu-v6e-{tp * dp}.yaml"
    cm = _core.CostModel(str(config), str(machine))
    plan = json.dumps(
        {
            "tp": tp,
            "dp": dp,
            "expert_parallel": ep,
            "weight_format": "bf16",
            "kv_format": "bf16",
            "act_format": "bf16",
            "default_placement": {"hbm": 1.0},
            "placement": {"kv": {"hbm": 1.0}},
        }
    )
    seconds: list[float] = []
    for length in contexts:
        state = json.dumps({"contexts": [length]})
        step = json.loads(cm.step(plan, state))
        if not step["feasible"] or not step["realisable_engine"]:
            raise ValueError(f"{model}, TP{tp} DP{dp} at context {length} cannot run")
        seconds.append(step["tpot"])
    return 1000 * fmean(seconds)


def compare(label: str, predicted: float, measured: float) -> None:
    error = predicted / measured - 1
    print(f"{label:<29} {predicted:10.4f} {measured:10.4f} {error:+9.2%}")


def main() -> None:
    print("TPOT (ms)                      Lamport   Observed     Error")
    # First output from prefill. Each remaining output reads the previous KV.
    prior = range(1024, 1024 + 255)
    tp8 = predict("qwen3-30b-a3b", 8, 1, prior, ep=True)
    tp4 = predict("qwen3-30b-a3b", 4, 2, prior, ep=True)
    observed8 = fmean([5.326204390843143, 5.326553546745076])
    observed4 = fmean([6.8564905233137345, 6.851722277901935])
    compare("v6e-8 Qwen TP8 DP1 EP8", tp8, observed8)
    compare("v6e-8 Qwen TP4 DP2 EP8", tp4, observed4)
    llama = predict("llama-3.1-8b", 1, 1, range(512, 512 + 127), ep=False)
    compare("v6e-1 Llama Nov 16 median", llama, 14.379)
    compare("v6e-1 Llama Nov 15 single", llama, 14.88)
    print()
    compare("Qwen TP4/TP8 ratio (unitless)", tp4 / tp8, observed4 / observed8)
    # Sensitivity only. A static allocation need not read every slot.
    padded = predict("llama-3.1-8b", 1, 1, range(639, 640), ep=False)
    print(f"Llama charging 639 KV positions every step: {padded:.4f} ms")


if __name__ == "__main__":
    main()
