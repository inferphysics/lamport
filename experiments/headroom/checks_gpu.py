"""Trust checks C and C-MoE (``docs/headroom-test.md`` §3) against published GPU numbers.

Reference points:
- C-8B: NVIDIA NIM 1.8.0 docs, Llama-3.1-8B BF16, 1x H100 SXM, TP1, concurrency 1, 1000 in /
  1000 out: ITL 6.52 ms. Primary source, but the engine is not stated (not necessarily vLLM).
  https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance.html
- C-70B: same NIM page, Llama-3.3-70B (same architecture as 3.1-70B) BF16, 8x H100, TP8,
  concurrency 1, 1000/1000: ITL 10.25 ms.
- C-MoE: Jarvis Labs blog 2026-05-18 (third party), Qwen3-30B-A3B BF16, 2x H100, TP2, vLLM
  (version not recorded), ShareGPT inputs, 256 out, concurrency 60: mean TPOT 15.35 ms.
  https://jarvislabs.ai/blog/vllm-sglang-trtllm-comparison

Decode context is taken at the midpoint of generation. ShareGPT's mean prompt length is assumed
at 300 tokens (not stated in the source). The model's step excludes prefill interference, which
the C-MoE reference includes (continuous batching under concurrency 60). Band: +-20%. Nothing is
tuned to pass.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from common import RESULTS, load_machine, load_model, provenance
from lamport.reference.costmodel import Calib, CostModel, Plan, State

CASES = [
    (
        "C-8B",
        "llama-3.1-8b",
        "h100-host",
        Plan(tp=1),
        1,
        1000 + 500,
        6.52,
        "NIM 1.8.0 docs (engine not stated), primary",
    ),
    (
        "C-70B",
        "llama-3.1-70b",
        "h100x8-nvlink",
        Plan(tp=8),
        1,
        1000 + 500,
        10.25,
        "NIM docs, Llama-3.3-70B (engine not stated), primary",
    ),
    (
        "C-MoE",
        "qwen3-30b-a3b",
        "h100x8-nvlink",
        Plan(tp=2),
        60,
        300 + 128,
        15.35,
        "Jarvis Labs blog (vLLM, version unrecorded), third party; ShareGPT prompt 300 assumed",
    ),
]
BAND = 0.20


def main() -> int:
    calib = Calib()
    rows = []
    for cid, model_name, mname, plan, b, ctx, ref_ms, src in CASES:
        model, mprov = load_model(model_name)
        machine, hprov = load_machine(mname)
        cm = CostModel(model, machine, calib)
        fast = machine["device"]["tiers"][0]["name"]
        p = Plan(tp=plan.tp, default_placement={fast: 1.0}, placement={"kv": {fast: 1.0}})
        r = cm.step(p, State(contexts=np.full(b, float(ctx))))
        pred = r.tpot * 1e3
        err = pred / ref_ms - 1
        rows.append(
            {
                "check": cid,
                "predicted_ms": pred,
                "reference_ms": ref_ms,
                "error": err,
                "pass": abs(err) <= BAND,
                "feasible": r.feasible,
                "source": src,
                "host_ms": r.t_cpu * 1e3,
                "sync_ms": sum(lc.t_sync for lc in r.layers) * 1e3,
                "provenance": provenance(calib, **mprov, **hprov),
            }
        )
        print(
            f"{cid:6s} predicted {pred:6.2f} ms vs {ref_ms:6.2f} ms ({err:+.0%}) "
            f"pass={abs(err) <= BAND} host={r.t_cpu * 1e3:.2f}ms "
            f"sync={rows[-1]['sync_ms']:.2f}ms  [{src}]"
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "checks_gpu.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
