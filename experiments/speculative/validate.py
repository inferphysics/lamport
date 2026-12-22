"""Speculative decoding against published measurements (#271).

Two checks, both on H200 (the hardware the sources used), uncalibrated and on the shipped public
vLLM calibration. Nothing is fitted to the published numbers.

1. **MTP, with published acceptance** (LMSYS, 2025-07-17, https://www.lmsys.org/blog/2025-07-17-mtp):
   DeepSeek-V3 on 16x H200 in SGLang, 2 concurrent requests per rank at 65,536 input tokens.
   A 3-token MTP window with mean acceptance length 2.18 gave 81.5 vs 51 tok/s per rank
   (+59.8%); a 4-token window with 2.44 gave 82.0 (+60.8%). We plan the same load per device on
   8x H200 (16 requests) with and without speculation, using a constant per-position acceptance
   that reproduces each acceptance length, and compare the speed-ups.

2. **Draft models, acceptance not published** (NVIDIA, 2024-12-17,
   https://developer.nvidia.com/blog/boost-llama-3-3-70b-inference-throughput-3x-with-nvidia-tensorrt-llm-speculative-decoding):
   Llama 3.3 70B (Llama 3.1 70B's architecture) on one H200, FP8, batch 1, draft length 10, in
   TensorRT-LLM: 3.55x with Llama 3.2 1B, 3.16x with 3B, 2.63x with 3.1 8B. The post gives no
   acceptance, so this is a consistency check: the constant acceptance each speed-up implies in
   our model, which should be plausible and should rise with the draft's size.

Run: ``uv run python experiments/speculative/validate.py`` (a few minutes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lamport import _core, planner, public
from lamport.speculative import Speculative

ROOT = Path(__file__).resolve().parents[2]
H200 = ROOT / "machines" / "h200x8-nvlink.yaml"


def model(name: str) -> Path:
    return ROOT / "models" / name


def constant_rate(k: int, length: float) -> float:
    """Per-position acceptance ``a`` with ``1 + a + ... + a^k = length`` (bisection)."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(mid**j for j in range(k + 1)) < length else (lo, mid)
    return lo


def mtp_check(calibration: str | None) -> list[str]:
    rows = []
    cal = None if calibration is None else _calibration_path(calibration)
    kw = dict(concurrency=16, context=65536 + 2048, weight_format="fp8", compute_format="fp8",
              calibration=cal)  # fmt: skip
    base = planner.plan(model("deepseek-v3"), H200, **kw)  # type: ignore[arg-type]
    assert base is not None
    t0 = base["ir"]["prediction"]["tpot_s"]
    for k, length, published in [(3, 2.18, 81.5 / 51), (4, 2.44, 82.0 / 51)]:
        a = constant_rate(k, length)
        spec = Speculative(k, (a,) * k)
        r = planner.plan(model("deepseek-v3"), H200, speculative=spec, **kw)  # type: ignore[arg-type]
        assert r is not None
        t1 = r["ir"]["prediction"]["tpot_s"]
        case = f"DeepSeek-V3 MTP, k={k}, length {length} (a={a:.3f})"
        tpot = f"{t0 * 1e3:.1f} -> {t1 * 1e3:.1f} ms"
        rows.append(f"| {case} | {published:.2f}x | {t0 / t1:.2f}x | {tpot} |")
    return rows


def draft_check(calibration: str | None) -> list[str]:
    rows = []
    plan = json.dumps({"tp": 1, "weight_format": "fp8", "compute_format": "fp8"})
    plain = json.dumps({"contexts": [600.0]})
    cal = None if calibration is None else str(_calibration_path(calibration))
    for draft, published in [("llama-3.2-1b", 3.55), ("llama-3.2-3b", 3.16),
                             ("llama-3.1-8b", 2.63)]:  # fmt: skip
        cm = _core.CostModel(str(model("llama-3.1-70b") / "config.json"), str(H200), "{}", cal,
                             str(model(draft) / "config.json"))  # fmt: skip
        t0 = json.loads(cm.step(plan, plain, False))["tpot"]

        def speedup(a: float, cm: Any = cm, t0: float = t0) -> float:
            st = json.dumps({"contexts": [600.0], "spec_k": 10, "acceptance": [a] * 10})
            return float(t0 / json.loads(cm.step(plan, st, False))["tpot"])

        lo, hi = 0.0, 1.0
        if speedup(1.0) < published:
            rows.append(f"| 70B + {draft}, k=10 | {published:.2f}x | unreachable "
                        f"(max {speedup(1.0):.2f}x at a=1) | |")  # fmt: skip
            continue
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if speedup(mid) < published else (lo, mid)
        tps = sum(lo**j for j in range(11))
        rows.append(f"| 70B + {draft}, k=10 | {published:.2f}x | implied a={lo:.3f} "
                    f"({tps:.2f} tokens/step) | plain {t0 * 1e3:.2f} ms |")  # fmt: skip
    return rows


def _calibration_path(spec: str) -> Path:
    return Path(public.resolve(spec, "h200x8-nvlink").path)


def main() -> None:
    for label, cal in [("uncalibrated", None), ("public vLLM calibration", "public")]:
        print(f"\n### {label}\n")
        print("| Case | Published | Lamport | TPOT |")
        print("|---|---|---|---|")
        for row in mtp_check(cal) + draft_check(cal):
            print(row)


if __name__ == "__main__":
    main()
