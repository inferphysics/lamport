"""Lamport's uncalibrated RNGD predictions against FuriosaAI's published figures (issue #108).

Usage: ``python experiments/rngd/published_check.py``

Validation only. The figures are rounded, read from FuriosaAI's blog posts, and their prompt and
output lengths are not stated, so each is predicted over a range of plausible lengths, through the
same serving prediction ``calibrate public`` uses (``public.Predictor``: closed-loop decode with
the other requests' prompts mixed in). Nothing here is fitted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from lamport import machine, public  # noqa: E402

QWEN_URL = (
    "https://furiosa.ai/blog/rngd-serves-up-to-7-4x-more-slo-compliant-users-than-rtx-pro-6000"
)
LLAMA_URL = (
    "https://furiosa.ai/blog/press-release-furiosaai-ends-2024-on-a-high-note-llama-3-1-"
    "performance-sdk-release-leadership-expansion"
)

# (label, model, tp, weights, concurrency, published output tok/s (low, high), source, SDK)
FIGURES = [
    ("Qwen3-32B FP8, 4 cards, batch 32", "qwen3-32b", 4, "fp8", 32, (1100.0, 1100.0),
     QWEN_URL, "March 2026 SDK"),
    ("Qwen3-32B FP8, 4 cards, batch 64", "qwen3-32b", 4, "fp8", 64, (1500.0, 1500.0),
     QWEN_URL, "March 2026 SDK"),
    ("Qwen3-32B FP8, 4 cards, batch 32", "qwen3-32b", 4, "fp8", 32, (750.0, 750.0),
     QWEN_URL, "February 2026 SDK"),
    ("Qwen3-32B FP8, 4 cards, batch 64", "qwen3-32b", 4, "fp8", 64, (1200.0, 1200.0),
     QWEN_URL, "February 2026 SDK"),
    ("Llama-3.1-8B BF16, 1 card, 1 user", "llama-3.1-8b", 1, "bf16", 1, (40.0, 60.0),
     LLAMA_URL, "December 2024 SDK"),
]  # fmt: skip
LENGTHS = [(1024, 1024), (2048, 512), (4096, 1024)]  # (isl, osl): unpublished, so a range


def main() -> int:
    base = machine.load(ROOT / "machines" / "furiosa-rngd8.yaml").data
    sp = public.space(base, ("bw", "hop", "c0"))
    pr = public.Predictor(ROOT, base, sp)
    x = np.asarray(sp.start)
    print("| Published (FuriosaAI) | SDK | ms/token, published | ms/token, Lamport "
          "(uncalibrated) | Published / predicted |")  # fmt: skip
    print("|---|---|---|---|---|")
    for label, model, tp, weights, conc, (lo, hi), url, sdk in FIGURES:
        pred = []
        for isl, osl in LENGTHS:
            p = public.Point(
                id="check", source=public.Source(url, "primary-vendor", "", "page"),
                engine="furiosa-llm", model=model, machine="furiosa-rngd8", tp=tp,
                metric="throughput", statistic="mean", value=1.0, concurrency=conc,
                isl=isl, osl=osl, weight_format=weights, kv_format=weights,
            )  # fmt: skip
            pred.append(conc / pr.predict(p, x) * 1e3)  # ms per output token
        meas = (conc / hi * 1e3, conc / lo * 1e3)
        ratio = (meas[0] / max(pred), meas[1] / min(pred))
        m = f"{meas[0]:.0f}" if meas[0] == meas[1] else f"{meas[0]:.0f}-{meas[1]:.0f}"
        print(f"| [{label}]({url}) | {sdk} | {m} | {min(pred):.1f}-{max(pred):.1f} | "
              f"{ratio[0]:.1f}-{ratio[1]:.1f}x |")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
