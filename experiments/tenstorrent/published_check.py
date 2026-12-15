"""Lamport's uncalibrated predictions against tt-inference-server's measured results (issue #124).

Usage: ``python experiments/tenstorrent/published_check.py``

Validation only. The figures are the ``targets.measured`` entries (never ``theoretical``) in
tt-inference-server's model_performance_reference.json at a pinned commit, for models Lamport
ships. TPOT is taken as 1000 / ``tput_user`` (ms per output token per user). The weight format of
the ``llama31_8b_qb2`` implementation is not stated in the file, so each point is predicted at
BF16 and at BLOCKFP8 (Lamport's mxint8). Predictions use the same serving prediction
``calibrate public`` uses (``public.Predictor``), as single batches: each run sends
max_concurrency prompts at once (``num_prompts`` equals it, or is 8 at concurrency 1), so no prompt
arrives while the batch decodes. Nothing here is fitted.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from lamport import machine, public  # noqa: E402

REF_URL = (
    "https://github.com/tenstorrent/tt-inference-server/blob/"
    "9fd622e18121123282233bdf9f1c075787515097/reference_config/benchmarking/"
    "benchmark_targets/model_performance_reference.json"
)

# meta-llama/Llama-3.1-8B-Instruct on p300x2, impl llama31_8b_qb2, 4 chips:
# (isl, osl, max_concurrency, measured ttft_ms, measured tput_user tok/s)
MEASURED = [
    (128, 128, 1, 28.56452900596196, 131.33333944432843),
    (2048, 128, 1, 118.30671374627855, 124.4585693916049),
    (8192, 128, 1, 572.5038492601016, 116.03800663797645),
    (2048, 128, 32, 3434.264019902912, 86.02750749207902),
]  # fmt: skip
FORMATS = (("bf16", "BF16"), ("mxint8", "BLOCKFP8"))
MACHINE = "tenstorrent-p300x2"


def main() -> int:
    base = machine.load(ROOT / "machines" / f"{MACHINE}.yaml").data
    sp = public.space(base, ("bw", "hop", "c0"))
    pr = public.Predictor(ROOT, base, sp)
    x = np.asarray(sp.start)
    src = public.Source(REF_URL, "primary-vendor", "", "raw-file")

    def pred(metric: str, isl: int, osl: int, conc: int, fmt: str) -> float:
        p = public.Point(
            id="check", source=src, engine="tt-inference-server", model="llama-3.1-8b",
            machine=MACHINE, tp=4, metric=metric, statistic="mean", value=1.0,
            concurrency=conc, isl=isl, osl=osl, weight_format=fmt, kv_format="bf16",
            single_batch=True,
        )  # fmt: skip
        return pr.predict(p, x) * 1e3  # ms

    print(f"Llama-3.1-8B-Instruct on {MACHINE} (4 chips, TP4), measured: [{REF_URL}]\n")
    print("| ISL/OSL, concurrency | TPOT measured (ms) | Lamport BF16 | Lamport BLOCKFP8 "
          "| TTFT measured (ms) | Lamport BF16 | Lamport BLOCKFP8 |")  # fmt: skip
    print("|---|---|---|---|---|---|---|")
    for isl, osl, conc, ttft, tput_user in MEASURED:
        tpot = 1e3 / tput_user
        cells = [f"{isl}/{osl}, {conc}", f"{tpot:.1f}"]
        for fmt, _ in FORMATS:
            t = pred("tpot", isl, osl, conc, fmt)
            cells.append(f"{t:.1f} ({(t / tpot - 1) * 100:+.0f}%)")
        cells.append(f"{ttft:.0f}")
        for fmt, _ in FORMATS:
            t = pred("ttft", isl, osl, conc, fmt)
            cells.append(f"{t:.0f} ({(t / ttft - 1) * 100:+.0f}%)")
        print("| " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
