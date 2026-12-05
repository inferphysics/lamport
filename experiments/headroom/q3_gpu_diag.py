"""Q3-GPU diagnosis (exploratory, not pre-registered): which part of the Lamport arm costs TTFT?

The pre-registered Lamport arm changes two things at once against the baseline: routing
(rendezvous hash of the first block, bounded load) and the CPU-tier policy (GDSF instead of
ARC). This factorial separates them on the two Mooncake traces, where the arm lost
(``docs/headroom-report.md``, Q3-GPU). Rates are absolute req/s at roughly 0.3x and 0.9x of the
baseline capacity on the conversation trace. Writes ``results/headroom/q3_gpu_diag.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

from common import RESULTS, ROOT, provenance
from gpu_sim import load_trace, simulate
from lamport.reference.costmodel import Calib
from q3_gpu import MACHINE, MODEL, N, make_setup, poisson

TRACES = ["mooncake_conversation_trace.jsonl", "mooncake_toolagent_trace.jsonl"]
RATES = [0.3, 0.9]
ROUTING = {
    "least-loaded": "baseline",
    "first-block-hash": "lamport",
    "prefix-aware": "lamport-prefix",
}
KEYS = [
    "rejected",
    "tpot_attainment",
    "ttft_attainment",
    "ttft_p99_s",
    "gpu_hit_rate",
    "cpu_hit_rate",
]


def main() -> int:
    calib = Calib()
    setup = make_setup(calib)
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for tname in TRACES:
        trace = load_trace(ROOT / "data" / "traces" / tname, 2000)
        for rate in RATES:
            arrivals = poisson(trace, rate)
            for routing, arm in ROUTING.items():
                for cpu in ("arc", "gdsf"):
                    m = simulate(arrivals, N, setup, arm, cpu=cpu)  # type: ignore[arg-type]
                    row = {"trace": tname, "rate": rate, "routing": routing, "cpu": cpu}
                    row |= {k: m[k] for k in KEYS}
                    rows.append(row)
                    print(
                        f"[{time.time() - t0:5.0f}s] {tname[:22]} rate={rate} {routing:16s} "
                        f"{cpu:4s} ttft_ok={m['ttft_attainment']:.3f} "
                        f"p99={m['ttft_p99_s']:.2f}s cpu_hit={m['cpu_hit_rate']:.3f}",
                        flush=True,
                    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {"rows": rows, "provenance": provenance(calib, model=MODEL, machine=MACHINE, limit=2000)}
    (RESULTS / "q3_gpu_diag.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
