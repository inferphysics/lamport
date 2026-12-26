"""Colocated sizing against the simulator (issue #357).

For each case, size the best colocated layout at a fixed decode batch, then simulate it: the
highest simulated rate meeting the mean targets (``disagg.simulate_layout``), and the simulated
TTFT and TPOT at the analytic rate. A sound model puts the simulated metric that binds at its
target, and the simulated rate near the analytic one, for every batch, length spread and cache.

    uv run --no-sync python experiments/slot_residency/check.py OUT.jsonl [CASE ...]

A case is ``model:machine:workload:cache:batch`` (cache 1 or 0); with none, the grid below.
``NREQ`` sets the simulated requests (default 4000: shorter runs overstate the simulated rate
on heavy-tailed traces, whose queues are slow to settle).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from lamport import disagg

ROOT = Path(__file__).resolve().parents[2]
WORKLOADS = [
    ("mooncake-toolagent", (1, 0)),
    ("mooncake-conversation", (1, 0)),
    ("azure-conv-2023", (0,)),
    ("azure-code-2023", (0,)),
    ("burstgpt-1", (0,)),
]
BATCHES = (8, 32, 128)
CASE = "llama-3.1-8b:h100x8-nvlink:{}:{}:{}"
GRID = [CASE.format(w, c, b) for w, cs in WORKLOADS for c in cs for b in BATCHES]


def run(case: str) -> dict:
    model, mach, wl, cache, b = case.split(":")
    t0 = time.time()
    s = disagg.Sizer(
        ROOT / "models" / model,
        ROOT / "machines" / f"{mach}.yaml",
        ROOT / "workloads" / f"{wl}.yaml",
        ttft_target_s=2.0,
        tpot_target_s=0.05,
        prefix_cache=cache == "1",
    )
    s.batches = lambda: [int(b)]  # type: ignore[method-assign]
    colo = [x for d in s.sizes() if (x := s.colocated(d)) is not None]
    if not colo:
        return {"case": case, "analytic": None, "seconds": time.time() - t0}
    lay = max(colo, key=lambda x: x.requests_per_s)
    pool = lay.pools["colocated"]
    n = int(os.environ.get("NREQ", "4000"))
    sim = disagg.simulate_layout(s, lay, requests=n, iterations=10)
    at = sim["at_analytic_rate"]
    return {
        "case": case,
        "analytic": lay.requests_per_s,
        "simulated": sim["simulated_requests_per_s"],
        "ratio": sim["ratio"],
        "devices": pool.devices,
        "instances": lay.instances,
        "detail": pool.detail,
        "ttft_s": pool.ttft_s,
        "tpot_s": pool.tpot_s,
        "sim_ttft_s": at["ttft"]["mean"],
        "sim_tpot_s": at["tpot"]["mean"],
        "seconds": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for case in sys.argv[2:] or GRID:
        r = run(case)
        with out.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)
