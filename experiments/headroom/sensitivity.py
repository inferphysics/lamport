"""Sensitivity (``docs/headroom-test.md`` §7) on the core Phase 1 cases.

Parameters are varied jointly, each uniformly in [0.7, 1.3] (rho in [0.7, 1.0]), over N seeded
samples. For every sample the Q1 gain (L-static vs best of B1, B2) and the gain vs B1 alone are
recomputed. A gain is robust if it stays above its threshold in >= 80% of samples.
Usage: ``uv run python experiments/headroom/sensitivity.py [N]`` (default 20).
"""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from cells import FORMATS, OUTPUT, summarise
from common import RESULTS, load_machine, load_model, provenance
from contenders import CONTENDERS, family
from lamport.reference.costmodel import Calib, CostModel, State

CORE_MACHINES = ["corsair-2card-bridged", "sn40l-16"]
CORE_MODELS = ["llama-3.1-70b", "qwen3-30b-a3b"]
CONTEXTS = [32768, 131072]
CONCURRENCY = [1, 8, 32]
THRESHOLDS = (0.15, 0.30)


def perturb(machine: dict[str, Any], f: dict[str, float]) -> dict[str, Any]:
    m = copy.deepcopy(machine)
    first_path = m["device"]["tiers"][0]["path"]
    for p in m["device"]["paths"]:
        if p["id"] != first_path:
            p["read_bytes_per_s"] *= f["tier_bw"]
    for lvl in m["topology"]:
        lvl["hop_ns"] *= f["link_latency"]
        lvl["bytes_per_s"] *= f["link_bw"]
    eff = m["device"]["compute"]["efficiency"]
    for k in eff:
        eff[k] = min(1.0, eff[k] * f["efficiency"])
    t0 = m["device"]["tiers"][0]
    if t0["kind"] == "sram":
        t0["capacity_bytes"] *= f["sram_size"]
    return m


def main(n: int = 20) -> int:
    rng = np.random.default_rng(20261205)
    samples = [
        {
            "tier_bw": rng.uniform(0.7, 1.3),
            "link_latency": rng.uniform(0.7, 1.3),
            "link_bw": rng.uniform(0.7, 1.3),
            "efficiency": rng.uniform(0.7, 1.3),
            "sram_size": rng.uniform(0.7, 1.3),
            "rho": rng.uniform(0.7, 1.0),
        }
        for _ in range(n)
    ]
    per_sample = []
    for i, f in enumerate(samples):
        calib = dataclasses.replace(Calib(), rho=f["rho"])
        rows: list[dict[str, Any]] = []
        for mname in CORE_MACHINES:
            machine = perturb(load_machine(mname)[0], f)
            base = FORMATS[family(machine)]
            for model_name in CORE_MODELS:
                model, _ = load_model(model_name)
                cm = CostModel(model, machine, calib)
                for c in CONTEXTS:
                    for b in CONCURRENCY:
                        state = State(contexts=np.full(b, float(c + OUTPUT)))
                        for name, fn in CONTENDERS.items():
                            out = fn(cm, base, state)
                            row = {"machine": mname, "model": model_name, "popularity": "uniform",
                                   "context": c, "concurrency": b, "contender": name,
                                   "feasible": out is not None}  # fmt: skip
                            if out is not None:
                                row |= {"tpot_ms": out[1].tpot * 1e3,
                                        "throughput": out[1].throughput}  # fmt: skip
                            rows.append(row)
        s = summarise(rows)
        per_sample.append({"factors": f, "gains": s["gains"]})
        g = s["gains"]
        print(f"sample {i + 1}/{n}: q1 median {g['q1_all'] and g['q1_all']['median']:.3f}, "
              f"vs B1 median {g['l_static_vs_b1'] and g['l_static_vs_b1']['median']:.3f}",
              flush=True)  # fmt: skip

    def robust(key: str) -> dict[str, float]:
        meds = [p["gains"][key]["median"] for p in per_sample if p["gains"][key]]
        return {f">={t:.0%}": float(np.mean([m - 1 >= t for m in meds])) for t in THRESHOLDS} | {
            "median_of_medians": float(np.median(meds)) if meds else float("nan")
        }

    out = {
        "robust_q1": robust("q1_all"),
        "robust_vs_b1": robust("l_static_vs_b1"),
        "samples": per_sample,
        "provenance": provenance(Calib(), machines=CORE_MACHINES, models=CORE_MODELS, n=n),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "sensitivity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        json.dumps({"robust_q1": out["robust_q1"], "robust_vs_b1": out["robust_vs_b1"]}, indent=2)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 20))
