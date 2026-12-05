"""Why is the dense-model gain small? (follow-up to Phase 1, requested 2026-12-05)

Three checks on dense models (Llama-3.1-8B/70B) on M1-M3:
1. Finer concurrency grid (1, 2, 4, ..., 256) so a coarse grid cannot hide differences.
2. B2 read literally ("uniform TP/PP", headroom-test.md §5): one fixed even split - TP over the
   largest group KV heads allow, PP over the rest, one group - with tiers filled fastest-first.
   Reported next to the generous B2 (best split anywhere).
3. Where L-static's step time goes: share of layers bound by reads vs compute, and how far the
   generous B2 is from L-static (which is exact within the cost model).

Writes results/headroom/dense_diagnosis.json.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from cells import FORMATS, OUTPUT, TARGETS_MS
from common import RESULTS, load_machine, load_model, provenance
from contenders import b1, b2, family, l_static
from lamport.reference.costmodel import Calib, CostModel, Plan, State, fill_fastest_first

MACHINES = [
    "corsair-1card",
    "corsair-2card-bridged",
    "corsair-4card",
    "sn40l-8",
    "sn40l-16",
    "fractile-like",
]
MODELS = ["llama-3.1-8b", "llama-3.1-70b"]
CONTEXTS = [4096, 32768, 131072]
CONCURRENCY = [1, 2, 4, 8, 16, 32, 64, 128, 256]


def b2_fixed(cm: CostModel, base: Plan, state: State) -> tuple[Plan, Any] | None:
    """One fixed even split: the largest TP the KV heads allow, PP over the rest, G = 1."""
    n = int(cm.mv.m["device_count"])
    kvh = cm.model.layers[0].kv_heads or n
    tp = max(d for d in range(1, n + 1) if n % d == 0 and (kvh % d == 0 or d % kvh == 0))
    plan = dataclasses.replace(base, tp=tp, pp=n // tp, groups_in_flight=1)
    try:
        plan = fill_fastest_first(cm.model, cm.mv.m, plan, state, cm.calib)
        r = cm.step(plan, state)
    except ValueError:
        return None
    return (plan, r) if r.feasible else None


CONTENDERS = {"B1": b1, "B2-fixed": b2_fixed, "B2": b2, "L-static": l_static}


def main() -> int:
    calib = Calib()
    rows: list[dict[str, Any]] = []
    t0 = time.time()
    for mname in MACHINES:
        machine, _ = load_machine(mname)
        base = FORMATS[family(machine)]
        for model_name in MODELS:
            model, _ = load_model(model_name)
            cm = CostModel(model, machine, calib)
            for c in CONTEXTS:
                for b in CONCURRENCY:
                    state = State(contexts=np.full(b, float(c + OUTPUT)))
                    for name, fn in CONTENDERS.items():
                        out = fn(cm, base, state)
                        row: dict[str, Any] = {
                            "machine": mname,
                            "model": model_name,
                            "context": c,
                            "concurrency": b,
                            "contender": name,
                            "feasible": out is not None,
                        }
                        if out is not None:
                            plan, r = out
                            bn: dict[str, int] = {}
                            for lc in r.layers:
                                kind = "compute" if lc.bottleneck == "compute" else "read"
                                bn[kind] = bn.get(kind, 0) + 1
                            row |= {
                                "tp": plan.tp,
                                "pp": plan.pp,
                                "groups": plan.groups_in_flight,
                                "tpot_ms": r.tpot * 1e3,
                                "throughput": r.throughput,
                                "read_bound_share": bn.get("read", 0) / max(len(r.layers), 1),
                            }
                        rows.append(row)
                print(f"[{time.time() - t0:5.0f}s] {mname} {model_name} c={c}", flush=True)
    summary = summarise(rows)
    summary["provenance"] = provenance(
        calib, machines=MACHINES, models=MODELS, concurrency=CONCURRENCY
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "dense_diagnosis.json").write_text(
        json.dumps({"rows": rows, **summary}, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["gains"], indent=2))
    return 0


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    best: dict[tuple[Any, ...], dict[str, float]] = {}
    for target in TARGETS_MS:
        for r in rows:
            if r["feasible"] and r["tpot_ms"] <= target:
                k = (r["machine"], r["model"], r["context"], target)
                cur = best.setdefault(k, {})
                cur[r["contender"]] = max(cur.get(r["contender"], 0.0), r["throughput"])

    def ratios(num: str, den: str) -> list[float]:
        return [v[num] / v[den] for v in best.values() if v.get(num) and v.get(den)]

    def dist(x: list[float]) -> dict[str, float] | None:
        if not x:
            return None
        a = np.array(x)
        return {
            "n": len(a),
            "median": float(np.median(a)),
            "p25": float(np.percentile(a, 25)),
            "p75": float(np.percentile(a, 75)),
            "max": float(a.max()),
        }

    read_share = [
        r["read_bound_share"] for r in rows if r["feasible"] and r["contender"] == "L-static"
    ]
    return {
        "gains": {
            "l_static_vs_b2_generous": dist(ratios("L-static", "B2")),
            "l_static_vs_b2_fixed": dist(ratios("L-static", "B2-fixed")),
            "l_static_vs_b1": dist(ratios("L-static", "B1")),
            "b2_generous_vs_b2_fixed": dist(ratios("B2", "B2-fixed")),
            "l_static_read_bound_layer_share_median": float(np.median(read_share))
            if read_share
            else None,
        },
        "cells": [
            {"machine": k[0], "model": k[1], "context": k[2], "target_ms": k[3], **v}
            for k, v in sorted(best.items())
        ],
    }


if __name__ == "__main__":
    sys.exit(main())
