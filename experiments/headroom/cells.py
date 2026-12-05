"""Phase 1 fixed cells: Q1 (L-static vs best of B1, B2) and Q2 (B3 vs B1) on M1-M3.

B2 is implemented generously: the best split in the whole split space with tiers filled
fastest-first (uniform per layer). Because that already includes split search, the summary also
reports L-static vs B1 alone, so the gain from choosing the split and the gain from placement
can be told apart.

Writes ``results/headroom/cells.csv`` (one row per cell and contender) and
``results/headroom/phase1_summary.json`` (throughput at each TPOT target and the gains).
Usage: ``uv run python experiments/headroom/cells.py [--quick]``.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from common import RESULTS, load_machine, load_model, provenance
from contenders import CONTENDERS, family
from lamport.reference.costmodel import Calib, CostModel, Plan, State

MACHINES = ["corsair-1card", "corsair-2card-bridged", "corsair-4card", "sn40l-8", "sn40l-16",
            "fractile-like"]  # fmt: skip
MODELS = ["llama-3.1-8b", "llama-3.1-70b", "qwen3-30b-a3b"]
CONTEXTS = [4096, 32768, 131072]
CONCURRENCY = [1, 8, 32, 128]
OUTPUT = 512
TARGETS_MS = [20.0, 50.0]
FORMATS = {  # same formats for every contender on a machine
    "corsair": Plan(weight_format="mxint8", compute_format="mxint8", kv_format="fp8"),
    "sn40l": Plan(weight_format="bf16", compute_format="bf16", kv_format="bf16"),
    "fractile": Plan(weight_format="fp8", compute_format="fp8", kv_format="fp8"),
}
SKEW = 0.8  # Zipf exponent for skewed expert popularity (assumed until EPLB data is added)


def popularity(experts: int, top_k: int, skew: float) -> np.ndarray:
    w = 1.0 / np.arange(1, experts + 1) ** skew
    p = np.minimum(top_k * w / w.sum(), 1.0)
    return np.asarray(p * top_k / p.sum())


def main(
    quick: bool = False,
    machines: list[str] | None = None,
    models: list[str] | None = None,
    tag: str = "",
) -> int:
    calib = Calib()
    RESULTS.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    machines = machines or (MACHINES[:2] if quick else MACHINES)
    models = models or (MODELS[:1] if quick else MODELS)
    t0 = time.time()
    for mname in machines:
        machine, hprov = load_machine(mname)
        base = FORMATS[family(machine)]
        for model_name in models:
            model, mprov = load_model(model_name)
            moe = next((layer.moe for layer in model.layers if layer.moe), None)
            pops = ["uniform", "skewed"] if moe else ["dense"]
            cm = CostModel(model, machine, calib)
            for pop, c, b in ((p, c, b) for p in pops for c in CONTEXTS for b in CONCURRENCY):
                exp_pop = None
                if pop == "skewed" and moe:
                    exp_pop = popularity(moe.experts, moe.top_k, SKEW)
                # Contexts at the end of generation: prompt + output (capacity), decode reads
                # at the midpoint of the output.
                state = State(contexts=np.full(b, float(c + OUTPUT)), expert_popularity=exp_pop)
                for name, fn in CONTENDERS.items():
                    out = fn(cm, base, state)
                    row = {"machine": mname, "model": model_name, "popularity": pop,
                           "context": c, "concurrency": b, "contender": name,
                           "feasible": out is not None,
                           "machine_sha256": hprov["machine_sha256"],
                           "config_sha256": mprov["config_sha256"]}  # fmt: skip
                    if out is not None:
                        plan, r = out
                        row |= {
                            "tp": plan.tp, "dp": plan.dp, "pp": plan.pp,
                            "ep": plan.expert_parallel, "groups": plan.groups_in_flight,
                            "tpot_ms": r.tpot * 1e3, "throughput": r.throughput,
                        }  # fmt: skip
                    rows.append(row)
                print(f"[{time.time() - t0:6.0f}s] {mname} {model_name} {pop} c={c} B={b}",
                      flush=True)  # fmt: skip
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                  if k in rows[0] else 99)  # fmt: skip
    with open(RESULTS / f"cells{tag}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows)
    summary["provenance"] = provenance(calib, machines=machines, models=models,
                                       formats={k: dataclasses.asdict(v)
                                                for k, v in FORMATS.items()},
                                       skew=SKEW, output=OUTPUT)  # fmt: skip
    (RESULTS / f"phase1_summary{tag}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["gains"], indent=2))
    return 0


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Throughput at each TPOT target (best concurrency meeting it) and the Q1/Q2 gains."""
    groups: dict[tuple[Any, ...], dict[str, float]] = {}
    for target in TARGETS_MS:
        for r in rows:
            if not r["feasible"] or r["tpot_ms"] > target:
                continue
            key = (r["machine"], r["model"], r["popularity"], r["context"], target)
            cur = groups.setdefault(key, {})
            cur[r["contender"]] = max(cur.get(r["contender"], 0.0), r["throughput"])
    table, q1, q2, vs_b1 = [], [], [], []
    for (m, model, pop, c, target), tp in sorted(groups.items()):
        base = max(tp.get("B1", 0.0), tp.get("B2", 0.0))
        lam = tp.get("L-static", 0.0)
        g1 = lam / base if base > 0 else None
        # B3 is B1's split with a budget sweep that includes B1's own placement, so B3 >= B1.
        g2 = max(tp.get("B3", 0.0), tp["B1"]) / tp["B1"] if tp.get("B1") else None
        gb1 = lam / tp["B1"] if tp.get("B1") else None
        if gb1 is not None:
            vs_b1.append(gb1)
        table.append({"machine": m, "model": model, "popularity": pop, "context": c,
                      "target_ms": target, **tp, "q1_gain": g1, "q2_gain": g2,
                      "gain_vs_b1": gb1})  # fmt: skip
        if g1 is not None:
            q1.append(g1)
        if g2 is not None:
            q2.append(g2)

    def dist(x: list[float]) -> dict[str, float] | None:
        if not x:
            return None
        a = np.array(x)
        return {"n": len(a), "median": float(np.median(a)),
                "p25": float(np.percentile(a, 25)), "p75": float(np.percentile(a, 75)),
                "max": float(a.max()), "min": float(a.min())}  # fmt: skip

    long_ctx = [t["q1_gain"] for t in table if t["q1_gain"] and t["context"] >= 32768]
    return {"gains": {"q1_all": dist(q1), "q1_long_context": dist(long_ctx), "q2": dist(q2),
                      "l_static_vs_b1": dist(vs_b1)},
            "table": table}  # fmt: skip


def resummarise() -> int:
    """Recompute the summary from ``cells.csv`` without re-running the cells."""
    with open(RESULTS / "cells.csv", encoding="utf-8") as f:
        rows: list[dict[str, Any]] = []
        for r in csv.DictReader(f):
            row: dict[str, Any] = dict(r)
            row["feasible"] = r["feasible"] == "True"
            for k in ("context", "concurrency"):
                row[k] = int(r[k])
            for k in ("tpot_ms", "throughput"):
                row[k] = float(r[k]) if r.get(k) else None
            rows.append(row)
    old = json.loads((RESULTS / "phase1_summary.json").read_text(encoding="utf-8"))
    summary = summarise(rows)
    summary["provenance"] = old.get("provenance")
    summary["resummarised"] = provenance(Calib())
    (RESULTS / "phase1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["gains"], indent=2))
    return 0


if __name__ == "__main__":
    if "--resummarise" in sys.argv:
        sys.exit(resummarise())
    args = sys.argv[1:]

    def opt(name: str) -> list[str] | None:
        return args[args.index(name) + 1].split(",") if name in args else None

    sys.exit(
        main(
            quick="--quick" in args,
            machines=opt("--machines"),
            models=opt("--models"),
            tag=(opt("--tag") or [""])[0],
        )
    )
