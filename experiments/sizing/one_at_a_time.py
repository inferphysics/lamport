"""Exact inverse sizing vs one parameter at a time (validation (b) of the Option 2 screen).

The baseline is how sizing is usually done by hand, made as strong as possible: start from the
largest machine on the grid, lower one parameter at a time to the smallest grid value that still
meets the TPOT target, and repeat until nothing changes. Every parameter order is tried; the
cheapest and dearest outcomes over orders are reported. Both methods use the same planner, the
same grid and the same price file, so the only difference is the search.

Run: uv run python experiments/sizing/one_at_a_time.py [-o results/sizing/one-at-a-time.md]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

from lamport import machine, sizing

ROOT = Path(__file__).resolve().parents[2]

CORSAIR_GRID = {
    "tier.sram.capacity_bytes": ["64MB", "128MB", "256MB", "512MB", "1GB", "2GB", "4GB"],
    "tier.lpddr.read_bytes_per_s": ["25GB/s", "50GB/s", "100GB/s", "200GB/s"],
    "level.bridge.devices": ["1", "2", "4"],
}
SN40L_GRID = {
    "tier.sram.capacity_bytes": ["260MB", "520MB", "1GB", "2GB"],
    "tier.hbm.capacity_bytes": ["16GB", "32GB", "64GB", "128GB"],
    "tier.hbm.read_bytes_per_s": ["0.9TB/s", "1.8TB/s", "3.6TB/s"],
    "level.node.devices": ["2", "4", "8"],
}
CASES: list[tuple[str, str, dict[str, list[str]], str, dict[str, Any]]] = [
    (m, "corsair-2card-bridged", CORSAIR_GRID, "illustrative-relative",
     {"weight_format": "mxint4", "kv_format": "fp8"})
    for m in ("llama-3.1-8b", "llama-3.1-70b", "qwen3-30b-a3b")
] + [
    (m, "sn40l-16", SN40L_GRID, "illustrative-relative-sn40l", {})
    for m in ("llama-3.1-8b", "llama-3.1-70b", "qwen3-30b-a3b")
]  # fmt: skip
FACTORS = (1.05, 1.25, 1.6, 2.5, 4.0)  # targets as multiples of the largest machine's TPOT


def greedy(inv: Any, target: float, order: tuple[int, ...]) -> tuple[tuple[int, ...] | None, set]:
    """One parameter at a time from the top of the grid; returns the point and the points it
    planned."""
    touched: set[tuple[int, ...]] = set()

    def ok(idx: tuple[int, ...]) -> bool:
        touched.add(idx)
        p = inv.evaluate(idx)
        return p.tpot_s is not None and p.tpot_s <= target

    idx = tuple(len(g) - 1 for g in inv.grids)
    if not ok(idx):
        return None, touched
    changed = True
    while changed:
        changed = False
        for k in order:
            while idx[k] > 0:
                nb = (*idx[:k], idx[k] - 1, *idx[k + 1 :])
                if not ok(nb):
                    break
                idx, changed = nb, True
    return idx, touched


def run_case(model: str, mach: str, grid_text: dict[str, list[str]], prices_name: str,
             formats: dict[str, Any]) -> list[dict[str, Any]]:  # fmt: skip
    grid = {p: [sizing.parse_value(p, v) for v in vs] for p, vs in grid_text.items()}
    prices = sizing.load_prices(ROOT / "prices" / f"{prices_name}.yaml")
    config = ROOT / "models" / model / "config.json"
    plan_json = json.dumps({"weight_format": formats.get("weight_format", "bf16"),
                            "kv_format": formats.get("kv_format", "bf16"),
                            "compute_format": None})  # fmt: skip
    state = json.dumps({"contexts": [4096.0] * 8})
    base = machine.load(ROOT / "machines" / f"{mach}.yaml").data

    def mk(workers: int = 1) -> Any:
        return sizing._Inverse(config, base, grid, prices, plan_json=plan_json,
                               state_json=state, groups=(1,), mode="hal",
                               workers=workers)  # fmt: skip

    top = mk(workers=8)  # also the shared planner cache for the baseline (counts are per run)
    # Plan the whole grid once, in parallel: both methods then read from this cache, so the
    # run is fast, and the planned counts below are counted per method, not from the cache.
    top.evaluate_many(list(itertools.product(*(range(len(g)) for g in top.grids))))
    top_t = top.evaluate(tuple(len(g) - 1 for g in top.grids)).tpot_s
    if top_t is None:
        return []
    rows = []
    for f in FACTORS:
        target = top_t * f
        exact = mk(workers=1)
        # Same plans as planning afresh (each machine has one best plan), read from the cache;
        # exact.memo still records every machine this search would plan.
        exact._plan = top.memo.__getitem__
        t0 = time.perf_counter()
        found = exact.search(target)
        dt = time.perf_counter() - t0
        exact.close()
        assert found is not None
        best = exact.evaluate(found).cost
        outcomes = []
        for order in itertools.permutations(range(len(grid))):
            idx, touched = greedy(top, target, order)
            assert idx is not None
            outcomes.append((top.evaluate(idx).cost, len(touched)))
        rows.append({
            "model": model, "machine": mach, "target_ms": target * 1e3,
            "exact_cost": best, "exact_planned": len(exact.memo), "exact_s": dt,
            "greedy_best": min(c for c, _ in outcomes) / best,
            "greedy_worst": max(c for c, _ in outcomes) / best,
            "greedy_planned": max(n for _, n in outcomes),
            "grid": math.prod(len(g) for g in exact.grids),
            "warnings": sorted(exact.warnings),
        })  # fmt: skip
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--output")
    args = ap.parse_args()
    rows = []
    for c in CASES:
        t0 = time.perf_counter()
        rows += run_case(*c)
        print(f"{c[0]} on {c[1]}: {time.perf_counter() - t0:.0f} s", file=sys.stderr, flush=True)
    lines = [
        "| model | machine | TPOT target (ms) | exact cost | planned (exact / grid) | "
        "one-at-a-time cost, best order | worst order | planned per order |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['machine']} | {r['target_ms']:.2f} | {r['exact_cost']:,.0f} | "
            f"{r['exact_planned']} / {r['grid']} | {r['greedy_best']:.2f}x | "
            f"{r['greedy_worst']:.2f}x | {r['greedy_planned']} |"
        )
    worse = [r for r in rows if r["greedy_best"] > 1 + 1e-9]
    wworse = [r for r in rows if r["greedy_worst"] > 1 + 1e-9]
    summary = (
        f"\n{len(rows)} cases. One parameter at a time is dearer than the exact answer in "
        f"{len(worse)} cases with the best order (max {max(r['greedy_best'] for r in rows):.2f}x) "
        f"and in {len(wworse)} with the worst order "
        f"(max {max(r['greedy_worst'] for r in rows):.2f}x). Warnings: "
        f"{sum(len(r['warnings']) for r in rows)}."
    )
    text = "\n".join(lines) + "\n" + summary + "\n"
    print(text)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
