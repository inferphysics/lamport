"""Does Lamport rank configurations correctly, and what does its choice cost?

Usage: ``python experiments/public_calibration/ranking.py`` (after ``fetch_inferencemax.py``).

InferenceMAX measures one model at several tensor-parallel sizes on one GPU, engine image,
workload and concurrency. For every such group this asks three questions of the cost model,
each answered with **held-out** predictions (every benchmark run predicted by a public
calibration fitted to the machine's other runs) and with the uncalibrated model:

1. **Paired error** (``cost-model.md`` §12): for two configurations A and B,
   ``ln(pred_A / pred_B) - ln(meas_A / meas_B)``. Its spread sets the tie band: two plans
   predicted closer than the band are not reliably ordered.
2. **Ranking**: how often the faster configuration (TPOT) and the more efficient one (output
   tokens/s per GPU, ``C / (TPOT * TP)``) is predicted as such; also for pairs predicted more
   than 10% and 20% apart.
3. **Decision regret**: the deployment choice "the TP with the most output per GPU whose TPOT
   meets the target", for targets of 10, 20 and 40 ms. Regret is the measured shortfall of
   Lamport's pick against the best measured choice; a pick that misses the target in measurement
   counts as a violation; predicting that no TP meets it (a feasible one existed) counts as
   declined. Baselines: always TP=8, and the smallest TP that holds the model.

Only the corpus's mean-TPOT rows are used; its TTFT and throughput rows for the same runs are
left out, so each group holds one row per TP.

Writes ``results/public_calibration/ranking.json`` and prints a summary.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations" / "public" / "corpus" / "inferencemax.yaml"
RESULTS = ROOT / "results" / "public_calibration"
PARAMS = ("bw", "hop", "c0")
ENGINES = ("vllm", "trtllm")
TARGETS_MS = (10.0, 20.0, 40.0)
MARGINS = (0.05, 0.10, 0.15, 0.20)  # pick with predicted TPOT <= target / (1 + margin)


@dataclass(frozen=True)
class Row:
    point: public.Point
    held_out: float  # predicted TPOT, s, by a fit that never saw this run
    uncalibrated: float

    @property
    def measured(self) -> float:
        return self.point.value

    def per_gpu(self, tpot: float) -> float:
        return self.point.concurrency / (tpot * self.point.tp)


def held_out_rows(pts: Sequence[public.Point]) -> list[Row]:
    rows = []
    for name, engine in sorted({(p.machine, p.engine) for p in pts}):
        base = machine.load(ROOT / "machines" / f"{name}.yaml").data
        sp = public.space(base, PARAMS)
        pr = public.Predictor(ROOT, base, sp)
        usable = []
        for p in pts:
            if p.machine != name or p.engine != engine:
                continue
            try:
                pr.predict(p, sp.start)
            except ValueError:
                continue
            usable.append(p)
        if len({p.source.url for p in usable}) < 2:
            continue
        for h in public.leave_one_source_out(ROOT, name, usable, PARAMS):
            rows.append(Row(h.point, h.predicted, h.uncalibrated))
    return rows


def groups(rows: Sequence[Row]) -> dict[tuple[Any, ...], list[Row]]:
    g: dict[tuple[Any, ...], list[Row]] = defaultdict(list)
    for r in rows:
        p = r.point
        g[(p.machine, p.engine, p.engine_version, p.model, p.weight_format, p.isl, p.osl,
           p.concurrency)].append(r)  # fmt: skip
    return {k: sorted(v, key=lambda r: r.point.tp) for k, v in g.items() if len(v) > 1}


def _pairs(gs: dict[tuple[Any, ...], list[Row]]) -> list[tuple[Row, Row]]:
    out = []
    for rows in gs.values():
        by_tp = {r.point.tp: r for r in rows}  # one point per TP in a group
        out += list(itertools.combinations(sorted(by_tp.values(), key=lambda r: r.point.tp), 2))
    return out


def paired(pairs: Sequence[tuple[Row, Row]], pred: Callable[[Row], float]) -> dict[str, Any]:
    err, tpot_ok, gpu_ok, gaps = [], [], [], []
    for a, b in pairs:
        pa, pb = pred(a), pred(b)
        e = math.log(pa / pb) - math.log(a.measured / b.measured)
        err.append(e)
        gap = abs(math.log(pa / pb))
        gaps.append(gap)
        tpot_ok.append((pa < pb) == (a.measured < b.measured))
        gpu_ok.append((a.per_gpu(pa) > b.per_gpu(pb)) == (a.per_gpu(a.measured)
                                                         > b.per_gpu(b.measured)))  # fmt: skip
    e = np.abs(np.array(err))
    g = np.array(gaps)
    t = np.array(tpot_ok)
    u = np.array(gpu_ok)

    def acc(mask: np.ndarray, x: np.ndarray) -> dict[str, Any]:
        return {"n": int(mask.sum()), "accuracy": float(x[mask].mean()) if mask.any() else None}

    bins = {}
    for lo, hi in ((0.0, 0.05), (0.05, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.30),
                   (0.30, 0.50), (0.50, math.inf)):  # fmt: skip
        m = (g > math.log1p(lo)) & (g <= math.log1p(hi))
        bins[f"{lo:.2f}-{hi:.2f}"] = acc(m, t)

    return {
        "pairs": len(pairs),
        "tpot_ranking_by_predicted_gap": bins,
        "paired_error": {
            "median": float(np.expm1(np.median(e))),
            "p80": float(np.expm1(np.percentile(e, 80))),
            "p90": float(np.expm1(np.percentile(e, 90))),
            "p95": float(np.expm1(np.percentile(e, 95))),
        },
        "tpot_ranking": acc(np.ones_like(t, bool), t),
        "per_gpu_ranking": acc(np.ones_like(u, bool), u),
        "per_gpu_ranking_gap_10pct": acc(g > math.log(1.10), u),
        "per_gpu_ranking_gap_20pct": acc(g > math.log(1.20), u),
    }


def regret(
    gs: dict[tuple[Any, ...], list[Row]], choose: Callable[[list[Row], float], Row | None]
) -> dict[str, Any]:
    out = {}
    for target_ms in TARGETS_MS:
        target = target_ms / 1e3
        losses, violations, declined, n = [], 0, 0, 0
        for rows in gs.values():
            by_tp = list({r.point.tp: r for r in rows}.values())
            ok = [r for r in by_tp if r.measured <= target]
            if not ok:
                continue  # no measured TP meets the target: nothing to choose well
            best = max(r.per_gpu(r.measured) for r in ok)
            pick = choose(by_tp, target)
            n += 1
            if pick is None:  # predicted that no TP meets the target: says so, picks nothing
                declined += 1
                continue
            if pick.measured > target:
                violations += 1
                continue
            losses.append(1 - pick.per_gpu(pick.measured) / best)
        arr = np.array(losses) if losses else np.zeros(1)
        out[f"{target_ms:g}ms"] = {
            "decisions": n,
            "violations": violations,
            "declined": declined,
            "optimal": int(np.sum(arr < 1e-9)) if losses else 0,
            "mean_shortfall": float(arr.mean()) if losses else None,
            "p90_shortfall": float(np.percentile(arr, 90)) if losses else None,
        }
    return out


def by_prediction(
    pred: Callable[[Row], float], margin: float = 0.0
) -> Callable[[list[Row], float], Row | None]:
    """Most output per GPU among TPs predicted to meet ``target / (1 + margin)``."""

    def choose(rows: list[Row], target: float) -> Row | None:
        ok = [r for r in rows if pred(r) * (1 + margin) <= target]
        return max(ok, key=lambda r: r.per_gpu(pred(r))) if ok else None

    return choose


def always_tp8(rows: list[Row], target: float) -> Row | None:
    return max(rows, key=lambda r: r.point.tp)


def smallest_tp(rows: list[Row], target: float) -> Row | None:
    return min(rows, key=lambda r: r.point.tp)


def main() -> int:
    pts = [p for p in public.load_corpus(CORPUS) if p.engine in ENGINES and p.metric == "tpot"]
    rows = held_out_rows(pts)
    gs = groups(rows)
    pairs = _pairs(gs)
    result = {
        "rows": len(rows),
        "groups": len(gs),
        "paired": {
            "held_out_calibrated": paired(pairs, lambda r: r.held_out),
            "uncalibrated": paired(pairs, lambda r: r.uncalibrated),
        },
        "regret": {
            "lamport_held_out_calibrated": regret(gs, by_prediction(lambda r: r.held_out)),
            **{
                f"lamport_held_out_calibrated_margin_{m:.2f}": regret(
                    gs, by_prediction(lambda r: r.held_out, m)
                )
                for m in MARGINS
            },
            "lamport_uncalibrated": regret(gs, by_prediction(lambda r: r.uncalibrated)),
            "always_tp8": regret(gs, always_tp8),
            "smallest_tp": regret(gs, smallest_tp),
        },
    }
    per_machine = {}
    for name in sorted({k[0] for k in gs}):
        sub = {k: v for k, v in gs.items() if k[0] == name}
        per_machine[name] = paired(_pairs(sub), lambda r: r.held_out)
    result["paired_by_machine"] = per_machine
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "ranking.json").write_bytes(json.dumps(result, indent=2).encode("utf-8"))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
