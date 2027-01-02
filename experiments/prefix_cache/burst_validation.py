"""Check the session replay's burst behaviour against arXiv 2612.29390 (#485, decision 0025).

The paper (Valse, Samani, Jannesari, v2) proves that under greedy FCFS with an LRU prefix
cache, a session rate above the all-miss rate ``lambda_c`` eventually loses its hits, and
measures on an engine (Qwen2.5-7B on one A100, SGLang, a 300,000-token pool) how often a
burst of extra sessions traps a system running at 1.65 ``lambda_c``: 0/5, 3/5, 3/5, 4/5 and
5/5 runs for bursts of 25, 40, 50, 60 and 100 sessions (its own simulator: 3/45, 16/45,
28/45, 37/45, 45/45). Without a burst, 1.65 holds for 8,700 s, and 2.5 collapses within
11,200 s. It has no FreeInference result: its authors find that trace too thin to define an
arrival intensity.

This replays the same workload through Lamport's simulator: sessions of
``min(Geometric(1/15), 60)`` turns, a 2,000-token first prompt, 650 more tokens a turn (550
fresh, the previous 100 decoded), 100 output tokens, an exponential 5 s tool time between
turns. The model is Llama 3.1 8B on one A100 (the repository has no Qwen2.5-7B file), so
rates are multiples of this simulator's own ``lambda_c``, found by bisection with the cache
off. Differences from the paper, each stated where it matters: 16-token blocks, not whole
sessions; the cache counts only blocks no running request holds, beside a KV that admits
requests at their final length; finished sessions stay in the cache until evicted.

    uv run --no-sync python experiments/prefix_cache/burst_validation.py \\
        --out experiments/prefix_cache/burst_validation.json

A run is trapped when the follow-up turns sent in its last 3,000 s take less than 20% of
their prompt tokens from cache (the paper's test); the share of 1,000 s windows after the
first below that is reported too, as the paper's fraction of the day trapped.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from lamport import _core, burst, planner
from lamport import simulate as sim

ROOT = Path(__file__).resolve().parents[2]
BLOCK = 16
TRAILING_S = 3000.0
TRAPPED_BELOW = 0.2
WARMUP_S = 1000.0
WINDOW_S = 1000.0


def templates(n: int, seed: int) -> list[list[burst.Turn]]:
    """``n`` sessions of the paper's synthetic agent workload."""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        turns = 1
        while turns < 60 and rng.random() >= 1 / 15:
            turns += 1
        t = []
        for k in range(turns):
            prompt = 2000 + 650 * k
            t.append(burst.Turn(prompt=prompt, output=100,
                                blocks=tuple(range(-(-prompt // BLOCK))),
                                think_s=0.0 if k == 0 else rng.expovariate(1 / 5.0)))  # fmt: skip
        out.append(t)
    return out


def _setup(batch: int) -> tuple[sim.StepTime, str]:
    cm = _core.CostModel(str(ROOT / "models" / "llama-3.1-8b" / "config.json"),
                         str(ROOT / "machines" / "a100x8-nvlink.yaml"), "{}", None)  # fmt: skip
    r = planner.search_state(cm, {"weight_format": "bf16", "kv_format": "bf16"},
                             {"contexts": [8192.0] * batch}, 1)  # fmt: skip
    if r is None:
        raise SystemExit("no plan for one A100")
    return sim.cached(cm.step_time), json.dumps(r["plan"])


def run(step: sim.StepTime, pj: str, tpl: list[list[burst.Turn]], *, rate: float,
        horizon_s: float, seed: int, cache_tokens: int | None, batch: int,
        burst_n: int = 0, burst_at_s: float = 0.0) -> dict[str, Any]:  # fmt: skip
    reqs = burst.sessions(tpl, rate, horizon_s, seed=seed, burst=burst_n,
                          burst_at_s=burst_at_s)  # fmt: skip
    first = {id(r) for r in reqs if math.isfinite(r.arrival)}
    cache = None if cache_tokens is None else sim.BlockCache(cache_tokens // BLOCK, BLOCK)
    inst = sim.Instance("colocated", pj, batch, 8192, cache=cache)
    sim.simulate(step, [inst], reqs, horizon_s=horizon_s)
    sent = [r for r in reqs if math.isfinite(r.arrival) and r.arrival < horizon_s]
    tail = [r for r in sent if id(r) not in first and r.arrival >= horizon_s - TRAILING_S
            and r.prefilled >= r.prompt]  # fmt: skip
    tokens = sum(r.prompt for r in tail)
    hit = sum(r.cached for r in tail) / tokens if tokens else None
    windows = []
    for lo in range(int(WARMUP_S), int(horizon_s), int(WINDOW_S)):
        w = [r for r in sent if id(r) not in first and lo <= r.arrival < lo + WINDOW_S
             and r.prefilled >= r.prompt]  # fmt: skip
        tok = sum(r.prompt for r in w)
        if tok:
            windows.append(sum(r.cached for r in w) / tok)
    trapped_share = sum(h < TRAPPED_BELOW for h in windows) / len(windows) if windows else None
    outstanding = [sum(1 for r in sent if r.arrival < t and not r.rejected
                       and (r.finish is None or r.finish >= t))
                   for t in (horizon_s / 2, horizon_s)]  # fmt: skip
    return {"seed": seed, "sent": len(sent), "trailing_hit": hit,
            "trapped": hit is not None and hit < TRAPPED_BELOW,
            "trapped_share": trapped_share,
            "outstanding_mid_end": outstanding}  # fmt: skip


def _stable(
    step: sim.StepTime,
    pj: str,
    tpl: list[list[burst.Turn]],
    rate: float,
    *,
    batch: int,
    horizon_s: float,
    seeds: range,
) -> bool:
    """No cache: every seed ends the horizon with at most 10% (plus 8) more requests
    outstanding than at its middle."""
    for s in seeds:
        r = run(step, pj, tpl, rate=rate, horizon_s=horizon_s, seed=s, cache_tokens=None,
                batch=batch)  # fmt: skip
        mid, end = r["outstanding_mid_end"]
        if end > 1.1 * mid + 8:
            return False
    return True


def all_miss_rate(step: sim.StepTime, pj: str, tpl: list[list[burst.Turn]], *, batch: int,
                  horizon_s: float, iterations: int, seeds: range) -> float:  # fmt: skip
    """The highest session rate the simulator drains with no cache (:func:`_stable`), by
    doubling then bisection."""
    lo, hi = 0.0, 0.05
    while _stable(step, pj, tpl, hi, batch=batch, horizon_s=horizon_s, seeds=seeds):
        lo, hi = hi, 2 * hi
    for _ in range(iterations):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if _stable(step, pj, tpl, m, batch=batch, horizon_s=horizon_s,
                                    seeds=seeds) else (lo, m)  # fmt: skip
    return lo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--cache-tokens", type=int, default=300_000)
    ap.add_argument("--levels", type=float, nargs="+",
                    default=[0.5, 0.75, 0.9, 1.35, 1.65, 2.5])  # fmt: skip
    ap.add_argument("--bursts", type=int, nargs="+", default=[25, 40, 50, 60, 100])
    ap.add_argument("--burst-level", type=float, default=1.65)
    ap.add_argument("--horizon", type=float, default=8700.0)
    ap.add_argument("--burst-at", type=float, default=3600.0)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    t0 = time.time()
    step, pj = _setup(args.batch)
    tpl = templates(4000, seed=12)
    turns = sum(len(t) for t in tpl) / len(tpl)
    lam_c = all_miss_rate(step, pj, tpl, batch=args.batch, horizon_s=2 * args.horizon,
                          iterations=8, seeds=range(3))  # fmt: skip
    print(f"lambda_c {lam_c:.4f} sessions/s ({lam_c * turns:.3f} req/s, {turns:.1f} turns "
          f"per session) in {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    out: dict[str, Any] = {"paper": "arXiv 2612.29390 v2", "model": "llama-3.1-8b",
                           "machine": "a100x8-nvlink.yaml (one device)", "batch": args.batch,
                           "cache_tokens": args.cache_tokens, "block_tokens": BLOCK,
                           "horizon_s": args.horizon, "turns_per_session": turns,
                           "lambda_c": lam_c, "no_burst": [], "burst": []}  # fmt: skip
    seeds = range(args.seeds)
    for level in args.levels:
        rs = [run(step, pj, tpl, rate=level * lam_c, horizon_s=args.horizon, seed=s,
                  cache_tokens=args.cache_tokens, batch=args.batch) for s in seeds]  # fmt: skip
        n = sum(r["trapped"] for r in rs)
        out["no_burst"].append({"level": level, "trapped": n, "runs": rs})
        share = sum(r["trapped_share"] or 0 for r in rs) / len(rs)
        print(f"no burst, {level:g} lambda_c: trapped {n}/{len(rs)}, {share:.0%} of windows "
              f"({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
    for b in args.bursts:
        rs = [run(step, pj, tpl, rate=args.burst_level * lam_c, horizon_s=args.horizon,
                  seed=s, cache_tokens=args.cache_tokens, batch=args.batch, burst_n=b,
                  burst_at_s=args.burst_at) for s in seeds]  # fmt: skip
        n = sum(r["trapped"] for r in rs)
        out["burst"].append({"level": args.burst_level, "burst": b, "trapped": n, "runs": rs})
        print(f"burst {b} at {args.burst_level:g} lambda_c: trapped {n}/{len(rs)} "
              f"({time.time() - t0:.0f} s)", flush=True)  # fmt: skip
        args.out.write_bytes((json.dumps(out, indent=1) + "\n").encode("utf-8"))
    args.out.write_bytes((json.dumps(out, indent=1) + "\n").encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
