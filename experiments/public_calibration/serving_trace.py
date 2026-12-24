"""Linear-time reduction of a closed-loop serving trace for offline calibration.

One colocated GPU group, no independent clock events. In this regime step
durations change wall time, never the order of decode, prefill or admission.
Use the ordinary cache and exact capacity probe. Record one tick per step
so request boundaries are integer indices, including equal-time arrivals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import serving
from lamport import public
from lamport import simulate as sim


@dataclass
class Trace:
    states: list[str]
    weights: np.ndarray
    request: np.ndarray
    state: np.ndarray


def trace(
    root: Path,
    base: dict[str, Any],
    p: public.Point,
    cm: Any,
    plan: str,
    *,
    lookahead: bool = False,
) -> Trace:
    """Mean TPOT weights and, only at low load, paths to first token."""
    states: list[str] = []
    timeline: list[int] = []
    popularity = public._expert_popularity(root, base, p)

    def register(pl: str, payload: str) -> float | None:
        t = cm.step_time(pl, payload)
        if t is None or not math.isfinite(t):
            return None
        states.append(payload)
        return float(len(states))

    lookup = sim.cached(serving._with_popularity(register, popularity))

    def tick(pl: str, payload: str) -> float | None:
        index = lookup(pl, payload)
        if index is None:
            return None
        timeline.append(int(index) - 1)
        return 1.0

    probe = sim.cached(serving._with_popularity(cm.step_time, popularity)).probe
    c = p.concurrency
    reqs = serving.requests(p.isl, p.osl, 12 * c, seed=serving.run_seed(p.id))[2 * c :]
    instance = sim.Instance("colocated", plan, c, serving.BUDGET)
    result = sim.simulate(
        sim._CachedStep(tick, probe), [instance], reqs, concurrency=c, lookahead=lookahead
    )
    if result.completed != len(reqs) or result.rejected:
        raise ValueError(f"{p.id}: incomplete replay")
    seq = np.asarray(timeline, dtype=int)
    ends = np.array([q.finish for q in reqs], dtype=int)
    intervals = np.array([q.output - 1 for q in reqs], dtype=int)
    if intervals.min() < 1 or ends.max() != len(seq):
        raise ValueError(f"{p.id}: expected complete multi-token requests")
    # Each step contributes to each active request's TPOT with weight
    # 1 / (number of requests * number of decode intervals of this request).
    starts = ends - intervals
    weight = 1.0 / (len(reqs) * intervals)
    change = np.zeros(len(seq) + 1)
    np.add.at(change, starts, weight)
    np.add.at(change, ends, -weight)
    active = np.cumsum(change)[:-1]
    weights = np.bincount(seq, weights=np.maximum(0, active), minlength=len(states))
    if active.min() < -1e-12 or abs(weights.sum() - 1) > 1e-9:
        raise ArithmeticError("invalid interval weights")
    request = state = np.empty(0, dtype=int)
    if c <= public.TTFT_MAX_CONCURRENCY:
        arrivals = np.array([q.arrival for q in reqs], dtype=int)
        if not np.array_equal(starts, [q.first_token for q in reqs]) or (starts <= arrivals).any():
            raise ArithmeticError("unexpected first-token boundary")
        request = np.repeat(np.arange(len(reqs)), starts - arrivals)
        state = np.concatenate([seq[i:j] for i, j in zip(arrivals, starts, strict=True)])
    return Trace(states, weights, request, state)
