"""Opt-in robust pick for the fleet solve (#361): ``pd --deployment-graph --robust-pick``.

The outer solve returns one plan, the best at the model's nominal step times. On a model nobody
has measured, the step times are off by a factor that is largely shared by every configuration
(the error is systematic, not per configuration), so the nominal plan can sit right at the TPOT
target and miss it. This pick solves once per slow-down scenario, then keeps the plan with the
smallest worst-case shortfall over the scenarios.

A scenario is a factor ``k`` on every predicted TPOT: the quantiles of measured/predicted mean TPOT
on held-out models of the public corpus (``calibrations/public/robust.json``, written by
``experiments/robust_fleet/regret.py``). A plan with a fixed layout and batch meets the target in
scenario ``k`` when ``k <= target / its nominal TPOT`` (its headroom), and its throughput scales by
``1/k`` like every other plan's, so the factor cancels from the shortfall: a plan's shortfall in
a scenario is ``1 - value / best value among plans that meet the target there``, and 1 where it
misses.
Value is the rate (highest-rate solve) or ``1 / cost`` (cheapest at a rate).

What the evidence supports, and what it does not: on 484 held-out decisions (32 model-machine
clusters) the pick cut missed TPOT targets from 14% to 1% (90% interval of the cut: 9 to 18
points) at no clear throughput cost (mean regret +0.5 points, interval -4.4 to +5.3). It was
proposed to cut mean regret by 20% and does not; the miss rate is the criterion it is offered on,
chosen after the regret test (#361, decision 0022). TPOT only: TTFT under load has its own error
(#360), and a scenario can't repair an error the model has no parameter for.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lamport import public

SCHEMA = "robust-scenarios-v1"


@dataclass(frozen=True)
class Scenarios:
    """Slow-down factors on predicted TPOT and where they came from."""

    factors: tuple[float, ...]
    quantiles: tuple[float, ...]
    evidence: dict[str, Any]
    path: Path


def load(path: str | Path | None = None) -> Scenarios:
    """The shipped scenarios (``calibrations/public/robust.json``), or ``path``'s."""
    p = Path(path) if path is not None else public.public_dir() / "robust.json"
    doc = json.loads(p.read_text(encoding="utf-8"))
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{p}: not a {SCHEMA} file")
    k = tuple(float(x) for x in doc["tpot_factors"])
    if not k or any(not (math.isfinite(x) and x > 0) for x in k):
        raise ValueError(f"{p}: tpot_factors must be positive numbers")
    return Scenarios(k, tuple(float(q) for q in doc["quantiles"]), dict(doc.get("evidence", {})), p)


@dataclass(frozen=True)
class Candidate:
    """One plan: its value (higher is better), the largest factor it still meets the TPOT
    target at, and the scenario it was solved for."""

    value: float
    headroom: float
    solved_for: float


def shortfalls(cands: Sequence[Candidate], factors: Sequence[float]) -> list[list[float | None]]:
    """``[candidate][scenario]``: shortfall from the best plan meeting the target in that
    scenario (1 where the candidate misses it); None where no candidate meets it (the scenario
    can't rank them)."""
    out: list[list[float | None]] = [[] for _ in cands]
    for k in factors:
        ok = [c.value for c in cands if c.headroom >= k * (1 - 1e-9)]
        top = max(ok, default=0.0)
        for i, c in enumerate(cands):
            if top <= 0:
                out[i].append(None)
            elif c.headroom >= k * (1 - 1e-9):
                out[i].append(1 - c.value / top)
            else:
                out[i].append(1.0)
    return out


def pick(cands: Sequence[Candidate], factors: Sequence[float]) -> tuple[int, list[float]] | None:
    """The candidate with the smallest worst-case shortfall, and every candidate's worst case;
    ties go to the higher value. None without candidates."""
    if not cands:
        return None
    s = shortfalls(cands, factors)
    worst = [max((x for x in row if x is not None), default=0.0) for row in s]
    best = min(range(len(cands)), key=lambda i: (round(worst[i], 12), -cands[i].value))
    return best, worst


def headroom(sol: dict[str, Any], target_s: float) -> float:
    """``target / the largest nominal TPOT`` over a solution's decoding runs (``read``'s
    ``tpot_s``); infinite with none (prefill only cannot happen in a full solution)."""
    tp = [r["tpot_s"] for r in sol["runs"] if r.get("tpot_s") is not None]
    return target_s / max(tp) if tp else math.inf


def value(sol: dict[str, Any], rate: float | None) -> float:
    """Higher is better: the rate for the highest-rate solve, ``1 / cost`` at a target rate."""
    if rate is None:
        return float(sol["requests_per_s"])
    c = sol.get("cost")
    return 1.0 / float(c) if c else math.inf


def solve(
    make: Callable[[float], Any],
    tpot_s: float,
    rate: float | None,
    scenarios: Scenarios,
    nominal: tuple[Any, dict[str, Any] | None],
    *,
    exact: bool = False,
) -> dict[str, Any]:
    """Score the nominal plan (``nominal``: its sizer and solution, at ``tpot_s``) and the plan
    solved at ``tpot_s / k`` for each scenario ``k`` (``make(target)`` builds the graph sizer at a
    TPOT target; a factor within 1% of 1 reuses the nominal solve) in every scenario, and keep
    the robust one. Returns the ``robust`` block of ``pd-graph-v1``: ``pick`` and ``nominal``
    index ``candidates`` (``pick`` None if no plan meets the targets in any scenario); the
    ``sizers`` entry (dropped before writing JSON) is each candidate's sizer, for its record."""
    cands: list[Candidate] = []
    rows: list[dict[str, Any]] = []
    sizers: list[Any] = []

    def add(gs: Any, sol: dict[str, Any] | None, k: float) -> int | None:
        if sol is None:
            return None
        sol = {key: v for key, v in sol.items() if key != "currency"}
        c = Candidate(value(sol, rate), headroom(sol, tpot_s), k)
        for i, d in enumerate(cands):
            if (abs(c.value - d.value) <= 1e-9 * max(abs(c.value), 1.0)
                    and abs(c.headroom - d.headroom) <= 1e-9 * max(c.headroom, 1.0)):  # fmt: skip
                return i  # the same plan from another scenario
        cands.append(c)
        rows.append({"solved_for_factor": k, "tpot_target_s": tpot_s / k,
                     "headroom": c.headroom, "solution": sol})  # fmt: skip
        sizers.append(gs)
        return len(cands) - 1

    n = add(nominal[0], nominal[1], 1.0)
    for k in scenarios.factors:
        if abs(k - 1) < 0.01:
            continue
        gs = make(tpot_s / k)
        add(gs, gs.solve(rate, exact=exact), k)
    got = pick(cands, scenarios.factors)
    if got is not None:
        for row, w, s in zip(rows, got[1], shortfalls(cands, scenarios.factors), strict=True):
            row["worst_shortfall"] = w
            row["shortfall"] = s
    return {
        "scenarios": {
            "tpot_factors": list(scenarios.factors),
            "quantiles": list(scenarios.quantiles),
            "file": str(scenarios.path),
            "evidence": scenarios.evidence,
        },
        "objective": "highest rate" if rate is None else "lowest cost",
        "requests_per_s": rate,
        "candidates": rows,
        "pick": None if got is None else got[0],
        "nominal": n,
        "sizers": sizers,
    }


def record_sizer(result: dict[str, Any], default: Any, at_rate: bool) -> Any:
    """Pop the ``sizers`` from ``result``'s robust blocks (they are not JSON) and return the
    sizer of the pick a deployment record describes: the target rate's (``at_rate``) or the
    highest rate's; ``default`` without a robust block or a pick."""
    rb = result.get("robust")
    if rb is None:
        return default
    blocks = [rb["highest"], *rb.get("rows", [])]
    b = blocks[-1] if at_rate else blocks[0]
    got = default if b["pick"] is None else b["sizers"][b["pick"]]
    for x in blocks:
        x.pop("sizers")
    return got


def report_lines(rb: dict[str, Any], lines: Callable[[dict[str, Any]], list[str]]) -> list[str]:
    """Plain-text lines for the ``robust`` block; ``lines`` formats one solution."""
    k = rb["scenarios"]["tpot_factors"]
    ev = rb["scenarios"]["evidence"]
    head = (f"robust pick over {len(k)} TPOT scenarios (x{min(k):.2f} to x{max(k):.2f}, held-out "
            f"models of the public corpus)")  # fmt: skip
    if ev:
        head += (
            f": cut missed TPOT targets {100 * ev['missed_nominal']:.0f}% -> "
            f"{100 * ev['missed_robust']:.0f}% on {ev['decisions']} held-out decisions"
        )
    out = [head]
    if rb["pick"] is None:
        return [*out, "  no scenario has a deployment that meets the targets"]
    i, n = rb["pick"], rb["nominal"]
    c = rb["candidates"][i]
    first, *rest = lines(c["solution"])
    same = "same as the nominal plan" if i == n else "differs from the nominal plan"
    out.append(f"  pick ({same}; meets TPOT up to x{c['headroom']:.2f} slower, worst shortfall "
               f"{100 * c['worst_shortfall']:.0f}%): {first}")  # fmt: skip
    out += [f"  {x}" for x in rest]
    if n is not None and n != i:
        m = rb["candidates"][n]
        out.append(f"  nominal plan meets TPOT up to x{m['headroom']:.2f} slower, worst shortfall "
                   f"{100 * m['worst_shortfall']:.0f}%")  # fmt: skip
    return out
