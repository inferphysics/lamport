"""Trace-driven decode simulator for Q3-HAL (``docs/headroom-test.md`` §12).

One instance, one split, continuous batching. Each step: chunked prefill of the head of the
prefill queue (token budget) plus one decode token for every running request, costed with
``CostModel.step``. Arms differ only in how weights are placed over time:

- ``static``: one weight placement for the whole trace (B3's budget).
- ``dynamic``: re-planned every ``replan_s`` with the HAL-mode placement MILP on the current
  batch; applied only if the predicted gain over the next interval exceeds the move cost; the move
  cost (bytes moved / slowest weight path bandwidth) is added to the next step.

In both arms KV fills the fast tier left after weights, then the next KV-capable device tier
(the same rule, so KV management is not what differs). Admission is FIFO while the KV of admitted
requests at their final length fits.
"""

from __future__ import annotations

import dataclasses
import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from lamport.reference.costmodel import CostModel, Plan, State, fmt_bytes
from lamport.reference.placement import solve

Arm = Literal["static", "dynamic"]


@dataclass
class Request:
    arrival: float
    prompt: int
    output: int
    prefilled: int = 0
    generated: int = 0
    first_token: float | None = None
    finish: float | None = None


def load_trace(path: Path, limit: int) -> list[Request]:
    """Mooncake JSONL (timestamp in ms) or Azure CSV, first ``limit`` requests, t0 = 0."""
    reqs: list[Request] = []
    if path.suffix == ".jsonl":
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                reqs.append(Request(d["timestamp"] / 1e3, d["input_length"], d["output_length"]))
                if len(reqs) >= limit:
                    break
    else:
        import csv
        from datetime import datetime

        with open(path, encoding="utf-8") as f:
            rows = csv.DictReader(f)
            for row in rows:
                ts = datetime.fromisoformat(row["TIMESTAMP"][:26]).timestamp()
                reqs.append(Request(ts, int(row["ContextTokens"]), int(row["GeneratedTokens"])))
                if len(reqs) >= limit:
                    break
    t0 = min(r.arrival for r in reqs)
    for r in reqs:
        r.arrival -= t0
        r.output = max(1, r.output)
    return reqs


@dataclass
class Placement:
    """Weight placement plus what the KV rule needs."""

    plan: Plan  # layer_placement holds weights (and expert) fractions; KV filled per step
    fast_free: list[float]  # per stage: fast-tier bytes left after weights and heads
    kv_tier: str  # next KV-capable device tier
    weight_bytes: dict[str, float]  # per tier, worst stage (for move costs)


def _placement(cm: CostModel, plan: Plan, state: State) -> Placement:
    mv = cm.mv
    tiers = mv.tier_order
    fast = tiers[0]
    kv_tier = next(t for t in tiers[1:] if mv.tiers[t]["kind"] not in {"host", "nvme"}
                   and "kv" in mv.tiers[t]["uses"])  # fmt: skip
    probe = dataclasses.replace(plan, placement={**plan.placement, "kv": {kv_tier: 1.0}})
    used, limit = cm._capacity(probe, State(contexts=np.zeros(1)), _stages(cm, probe))
    stages = _stages(cm, probe)
    free = []
    for stage in stages:
        w = sum(cm._layer_weight_bytes(layer, probe)[fast] for layer in stage)
        free.append(limit[fast] - w)
    emb = cm.model.vocab * cm.model.hidden * 2.0 / plan.tp
    free[0] -= emb
    free[-1] -= emb
    return Placement(probe, free, kv_tier, used)


def _stages(cm: CostModel, plan: Plan) -> list[list]:  # type: ignore[type-arg]
    layers = list(cm.model.layers)
    out, i = [], 0
    for n in plan.stages(len(layers)):
        out.append(layers[i : i + n])
        i += n
    return out


def _with_kv(cm: CostModel, pl: Placement, state: State) -> Plan:
    """KV rule: fill the fast tier left after weights, then the next KV tier (per stage)."""
    fast = cm.mv.tier_order[0]
    plan = pl.plan
    lp = {k: dict(v) for k, v in plan.layer_placement.items()}
    tokens = float(np.sum(state.contexts)) + state.prefill_context + state.prefill_tokens
    kvb = fmt_bytes(plan.kv_format)
    for stage, free in zip(_stages(cm, plan), pl.fast_free, strict=True):
        kv = sum(
            tokens * layer.kv_elements_per_token * kvb * cm._kv_share(layer, plan)
            for layer in stage
        )
        f = 1.0 if kv <= 0 else min(1.0, max(free, 0.0) / kv)
        frac = {fast: 1.0} if f >= 1 else ({pl.kv_tier: 1.0} if f <= 0 else
                                           {fast: f, pl.kv_tier: 1.0 - f})  # fmt: skip
        for layer in stage:
            lp.setdefault(layer.index, {})["kv"] = frac
    return dataclasses.replace(plan, layer_placement=lp)


@dataclass
class SimResult:
    arm: str
    requests: list[Request]
    sim_time: float
    moved_bytes: float
    replans: int
    steps: int
    notes: list[str] = field(default_factory=list)

    def metrics(self, tpot_target: float) -> dict[str, float]:
        done = [r for r in self.requests if r.finish is not None and r.first_token is not None]
        tpot = np.array([(r.finish - r.first_token) / max(r.output - 1, 1) for r in done])  # type: ignore[operator]
        ttft = np.array([r.first_token - r.arrival for r in done])  # type: ignore[operator]
        good = sum(r.output for r, t in zip(done, tpot, strict=True) if t <= tpot_target)
        return {
            "completed": len(done),
            "goodput_tok_s": good / self.sim_time if self.sim_time else 0.0,
            "attainment": float(np.mean(tpot <= tpot_target)) if done else 0.0,
            "tpot_p50_ms": float(np.percentile(tpot, 50) * 1e3) if done else float("nan"),
            "tpot_p99_ms": float(np.percentile(tpot, 99) * 1e3) if done else float("nan"),
            "ttft_p50_s": float(np.percentile(ttft, 50)) if done else float("nan"),
            "ttft_p99_s": float(np.percentile(ttft, 99)) if done else float("nan"),
            "moved_gb_per_s": self.moved_bytes / self.sim_time / 1e9 if self.sim_time else 0.0,
            "replans": self.replans,
            "steps": self.steps,
        }


def simulate(
    cm: CostModel,
    static_plan: Plan,
    trace: list[Request],
    arm: Arm,
    *,
    max_batch: int = 64,
    prefill_budget: int = 2048,
    replan_s: float = 1.0,
    kv_capacity_tokens: float,
    stepper: Any = None,
) -> SimResult:
    """``stepper`` (e.g. ``fast.RustStepper``) replaces ``cm.step`` for the per-step cost."""

    def cycle(plan: Plan, st: State) -> float:
        if stepper is not None:
            return float(stepper.cycle(plan, st))
        return cm.step(plan, st).cycle

    reqs = [dataclasses.replace(r) for r in trace]
    pending = deque(sorted(reqs, key=lambda r: r.arrival))
    prefill_q: deque[Request] = deque()
    running: list[Request] = []
    t, kv_reserved, moved, replans, steps = 0.0, 0.0, 0.0, 0, 0
    pl = _placement(cm, static_plan, State(contexts=np.ones(1)))
    next_replan, extra = replan_s, 0.0
    slow_bw = min(cm.mv.tier_bw(x) for x in cm.mv.tier_order[:2])
    while pending or prefill_q or running:
        if not prefill_q and not running and pending and pending[0].arrival > t:
            t = pending[0].arrival
        while pending and pending[0].arrival <= t and len(running) + len(prefill_q) < max_batch:
            r = pending[0]
            need = r.prompt + r.output
            if kv_reserved + need > kv_capacity_tokens:
                break
            kv_reserved += need
            prefill_q.append(pending.popleft())
        # Build the step: decode tokens for running requests + one prefill chunk.
        ctx = np.array([r.prompt + r.generated for r in running], dtype=np.float64)
        chunk, chunk_ctx, head = 0, 0, None
        if prefill_q:
            head = prefill_q[0]
            chunk = min(prefill_budget, head.prompt - head.prefilled)
            chunk_ctx = head.prefilled
        state = State(contexts=ctx if len(ctx) else np.zeros(0), prefill_tokens=chunk,
                      prefill_context=chunk_ctx)  # fmt: skip
        if len(ctx) == 0 and chunk == 0:
            break
        if len(ctx) == 0:
            state = dataclasses.replace(state, contexts=np.zeros(1))  # prefill-only step
        if arm == "dynamic" and t >= next_replan and len(running) > 0:
            next_replan = t + replan_s
            cand = solve(cm, dataclasses.replace(static_plan, layer_placement={}), state, "hal")
            if cand is not None and cand.step.feasible:
                new = _placement(cm, cand.plan, state)
                cur = cycle(_with_kv(cm, pl, state), state)
                nxt = cycle(_with_kv(cm, new, state), state)
                move = sum(abs(new.weight_bytes[k] - pl.weight_bytes[k])
                           for k in pl.weight_bytes) / 2  # fmt: skip
                if (cur - nxt) * (replan_s / max(cur, 1e-9)) > move / slow_bw:
                    pl, extra = new, extra + move / slow_bw
                    moved += move
                    replans += 1
        dt = cycle(_with_kv(cm, pl, state), state) + extra
        extra = 0.0
        t += dt
        steps += 1
        for r in running:
            r.generated += 1
        for r in [r for r in running if r.generated >= r.output]:
            r.finish = t
            running.remove(r)
            kv_reserved -= r.prompt + r.output
        if head is not None:
            head.prefilled += chunk
            if head.prefilled >= head.prompt:
                prefill_q.popleft()
                head.first_token = t
                head.generated = 1
                if head.generated >= head.output:
                    head.finish = t
                    kv_reserved -= head.prompt + head.output
                else:
                    running.append(head)
    return SimResult(arm, reqs, t, moved, replans, steps)
