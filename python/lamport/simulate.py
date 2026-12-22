"""Trace-driven simulation of serving instances (issues #10 and #11).

Requests arrive (Poisson, or gamma with a given coefficient of variation for burstier traffic)
with lengths drawn from a ``workload-v1`` file by the same seeded sampler ``lamport bench``
uses. Each instance runs continuous batching as vLLM and SGLang do: every step decodes one token
for each running request and prefills from the head of the queue within a token budget and
the KV room (a step that doesn't fit is retried with half the prefill tokens); the step's
time is Lamport's cost model evaluated on that exact batch (``CostModel.step_time``).

Three instance kinds:

* ``colocated``: prefill and decode on the same instance (chunked prefill).
* ``prefill``: prompts only, in chunks; a finished prompt's KV is sent to a decode instance
  (``transfer_s(prompt)`` later).
* ``decode``: receives requests with their KV and generates; the first token comes from its
  first decode step.

Requests go to the least-loaded instance of the right kind (outstanding tokens); requests
arriving at the same instant are queued before a step starts, so they batch together. Arrivals
are open loop (a schedule) or closed loop (``concurrency=C``: each finishing request's client
issues the next, as ``vllm bench serve --max-concurrency C`` does). The result
gives TTFT and TPOT percentiles, throughput, and the share of requests meeting the targets.

Admission (issue #270): a request joins a colocated or decode instance's running batch only
while the batch is below the plan's batch size and the batch's KV, every request at its final
length (prompt plus output), fits the instance's memory, as the cost model judges it. Otherwise
it waits in the queue, so its wait shows in TTFT. Reserving each request's full output is
SGLang's conservative admission with no early release; vLLM admits on current need and
preempts on overflow, which this simulator doesn't model, so admission here can only be the
same or later. A request that can't fit even alone is rejected and never completes; so is one
whose prompt a prefill instance can't hold.

Approximations: when a step prefills pieces of several prompts, the cost model sees one prefill
of their total tokens at their token-weighted mean context; a prompt is prefilled before its
decode starts (no preemption).
"""

from __future__ import annotations

import functools
import heapq
import json
import math
import random
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from lamport import bench

Kind = Literal["colocated", "prefill", "decode"]


@dataclass
class Req:
    """One simulated request."""

    arrival: float
    prompt: int
    output: int
    images: float = 0.0  # encoded with the request's first prefill chunk
    prefilled: int = 0
    generated: int = 0
    first_token: float | None = None
    finish: float | None = None
    rejected: bool = False  # too long for the instance it was routed to; never served


@dataclass
class Instance:
    """One engine instance: a plan (cost-model JSON) and its limits."""

    kind: Kind
    plan_json: str
    max_batch: int
    budget: int  # prefill tokens per step (colocated: including the decodes)
    # The instance's own cost model, when it runs on a different machine from the others
    # (prefill on one machine file, decode on another); ``None`` uses the run's.
    step_time: StepTime | None = None
    queue: deque[Req] = field(default_factory=deque)
    running: list[Req] = field(default_factory=list)
    busy_until: float | None = None
    steps: int = 0

    def load(self) -> int:
        """Outstanding tokens: prompts to prefill here, plus outputs still to generate."""
        q = sum(r.prompt - r.prefilled + (0 if self.kind == "prefill" else r.output)
                for r in self.queue)  # fmt: skip
        if self.kind != "prefill":
            q += sum(r.output - r.generated for r in self.running)
        return q


def arrivals(
    workload: str, rate: float, n: int, *, seed: int = 0, cv: float = 1.0,
    max_model_len: int | None = None, images: float = 0.0,
) -> list[Req]:  # fmt: skip
    """``n`` requests at ``rate`` per second (gamma inter-arrivals with coefficient of variation
    ``cv``; 1 is Poisson), lengths from the workload, each with ``images`` images (the
    workload's mean ``images_per_request``)."""
    reqs, _ = bench.requests_from(n, seed, workload=workload, max_model_len=max_model_len)
    rng = random.Random(seed ^ 0xA77)
    shape = 1.0 / (cv * cv)
    t, out = 0.0, []
    for r in reqs:
        t += rng.gammavariate(shape, 1.0 / (shape * rate))
        out.append(Req(t, r.prompt_tokens, max(1, r.output_tokens), images))
    return out


StepTime = Callable[[str, str], "float | None"]


@dataclass(frozen=True)
class _CachedStep:
    timed: StepTime
    probe: StepTime

    def __call__(self, plan_json: str, state_json: str) -> float | None:
        return self.timed(plan_json, state_json)


def cached(step_time: StepTime, quantum: int = 128) -> StepTime:
    """``step_time`` memoised on the step's shape: decodes, total decode context rounded to
    ``quantum`` tokens, prefill tokens and prefill context rounded likewise. Neighbouring steps
    differ by one token per request, so this changes step times by a small fraction while
    cutting cost-model calls several-fold (``tests/python/test_simulate.py`` bounds the error).
    ``quantum`` 0 disables it."""
    if quantum <= 0:
        return step_time
    memo: dict[tuple[str, int, int, int, int, float], float | None] = {}

    def f(plan_json: str, state_json: str) -> float | None:
        st = json.loads(state_json)
        ctx = st["contexts"]
        key = (plan_json, len(ctx), round(sum(ctx) / quantum), st.get("prefill_tokens", 0),
               round(st.get("prefill_context", 0) / quantum),
               st.get("prefill_images", 0.0))  # fmt: skip
        if key not in memo:
            memo[key] = step_time(plan_json, state_json)
        return memo[key]

    # Admission is a hard capacity check. A rounded key can admit an oversized request,
    # reject a smaller one, or seed the next decode time with a future context. Reuse
    # only an identical probe while the same batch waits for a request to finish.
    probe = (
        step_time.probe
        if isinstance(step_time, _CachedStep)
        else functools.lru_cache(maxsize=1)(step_time)
    )
    return _CachedStep(f, probe)


def _feasible(step_time: StepTime, inst: Instance, state: dict[str, Any]) -> bool:
    probe = step_time.probe if isinstance(step_time, _CachedStep) else step_time
    t = probe(inst.plan_json, json.dumps(state))
    return t is not None and math.isfinite(t)


def _fits(step_time: StepTime, inst: Instance, reqs: Sequence[Req]) -> bool:
    """Whether ``reqs`` fit the instance's KV together at their final lengths (prompt plus
    output): the cost model gives a finite decode step for that batch."""
    state = {"contexts": [float(r.prompt + r.output) for r in reqs]}
    return _feasible(step_time, inst, state)


def _prompt_fits(step_time: StepTime, inst: Instance, r: Req) -> bool:
    """Whether a prefill instance can hold ``r``'s whole prompt in KV (its last prefill token
    at the prompt's full context)."""
    state = {"contexts": [1.0], "prefill_tokens": 1, "prefill_context": r.prompt - 1}
    return _feasible(step_time, inst, state)


def _admit(inst: Instance, now: float, step_time: StepTime) -> list[Req]:
    """Move queued requests into the running batch, in order, while the batch is below
    ``max_batch`` and its KV, every request at its final length, still fits. A request that
    doesn't fit waits at the head of the queue until running requests finish (as vLLM's and
    SGLang's schedulers hold requests back for KV); one that doesn't fit even alone can never
    run here and is returned, rejected."""
    rejected: list[Req] = []
    while (
        inst.queue
        and len(inst.running) < inst.max_batch
        and (inst.kind == "decode" or inst.queue[0].arrival <= now)
    ):
        head = inst.queue[0]
        if not _fits(step_time, inst, [*inst.running, head]):
            if inst.running:
                break
            rejected.append(inst.queue.popleft())
            continue
        inst.running.append(inst.queue.popleft())
    return rejected


def _batch(inst: Instance, now: float,
           limit: int | None = None) -> tuple[dict[str, Any], list[tuple[Req, int]]]:  # fmt: skip
    """The next step's cost-model state and the prefill pieces it carries, at most ``limit``
    prefill tokens (default: the instance's budget). Admission (``_admit``) runs first."""
    decoding = [r for r in inst.running if r.prefilled >= r.prompt]
    contexts = [float(r.prompt + r.generated) for r in decoding]
    room = inst.budget - (len(decoding) if inst.kind == "colocated" else 0)
    if limit is not None:
        room = min(room, limit)
    pieces: list[tuple[Req, int]] = []
    source = inst.queue if inst.kind == "prefill" else [r for r in inst.running
                                                         if r.prefilled < r.prompt]  # fmt: skip
    for r in source:
        if room <= 0:
            break
        n = min(room, r.prompt - r.prefilled)
        pieces.append((r, n))
        room -= n
    state: dict[str, Any] = {"contexts": contexts or [1.0]}
    if pieces:
        total_prefill = sum(n for _, n in pieces)
        state["prefill_tokens"] = total_prefill
        state["prefill_context"] = round(sum(n * r.prefilled for r, n in pieces) / total_prefill)
        images = sum(r.images for r, _ in pieces if r.prefilled == 0)
        if images:
            state["prefill_images"] = images
    return state, pieces


@dataclass
class SimResult:
    """Percentiles over completed requests (seconds), throughput and target attainment."""

    requests: int
    completed: int
    duration_s: float
    requests_per_s: float
    ttft: dict[str, float]
    tpot: dict[str, float]
    met: float | None  # share meeting both targets, if given
    stable: bool  # the queue didn't keep growing (late TTFT not far above early TTFT)
    rejected: int = 0  # requests too long for an instance's KV, never served


def _pct(xs: Sequence[float], q: float) -> float:
    return bench.percentile(xs, q) if xs else math.nan


class _Run:
    """Event loop state: a heap of (time, order, type, payload); type 0 = arrival, 1 = step
    end, 2 = KV arrives at a decode instance."""

    def __init__(self, step_time: StepTime, instances: list[Instance],
                 transfer_s: Callable[[int], float]) -> None:  # fmt: skip
        self.step_time, self.transfer_s = step_time, transfer_s
        self.front = [i for i in instances if i.kind in ("colocated", "prefill")]
        self.decode = [i for i in instances if i.kind == "decode"]
        self.events: list[tuple[float, int, int, Any]] = []
        self.order = 0
        self.pending: deque[Req] | None = None  # closed loop: requests not yet issued
        self.rejected: list[Req] = []  # too long to fit an instance's KV even alone

    def push(self, t: float, typ: int, payload: Any) -> None:
        heapq.heappush(self.events, (t, self.order, typ, payload))
        self.order += 1

    def start(self, inst: Instance, now: float) -> None:
        if inst.busy_until is not None:
            return
        step_time = inst.step_time or self.step_time
        if inst.kind != "prefill":
            for r in _admit(inst, now, step_time):
                self._reject(r, now)
        state, pieces = _batch(inst, now)
        decoding = [r for r in inst.running if r.prefilled >= r.prompt]
        if not pieces and not decoding:
            return
        t = step_time(inst.plan_json, json.dumps(state))
        # Engines schedule only the prefill tokens they have KV room for: halve the step's
        # prefill until it fits. Without any prefill it must fit, or the plan can't run.
        limit = int(state.get("prefill_tokens", 0))
        while (t is None or not math.isfinite(t)) and limit > 0:
            limit //= 2
            state, pieces = _batch(inst, now, limit)
            if not pieces and not decoding:
                break
            t = step_time(inst.plan_json, json.dumps(state))
        if t is None or not math.isfinite(t):
            raise ValueError(f"the {inst.kind} plan is infeasible at a simulated batch")
        inst.busy_until = now + t
        inst.steps += 1
        self.push(now + t, 1, (inst, pieces, decoding))

    def route(self, pool: list[Instance], r: Req, now: float, *, start: bool = True) -> Instance:
        inst = min(pool, key=lambda i: (i.load(), id(i)))
        if inst.kind == "prefill" and not _prompt_fits(inst.step_time or self.step_time, inst, r):
            self._reject(r, now)  # the prompt's KV doesn't fit this instance at all
            return inst
        inst.queue.append(r)
        if start:
            self.start(inst, now)
        return inst

    def step_end(self, inst: Instance, pieces: list[tuple[Req, int]], decoding: list[Req],
                 now: float) -> None:  # fmt: skip
        inst.busy_until = None
        for r, n in pieces:
            r.prefilled += n
        for r in decoding:
            r.generated += 1
            if r.first_token is None:
                r.first_token = now
            if r.generated >= r.output:
                r.finish = now
                self._issue_next(now)
        for r, _ in pieces:
            if r.prefilled < r.prompt:
                continue
            if inst.kind == "colocated" and r.first_token is None:
                r.first_token, r.generated = now, 1  # the prefill step emits token 1
                if r.generated >= r.output:
                    r.finish = now
                    self._issue_next(now)
            elif inst.kind == "prefill":
                inst.queue.remove(r)
                self.push(now + self.transfer_s(r.prompt), 2, r)
        inst.running = [r for r in inst.running if r.finish is None]
        self.start(inst, now)

    def _reject(self, r: Req, now: float) -> None:
        r.rejected = True
        self.rejected.append(r)
        self._issue_next(now)

    def _issue_next(self, now: float) -> None:
        """Closed loop: a finished request's client issues the next one at once."""
        if self.pending:
            r = self.pending.popleft()
            r.arrival = now
            self.push(now, 0, r)

    def run(self, reqs: list[Req], end: float, concurrency: int | None = None) -> None:
        if concurrency is not None:
            if concurrency < 1:
                raise ValueError("concurrency must be at least 1")
            self.pending = deque(reqs[concurrency:])
            reqs = reqs[:concurrency]
            for r in reqs:
                r.arrival = 0.0
        for r in reqs:
            self.push(r.arrival, 0, r)
        while self.events:
            now, _, typ, payload = heapq.heappop(self.events)
            if now > end:
                break
            if typ == 0:
                # Requests arriving at the same instant are queued before any step starts, so
                # the scheduler batches them as an engine's would.
                touched = [self.route(self.front, payload, now, start=False)]
                while self.events and self.events[0][0] == now and self.events[0][2] == 0:
                    _, _, _, nxt = heapq.heappop(self.events)
                    touched.append(self.route(self.front, nxt, now, start=False))
                started: set[int] = set()
                for inst in touched:
                    if id(inst) not in started:
                        started.add(id(inst))
                        self.start(inst, now)
            elif typ == 2:
                self.route(self.decode, payload, now)
            else:
                inst, pieces, decoding = payload
                self.step_end(inst, pieces, decoding, now)


class _LookaheadRun(_Run):
    """One colocated engine that queues its next batch before delivering results.

    The client's clock starts at completion. With a batch in flight, its
    replacement misses the next scheduling decision too. An idle device
    accepts the replacement immediately. No fixed time is added to a step.
    """

    successors: list[Req] | None = None

    def _issue_next(self, now: float) -> None:
        if self.successors is None:
            super()._issue_next(now)
        elif self.pending:
            r = self.pending.popleft()
            r.arrival = now
            self.successors.append(r)

    def step_end(self, inst: Instance, pieces: list[tuple[Req, int]], decoding: list[Req],
                 now: float) -> None:  # fmt: skip
        clients: list[Req] = []
        self.successors = clients
        super().step_end(inst, pieces, decoding, now)
        self.successors = None
        for req in clients:
            self.push(inst.busy_until if inst.busy_until is not None else now, 0, req)


def _summary(reqs: list[Req], ttft_target_s: float | None,
             tpot_target_s: float | None) -> SimResult:  # fmt: skip
    done = [r for r in reqs if r.finish is not None and r.first_token is not None]
    ttft = [r.first_token - r.arrival for r in done]  # type: ignore[operator]
    per_tok = [(r.finish - r.first_token) / (r.output - 1) if r.output > 1 else 0.0  # type: ignore[operator]
               for r in done]  # fmt: skip
    tpot = [x for x, r in zip(per_tok, done, strict=True) if r.output > 1]
    t_end = max((r.finish or 0.0 for r in done), default=0.0)
    met = None
    if (ttft_target_s is not None or tpot_target_s is not None) and reqs:
        ok = sum((ttft_target_s is None or a <= ttft_target_s)
                 and (tpot_target_s is None or b <= tpot_target_s)
                 for a, b in zip(ttft, per_tok, strict=True))  # fmt: skip
        met = ok / len(reqs)
    half = len(done) // 2
    early, late = ttft[: half // 2], ttft[-max(1, half // 2) :]
    rejected = sum(r.rejected for r in reqs)
    stable = len(done) + rejected == len(reqs) and (
        not early or _pct(late, 50) <= 2 * _pct(early, 50) + 0.05
    )
    return SimResult(
        requests=len(reqs),
        completed=len(done),
        duration_s=t_end,
        requests_per_s=len(done) / t_end if t_end > 0 else 0.0,
        ttft={"mean": sum(ttft) / len(ttft) if ttft else math.nan, "p50": _pct(ttft, 50),
              "p99": _pct(ttft, 99)},
        tpot={"mean": sum(tpot) / len(tpot) if tpot else math.nan, "p50": _pct(tpot, 50),
              "p99": _pct(tpot, 99)},
        met=met,
        stable=stable,
        rejected=rejected,
    )  # fmt: skip


def simulate(
    step_time: StepTime,
    instances: list[Instance],
    reqs: list[Req],
    *,
    transfer_s: Callable[[int], float] = lambda _: 0.0,
    ttft_target_s: float | None = None,
    tpot_target_s: float | None = None,
    horizon_s: float | None = None,
    concurrency: int | None = None,
    measure: slice | None = None,
    lookahead: bool = False,
) -> SimResult:
    """Run ``reqs`` through ``instances`` (colocated ones, or prefill and decode pools).

    ``concurrency``: closed loop, as ``vllm bench serve --max-concurrency C --request-rate
    inf`` runs: the first ``C`` requests start at once and each finishing request's client
    issues the next (the requests' own arrival times are ignored). ``measure``: summarise only
    these requests (e.g. ``slice(warmup, None)`` to drop warm-up requests).
    ``lookahead``: single colocated closed loop with one extra batch queued before
    the engine processes a replacement request. The initial wave is unchanged."""
    if lookahead and (
        concurrency is None or len(instances) != 1 or instances[0].kind != "colocated"
    ):
        raise ValueError("lookahead requires one colocated instance and closed-loop requests")
    runner = _LookaheadRun if lookahead else _Run
    runner(step_time, instances, transfer_s).run(
        reqs, horizon_s if horizon_s is not None else math.inf, concurrency
    )
    return _summary(reqs if measure is None else reqs[measure], ttft_target_s, tpot_target_s)


def under_load(
    step_time: StepTime,
    plan: dict[str, Any],
    workload: str,
    *,
    concurrency: int,
    tpot_s: float,
    budget: int = 2048,
    requests: int = 1000,
    seed: int = 0,
    max_model_len: int | None = None,
    iterations: int = 5,
    load: float = 0.8,
    images_per_request: float = 0.0,
) -> dict[str, Any]:
    """The highest Poisson arrival rate the plan keeps up with (bisection), and TTFT and TPOT at
    ``load`` times that rate. ``B / (E[output] · TPOT)`` (decode alone) bounds the rate from
    above; prefill work beside the decodes lowers it. The engine's token budget is per
    scheduler, so it scales with the plan's DP ranks."""
    sample = arrivals(workload, 1.0, requests, seed=seed, max_model_len=max_model_len)
    mean_out = sum(r.output for r in sample) / len(sample)
    ceiling = concurrency / (mean_out * tpot_s)
    ranks = int(plan.get("dp", 1))
    plan_json = json.dumps(plan)
    step_time = cached(step_time)

    def run(rate: float) -> SimResult:
        reqs = arrivals(workload, rate, requests, seed=seed, max_model_len=max_model_len,
                        images=images_per_request)  # fmt: skip
        inst = Instance("colocated", plan_json, concurrency, budget * ranks)
        return simulate(step_time, [inst], reqs)

    lo, hi = 0.0, ceiling
    for _ in range(iterations):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if run(mid).stable else (lo, mid)
    at = run(load * lo) if lo > 0 else None
    return {
        "max_rate": lo, "decode_only_rate": ceiling, "load": load, "requests": requests,
        "budget": budget * ranks,
        "ttft_s": at.ttft if at else None, "tpot_s": at.tpot if at else None,
    }  # fmt: skip
