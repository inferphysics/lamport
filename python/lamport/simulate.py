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

KV links (decision 0018, step 7): a prefill instance with a ``link`` sends each finished
prompt's KV as a transfer that shares bandwidth with every other transfer in flight. Each
transfer crosses three resources: the sending instance's lanes (its devices times the link's
per-device bandwidth), the receiving instance's lanes, and the link's shared fabric, if it has
one. Rates are max-min fair (progressive filling), recomputed whenever a transfer starts or
ends, so a link that is busy makes later transfers wait. The receiving decode instance is
chosen when the prompt finishes (least loaded, as engines' routers pick the decode before the
KV moves), and the request counts towards its load from then. A transfer that runs alone
takes exactly the time ``transfer_s`` gives. Layer-wise hand-offs keep their overlap with
prefill as a credit on the transfer's time (its hidden share), but all of their bytes cross
the link after the prompt finishes, which charges the link's load slightly later than it
happens, so contention is overstated, never understated. Without a ``link`` the hand-off is
the ``transfer_s(prompt)`` delay and never queues.

Requests go to the least-loaded instance of the right kind (outstanding tokens); requests
arriving at the same instant are queued before a step starts, so they batch together. Arrivals
are open loop (a schedule) or closed loop (``concurrency=C``: each finishing request's client
issues the next, as ``vllm bench serve --max-concurrency C`` does), or per session
(``Req.session``, #485): a session's first turn arrives at its ``arrival`` and each later one
``think_s`` after the previous turn finishes, so a queue that slows a turn delays the rest of
its session, as a client waiting for its answer would. The result
gives TTFT and TPOT percentiles, throughput, and the share of requests meeting the targets.

Admission (issue #270): a request joins a colocated or decode instance's running batch only
while the batch is below the plan's batch size and the batch's KV, every request at its final
length (prompt plus output), fits the instance's memory, as the cost model judges it. Otherwise
it waits in the queue, so its wait shows in TTFT. Reserving each request's full output is
SGLang's conservative admission with no early release; vLLM admits on current need and
preempts on overflow, which this simulator doesn't model, so admission here can only be the
same or later. A request that can't fit even alone is rejected and never completes; so is one
whose prompt a prefill instance can't hold.

Prefix cache (decision 0019): a colocated or prefill instance with ``prefix`` serves that
many tokens of each prompt it is given from its cache, so only the rest is prefilled (the
sizers give the share the workload's curve predicts at the instance's cache). For a trace
replay, requests carry their prefix blocks (``Req.blocks``) and an instance with a ``cache``
(:class:`BlockCache`, LRU) serves the leading blocks it holds; such requests go to the
instance with the least work after taking them, its outstanding tokens plus the prompt's
uncached ones (as NVIDIA Dynamo's KV router weighs overlap against load); a prompt's blocks
enter the cache when its prefill finishes. With a lower tier (``restore`` for the analytic
share, or a ``BlockCache`` with a ``fast`` part for a replay), a request whose cached prefix
reaches into the lower tier joins the instance's queue only once that KV has been read back.

Approximations: when a step prefills pieces of several prompts, the cost model sees one prefill
of their total tokens at their token-weighted mean context; a prompt is prefilled before its
decode starts (no preemption).
"""

from __future__ import annotations

import heapq
import json
import math
import random
from bisect import bisect
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

from lamport import bench
from lamport import eviction as eviction_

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
    prefill_done: float | None = None  # prefill-and-decode only: when the prompt finished
    kv_arrival: float | None = None  # and when its KV reached the decode instance
    rejected: bool = False  # too long for the instance it was routed to; never served
    blocks: tuple[int, ...] | None = None  # trace replay: the prompt's prefix-block hashes
    cached: int = 0  # prompt tokens the instance's prefix cache served
    # Session replay (#485): a later turn of ``session`` is sent ``think_s`` after the previous
    # turn of the session finishes (or is rejected), not at its own ``arrival``.
    session: int | None = None
    think_s: float = 0.0


class Wire(NamedTuple):
    """One KV hand-off on a :class:`Link`: the bytes that cross it, the time spent off the wire
    (latency, the connector's overhead, any format conversion), and, for layer-wise
    hand-offs, the wire time that the prompt's prefill hides and the least wire time that
    stays exposed (one layer's share)."""

    bytes: float
    fixed_s: float = 0.0
    hidden_s: float = 0.0
    floor_s: float = 0.0


@dataclass(eq=False)
class Fabric:
    """Bandwidth shared by every transfer on the links that name it (one graph link's
    ``bytes_per_s`` in one direction)."""

    bytes_per_s: float

    def __post_init__(self) -> None:
        if not self.bytes_per_s > 0:
            raise ValueError("a fabric's bandwidth must be positive")


@dataclass(eq=False)
class Link:
    """A KV link from prefill instances to decode instances, as a queued resource:
    ``lane_bytes_per_s`` per device at each end, the ``fabric`` its transfers share with any
    other link on it (``None``: the link is only its lanes), and ``wire(prompt)`` the hand-off
    of one prompt."""

    lane_bytes_per_s: float
    wire: Callable[[int], Wire]
    fabric: Fabric | None = None

    def __post_init__(self) -> None:
        if not self.lane_bytes_per_s > 0:
            raise ValueError("a link's bandwidth must be positive")


class BlockCache:
    """A cache of prefix blocks: ``capacity`` blocks of ``block_tokens`` tokens. By default
    LRU; with ``fast`` blocks of it in the KV tier, the most recent ``fast`` blocks are there
    and the rest in the lower tier (one LRU split by recency: what a cache of ``fast`` blocks
    alone would hold is exactly the fast part).

    ``eviction`` and ``watermark`` replay another engine policy (:mod:`lamport.eviction`,
    decision 0024), as the curve fitted with them does; that cache is one tier."""

    def __init__(self, capacity: int, block_tokens: int, fast: int | None = None, *,
                 eviction: str = "lru",
                 watermark: tuple[float, float] | None = None) -> None:  # fmt: skip
        self.capacity, self.block_tokens = capacity, block_tokens
        self.fast_capacity = capacity if fast is None else min(fast, capacity)
        self.fast: OrderedDict[int, None] = OrderedDict()  # most recent last
        self.slow: OrderedDict[int, None] = OrderedDict()
        self.policy: eviction_.Cache | None = None
        if eviction != "lru" or watermark is not None:
            if self.fast_capacity < capacity:
                raise ValueError("a tiered block cache is LRU; give eviction only for one tier")
            self.policy = eviction_.make(eviction, capacity, watermark)

    @property
    def blocks(self) -> list[int]:
        """Every cached block, least recent first (LRU only)."""
        if self.policy is not None:
            raise ValueError("blocks lists an LRU cache's order")
        return [*self.slow, *self.fast]

    def match(self, blocks: Sequence[int]) -> int:
        """How many of ``blocks``' leading blocks are cached."""
        if self.policy is not None:
            return self.policy.match(blocks)
        k = 0
        for b in blocks:
            if b not in self.fast and b not in self.slow:
                break
            k += 1
        return k

    def lookup(self, blocks: Sequence[int]) -> tuple[int, int]:
        """:meth:`match`, and how many of those come from the lower tier; the matched blocks
        become the most recent (those from the lower tier move up into the KV tier)."""
        k = self.match(blocks)
        if self.policy is not None:
            self.policy.touch(blocks[:k])
            return k, 0
        slow = sum(1 for b in blocks[:k] if b in self.slow)
        self._touch(blocks[:k])
        return k, slow

    def insert(self, blocks: Sequence[int]) -> None:
        """Mark every block used, adding the missing ones and evicting what the policy picks."""
        if self.policy is not None:
            self.policy.store(blocks)
            return
        self._touch(blocks)

    def _touch(self, blocks: Sequence[int]) -> None:
        # Tail first, so the prefix's head is the most recent (engines evict the tail first).
        for b in reversed(blocks):
            self.slow.pop(b, None)
            self.fast.pop(b, None)
            self.fast[b] = None
        while len(self.fast) > self.fast_capacity:
            b, _ = self.fast.popitem(last=False)
            self.slow[b] = None
        while len(self.fast) + len(self.slow) > self.capacity:
            self.slow.popitem(last=False)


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
    # Devices (the instance's lanes on a link), and for a prefill instance the link its KV
    # leaves on; ``None`` hands off by a delay: ``transfer_s`` if given, else the run's.
    devices: int = 1
    link: Link | None = None
    transfer_s: Callable[[int], float] | None = None
    # A prefill instance's decode instances (``None``: every decode instance of the run).
    targets: list[Instance] | None = None
    # Work per second, in the tokens ``load`` counts: routing picks the instance that would
    # drain its load soonest. Equal speeds route by load alone.
    speed: float = 1.0
    # Prefix cache: the tokens of a prompt it serves (the analytic share), or, for requests
    # with blocks, an LRU block cache.
    prefix: Callable[[int], int] | None = None
    cache: BlockCache | None = None
    expert_popularity: tuple[float, ...] | None = None
    # Seconds a request's cached KV takes to come back from the lower tier: for ``prefix``,
    # a function of the prompt; for a ``cache``, seconds per block read from its lower tier.
    restore: Callable[[int], float] | None = None
    restore_per_block_s: float = 0.0
    queue: deque[Req] = field(default_factory=deque)
    incoming: list[Req] = field(default_factory=list)  # decode: KV on its way here
    running: list[Req] = field(default_factory=list)
    busy_until: float | None = None
    steps: int = 0

    def load(self) -> int:
        """Outstanding tokens: prompts to prefill here, plus outputs still to generate."""
        q = sum(r.prompt - r.prefilled + (0 if self.kind == "prefill" else r.output)
                for r in self.queue)  # fmt: skip
        if self.kind != "prefill":
            q += sum(r.output - r.generated for r in self.running)
            q += sum(r.output for r in self.incoming)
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


class PromptAdjustment(NamedTuple):
    scale: float = 1.0
    reason: str | None = None

    def fields(self) -> dict[str, float | str]:
        fields: dict[str, float | str] = {"prompt_scale": self.scale}
        if self.reason:
            fields["prompt_scale_reason"] = self.reason
        return fields


def replacement_summary(result: dict[str, Any]) -> str:
    if reason := result.get("prompt_scale_reason"):
        return f"replacement timing: using the original prompt increment (x1) because {reason}"
    return f"replacement timing: simulated prompt increment x{result['prompt_scale']:.4g}"


@dataclass(frozen=True)
class ReplacementTiming:
    """Medians (seconds) from an earlier closed-loop sweep on one deployment.

    The first ITL is at the concurrency where TTFT was measured. Use the sweep's
    mean lengths, TP and fixed client overhead, not the lengths of a single request.
    """

    tp: int
    isl: int
    osl: int
    ttft_s: float
    itl_s: tuple[tuple[int, float], ...]
    serving_overhead_s: float

    def __post_init__(self) -> None:
        loads = [c for c, _ in self.itl_s]
        times = [self.ttft_s, *(t for _, t in self.itl_s)]
        if not loads or min(loads) < 2 or loads != sorted(set(loads)):
            raise ValueError("expected increasing ITL concurrencies starting at 2 or above")
        if not all(type(n) is int and n > 0 for n in (self.tp, self.isl, self.osl, *loads)):
            raise ValueError("TP, lengths and concurrencies must be positive integers")
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError("TTFT and ITL must be positive and finite")
        if not math.isfinite(self.serving_overhead_s) or self.serving_overhead_s < 0:
            raise ValueError("serving overhead must be nonnegative and finite")

    def mixed_s(self, concurrency: int) -> float:
        """One replacement joins C-1 decodes. Clamp the ITL beyond the measured range."""
        loads = [c for c, _ in self.itl_s]
        intervals = [t for _, t in self.itl_s]
        i = bisect(loads, concurrency)
        if i == 0 or i == len(loads):
            itl = intervals[0 if i == 0 else -1]
        else:
            share = (concurrency - loads[i - 1]) / (loads[i] - loads[i - 1])
            itl = intervals[i - 1] + share * (intervals[i] - intervals[i - 1])
        # step_end starts another step before the replacement arrival is processed.
        # One reference interval is already spent waiting. Only the change in the
        # streaming interval is charged for increasing the load.
        return self.ttft_s - intervals[0] - self.serving_overhead_s + (itl - intervals[0])

    def _incompatible(self, inst: Instance) -> str | None:
        if inst.kind != "colocated":
            return "the layout is disaggregated"
        plan = json.loads(inst.plan_json)
        if (tp := plan.get("tp", 1)) != self.tp:
            return f"plan TP {tp} differs from measured TP {self.tp}"
        for dim in ("pp", "dp"):
            if plan.get(dim, 1) != 1:
                return f"the plan uses {dim.upper()} {plan[dim]} (requires {dim.upper()} 1)"
        if plan.get("expert_parallel"):
            return "the plan uses expert parallelism (EP)"
        if inst.max_batch < (minimum := self.itl_s[0][0]):
            return f"batch limit {inst.max_batch} is below the first measured concurrency {minimum}"
        return None

    def adjustment(
        self, step_time: StepTime, inst: Instance, *, images: float = 0.0
    ) -> PromptAdjustment:
        """Calibrate the prompt increment at a nominal batch or explain why it stays unchanged."""
        if images:
            return PromptAdjustment(reason="the workload includes images")
        if reason := self._incompatible(inst):
            return PromptAdjustment(reason=reason)
        c = inst.max_batch
        state: dict[str, Any] = {"contexts": [self.isl + self.osl / 2] * (c - 1)}
        if inst.expert_popularity is not None:
            state["expert_popularity"] = list(inst.expert_popularity)
        decode = step_time(inst.plan_json, json.dumps(state))
        state.update(prefill_tokens=self.isl, prefill_context=0)
        mixed = step_time(inst.plan_json, json.dumps(state))
        target = self.mixed_s(c)
        if decode is None or mixed is None:
            return PromptAdjustment(reason="the nominal batch does not fit")
        if not 0 < decode < mixed or not decode < target:
            return PromptAdjustment(reason="the nominal step has no positive prompt increment")
        scale = (target - decode) / (mixed - decode)
        if not math.isfinite(scale) or scale <= 0:
            return PromptAdjustment(reason="the measured scale is invalid")
        return PromptAdjustment(scale)


def cached(step_time: StepTime, quantum: int = 128, *, prompt_scale: float = 1.0) -> StepTime:
    """``step_time`` memoised on the step's shape: decodes, total decode context rounded to
    ``quantum`` tokens, prefill tokens and prefill context rounded likewise. Neighbouring steps
    differ by one token per request, so this changes step times by a small fraction while
    cutting cost-model calls several-fold (``tests/python/test_simulate.py`` bounds the error).
    ``quantum`` 0 disables it. A replacement calibration scales only the positive
    prompt increment. The paired decode uses the exact contexts, outside the cache."""
    if not math.isfinite(prompt_scale) or prompt_scale <= 0:
        raise ValueError("prompt scale must be positive and finite")
    if quantum <= 0 and prompt_scale == 1.0:
        return step_time
    memo: dict[tuple[str, int, int, int, int, float, tuple[float, ...] | None], float | None] = {}

    def f(plan_json: str, state_json: str) -> float | None:
        st = json.loads(state_json)
        if quantum > 0:
            ctx = st["contexts"]
            pop = st.get("expert_popularity")
            key = (plan_json, len(ctx), round(sum(ctx) / quantum), st.get("prefill_tokens", 0),
                   round(st.get("prefill_context", 0) / quantum),
                   st.get("prefill_images", 0.0),
                   None if pop is None else tuple(pop))  # fmt: skip
            if key not in memo:
                memo[key] = step_time(plan_json, state_json)
            total = memo[key]
        else:
            total = step_time(plan_json, state_json)
        if prompt_scale == 1.0 or not st.get("prefill_tokens") or total is None:
            return total
        decode = {k: st[k] for k in ("contexts", "expert_popularity") if k in st}
        base = step_time(plan_json, json.dumps(decode))
        if base is None or not 0 < base < total or not math.isfinite(total):
            return total
        adjusted = base + prompt_scale * (total - base)
        return adjusted if math.isfinite(adjusted) else total

    return f


def _fits(step_time: StepTime, inst: Instance, reqs: Sequence[Req]) -> bool:
    """Whether ``reqs`` fit the instance's KV together at their final lengths (prompt plus
    output): the cost model gives a finite decode step for that batch."""
    state = {"contexts": [float(r.prompt + r.output) for r in reqs]}
    if inst.expert_popularity is not None:
        state["expert_popularity"] = list(inst.expert_popularity)
    t = step_time(inst.plan_json, json.dumps(state))
    return t is not None and math.isfinite(t)


def _prompt_fits(step_time: StepTime, inst: Instance, r: Req) -> bool:
    """Whether a prefill instance can hold ``r``'s whole prompt in KV (its last prefill token
    at the prompt's full context)."""
    state = {"contexts": [1.0], "prefill_tokens": 1, "prefill_context": r.prompt - 1}
    if inst.expert_popularity is not None:
        state["expert_popularity"] = list(inst.expert_popularity)
    t = step_time(inst.plan_json, json.dumps(state))
    return t is not None and math.isfinite(t)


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
    if inst.expert_popularity is not None:
        state["expert_popularity"] = list(inst.expert_popularity)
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
    # Prefill end to KV arrival at the decode instance (seconds), over completed requests that
    # were handed off; ``None`` if none were.
    handoff: dict[str, float] | None = None


class _Port:
    """Bandwidth that transfers share: one instance's lanes on a link, or a link's fabric."""

    __slots__ = ("bytes_per_s",)

    def __init__(self, bytes_per_s: float) -> None:
        self.bytes_per_s = bytes_per_s


class _Flow:
    """One transfer in flight."""

    __slots__ = ("bytes", "dst", "ports", "rate", "remaining", "req", "start", "wire")

    def __init__(self, req: Req, dst: Instance, ports: tuple[_Port, ...], wire: Wire,
                 start: float) -> None:  # fmt: skip
        self.req, self.dst, self.ports, self.wire, self.start = req, dst, ports, wire, start
        self.bytes = self.remaining = wire.bytes
        self.rate = 0.0


def _max_min(flows: Sequence[_Flow]) -> None:
    """Max-min fair rates by progressive filling: raise every unfrozen flow's rate together;
    when a port is full, freeze the flows crossing it."""
    left: dict[_Port, float] = {}
    users: dict[_Port, int] = {}
    for f in flows:
        for p in f.ports:
            left[p] = p.bytes_per_s
            users[p] = users.get(p, 0) + 1
    active = list(flows)
    while active:
        share = min((left[p] / users[p] for p in users if users[p]), default=math.inf)
        if not math.isfinite(share):
            for f in active:
                f.rate = math.inf
            return
        full = {p for p in users if users[p] and left[p] / users[p] <= share * (1 + 1e-12)}
        nxt = []
        for f in active:
            if any(p in full for p in f.ports):
                f.rate = share
                for p in f.ports:
                    left[p] -= share
                    users[p] -= 1
            else:
                nxt.append(f)
        active = nxt


def _pct(xs: Sequence[float], q: float) -> float:
    return bench.percentile(xs, q) if xs else math.nan


class _Run:
    """Event loop state: a heap of (time, order, type, payload); type 0 = arrival, 1 = step
    end, 2 = KV arrives at a decode instance, 3 = the next transfer on the links finishes
    (stale unless its payload is the current ``net_version``), 4 = a request's cached KV is
    back from the lower tier and it joins its instance's queue."""

    def __init__(self, step_time: StepTime, instances: list[Instance],
                 transfer_s: Callable[[int], float]) -> None:  # fmt: skip
        self.step_time, self.transfer_s = step_time, transfer_s
        # Routing ties go to the instance given the fewest requests so far, then to the one
        # listed first (not to its address, so runs repeat): idle instances share arrivals, as
        # a round-robin router's would, instead of the first idle one taking them all.
        self.order_of = {id(i): n for n, i in enumerate(instances)}
        self.given = dict.fromkeys(self.order_of, 0)
        self.front = [i for i in instances if i.kind in ("colocated", "prefill")]
        self.decode = [i for i in instances if i.kind == "decode"]
        self.events: list[tuple[float, int, int, Any]] = []
        self.order = 0
        self.pending: deque[Req] | None = None  # closed loop: requests not yet issued
        self.turns: dict[int, deque[Req]] = {}  # session replay: each session's later turns
        self.rejected: list[Req] = []  # too long to fit an instance's KV even alone
        self.flows: list[_Flow] = []  # transfers in flight on every link
        self.net_time = 0.0
        self.net_version = 0
        self.ports: dict[tuple[int, float], _Port] = {}  # (instance, lane rate) lanes
        self.fabrics: dict[int, _Port] = {}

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

    def _rank(self, i: Instance) -> tuple[float, int, int]:
        """Routing order: the soonest to drain its outstanding work, then the fewest requests
        given, then list order."""
        return i.load() / i.speed, self.given[id(i)], self.order_of[id(i)]

    def route(self, pool: list[Instance], r: Req, now: float, *, start: bool = True) -> Instance:
        if r.blocks is not None and any(i.cache is not None for i in pool):
            blocks = r.blocks

            def after(i: Instance) -> tuple[float, int, int]:
                hit = i.cache.match(blocks) * i.cache.block_tokens if i.cache else 0
                return ((i.load() + max(1, r.prompt - hit)) / i.speed, self.given[id(i)],
                        self.order_of[id(i)])  # fmt: skip

            inst = min(pool, key=after)
        else:
            inst = min(pool, key=self._rank)
        self.given[id(inst)] += 1
        if inst.kind == "prefill" and not _prompt_fits(inst.step_time or self.step_time, inst, r):
            self._reject(r, now)  # the prompt's KV doesn't fit this instance at all
            return inst
        if inst.kind in ("colocated", "prefill"):
            delay = self._serve_cached(inst, r)
            if delay > 0:  # it joins the queue once its KV is back from the lower tier
                self.push(now + delay, 4, (inst, r))
                return inst
        inst.queue.append(r)
        if start:
            self.start(inst, now)
        return inst

    @staticmethod
    def _serve_cached(inst: Instance, r: Req) -> float:
        """Start ``r``'s prefill after the prefix the instance's cache holds (at least one
        token is always computed); returns the seconds its KV takes to come back from the
        lower tier."""
        got, delay = 0, 0.0
        if r.blocks is not None and inst.cache is not None:
            k, slow = inst.cache.lookup(r.blocks)
            got = k * inst.cache.block_tokens
            delay = slow * inst.restore_per_block_s
        elif inst.prefix is not None:
            got = inst.prefix(r.prompt)
            if inst.restore is not None:
                delay = inst.restore(r.prompt)
        r.cached = r.prefilled = max(0, min(r.prompt - 1, got))
        return delay

    def step_end(self, inst: Instance, pieces: list[tuple[Req, int]], decoding: list[Req],
                 now: float) -> None:  # fmt: skip
        inst.busy_until = None
        for r, n in pieces:
            r.prefilled += n
            if r.prefilled >= r.prompt and inst.cache is not None and r.blocks is not None:
                inst.cache.insert(r.blocks)
        for r in decoding:
            r.generated += 1
            if r.first_token is None:
                r.first_token = now
            if r.generated >= r.output:
                r.finish = now
                self._done(r, now)
        for r, _ in pieces:
            if r.prefilled < r.prompt:
                continue
            if inst.kind == "colocated" and r.first_token is None:
                r.first_token, r.generated = now, 1  # the prefill step emits token 1
                if r.generated >= r.output:
                    r.finish = now
                    self._done(r, now)
            elif inst.kind == "prefill":
                inst.queue.remove(r)
                r.prefill_done = now
                if inst.link is None:
                    delay = (inst.transfer_s or self.transfer_s)(r.prompt)
                    self.push(now + delay, 2, r if inst.targets is None else (r, inst.targets))
                else:
                    self.send(inst, inst.link, r, now)
        inst.running = [r for r in inst.running if r.finish is None]
        self.start(inst, now)

    def _port(self, inst: Instance, link: Link) -> _Port:
        # An instance's lanes are its own, whichever link uses them (at that link's rate).
        key = (id(inst), link.lane_bytes_per_s)
        if key not in self.ports:
            self.ports[key] = _Port(inst.devices * link.lane_bytes_per_s)
        return self.ports[key]

    def send(self, src: Instance, link: Link, r: Req, now: float) -> None:
        """Start ``r``'s KV transfer to the least-loaded of ``src``'s decode instances."""
        dst = min(src.targets or self.decode, key=self._rank)
        self.given[id(dst)] += 1
        dst.incoming.append(r)
        ports = [self._port(src, link), self._port(dst, link)]
        if link.fabric is not None:
            if id(link.fabric) not in self.fabrics:
                self.fabrics[id(link.fabric)] = _Port(link.fabric.bytes_per_s)
            ports.append(self.fabrics[id(link.fabric)])
        self._advance(now)
        self.flows.append(_Flow(r, dst, tuple(ports), link.wire(r.prompt), now))
        self._reschedule(now)

    def _advance(self, now: float) -> None:
        dt = now - self.net_time
        if dt > 0:
            for f in self.flows:
                f.remaining -= f.rate * dt
        self.net_time = now

    def _reschedule(self, now: float) -> None:
        _max_min(self.flows)
        self.net_version += 1
        if self.flows:
            t = min(now + (f.remaining / f.rate if f.rate > 0 else math.inf) for f in self.flows)
            self.push(max(t, now), 3, self.net_version)

    def transfers_end(self, now: float) -> None:
        """Deliver the transfers that have finished, and re-share the links."""
        self._advance(now)
        # Done within a nanosecond or a billionth of its bytes (float residue of the step).
        done = [f for f in self.flows
                if f.remaining <= max(1e-9 * f.bytes, 1e-9 * f.rate)]  # fmt: skip
        self.flows = [f for f in self.flows if f not in done]
        for f in done:
            w = f.wire
            exposed = max(now - f.start - w.hidden_s, w.floor_s)
            self.push(f.start + exposed + w.fixed_s, 2, (f.req, f.dst))
        self._reschedule(now)

    def arrive(self, r: Req, now: float) -> None:
        """Requests arriving at the same instant are queued before any step starts, so the
        scheduler batches them as an engine's would."""
        touched = [self.route(self.front, r, now, start=False)]
        while self.events and self.events[0][0] == now and self.events[0][2] == 0:
            _, _, _, nxt = heapq.heappop(self.events)
            touched.append(self.route(self.front, nxt, now, start=False))
        started: set[int] = set()
        for inst in touched:
            if id(inst) not in started:
                started.add(id(inst))
                self.start(inst, now)

    def kv_arrives(self, payload: Req | tuple[Req, Instance | list[Instance]],
                   now: float) -> None:  # fmt: skip
        """A request's KV reaches the decode side: the instance chosen when its transfer
        started, or (a delay hand-off) the least-loaded of its prefill instance's targets, or
        of every decode instance."""
        if not isinstance(payload, tuple):
            payload.kv_arrival = now
            self.route(self.decode, payload, now)
            return
        r, dst = payload
        r.kv_arrival = now
        if isinstance(dst, list):
            self.route(dst, r, now)
            return
        dst.incoming.remove(r)
        dst.queue.append(r)
        self.start(dst, now)

    def _reject(self, r: Req, now: float) -> None:
        r.rejected = True
        self.rejected.append(r)
        self._done(r, now)

    def _done(self, r: Req, now: float) -> None:
        """``r`` finished or was rejected: its client sends what comes next."""
        self._issue_next(now)
        if r.session is not None and (later := self.turns.get(r.session)):
            nxt = later.popleft()
            nxt.arrival = now + nxt.think_s
            self.push(nxt.arrival, 0, nxt)

    def _issue_next(self, now: float) -> None:
        """Closed loop: a finished request's client issues the next one at once."""
        if self.pending:
            r = self.pending.popleft()
            r.arrival = now
            self.push(now, 0, r)

    def _hold_later_turns(self, reqs: list[Req]) -> list[Req]:
        """The requests sent at their own arrival: each session's first turn and every request
        without one. The later turns wait in ``turns`` for the previous one to finish."""
        first = []
        for r in reqs:
            if r.session is None:
                first.append(r)
            elif r.session in self.turns:
                self.turns[r.session].append(r)
            else:
                self.turns[r.session] = deque()
                first.append(r)
        return first

    def _closed_loop(self, reqs: list[Req], concurrency: int) -> list[Req]:
        """The first ``concurrency`` requests, all sent at 0; the rest wait in ``pending``."""
        if concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if any(r.session is not None for r in reqs):
            raise ValueError("concurrency and sessions both set when requests are sent")
        self.pending = deque(reqs[concurrency:])
        for r in reqs[:concurrency]:
            r.arrival = 0.0
        return reqs[:concurrency]

    def run(self, reqs: list[Req], end: float, concurrency: int | None = None) -> None:
        if concurrency is not None:
            reqs = self._closed_loop(reqs, concurrency)
        for r in self._hold_later_turns(reqs):
            self.push(r.arrival, 0, r)
        while self.events:
            now, _, typ, payload = heapq.heappop(self.events)
            if now > end:
                break
            if typ == 0:
                self.arrive(payload, now)
            elif typ == 2:
                self.kv_arrives(payload, now)
            elif typ == 3:
                if payload == self.net_version:
                    self.transfers_end(now)
            elif typ == 4:  # a request's cached KV is back from the lower tier
                inst, r = payload
                inst.queue.append(r)
                self.start(inst, now)
            else:
                inst, pieces, decoding = payload
                self.step_end(inst, pieces, decoding, now)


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
    hand = [r.kv_arrival - r.prefill_done for r in done
            if r.kv_arrival is not None and r.prefill_done is not None]  # fmt: skip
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
        handoff=None if not hand else {"mean": sum(hand) / len(hand), "p50": _pct(hand, 50),
                                       "p99": _pct(hand, 99)},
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
) -> SimResult:
    """Run ``reqs`` through ``instances`` (colocated ones, or prefill and decode pools).

    ``concurrency``: closed loop, as ``vllm bench serve --max-concurrency C --request-rate
    inf`` runs: the first ``C`` requests start at once and each finishing request's client
    issues the next (the requests' own arrival times are ignored). Requests with a
    ``session`` are its turns in list order: the first arrives at its ``arrival``, each later
    one ``think_s`` after the previous finishes (its own ``arrival`` is overwritten).
    ``measure``: summarise only these requests (e.g. ``slice(warmup, None)`` to drop warm-up
    requests)."""
    _Run(step_time, instances, transfer_s).run(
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
    replacement: ReplacementTiming | None = None,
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
    adjustment = None
    if replacement is not None:
        nominal = Instance("colocated", plan_json, concurrency, budget * ranks)
        adjustment = replacement.adjustment(step_time, nominal, images=images_per_request)
    step_time = cached(step_time, prompt_scale=adjustment.scale if adjustment else 1.0)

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
        **(adjustment.fields() if adjustment else {}),
        "ttft_s": at.ttft if at else None, "tpot_s": at.tpot if at else None,
    }  # fmt: skip
