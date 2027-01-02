"""``lamport pd``: size prefill and decode pools on one machine (requirement P9).

The question: on these ``N`` devices, for this workload and these targets, do separate prefill
and decode instances (prefill/decode disaggregation, as vLLM, SGLang and Dynamo support) serve
more requests per second than colocated instances with chunked prefill, and with how many
devices on each side?

Everything is costed with Lamport's own model; the queueing is analytic, not simulated:

* **Decode instance** (``d`` devices): the planner's best plan for a batch of ``b`` of the
  workload's steady-state contexts, for ``b`` = the workload's concurrency ``B``, ``B/2``,
  ``B/4``, ... (a smaller batch may be the one that fits or meets TPOT). It completes
  ``b / (TPOT · E[output])`` requests per second; the best ``b`` is kept.
* **Prefill instance** (``p`` devices): the plan that minimises one prefill chunk's step. A
  prompt of ``L`` tokens takes ``S(L)``, the sum of its chunk steps (from the cost model, at
  equal-mass quantiles of the workload's prompt lengths). Requests arrive as a Poisson stream
  split evenly over prefill instances, each an M/G/1 queue: mean TTFT
  ``= E[S] + rho·E[S²] / (2·E[S]·(1 - rho)) + KV transfer``. The largest utilisation ``rho`` meeting
  the TTFT target follows in closed form.
* **KV transfer**: the prompt's KV (and a linear-attention model's recurrent state) crosses
  from the prefill to the decode instance over the slowest link that spans the machine, in
  parallel over ``min(p, d)`` devices; not overlapped with prefill (conservative).
* **Colocated** (``d`` devices, ``N/d`` instances, ``b`` batch slots as above; decision 0021):
  chunked prefill beside the decodes. At arrival rate ``lambda``, ``n = lambda·E[output]·TPOT``
  requests decode on average (Little's law), and every step is priced at that batch, not at
  ``b`` (``n`` is solved as a fixed point). Prompts pack into each step's token budget: a prompt
  costs its own prefill work plus its tokens' share of the step's fixed cost, and TPOT is the
  pure decode step stretched by the share of time prefill work takes. A request holds its slot
  while it prefills and decodes; with ``b`` slots it may wait for one (M/G/c, Erlang C), and
  TTFT adds the larger of that wait and the prefill queue's M/G/1 wait to its own prefill. The
  largest ``lambda`` meeting both targets (bisection) is the instance's rate.

* **Prefix cache** (a workload's ``prefix_cache``, decision 0019): a prompt's cached prefix is
  not prefilled; its suffix is, attending to the cached context. The share cached comes from the
  workload's curve at the instance's cache: its free KV beside its batch, in seconds of the
  prompt tokens it serves (``prefix.py``). That falls as the instance serves more, so each
  instance's rate and its hit rate are solved together (``prefix.solve_rate``). A prefill
  instance's hit rate is taken at the most it could serve alone (no hand-off), a lower bound
  on the hit rate it gets at its planned load. The KV handed to decode is the whole prompt's.

Pool sizes are searched over every ``(prefill instances x p, decode instances x d)`` that fits.
The answer is "disaggregate" only when it beats the best colocated layout by more than the
model's tie band (10%).
"""

from __future__ import annotations

import bisect
import copy
import dataclasses
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from lamport import _core, bench, energy, machine, planner, prefix
from lamport.simulate import ReplacementTiming, Wire, replacement_summary
from lamport.speculative import Speculative

TIE_BAND = 0.10
PORTS = {"prefill": 8100, "decode": 8200}  # HTTP ports of replica 0 per pool (vLLM's docs)
ROUTER_PORT = 8000
QUANTILES = 64
# Prefill times with a cached prefix are computed at this many shares of the prompt and
# interpolated linearly between them (the time is smooth in the share; see decision 0019).
CACHE_GRID = 16


@dataclass(frozen=True)
class Handoff:
    """How the KV hand-off between machines behaves beyond bytes over the link (#230)."""

    overhead_s: float = 0.0  # the connector's fixed cost per request (measured)
    relayout: bool = False  # the decode side re-blocks the KV (page size or head layout)
    layerwise: bool = False  # layers stream while later layers prefill (overlapped)


@dataclass(frozen=True)
class Lengths:
    """Prompt lengths at equal-mass quantiles, mean prompt and output lengths, and the mean
    square of output lengths (for the spread of slot holding times)."""

    prompts: list[float]
    prompt_mean: float
    output_mean: float
    output_m2: float = 0.0


def lengths(workload: str | Path, max_model_len: int | None, seed: int = 0) -> Lengths:
    """Seeded draws from the workload (the same sampler ``lamport bench`` uses)."""
    reqs, _ = bench.requests_from(8192, seed, workload=workload, max_model_len=max_model_len)
    ps = sorted(float(r.prompt_tokens) for r in reqs)
    k = len(ps) // QUANTILES
    grid = [sum(ps[i * k : (i + 1) * k]) / k for i in range(QUANTILES)]
    outs = [float(r.output_tokens) for r in reqs]
    return Lengths(grid, sum(ps) / len(ps), sum(outs) / len(outs),
                   sum(x * x for x in outs) / len(outs))  # fmt: skip


def _wall(cm: Any, plan: dict[str, Any], state: dict[str, Any]) -> tuple[float, float]:
    """One step's wall time and the tokens each decode accepts in it (#327)."""
    r = json.loads(cm.step(json.dumps(plan), json.dumps(state)))
    if not r["feasible"]:
        return math.inf, 1.0
    tps = float(r["tokens_per_step"])
    return float(r["tpot"]) * tps, tps


def prefill_time(
    cm: Any,
    plan: dict[str, Any],
    prompt: float,
    chunk: int,
    state: dict[str, Any] | None = None,
    *,
    images: float = 0.0,
    cached: int = 0,
) -> tuple[float, int]:
    """Seconds and steps to prefill ``prompt`` tokens in chunks of ``chunk`` beside the decodes
    of ``state`` (one token of context alone if ``None``); ``images`` are encoded with the first
    chunk (vision-language models). Each step counts its wall time: with speculating decodes
    beside the chunk, that is the time per token times the tokens they accept (#327). The first
    ``cached`` tokens come from the prefix cache: only the rest is prefilled, attending to them
    (a prompt with a cached prefix has its images' tokens cached with it)."""
    base = state or {"contexts": [1.0]}
    total = max(1, round(prompt))
    t, steps, done = 0.0, 0, max(0, min(cached, total - 1))
    while done < total:
        n = min(chunk, total - done)
        st = {**base, "prefill_tokens": n, "prefill_context": done}
        if done == 0 and images:
            st["prefill_images"] = images
        t += _wall(cm, plan, st)[0]
        steps += 1
        done += n
    return t, steps


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def mg1_wait(rho: float, es: float, es2: float) -> float:
    """Mean wait in an M/G/1 queue (Pollaczek-Khinchine) at utilisation ``rho``."""
    return math.inf if rho >= 1 else rho * es2 / (2 * es * (1 - rho))


def slot_wait(slots: int, load: float, hold: float, cs2: float) -> float:
    """Mean wait for one of ``slots`` batch slots: M/G/c by Allen-Cunneen, Erlang C at offered
    ``load`` (slots busy on average) times ``(1 + cs2) / 2``, with Poisson arrivals, mean holding
    time ``hold`` seconds and holding times' squared coefficient of variation ``cs2``."""
    if load <= 0:
        return 0.0
    if load >= slots:
        return math.inf
    blocked = 1.0  # Erlang B, by its recursion over the slots
    for k in range(1, slots + 1):
        blocked = load * blocked / (k + load * blocked)
    waits = slots * blocked / (slots - load * (1 - blocked))  # Erlang C
    return waits * hold / (slots - load) * (1 + cs2) / 2


@dataclass(frozen=True)
class Pool:
    """One instance type."""

    devices: int
    split: dict[str, Any]
    rate: float  # requests/s one instance sustains within the targets
    ttft_s: float | None = None
    tpot_s: float | None = None
    detail: str = ""
    batch: int | None = None  # decode/colocated: the decode batch the plan was searched for
    # With a prefix cache: the most requests/s the instance keeps up with when no prompt hits
    # (no latency target). Above it the rate holds only while the cache keeps hitting.
    all_miss_rate: float | None = None
    # With a curve measured with sessions: the mean wait before prefill that the hit rate was
    # read at, as the requests of the pool's own queue wait (#364).
    wait_s: float | None = None


@dataclass(frozen=True)
class _Rate:
    rate: float


@dataclass(frozen=True)
class CacheTiers:
    """An instance's prefix cache: tokens in its KV tier (``fast``) and in the lower tier
    (``slow``), one token's KV bytes per device, and the lower tier's read rate per device."""

    fast: float
    slow: float
    bytes_per_token: float
    read_bytes_per_s: float


@dataclass(frozen=True)
class Layout:
    """A deployment on the machine and what it sustains."""

    kind: str  # colocated | disaggregated
    requests_per_s: float
    devices_used: int
    instances: dict[str, int]
    pools: dict[str, Pool]
    link_bound: bool = False  # the link between machines, not a pool, limits the rate


def _all_miss_detail(rate: float, all_miss: float | None) -> str:
    """A pool's all-miss rate for its detail line, flagged when the rate exceeds it: under
    greedy FCFS admission with LRU, a rate above the all-miss rate eventually loses its hits
    and the queue grows (arXiv 2612.29390, Theorem 1), so it holds only for a while (#364)."""
    if all_miss is None:
        return ""
    flag = "; the rate relies on hits, which a burst can lose" if rate > all_miss else ""
    return f", all-miss {all_miss:.2f} req/s{flag}"


def _split(result: dict[str, Any]) -> dict[str, Any]:
    s = result["ir"]["split"]
    return {k: s[k] for k in ("tp", "dp", "pp", "expert_parallel", "groups_in_flight")}


class _ColocModel:
    """Grid, interpolation and TPOT fixed point shared by ``Sizer._coloc_wait`` and
    ``Sizer._coloc_pool``, so the P99 check and the sizer price the same colocated instance."""

    def __init__(
        self,
        b: int,
        budget: int,
        out: float,
        runs: Callable[[int], Sequence[tuple[float, float, float]]],
        step: Callable[[int], tuple[float, float]],
    ) -> None:
        self.b, self.budget, self.out = b, budget, out
        self.runs, self.step = runs, step
        self.ks = sorted({b, *(1 << i for i in range(b.bit_length()) if 1 << i < b)})
        self.memo: dict[int, tuple[float, ...]] = {}

    def grid(self, k: int) -> tuple[float, ...]:
        # With ``k`` decoding: mean and mean square of the prefill service time, prefill's
        # own work per request, the pure decode step (seconds per output token), tokens per
        # step, and a prompt's mean prefill time alone.
        if k not in self.memo:
            rs = self.runs(k)
            t_dec, tps = self.step(k)
            room = max(1, self.budget - k)
            fixed = t_dec * tps  # the step's cost with no prefill: weights and the decodes
            # Under load the scheduler packs prompts into each step's token budget, so a
            # prompt is charged its own prefill work plus its tokens' share of the step's
            # fixed cost, not a whole step per chunk.
            work = [t - n * fixed for t, n, _ in rs]  # prefill's own share of its steps
            s_c = [w + x / room * fixed for w, (_, _, x) in zip(work, rs, strict=True)]
            self.memo[k] = (sum(s_c) / len(s_c), sum(x * x for x in s_c) / len(s_c),
                            max(0.0, sum(work) / len(work)), t_dec, tps,
                            sum(t for t, _, _ in rs) / len(rs))  # fmt: skip
        return self.memo[k]

    def at(self, n: float) -> tuple[float, ...]:
        ks = self.ks
        if n <= ks[0]:
            return self.grid(ks[0])
        i = bisect.bisect_left(ks, n)
        lo, hi = ks[i - 1], ks[i]
        f = (n - lo) / (hi - lo)
        g0, g1 = self.grid(lo), self.grid(hi)
        return tuple(x + (y - x) * f for x, y in zip(g0, g1, strict=True))

    def tpot(self, lam: float, n: float) -> float:
        # Each step gives every decode a token; prefill work takes ``lam · E[work]`` of the
        # time, so decodes see the pure decode step stretched by the rest.
        _, _, work, t_dec, _, _ = self.at(n)
        busy = lam * work
        return math.inf if busy >= 1 else t_dec / (1 - busy)

    def decoding(self, lam: float) -> float | None:
        """The least ``n`` in ``[0, b]`` with ``n = lam · E[output] · TPOT(n)``; None if
        the decodes alone would need more than ``b`` slots."""
        b, out = self.b, self.out
        if lam * out * self.tpot(lam, b) > b:
            return None
        lo, hi = 0.0, float(b)
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if lam * out * self.tpot(lam, mid) > mid else (lo, mid)
        return hi


class Sizer:
    """Prefill/decode sizing for one model, machine and workload."""

    # Decode plan searches per (devices, batch), and their TPOT floors (#365).
    _decode: dict[tuple[int, int], tuple[dict[str, Any], dict[str, Any]] | None]
    _decode_floor: dict[tuple[int, int, float | None], float | None]
    _coloc_floor: dict[tuple[int, int], float | None]
    _pre_budget: dict[int, float]
    _all_miss: dict[int, float]  # prefill instance size: its all-miss rate
    waits: dict[tuple[str, int, int], float]  # instance key: the wait its hit rate was read at
    _rate_waits: dict[tuple[tuple[str, int, int], float], float]

    def __init__(
        self,
        model: str | Path,
        machine_path: str | Path,
        workload: str | Path,
        *,
        ttft_target_s: float | None = None,
        tpot_target_s: float | None = None,
        formats: dict[str, Any] | None = None,
        chunk: int = 8192,
        budget: int = 2048,
        max_model_len: int | None = None,
        mode: planner.Mode = "engine",
        engines: Sequence[str] = (),
        simulate_requests: int = 0,
        calibration: str | Path | None = None,
        link: tuple[float, float] | None = None,
        kv_conversion: Callable[[float, int], float] | None = None,
        handoff: Handoff | None = None,
        speculative: Speculative | None = None,
        prefix_cache: bool = True,
        prefix_cache_tier: str | None = None,
    ) -> None:
        """``calibration``: a ``calib-v1`` file for ``machine_path``; every cost model the
        sizing uses (pools, prefill and decode times, the simulator) is then calibrated.
        ``link``: ``(latency_s, bytes_per_s per device)`` the KV crosses to reach decode, when
        decode runs on another machine; by default the slowest link spanning this machine.
        ``kv_conversion(prompt, d)``: seconds to convert a ``prompt``-token request's KV to the
        decode instances' format on ``d`` devices, when the two formats differ. ``handoff``:
        connector overhead, re-blocking and layer-wise overlap (decode on another machine).
        ``speculative``: decode and colocated steps speculate (draft length and acceptance in
        their state, the draft model or MTP layers costed and placed); prefill steps don't.
        ``prefix_cache``: use the workload's ``prefix_cache`` (False: engines run without one).
        ``prefix_cache_tier``: a lower tier of the machine (host DRAM, DDR) that extends the prefix
        cache past the KV tier, as KV offloading does (vLLM's offloading connector, LMCache,
        SGLang HiCache); hits from it wait for their KV to be read back (#337)."""
        self.model, self.machine_path, self.workload = model, machine_path, workload
        self.calibration = None if calibration is None else str(calibration)
        self.speculative = speculative
        draft = None if speculative is None else speculative.draft_model
        self.cm = _core.CostModel(
            str(planner._config_path(model)),
            str(machine_path),
            "{}",
            self.calibration,
            None if draft is None else str(draft),
        )
        ws = json.loads(self.cm.workload_state(str(workload)))
        self.state: dict[str, Any] = ws["state"]
        if speculative is not None:
            self.state = speculative.apply(self.state)
        self.images = float(ws.get("images_per_request", 0.0))
        text, _ = _core.load_workload(str(workload))
        w = json.loads(text)
        ttft = ttft_target_s or (w["ttft_target_ms"] / 1e3 if w.get("ttft_target_ms") else None)
        if ttft is None:
            raise ValueError(
                "give a TTFT target (--ttft-target-ms or ttft_target_ms in the workload)"
            )
        self.ttft: float = float(ttft)
        # Time a request may wait for the server to come to its model (``--mix``): kept apart
        # from the target, which is reported as given.
        self.ttft_charge: float = 0.0
        self._pre_times: dict[int, list[float]] = {}
        self._coloc_runs: dict[tuple[int, int, int], list[tuple[float, int, float]]] = {}
        self._coloc_dec: dict[tuple[int, int, int], tuple[float, float]] = {}
        self.tpot: float | None = tpot_target_s or ws["tpot_target_s"]
        self.base = formats or {"weight_format": "bf16", "kv_format": "bf16"}
        self.chunk, self.budget, self.mode = chunk, budget, mode
        self.engines, self.max_model_len = list(engines), max_model_len
        self.simulate_requests = simulate_requests
        self.link = link
        self.kv_conversion = kv_conversion
        self.handoff = handoff or Handoff()
        self.len = lengths(workload, max_model_len)
        self.prefix = prefix.PrefixCache.from_workload(w) if prefix_cache else None
        # Prefill runs with a cached prefix, per (instance key, prompt quantile, grid share);
        # and per instance key (role, devices, batch) its cache in tokens and solved size.
        self._grid: dict[tuple[Any, int, int], tuple[float, int]] = {}
        self.cache: dict[tuple[str, int, int], tuple[float, float]] = {}
        self._pre_budget, self._all_miss, self.waits, self._rate_waits = {}, {}, {}, {}
        self.m = machine.load(machine_path).data
        self.n = int(self.m["device_count"])
        self.cache_tier = self._check_cache_tier(prefix_cache_tier)
        # Per instance key: its cache in the KV tier and the lower tier, tokens.
        self.tiers: dict[tuple[str, int, int], CacheTiers] = {}
        self._restore: dict[int, float] = {}  # prefill instance size: mean restore, seconds
        _, summary = _core.model_spec(str(planner._config_path(model)))
        size = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "fp32": 4.0}
        kvb = size.get(self.base.get("kv_format", "bf16"), 2.0)
        sb = size.get(self.base.get("state_format") or "bf16", 2.0)
        s = json.loads(summary)
        self.layers = max(1, int(s["layers"]))
        self.kv_bytes_per_token = float(s["kv_elements_per_token"]) * kvb
        # Linear-attention models also hand over each request's recurrent state (SSM state in
        # the plan's state format, convolution state in BF16).
        self.state_bytes = float(s["ssm_state_elements"]) * sb + float(s["conv_state_elements"]) * 2
        self._decode, self._decode_floor, self._coloc_floor = {}, {}, {}
        self._prefill: dict[int, tuple[dict[str, Any], dict[str, Any]] | None] = {}
        self.best: dict[str, Layout | None] = {}

    def linked(self, link: tuple[float, float], kv_conversion: Callable[[float, int], float] | None,
               handoff: Handoff) -> Sizer:  # fmt: skip
        """This machine's sizer handing its KV to another machine over ``link`` (``__init__``'s
        ``link``, ``kv_conversion`` and ``handoff``). It shares this one's cost model, plans and
        prefill times, which don't depend on the link."""
        s = copy.copy(self)
        s.link, s.kv_conversion, s.handoff = link, kv_conversion, handoff
        s.best = {}
        return s

    @property
    def ttft_budget(self) -> float:
        """The TTFT the pools may use: the target less the wait charged to switching."""
        return self.ttft - self.ttft_charge

    def sizes(self) -> list[int]:
        return [d for d in range(1, self.n + 1) if self.n % d == 0]

    def _link_bytes_per_s(self) -> float:
        if self.link is not None:
            return self.link[1]
        levels = [lv for lv in self.m["topology"] if lv["devices"] > 1]
        return min((float(lv["bytes_per_s"]) for lv in levels), default=math.inf)

    def transfer_s(self, prompt: float, p: int, d: int, prefill_s: float | None = None) -> float:
        """Seconds to hand a ``prompt``-token request's KV (and recurrent state) from a prefill
        instance of ``p`` devices to a decode instance of ``d``, in parallel over ``min(p, d)``
        devices. Within one machine the latency is not charged (as before); across machines it
        is the link's, plus the connector's overhead. Not overlapped with prefill, unless the
        hand-off is layer-wise and ``prefill_s`` (the prompt's prefill time) is given: then
        each layer streams while later layers prefill, so only what the remaining
        ``(L - 1) / L`` of the prefill can't hide is exposed, and never less than one layer's
        share."""
        bw = min(p, d) * self._link_bytes_per_s()
        if not math.isfinite(bw):
            return 0.0
        lat = self.link[0] if self.link is not None else 0.0
        wire = (prompt * self.kv_bytes_per_token + self.state_bytes) / bw
        if self.handoff.layerwise and prefill_s is not None:
            hidden = prefill_s * (self.layers - 1) / self.layers
            wire = max(wire - hidden, wire / self.layers)
        conv = self.kv_conversion(prompt, d) if self.kv_conversion is not None else 0.0
        return lat + self.handoff.overhead_s + wire + conv

    def wire(self, prompt: float, p: int, d: int, prefill_s: float | None = None) -> Wire:
        """:meth:`transfer_s`'s hand-off as a transfer for the simulator's queued links: the
        bytes, the time off the wire, and the layer-wise overlap. A transfer that runs alone
        at ``min(p, d)`` lanes takes :meth:`transfer_s`."""
        bw = min(p, d) * self._link_bytes_per_s()
        lat = self.link[0] if self.link is not None else 0.0
        conv = self.kv_conversion(prompt, d) if self.kv_conversion is not None else 0.0
        size = prompt * self.kv_bytes_per_token + self.state_bytes
        hidden = floor = 0.0
        if self.handoff.layerwise and prefill_s is not None:
            hidden = prefill_s * (self.layers - 1) / self.layers
            floor = size / bw / self.layers
        return Wire(size, lat + self.handoff.overhead_s + conv, hidden, floor)

    def batches(self) -> list[int]:
        b, out = len(self.state["contexts"]), []
        while b >= 1:
            out.append(b)
            b //= 2
        return out

    def batch_state(self, b: int) -> dict[str, Any]:
        """``b`` of the workload's stratified steady-state contexts (every ``B/b``-th)."""
        ctx = self.state["contexts"]
        step = len(ctx) / b
        return {**self.state, "contexts": [ctx[int(i * step + step / 2)] for i in range(b)]}

    def decode_plan(self, d: int, b: int) -> tuple[dict[str, Any], dict[str, Any]] | None:
        if (d, b) not in self._decode:
            r = planner.search_state(
                self.cm, self.base, self.batch_state(b), d, mode=self.mode, tpot_target_s=self.tpot
            )
            self._decode[(d, b)] = None if r is None else (r, r["plan"])
        return self._decode[(d, b)]

    def prefill_plan(self, p: int) -> tuple[dict[str, Any], dict[str, Any]] | None:
        if p not in self._prefill:
            st = {
                "contexts": [1.0],
                "prefill_tokens": self.chunk,
                "prefill_context": round(self.len.prompt_mean / 2),
            }
            r = planner.search_state(self.cm, self.base, st, p, mode=self.mode)
            self._prefill[p] = None if r is None else (r, r["plan"])
        return self._prefill[p]

    def decode_floor(self, d: int, b: int, limit: float | None = None) -> float | None:
        """A lower bound on any decode plan's TPOT on ``d`` devices at batch ``b``, cached;
        None if no split is valid. It is the plan search's cheap pruning bound, and for splits
        where that is below ``limit`` also the capacity-aware LP relaxation of the placement,
        which the cheap bound can undercut by orders of magnitude when weights spill to a slow
        tier (#365). Either way a lower bound, so skipping on it keeps the answer."""
        key = (d, b, limit)
        if key not in self._decode_floor:
            self._decode_floor[key] = planner.tpot_floor(
                self.cm, self.base, self.batch_state(b), d, mode=self.mode, limit=limit
            )
        return self._decode_floor[key]

    def coloc_misses_tpot(self, d: int, b: int) -> bool:
        """Whether no colocated instance with ``b`` slots on ``d`` devices can meet the TPOT
        target, proven before its plan search (#365). Such an instance runs its batch-``b``
        plan at ``k`` decodes on the grid ``_coloc_pool`` prices (1, 2, 4, ... and ``b``); its
        TPOT is a mix of those steps stretched by prefill's share, so it is at least the least
        of them. The floor bounds every split the batch-``b`` search can return at each of
        those states, so a floor above the target means no plan at ``b`` meets it."""
        if self.tpot is None:
            return False
        ks = sorted({b, *(1 << i for i in range(b.bit_length()) if 1 << i < b)})
        if (d, b) not in self._coloc_floor:
            self._coloc_floor[(d, b)] = planner.tpot_floor(
                self.cm,
                self.base,
                self.batch_state(b),
                d,
                mode=self.mode,
                limit=self.tpot,
                eval_states=[self.batch_state(k) for k in ks],
            )
        floor = self._coloc_floor[(d, b)]
        return floor is None or floor > self.tpot

    def decode_pool(self, d: int) -> Pool | None:
        """The decode instance on ``d`` devices at its best batch within the TPOT target.

        Batches are tried largest first. A batch is searched only if it could still win: its
        TPOT floor (``decode_floor``) must meet the target, and its best possible rate
        ``b / (floor * E[output])`` must beat the best found so far (#365). A skipped batch
        could at most tie, and a tie never replaces the earlier batch, so the answer is the
        one searching every batch gives."""
        best: Pool | None = None
        for b in self.batches():
            if (d, b) not in self._decode:
                # The TPOT a plan at this batch must reach to matter: within the target, and
                # fast enough to beat the best batch so far.
                need = [] if self.tpot is None else [self.tpot]
                if best is not None:
                    need.append(b / (best.rate * self.len.output_mean))
                floor = self.decode_floor(d, b, min(need) if need else None)
                if floor is None or (self.tpot is not None and floor > self.tpot):
                    continue  # no plan, or none within the target
                if best is not None and b / (floor * self.len.output_mean) <= best.rate:
                    continue  # can't beat the best batch so far
            got = self.decode_plan(d, b)
            if got is None:
                continue
            r, _ = got
            tpot = float(r["ir"]["prediction"]["tpot_s"])
            if self.tpot is not None and tpot > self.tpot:
                continue
            rate = b / (tpot * self.len.output_mean)
            if best is None or rate > best.rate:
                best = Pool(d, _split(r), rate, tpot_s=tpot, detail=f"batch {b}", batch=b)
        return best

    def _check_cache_tier(self, name: str | None) -> tuple[str, float] | None:
        """``prefix_cache_tier`` as ``(tier, read bytes/s per device)``, checked against the
        machine file: the tier must exist and hold KV. None without one."""
        if name is None:
            return None
        if self.prefix is not None and self.prefix.fixed:
            raise ValueError(
                "prefix_cache_tier needs a measured prefix_cache curve: a "
                "fixed hit_rate doesn't say which hits a smaller cache keeps"
            )
        dev = self.m["device"]
        tier = next((t for t in dev["tiers"] if t["name"] == name), None)
        if tier is None:
            have = ", ".join(t["name"] for t in dev["tiers"])
            raise ValueError(f"no tier {name!r} on {self.m['name']} (tiers: {have})")
        if "kv" not in tier.get("uses", []):
            raise ValueError(f"tier {name!r} on {self.m['name']} doesn't hold KV (uses: "
                             f"{', '.join(tier.get('uses', []))})")  # fmt: skip
        path = next(q for q in dev["paths"] if q["id"] == tier["path"])
        return name, float(_core.parse_quantity("bytes_per_s", str(path["read_bytes_per_s"])))

    def cache_capacity(self, plan: dict[str, Any], state: dict[str, Any]) -> CacheTiers:
        """The prefix cache an instance of ``plan`` keeps beside ``state``: the free bytes of
        its KV tier on its fullest device, over the bytes one token of a request's KV takes
        there, times its DP ranks (each keeps its own cache); and the same on the lower tier
        (``prefix_cache_tier``), whose hits are read back at its path's rate. 0 when the state
        alone doesn't fit."""
        pj = json.dumps(plan)
        base = json.loads(self.cm.step(pj, json.dumps(state)))
        none = CacheTiers(0.0, 0.0, 0.0, math.inf)
        if not base["feasible"]:
            return none
        n = max(1.0, float(round(self.len.prompt_mean)))
        one = json.loads(self.cm.step(pj, json.dumps({"contexts": [1.0]})))
        big = json.loads(self.cm.step(pj, json.dumps({"contexts": [1.0 + n]})))
        grow = {t: big["capacity_used"][t] - one["capacity_used"][t] for t in big["capacity_used"]}
        tier = max(grow, key=lambda t: grow[t])
        if grow[tier] <= 0:
            return none
        per_token = grow[tier] / n  # bytes of one token's KV on one device
        ranks = int(plan.get("dp", 1))

        def tokens(t: str) -> float:
            free = base["capacity_limit"][t] - base["capacity_used"][t]
            return float(max(0.0, free) / per_token * ranks)

        low = 0.0
        bw = math.inf
        if self.cache_tier is not None and self.cache_tier[0] != tier:
            # (A plan that keeps its KV in that tier already caches there: nothing to add.)
            name, bw = self.cache_tier
            low = tokens(name)
        return CacheTiers(tokens(tier), low, per_token, bw)

    def cache_tokens(self, plan: dict[str, Any], state: dict[str, Any]) -> float:
        """Prompt tokens an instance of ``plan`` keeps in its prefix cache beside ``state``,
        over every tier it uses (:meth:`cache_capacity`)."""
        c = self.cache_capacity(plan, state)
        return c.fast + c.slow

    def restore_s(self, tiers: CacheTiers, seconds: float, wait_s: float = 0.0) -> list[float]:
        """Seconds each prompt quantile waits for its cached KV from the lower tier, with a
        cache of ``seconds`` over both tiers. An LRU cache is a stack, so the KV tier holds
        exactly what a cache of its own size would: the hits beyond that share come from the
        lower tier, read back over its path on every device of the instance at once."""
        xs = self.len.prompts
        if self.prefix is None or tiers.slow <= 0 or not math.isfinite(seconds):
            return [0.0] * len(xs)
        fast_s = seconds * tiers.fast / (tiers.fast + tiers.slow)
        q = len(xs)
        out = []
        for i, x in enumerate(xs):
            u = (i + 0.5) / q
            slow = (prefix.cached_tokens(x, self.prefix.share(u, seconds, wait_s))
                    - prefix.cached_tokens(x, self.prefix.share(u, fast_s, wait_s)))  # fmt: skip
            out.append(max(0, slow) * tiers.bytes_per_token / tiers.read_bytes_per_s)
        return out

    def _grid_run(self, key: Any, plan: dict[str, Any], room: int, state: dict[str, Any] | None,
                  *, i: int, j: int) -> tuple[float, int]:  # fmt: skip
        k = (key, i, j)
        if k not in self._grid:
            x = self.len.prompts[i]
            c = prefix.cached_tokens(x, j / CACHE_GRID)
            self._grid[k] = prefill_time(self.cm, plan, x, room, state, images=self.images,
                                         cached=c)  # fmt: skip
        return self._grid[k]

    def cached_runs(self, key: Any, plan: dict[str, Any], room: int, state: dict[str, Any] | None,
                    seconds: float, *,
                    wait_s: float = 0.0) -> list[tuple[float, float]]:  # fmt: skip
        """Prefill seconds and steps of each prompt quantile with a cache of ``seconds``, each
        request waiting ``wait_s`` (a curve measured with sessions; #364): the share cached from
        the workload's curve, the run interpolated between the nearest of ``CACHE_GRID`` shares
        (computed once per ``key``)."""
        assert self.prefix is not None
        out: list[tuple[float, float]] = []
        for i, h in enumerate(self.prefix.shares(len(self.len.prompts), seconds, wait_s)):
            g = h * CACHE_GRID
            j = min(int(g), CACHE_GRID)
            f = g - j
            a = self._grid_run(key, plan, room, state, i=i, j=j)
            if f <= 1e-12:
                out.append((a[0], float(a[1])))
                continue
            b = self._grid_run(key, plan, room, state, i=i, j=j + 1)
            out.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f))
        return out

    def hit_share(self, seconds: float, wait_s: float = 0.0) -> float:
        """The share of the workload's prompt tokens a cache of ``seconds`` serves, each request
        waiting ``wait_s``."""
        if self.prefix is None:
            return 0.0
        xs = self.len.prompts
        hs = self.prefix.shares(len(xs), seconds, wait_s)
        return sum(prefix.cached_tokens(x, h) for x, h in zip(xs, hs, strict=True)) / sum(xs)

    def prefix_fn(self, key: tuple[str, int, int],
                  rate: float | None = None) -> Callable[[int], int] | None:  # fmt: skip
        """The tokens of a prompt an instance's cache serves, for the simulator: at the size
        solved for the instance, or at ``rate`` requests/s per instance if given. None
        without a prefix cache."""
        if self.prefix is None or key not in self.cache:
            return None
        cap, s = self.cache[key]
        if rate is not None and not self.prefix.fixed:
            s = cap / (rate * self.len.prompt_mean) if rate > 0 else math.inf
        cache, sec, w = self.prefix, s, self._wait_at_rate(key, rate, s)
        return lambda prompt: prefix.cached_tokens(
            prompt, cache.share(self.quantile(prompt), sec, w)
        )

    def restore_fn(self, key: tuple[str, int, int],
                   rate: float | None = None) -> Callable[[int], float] | None:  # fmt: skip
        """Seconds a prompt waits for its cached KV from the lower tier, for the simulator, at
        the same cache size as :meth:`prefix_fn`. None without a lower tier."""
        tiers = self.tiers.get(key)
        if self.prefix is None or tiers is None or tiers.slow <= 0 or key not in self.cache:
            return None
        cap, s = self.cache[key]
        if rate is not None:
            s = cap / (rate * self.len.prompt_mean) if rate > 0 else math.inf
        cache, sec, w = self.prefix, s, self._wait_at_rate(key, rate, s)
        fast_s = sec * tiers.fast / cap

        def wait(prompt: int) -> float:
            u = self.quantile(prompt)
            slow = (prefix.cached_tokens(prompt, cache.share(u, sec, w))
                    - prefix.cached_tokens(prompt, cache.share(u, fast_s, w)))  # fmt: skip
            return max(0, slow) * tiers.bytes_per_token / tiers.read_bytes_per_s

        return wait

    def quantile(self, prompt: float) -> float:
        """A prompt length's quantile in the workload's lengths, from their equal-mass
        quantiles (in ``[0, 1)``)."""
        grid = self.len.prompts
        return min(1.0 - 1e-12, bisect.bisect_left(grid, prompt) / len(grid))

    def _prefill_capacity(self, times: Sequence[float], restore: float = 0.0) -> Any:
        """The most requests/s one prefill instance with these prefill times serves within
        the TTFT budget alone (no hand-off), each request first waiting ``restore`` seconds
        for its KV from the lower tier, as an object with ``rate``; None if none."""
        es = sum(times) / len(times)
        es2 = sum(x * x for x in times) / len(times)
        slack = self.ttft_budget - es - restore
        if not math.isfinite(es) or slack <= 0:
            return None
        rho = slack / (slack + es2 / (2 * es))
        return _Rate(rho / es)

    def _prefill_times(self, p: int, plan: dict[str, Any]) -> list[float]:
        if self.prefix is None:
            if p not in self._pre_times:
                self._pre_times[p] = [
                    prefill_time(self.cm, plan, x, self.chunk, images=self.images)[0]
                    for x in self.len.prompts
                ]
            return self._pre_times[p]
        if p in self._pre_times and self._pre_budget.get(p) == self.ttft_budget:
            return self._pre_times[p]
        key = ("prefill", p, 0)
        tiers = self.cache_capacity(plan, {"contexts": [float(self.len.prompt_mean)]})
        cap = tiers.fast + tiers.slow

        cache = self.prefix

        def solve(w: float) -> tuple[float, float]:
            """The solved cache size with every request waiting ``w``, and the wait that rate
            gives: at the TTFT-bound rate the M/G/1 wait is the slack (``_prefill_capacity``)."""

            def at(sec: float) -> Any:
                times = [t for t, _ in self.cached_runs(key, plan, self.chunk, None, sec, wait_s=w)]
                return self._prefill_capacity(times, _mean(self.restore_s(tiers, sec, w)))

            _, sec = prefix.solve_rate(cap, self.len.prompt_mean, at, cache)
            times = [t for t, _ in self.cached_runs(key, plan, self.chunk, None, sec, wait_s=w)]
            slack = self.ttft_budget - _mean(times) - _mean(self.restore_s(tiers, sec, w))
            return sec, max(0.0, slack)

        w, sec = self._settle_wait(solve)
        self.cache[key], self.tiers[key], self.waits[key] = (cap, sec), tiers, w
        runs = self.cached_runs(key, plan, self.chunk, None, sec, wait_s=w)
        self._pre_times[p] = [t for t, _ in runs]
        self._restore[p] = _mean(self.restore_s(tiers, sec, w))
        self._pre_budget[p] = self.ttft_budget
        miss = [self._grid_run(key, plan, self.chunk, None, i=i, j=0)[0]
                for i in range(len(self.len.prompts))]  # fmt: skip
        self._all_miss[p] = len(miss) / sum(miss)
        return self._pre_times[p]

    def _settle_wait(self, solve: Callable[[float], tuple[float, float]]) -> tuple[float, float]:
        """The wait an instance's own queue gives when its hit rate is read at that wait (#364):
        ``solve(w)`` is the cache size solved with every request waiting ``w`` and the mean wait
        the resulting rate gives. Waiting longer costs hits and so time, which leaves less
        room to wait, so ``w - wait(w)`` rises and its root lies in ``[0, wait(0)]``, the wait with
        no extra wait (itself within the TTFT budget); it is found there by bisection (to
        1 ms). It is unique when the wait falls as ``w`` grows, as it does at a
        TTFT-bound rate in one tier; with a lower tier, fewer hits also mean less to restore,
        which can break that, and bisection then finds one root of several. This is the
        queue's steady state; the collapse a burst can start above the all-miss rate is not
        (``Pool.all_miss_rate``). Without a curve measured with sessions the wait is 0."""
        sec, got = solve(0.0)
        if self.prefix is None or not self.prefix.delayed or got <= 1e-3:
            return 0.0, sec
        lo, hi, best = 0.0, max(got, 1e-3), (0.0, sec)
        while hi - lo > 1e-3:
            mid = (lo + hi) / 2
            s, got = solve(mid)
            if got > mid:
                lo, best = mid, (mid, s)
            else:
                hi = mid
        return best

    def _wait_at_rate(self, key: tuple[str, int, int], rate: float | None, sec: float) -> float:
        """Mean queue wait for an instance at per-instance arrival ``rate`` with a session curve
        (decision 0025, #494). Without a session curve the wait is 0; without ``rate`` it is the
        wait already settled at the analytic rate. At a fixed ``rate``, waiting longer costs hits
        and so lengthens service, which increases the wait; fixed-point iteration from 0 finds
        the least steady-state wait (capped if the queue saturates)."""
        if self.prefix is None or not self.prefix.delayed:
            return 0.0
        if rate is None:
            return self.waits.get(key, 0.0)
        if rate <= 0:
            return 0.0
        ck = (key, rate)
        if ck in self._rate_waits:
            return self._rate_waits[ck]
        kind, d, b = key
        if kind == "prefill":
            got_p = self.prefill_plan(d)
            assert got_p is not None
            plan = got_p[1]

            def wait_once(w: float) -> float:
                times = [t for t, _ in self.cached_runs(key, plan, self.chunk, None, sec, wait_s=w)]
                es = sum(times) / len(times)
                es2 = sum(t * t for t in times) / len(times)
                return mg1_wait(rate * es, es, es2)
        else:
            got_d = self.decode_plan(d, b)
            assert got_d is not None
            plan = got_d[1]

            def wait_once(w: float) -> float:
                return self._coloc_wait(key, plan, sec, w, rate)

        cap_w = max(self.ttft_budget, self.prefix.delay_s[-1], 1.0) * 1000.0
        w = 0.0
        for _ in range(64):
            nxt = wait_once(w)
            if not math.isfinite(nxt) or nxt >= cap_w:
                w = cap_w
                break
            if abs(nxt - w) <= 1e-3:
                w = nxt
                break
            w = nxt
        self._rate_waits[ck] = w
        return w

    def _coloc_wait(self, key: tuple[str, int, int], plan: dict[str, Any], sec: float,
                    w: float, rate: float) -> float:  # fmt: skip
        """Mean queue wait of a colocated instance at arrival ``rate``, with its cache at
        ``(sec, w)``: the larger of the M/G/1 prefill wait and the M/G/c slot wait."""
        assert self.prefix is not None
        _, d, b = key
        xs = self.len.prompts
        hs = self.prefix.shares(len(xs), sec, w)
        todo = [float(max(1, round(x)) - min(prefix.cached_tokens(x, h), max(1, round(x)) - 1))
                for x, h in zip(xs, hs, strict=True)]  # fmt: skip
        step = self._coloc_step(d, b, plan)
        out, out_m2 = self.len.output_mean, self.len.output_m2

        def runs(k: int) -> Sequence[tuple[float, float, float]]:
            got = self.cached_runs((*key, k), plan, max(1, self.budget - k),
                                   self.batch_state(k), sec, wait_s=w)  # fmt: skip
            return [(t, n, x) for (t, n), x in zip(got, todo, strict=True)]

        model = _ColocModel(b, self.budget, out, runs, step)
        hi = model.decoding(rate)
        if hi is None:
            return math.inf
        es, es2, _, _, _, _ = model.at(hi)
        rho, t = rate * es, model.tpot(rate, hi)
        if rho >= 1 or not math.isfinite(t):
            return math.inf
        hold = es + out * t
        if rate * hold >= b:
            return math.inf
        spread = es2 - es * es + max(0.0, out_m2 - out * out) * t * t
        wait = slot_wait(b, rate * hold, hold, max(0.0, spread) / (hold * hold))
        return max(mg1_wait(rho, es, es2), wait)

    def restore_mean(self, p: int) -> float:
        """Mean seconds a request to a ``p``-device prefill instance waits for its cached KV
        from the lower tier (0 without one; call ``prefill_pool`` first)."""
        return self._restore.get(p, 0.0)

    def prefix_assumptions(self) -> dict[str, Any]:
        """What a plan with a prefix cache assumes, for its record (empty without one)."""
        if self.prefix is None:
            return {}
        what = (f"a fixed {self.prefix.hit_rate:.0%} of each prompt" if self.prefix.fixed else
                "the workload's LRU curve at each instance's free KV over the prompt tokens "
                "it serves")  # fmt: skip
        return {"prefix_cache": {
            "hit": what, "source": self.prefix.source,
            "router": "prefix-aware (sessions stay on the instance that holds their prefix)",
            "handoff": "the whole prompt's KV goes to decode",
            "stability": "each cached pool's all_miss_rate is what it keeps up with if nothing "
                         "hits; a pool planned above it holds only while its cache keeps hitting "
                         "(under greedy FCFS admission with LRU, such a rate eventually loses "
                         "its hits, arXiv 2612.29390)",
        }}  # fmt: skip

    def _cache_detail(self, key: tuple[str, int, int]) -> str:
        if self.prefix is None or key not in self.cache:
            return ""
        cap, sec = self.cache[key]
        w = self.waits.get(key, 0.0)
        out = f", prefix cache {cap / 1e6:.2f}M tokens, hit {self.hit_share(sec, w):.0%}"
        if self.prefix.delayed:
            out += f" at a {w * 1e3:.0f} ms wait (0 ms: {self.hit_share(sec):.0%})"
            if w > self.prefix.delay_s[-1]:
                out += (f", extrapolated past the curve's longest measured wait "
                        f"({self.prefix.delay_s[-1]:g} s)")  # fmt: skip
        tiers = self.tiers.get(key)
        if tiers is not None and tiers.slow > 0 and self.cache_tier is not None:
            restore = _mean(self.restore_s(tiers, sec, w))
            out += (f" ({tiers.slow / cap:.0%} of it in {self.cache_tier[0]}, mean restore "
                    f"{restore * 1e3:.1f} ms)")  # fmt: skip
        return out

    def prefill_pool(self, p: int, d: int) -> Pool | None:
        """A prefill instance on ``p`` devices feeding decode instances of ``d`` devices."""
        got = self.prefill_plan(p)
        if got is None:
            return None
        r, plan = got
        s = self._prefill_times(p, plan)
        es, es2 = sum(s) / len(s), sum(x * x for x in s) / len(s)
        if not math.isfinite(es):
            return None
        xfer = self.handoff_mean_s(p, d)
        restore = self.restore_mean(p)
        slack = self.ttft_budget - es - xfer - restore
        if slack <= 0:
            return None
        rho = slack / (slack + es2 / (2 * es))
        wait = mg1_wait(rho, es, es2)
        return Pool(
            p,
            _split(r),
            rho / es,
            ttft_s=es + wait + xfer + restore,
            detail=f"utilisation {rho:.2f}, mean prefill {es * 1e3:.1f} ms, "
            f"KV transfer {xfer * 1e3:.1f} ms"
            + self._cache_detail(("prefill", p, 0))
            + _all_miss_detail(rho / es, self._all_miss.get(p)),
            all_miss_rate=self._all_miss.get(p),
        )

    def prefill_moments(self, p: int) -> tuple[float, float]:
        """Mean and mean square of the workload's prefill times on ``p`` devices (call
        ``prefill_pool`` first)."""
        s = self._pre_times[p]
        return sum(s) / len(s), sum(x * x for x in s) / len(s)

    def handoff_mean_s(self, p: int, d: int) -> float:
        """Mean hand-off time alone, from a ``p``-device prefill instance to a ``d``-device
        decode instance (layer-wise overlap uses each prompt's own prefill time)."""
        if self.handoff.layerwise:
            s = self._pre_times[p]
            xs = [self.transfer_s(x, p, d, t) for x, t in zip(self.len.prompts, s, strict=True)]
            return sum(xs) / len(xs)
        return self.transfer_s(self.len.prompt_mean, p, d)

    def handoff_bytes(self) -> tuple[float, float]:
        """Mean and mean square of the bytes one request's hand-off sends."""
        bs = [x * self.kv_bytes_per_token + self.state_bytes for x in self.len.prompts]
        return sum(bs) / len(bs), sum(b * b for b in bs) / len(bs)

    def colocated(self, d: int) -> Layout | None:
        """``N/d`` colocated instances at their best batch and prefill load meeting both
        targets."""
        best: Pool | None = None
        plans: dict[int, tuple[dict[str, Any], dict[str, Any]]] = {}
        for b in self.batches():
            if (d, b) not in self._decode and self.coloc_misses_tpot(d, b):
                continue
            got = self.decode_plan(d, b)
            if got is None:
                continue
            plans[b] = got
            r, plan = got
            if self.prefix is None:

                def runs(k: int, plan: dict[str, Any] = plan,
                         b: int = b) -> list[tuple[float, int, float]]:  # fmt: skip
                    if (d, b, k) not in self._coloc_runs:
                        self._coloc_runs[(d, b, k)] = [
                            (*prefill_time(self.cm, plan, x, max(1, self.budget - k),
                                           self.batch_state(k), images=self.images),
                             float(max(1, round(x))))
                            for x in self.len.prompts]  # fmt: skip
                    return self._coloc_runs[(d, b, k)]

                pool = self._coloc_pool(d, b, r, runs, self._coloc_step(d, b, plan))
            else:
                pool = self._coloc_cached(d, b, got)
            if pool is not None and (best is None or pool.rate > best.rate):
                best = pool
        if best is None:
            return None
        if self.prefix is not None and best.batch is not None:
            miss = self._coloc_all_miss(d, best.batch, plans[best.batch])
            best = dataclasses.replace(
                best, all_miss_rate=miss, detail=best.detail + _all_miss_detail(best.rate, miss)
            )
        k = self.n // d
        return Layout("colocated", k * best.rate, k * d, {"colocated": k}, {"colocated": best})

    def _coloc_all_miss(self, d: int, b: int,
                        got: tuple[dict[str, Any], dict[str, Any]]) -> float | None:  # fmt: skip
        """The most requests/s a colocated instance (batch ``b``) keeps up with when no prompt
        hits the prefix cache, with no latency target (:meth:`_coloc_pool`, ``saturate``)."""
        r, plan = got
        key = ("colocated", d, b)
        n = len(self.len.prompts)

        def runs(k: int) -> list[tuple[float, float, float]]:
            room, state = max(1, self.budget - k), self.batch_state(k)
            out = []
            for i in range(n):
                t, steps = self._grid_run((*key, k), plan, room, state, i=i, j=0)
                out.append((t, float(steps), float(max(1, round(self.len.prompts[i])))))
            return out

        pool = self._coloc_pool(d, b, r, runs, self._coloc_step(d, b, plan), saturate=True)
        return None if pool is None else pool.rate

    def _coloc_step(self, d: int, b: int,
                    plan: dict[str, Any]) -> Callable[[int], tuple[float, float]]:  # fmt: skip
        """A colocated instance's pure decode step with ``k`` requests decoding, on its plan for
        batch ``b``: seconds per output token, and the tokens each decode accepts per step."""

        def step(k: int) -> tuple[float, float]:
            if (d, b, k) not in self._coloc_dec:
                t, tps = _wall(self.cm, plan, self.batch_state(k))
                self._coloc_dec[(d, b, k)] = (t / tps, tps)
            return self._coloc_dec[(d, b, k)]

        return step

    def _coloc_cached(self, d: int, b: int,
                      got: tuple[dict[str, Any], dict[str, Any]]) -> Pool | None:  # fmt: skip
        """:meth:`_coloc_pool` with the workload's prefix cache: the instance's rate and its
        cache solved together (``prefix.solve_rate``). The cache is the free KV beside the full
        batch ``b``, a lower bound when fewer requests decode."""
        assert self.prefix is not None
        r, plan = got
        key = ("colocated", d, b)
        tiers = self.cache_capacity(plan, self.batch_state(b))
        cap = tiers.fast + tiers.slow
        step = self._coloc_step(d, b, plan)
        cache = self.prefix

        def at(sec: float, w: float = 0.0) -> Pool | None:
            assert self.prefix is not None
            xs = self.len.prompts
            hs = self.prefix.shares(len(xs), sec, w)
            todo = [float(max(1, round(x)) - min(prefix.cached_tokens(x, h), max(1, round(x)) - 1))
                    for x, h in zip(xs, hs, strict=True)]  # fmt: skip

            def runs(k: int) -> list[tuple[float, float, float]]:
                got = self.cached_runs((*key, k), plan, max(1, self.budget - k),
                                       self.batch_state(k), sec, wait_s=w)  # fmt: skip
                return [(t, n, x) for (t, n), x in zip(got, todo, strict=True)]

            return self._coloc_pool(d, b, r, runs, step,
                                    restore=_mean(self.restore_s(tiers, sec, w)))  # fmt: skip

        def solve(w: float) -> tuple[float, float]:
            got, sec = prefix.solve_rate(cap, self.len.prompt_mean, lambda s: at(s, w),
                                         cache)  # fmt: skip
            return sec, 0.0 if got is None or got.wait_s is None else got.wait_s

        w, sec = self._settle_wait(solve)
        self.cache[key], self.tiers[key], self.waits[key] = (cap, sec), tiers, w
        pool: Pool | None = at(sec, w)
        if pool is None:
            return None
        return dataclasses.replace(pool, detail=pool.detail + self._cache_detail(key))

    def _coloc_pool(self, d: int, b: int, r: dict[str, Any],
                    runs: Callable[[int], Sequence[tuple[float, float, float]]],
                    step: Callable[[int], tuple[float, float]], *,
                    restore: float = 0.0, saturate: bool = False) -> Pool | None:  # fmt: skip
        """One colocated instance with ``b`` batch slots at the largest arrival rate meeting both
        targets (#357). ``runs(k)`` gives each prompt's prefill seconds and steps beside ``k``
        decodes, ``step(k)`` the pure decode step's seconds per output token and tokens per step;
        each request first waits ``restore`` seconds for its KV from the lower tier.

        At arrival rate ``lam``, ``n`` requests decode on average (Little's law: ``n = lam ·
        E[output] · TPOT``), and every step is priced at that batch, not at ``b``: TPOT and the
        prefill service time ``S_c`` follow ``n``, which follows TPOT, so ``n`` is the least fixed
        point in ``[0, b]`` (steps interpolated linearly between powers of two up to ``b``).
        Prompts pack into each step's token budget, so a prompt's ``S_c`` is its own prefill work
        plus its tokens' share of the step's fixed cost (weights and decodes), and TPOT is the
        pure decode step stretched by the share of time prefill work takes. A request holds its
        slot while it prefills and decodes, ``E[S_c] + E[output] · TPOT`` seconds; with ``b``
        slots it waits for one as in an M/G/c queue (:func:`slot_wait`). It then queues for the
        prefill server only among the admitted, so TTFT takes the larger of the two waits.

        With ``saturate``, the latency targets are dropped: the rate is the most the instance
        keeps up with at all (prefill server, decode time and slots each below saturation)."""
        out, out_m2 = self.len.output_mean, self.len.output_m2
        model = _ColocModel(b, self.budget, out, runs, step)
        ks, grid, at = model.ks, model.grid, model.at
        decoding, tpot = model.decoding, model.tpot

        def judge(lam: float) -> tuple[bool, float, float, float, float, float]:
            n = decoding(lam)
            if n is None:
                return False, b, math.inf, math.inf, 1.0, math.inf
            es, es2, _, _, _, alone = at(n)
            rho, t = lam * es, tpot(lam, n)
            hold = es + out * t
            spread = es2 - es * es + max(0.0, out_m2 - out * out) * t * t
            wait = slot_wait(b, lam * hold, hold, max(0.0, spread) / (hold * hold))
            # A request waits for a slot, then for the prefill server among the admitted; when
            # slots bind, few prompts queue behind them, so the larger wait governs.
            queue = mg1_wait(rho, es, es2)
            ttft = alone + max(queue, wait) + restore
            if saturate:
                good = rho < 1 and math.isfinite(t) and lam * hold < b
            else:
                good = ttft <= self.ttft_budget and (self.tpot is None or t <= self.tpot)
            return good, n, ttft, t, rho, wait

        fast = min(grid(k)[0] for k in ks)
        if not (math.isfinite(fast) and all(math.isfinite(x) for x in grid(b))):
            return None
        lo, hi = 1e-9 / fast, (1.0 - 1e-9) / fast
        if not judge(lo)[0]:
            return None
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if judge(mid)[0] else (lo, mid)
        _, n, ttft, t, rho, wait = judge(lo)
        _, _, work, t_dec, tps, alone = at(n)
        return Pool(
            d,
            _split(r),
            lo,
            batch=b,
            ttft_s=ttft,
            tpot_s=t,
            wait_s=max(0.0, ttft - alone - restore),
            detail=f"batch {b} ({n:.1f} decoding on average), prefill utilisation {rho:.2f}, "
            f"prefill work {lo * work:.0%} of the time, decode step {t_dec * tps * 1e3:.1f} ms"
            + (f", slot wait {wait * 1e3:.0f} ms" if wait >= 5e-4 else ""),
        )

    def disaggregated(self, p: int, d: int) -> Layout | None:
        dec = self.decode_pool(d)
        pre = self.prefill_pool(p, d) if dec is not None else None
        if dec is None or pre is None:
            return None
        best: Layout | None = None
        for np_ in range(1, (self.n - d) // p + 1):
            nd = (self.n - np_ * p) // d
            if nd < 1:
                break
            rate = min(np_ * pre.rate, nd * dec.rate)
            if best is None or rate > best.requests_per_s:
                best = Layout(
                    "disaggregated",
                    rate,
                    np_ * p + nd * d,
                    {"prefill": np_, "decode": nd},
                    {"prefill": pre, "decode": dec},
                )
        return best

    def layouts(self) -> tuple[list[Layout], list[Layout]]:
        """Every colocated and every disaggregated layout that meets the (mean) targets."""
        sizes = self.sizes()
        colo = [x for d in sizes if (x := self.colocated(d)) is not None]
        dis = [
            x
            for p in sizes
            for d in sizes
            if p + d <= self.n
            if (x := self.disaggregated(p, d)) is not None
        ]
        return colo, dis

    def run(self, *, replacement: ReplacementTiming | None = None) -> dict[str, Any]:
        """Best colocated and best disaggregated layouts, and the verdict."""
        colo, dis = self.layouts()
        best_c = max(colo, key=lambda x: x.requests_per_s, default=None)
        best_d = max(dis, key=lambda x: x.requests_per_s, default=None)
        self.best = {"colocated": best_c, "disaggregated": best_d}
        rc = best_c.requests_per_s if best_c else 0.0
        rd = best_d.requests_per_s if best_d else 0.0
        verdict = _verdict(rc, rd)
        simulation: dict[str, Any] | None = None
        if self.simulate_requests > 0:
            simulation = {
                k: simulate_layout(
                    self, lay, requests=self.simulate_requests, replacement=replacement
                )
                for k, lay in (("colocated", best_c), ("disaggregated", best_d))
                if lay is not None
            }
            sc = simulation.get("colocated", {}).get("simulated_requests_per_s", 0.0)
            sd = simulation.get("disaggregated", {}).get("simulated_requests_per_s", 0.0)
            simulation["ratio"] = sd / sc if sc else None
            simulation["analytic_verdict"] = verdict
            if replacement is None:
                verdict = _verdict(sc, sd)
            else:
                simulation["verdict_basis"] = "analytic"
        out = {
            "schema": "pd-sizing-v1",
            "targets": {
                "ttft_s": self.ttft,
                "tpot_s": self.tpot,
                "ttft_charge_s": self.ttft_charge,
            },
            "lengths": {"prompt_mean": self.len.prompt_mean, "output_mean": self.len.output_mean},
            "assumptions": {
                "prefill_chunk": self.chunk,
                "colocated_token_budget": self.budget,
                "tie_band": TIE_BAND,
                "queueing": "M/G/1 per prefill instance",
                **self.prefix_assumptions(),
            },
            "colocated": None if best_c is None else asdict(best_c),
            "disaggregated": None if best_d is None else asdict(best_d),
            "ratio": None if rc == 0 else rd / rc,
            "verdict": verdict,
            "simulation": simulation,
            "energy": self.energy(),
        }
        if self.engines:
            if verdict == "disaggregate" and best_d is not None:
                out.update(self.pool_launches(best_d))
            elif best_c is not None:
                out.update(self.colocated_launches(best_c))
        return out

    def energy(self) -> dict[str, Any] | None:
        """Requests/s per kW and joules per output token of the best layouts (``run``), or
        None when the machine file has no power figures."""
        if energy.power(self.m) is None:
            return None
        return {k: energy.layout_energy(self.m, lay, self.len.output_mean)
                for k, lay in self.best.items()}  # fmt: skip

    def _launch(
        self,
        state: dict[str, Any],
        devices: int,
        options: dict[str, Any],
        engines: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        r = planner.search_state(self.cm, self.base, state, devices, mode=self.mode,
                                 engines=list(self.engines if engines is None else engines),
                                 max_model_len=self.max_model_len,
                                 launch_options=options)  # fmt: skip
        if r is None:  # the same search found this plan while sizing
            raise RuntimeError("the sized plan is no longer found")
        launch: dict[str, Any] = r["launch"]
        return launch

    def colocated_launches(self, lay: Layout) -> dict[str, Any]:
        """Launch settings for the colocated layout: ``N/d`` instances of one plan."""
        pool = lay.pools["colocated"]
        assert pool.batch is not None
        launch = self._launch(self.batch_state(pool.batch), pool.devices,
                              {"instances": lay.instances["colocated"]})  # fmt: skip
        return {"launch": {"colocated": launch}, "router": {}}

    def pool_launches(self, lay: Layout) -> dict[str, Any]:
        """Launch settings for both pools on disjoint devices and ports, the router command
        per engine, and what an engine can't run (unequal attention TP with MLA)."""
        pre, dec = lay.pools["prefill"], lay.pools["decode"]
        n_pre, n_dec = lay.instances["prefill"], lay.instances["decode"]
        assert dec.batch is not None
        launches = {
            "prefill": self._launch(self.chunk_state(), pre.devices, {
                "role": "prefill", "prefill_chunk": self.chunk, "instances": n_pre,
                "first_device": 0, "port": PORTS["prefill"]}),
            "decode": self._launch(self.batch_state(dec.batch), dec.devices, {
                "role": "decode", "instances": n_dec, "first_device": n_pre * pre.devices,
                "port": PORTS["decode"]}),
        }  # fmt: skip
        _mla_tp_check(self, pre, dec, launches)
        return {"launch": launches, "router": self.router(launches)}

    def chunk_state(self) -> dict[str, Any]:
        """One prefill chunk at half the mean prompt, alone: the state prefill plans for."""
        return {"contexts": [1.0], "prefill_tokens": self.chunk,
                "prefill_context": round(self.len.prompt_mean / 2)}  # fmt: skip

    def prefill_tokens_per_s(self, devices: int) -> float:
        """Prompt tokens per second a prefill instance on ``devices`` sustains: one chunk over
        its predicted time (llm-d's ``peakPrefillThroughput`` measures the same)."""
        got = self.prefill_plan(devices)
        if got is None:
            raise RuntimeError("the sized plan is no longer found")
        t, _ = prefill_time(self.cm, got[1], self.chunk, self.chunk, images=self.images)
        return self.chunk / t

    def router(self, launches: dict[str, Any]) -> dict[str, str]:
        """The command that fronts the pools, per engine (neither engine starts one itself)."""
        out = {}
        for engine in self.engines:
            ports = {k: [PORTS[k] + i for i in range(launches[k][engine]["replicas"])]
                     for k in ("prefill", "decode")}  # fmt: skip
            if engine == "vllm":
                hosts = {k: " ".join(["localhost"] * len(v)) for k, v in ports.items()}
                out[engine] = (
                    "python tests/v1/kv_connector/nixl_integration/toy_proxy_server.py "
                    f"--port {ROUTER_PORT} --prefiller-hosts {hosts['prefill']} "
                    f"--prefiller-ports {' '.join(map(str, ports['prefill']))} "
                    f"--decoder-hosts {hosts['decode']} "
                    f"--decoder-ports {' '.join(map(str, ports['decode']))}"
                    "  # from the vLLM repository (a test utility)"
                )
            else:
                urls = " ".join(f"http://127.0.0.1:{q}" for k in ("prefill", "decode")
                                for q in ports[k])  # fmt: skip
                out[engine] = (f"sgl-router --model-id <model> --no-tokenizer --worker-urls "
                               f"{urls} --host 0.0.0.0 --port {ROUTER_PORT}")  # fmt: skip
        return out

    def _mla(self) -> bool:
        spec, _ = _core.model_spec(str(planner._config_path(self.model)))
        groups = json.loads(spec)["groups"]
        return any(g["attention"]["kind"] == "mla" for g in groups)


def _verdict(colocated: float, disaggregated: float) -> str:
    if disaggregated > colocated * (1 + TIE_BAND):
        return "disaggregate"
    if colocated > 0 or disaggregated > 0:
        return "colocate"
    return "neither layout meets the targets"


def _simulation_lines(sim: dict[str, Any], verdict: str) -> list[str]:
    out = []
    for kind in ("colocated", "disaggregated"):
        if kind in sim:
            v, a = sim[kind], sim[kind]["at_analytic_rate"]
            if "prompt_scale" in v:
                out.append(replacement_summary(v))
            out.append(
                f"simulated {kind}: {v['simulated_requests_per_s']:.2f} req/s meets the "
                f"targets ({v['ratio']:.2f}x the analytic rate); at the analytic rate TTFT "
                f"mean {a['ttft']['mean'] * 1e3:.0f} ms, p99 {a['ttft']['p99'] * 1e3:.0f} ms"
            )
    if sim.get("verdict_basis") == "analytic":
        if "colocated" not in sim:
            out.append("replacement timing skipped because no colocated layout is feasible")
        out.append(
            "Using the analytic verdict and ratio because replacement timing applies "
            "only to the colocated simulation."
        )
    elif sim["analytic_verdict"] != verdict:
        out.append(f"analytic verdict was: {sim['analytic_verdict']}")
    return out


def report(r: dict[str, Any]) -> str:
    """Plain-text summary."""
    out = [
        f"targets: TTFT {r['targets']['ttft_s'] * 1e3:.0f} ms (mean), TPOT "
        + (f"{r['targets']['tpot_s'] * 1e3:.0f} ms" if r["targets"]["tpot_s"] else "none")
    ]
    if r["targets"].get("ttft_charge_s"):
        out.append(f"  the pools below meet TTFT {r['targets']['ttft_s'] * 1e3:.0f} ms less "
                   f"{r['targets']['ttft_charge_s'] * 1e3:.0f} ms of waiting for the server to "
                   "come to this model (--mix)")  # fmt: skip
    for kind in ("colocated", "disaggregated"):
        lay = r[kind]
        if lay is None:
            out.append(f"{kind}: no layout meets the targets")
            continue
        inst = ", ".join(f"{n} {k}" for k, n in lay["instances"].items())
        out.append(
            f"{kind}: {lay['requests_per_s']:.2f} req/s on {lay['devices_used']} devices ({inst})"
        )
        for name, pool in lay["pools"].items():
            s = pool["split"]
            lat = []
            if pool["ttft_s"] is not None:
                lat.append(f"TTFT {pool['ttft_s'] * 1e3:.0f} ms")
            if pool["tpot_s"] is not None:
                lat.append(f"TPOT {pool['tpot_s'] * 1e3:.1f} ms")
            out.append(
                f"  {name}: {pool['devices']} devices (tp={s['tp']} dp={s['dp']} "
                f"pp={s['pp']}), {pool['rate']:.2f} req/s each; {', '.join(lat)}; "
                f"{pool['detail']}"
            )
        if e := energy.line((r.get("energy") or {}).get(kind)):
            out.append(e)
    sim = r.get("simulation")
    if sim:
        out.extend(_simulation_lines(sim, r["verdict"]))
    ratio = sim["ratio"] if sim and sim.get("verdict_basis") != "analytic" else r["ratio"]
    out.append(
        f"verdict: {r['verdict']}"
        + (f" (disaggregated / colocated = {ratio:.2f}x)" if ratio is not None else "")
    )
    return "\n".join(out)


def _instances(sizer: Sizer, lay: Layout,
               rate: float | None = None) -> tuple[list[Any], Callable[[int], float]]:  # fmt: skip
    """Simulator instances for a layout, and its KV transfer time per prompt. ``rate``: the
    requests/s offered to the layout, which sets each instance's prefix cache in seconds
    (default: the layout's own rate)."""
    from lamport import simulate  # noqa: PLC0415

    rate = lay.requests_per_s if rate is None else rate
    if lay.kind == "colocated":
        pool = lay.pools["colocated"]
        assert pool.batch is not None
        got = sizer.decode_plan(pool.devices, pool.batch)
        assert got is not None
        pj = json.dumps(got[1])
        k = lay.instances["colocated"]
        key = ("colocated", pool.devices, pool.batch)
        fn, rs = sizer.prefix_fn(key, rate / k), sizer.restore_fn(key, rate / k)
        insts = [simulate.Instance("colocated", pj, pool.batch, sizer.budget, prefix=fn,
                                   restore=rs) for _ in range(k)]  # fmt: skip
        return insts, lambda _: 0.0
    pre, dec = lay.pools["prefill"], lay.pools["decode"]
    assert dec.batch is not None
    p_plan, d_plan = sizer.prefill_plan(pre.devices), sizer.decode_plan(dec.devices, dec.batch)
    assert p_plan is not None and d_plan is not None
    k = lay.instances["prefill"]
    key = ("prefill", pre.devices, 0)
    fn, rs = sizer.prefix_fn(key, rate / k), sizer.restore_fn(key, rate / k)
    insts = [simulate.Instance("prefill", json.dumps(p_plan[1]), 1, sizer.chunk, prefix=fn,
                               restore=rs) for _ in range(k)]  # fmt: skip
    insts += [simulate.Instance("decode", json.dumps(d_plan[1]), dec.batch, 0)
              for _ in range(lay.instances["decode"])]  # fmt: skip
    return insts, lambda prompt: sizer.transfer_s(prompt, pre.devices, dec.devices)


def block_instances(sizer: Sizer, lay: Layout,
                    block_tokens: int) -> tuple[list[Any], Callable[[int], float]]:  # fmt: skip
    """:func:`_instances` with an LRU cache of ``block_tokens``-token blocks in each instance
    that caches prefixes, in place of the analytic share: requests with blocks (a session
    replay, #485) then hit what the cache actually holds. Each cache is the size the sizer
    solved for its pool, over both tiers, the KV tier the most recent blocks."""
    from lamport import simulate  # noqa: PLC0415

    if block_tokens < 1:
        raise ValueError("block_tokens must be at least 1")
    insts, xfer = _instances(sizer, lay)
    for inst in insts:
        if inst.kind == "decode":
            continue
        pool = lay.pools[inst.kind]
        key = (inst.kind, pool.devices, pool.batch if inst.kind == "colocated" else 0)
        if key not in sizer.cache:
            raise ValueError("the replay needs the pool's prefix cache: give a workload with a "
                             "prefix_cache curve, and drop --no-prefix-cache")  # fmt: skip
        cap, _ = sizer.cache[key]
        tiers = sizer.tiers.get(key)
        fast = None
        if tiers is not None and tiers.slow > 0:
            fast = int(tiers.fast // block_tokens)
            inst.restore_per_block_s = (block_tokens * tiers.bytes_per_token
                                        / tiers.read_bytes_per_s)  # fmt: skip
        inst.cache = simulate.BlockCache(int(cap // block_tokens), block_tokens, fast)
        inst.prefix, inst.restore = None, None
    return insts, xfer


def simulate_layout(
    sizer: Sizer,
    lay: Layout,
    *,
    requests: int = 1500,
    seed: int = 0,
    iterations: int = 7,
    replacement: ReplacementTiming | None = None,
) -> dict[str, Any]:
    """Check an analytic layout by simulation: its metrics at the analytic rate, and the
    highest simulated rate (bisection) at which mean TTFT and mean TPOT meet the targets and
    the queue stays stable."""
    from lamport import simulate  # noqa: PLC0415

    adjustment = None
    if replacement is not None and lay.kind == "colocated":
        instances, _ = _instances(sizer, lay)
        adjustment = replacement.adjustment(sizer.cm.step_time, instances[0], images=sizer.images)
    step_time = simulate.cached(
        sizer.cm.step_time, prompt_scale=adjustment.scale if adjustment else 1.0
    )

    def run(rate: float) -> simulate.SimResult:
        insts, xfer = _instances(sizer, lay, rate)
        reqs = simulate.arrivals(str(sizer.workload), rate, requests, seed=seed,
                                 max_model_len=sizer.max_model_len,
                                 images=sizer.images)  # fmt: skip
        return simulate.simulate(step_time, insts, reqs, transfer_s=xfer,
                                 ttft_target_s=sizer.ttft, tpot_target_s=sizer.tpot)  # fmt: skip

    def ok(r: simulate.SimResult) -> bool:
        # A rejected request (too long for an instance's KV) is an infinite TTFT: the mean fails.
        return r.stable and not r.rejected and r.ttft["mean"] <= sizer.ttft and (
            sizer.tpot is None or r.tpot["mean"] <= sizer.tpot)  # fmt: skip

    analytic = lay.requests_per_s
    at = run(analytic)
    lo, hi = 0.0, 2.0 * analytic
    for _ in range(iterations):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(run(mid)) else (lo, mid)
    return {"analytic_requests_per_s": analytic, "simulated_requests_per_s": lo,
            "ratio": lo / analytic if analytic > 0 else None,
            **(adjustment.fields() if adjustment else {}),
            "at_analytic_rate": asdict(at), "requests": requests, "seed": seed}  # fmt: skip


# --- Prefill on one machine, decode on another ---------------------------------------------


class HeteroSizer:
    """Prefill instances on one machine file, decode instances on another, the KV crossing
    ``link`` between them (for example GPU prefill and another vendor's decode).

    The question is whether to **pair** the two machines or to **run each separately**. Paired,
    ``n_p`` prefill instances of ``p`` devices on the prefill machine feed ``n_d`` decode
    instances of ``d`` devices on the decode machine; the layout sustains
    ``min(n_p · rate_p, n_d · rate_d)`` requests/s. Separately, each machine runs its own best
    layout (colocated or disaggregated within it, as ``Sizer`` finds) and the two rates add.
    Both use the same devices, so the comparison needs no prices. Pairing is recommended only
    beyond the tie band.
    """

    def __init__(
        self,
        model: str | Path,
        prefill_machine: str | Path,
        decode_machine: str | Path,
        workload: str | Path,
        *,
        link: tuple[float, float],
        link_capacity: float | None = None,
        calibration: str | Path | None = None,
        decode_calibration: str | Path | None = None,
        decode_formats: dict[str, Any] | None = None,
        handoff: Handoff | None = None,
        simulate_requests: int = 0,
        decode_prefix_cache_tier: str | None = None,
        **kwargs: Any,
    ) -> None:
        """``link``: ``(latency_s, bytes_per_s per device)`` between the machines: a hand-off moves
        over ``min(p, d)`` devices at that rate. ``link_capacity``: the whole link's bytes/s
        (default: the per-device rate times the devices on the smaller side, every device's link
        busy at once); the KV every request sends must fit it (#283). ``handoff``:
        the connector's overhead, re-blocking and layer-wise overlap (#230). ``kwargs``
        are ``Sizer``'s (targets, formats, chunk, budget, ...); ``formats`` is the prefill
        machine's, ``decode_formats`` the decode machine's (default: the same). When the KV
        formats differ, the KV crosses in the prefill format and is converted on the decode
        machine (``kv_conversion_s``). ``prefix_cache_tier`` (in ``kwargs``) is the prefill
        machine's lower cache tier and ``decode_prefix_cache_tier`` the decode machine's (#337):
        tier names are per machine file."""
        _check_link(link, link_capacity, handoff)
        pre = kwargs.pop("formats", None) or {"weight_format": "bf16", "kv_format": "bf16"}
        pre_tier = kwargs.pop("prefix_cache_tier", None)
        decode = Sizer(model, decode_machine, workload, calibration=decode_calibration,
                       formats=decode_formats or dict(pre),
                       prefix_cache_tier=decode_prefix_cache_tier, **kwargs)  # fmt: skip
        alone = Sizer(model, prefill_machine, workload, calibration=calibration, formats=pre,
                      prefix_cache_tier=pre_tier, **kwargs)  # fmt: skip
        self._pair(alone, decode, link=link, link_capacity=link_capacity, handoff=handoff,
                   simulate_requests=simulate_requests)  # fmt: skip

    @classmethod
    def from_sizers(
        cls,
        prefill: Sizer,
        decode: Sizer,
        *,
        link: tuple[float, float],
        link_capacity: float | None = None,
        handoff: Handoff | None = None,
        simulate_requests: int = 0,
    ) -> HeteroSizer:
        """Pair two machines' sizers, already built (each as it sizes its machine alone): their
        plans are shared, so a graph of pools sizes each machine once. ``prefill`` may be
        ``decode`` (two machines of one pool)."""
        _check_link(link, link_capacity, handoff)
        self = cls.__new__(cls)
        self._pair(prefill, decode, link=link, link_capacity=link_capacity, handoff=handoff,
                   simulate_requests=simulate_requests)  # fmt: skip
        return self

    def _pair(self, alone: Sizer, decode: Sizer, *, link: tuple[float, float],
              link_capacity: float | None, handoff: Handoff | None,
              simulate_requests: int) -> None:  # fmt: skip
        self.link, self.link_capacity = link, link_capacity
        self.handoff = handoff or Handoff()
        self.simulate_requests = simulate_requests
        self.formats = {"prefill": alone.base, "decode": decode.base}
        self.decode = decode
        src, dst = (self.formats[r].get("kv_format", "bf16") for r in ("prefill", "decode"))
        self.kv_conversion = None if src == dst else _kv_conversion(src, dst, self.decode)
        self._conv_rate: dict[int, float] = {}
        arrive = (
            None if self.kv_conversion is None and not self.handoff.relayout else self.arrival_s
        )
        self.prefill = alone.linked(link, arrive, self.handoff)
        # Each machine alone keeps its own KV path (the slowest link spanning it).
        self.prefill_alone = alone
        self.best_paired: Layout | None = None
        self._bytes: tuple[float, float] | None = None  # hand-off bytes' moments
        self._alone: dict[tuple[int, int], float] = {}  # mean hand-off alone per (p, d)
        self._steps: tuple[Callable[[str, str], float | None], ...] | None = None

    def kv_conversion_s(self, prompt: float, d: int) -> float:
        """Seconds to convert a ``prompt``-token request's KV to the decode format on a decode
        instance of ``d`` devices: read the received bytes and write the converted ones in each
        decode tier, in proportion to where the decode plan keeps its KV (by layer count), at
        that tier's bandwidth, spread over the ``d`` devices."""
        if d not in self._conv_rate:
            self._conv_rate[d] = _seconds_per_kv_byte(self.decode, d)
        per_token = self.prefill.kv_bytes_per_token + self.decode.kv_bytes_per_token
        return prompt * per_token * self._conv_rate[d]

    def step_times(self) -> tuple[Callable[[str, str], float | None], ...]:
        """Memoised step-time functions of the prefill and decode machines' cost models."""
        if self._steps is None:
            from lamport import simulate  # noqa: PLC0415

            self._steps = (simulate.cached(self.prefill.cm.step_time),
                           simulate.cached(self.decode.cm.step_time))  # fmt: skip
        return self._steps

    def relayout_s(self, prompt: float, d: int) -> float:
        """Seconds to re-block a ``prompt``-token request's KV on arrival (page size or head
        layout differs between the two engines): one more read and write of it in the decode
        format, through the decode plan's KV tiers, on ``d`` devices."""
        if d not in self._conv_rate:
            self._conv_rate[d] = _seconds_per_kv_byte(self.decode, d)
        return prompt * 2 * self.decode.kv_bytes_per_token * self._conv_rate[d]

    def arrival_s(self, prompt: float, d: int) -> float:
        """Work on the decode machine before a handed-off request can decode: KV format
        conversion when the formats differ, plus re-blocking when ``handoff.relayout``."""
        t = self.kv_conversion_s(prompt, d) if self.kv_conversion is not None else 0.0
        return t + (self.relayout_s(prompt, d) if self.handoff.relayout else 0.0)

    def link_summary(self) -> dict[str, Any]:
        """The link's figures for the output: per-device rate, latency, capacity and its
        source, the KV each request sends, and the requests/s that fills it."""
        given = self.link_capacity is not None
        return {
            "latency_s": self.link[0],
            "bytes_per_s": self.link[1],
            "capacity_bytes_per_s": self.link_capacity_for(),
            "capacity_source": "given" if given else "per-device rate x smaller side's devices",
            "kv_bytes_per_request": self.kv_bytes_per_request(),
            "requests_per_s": self.link_rate(),
        }

    def kv_bytes_per_request(self) -> float:
        """Mean bytes one request's hand-off sends over the link (its prompt's KV and any
        recurrent state, in the prefill machine's KV format)."""
        p = self.prefill
        return p.len.prompt_mean * p.kv_bytes_per_token + p.state_bytes

    def link_capacity_for(self, prefill_machines: int = 1, decode_machines: int = 1) -> float:
        """The link's bytes/s between that many machines of each type: as given, or the
        per-device rate times the devices on the smaller side."""
        if self.link_capacity is not None:
            return self.link_capacity
        sides = min(prefill_machines * self.prefill.n, decode_machines * self.decode.n)
        return self.link[1] * sides

    def link_rate(self, prefill_machines: int = 1, decode_machines: int = 1) -> float:
        """Requests/s the link can carry: its capacity over the KV bytes each request sends."""
        per = self.kv_bytes_per_request()
        cap = self.link_capacity_for(prefill_machines, decode_machines)
        return math.inf if per <= 0 else cap / per

    def link_waits(self, p: int, d: int, n_p: int, n_d: int, rate: float) -> tuple[float, float]:
        """Mean queueing on the link at ``rate`` with ``n_p`` prefill instances of ``p`` devices
        and ``n_d`` decode instances of ``d`` (#317): each prefill instance's lanes, each decode
        instance's lanes and a given link capacity are each an M/G/1 server of the hand-offs'
        bytes at that bandwidth (a hand-off lands on its own instance's devices, so lanes of
        idle devices carry nothing). Returns the waits at the sending side (its lanes) and the
        receiving side (its lanes and the shared capacity); 0 for a link inside one machine
        (unlimited)."""
        return self.waits_at(p, d, rate / n_p, rate / n_d, rate)

    def waits_at(self, p: int, d: int, per_prefill: float, per_decode: float,
                 total: float) -> tuple[float, float]:  # fmt: skip
        """``link_waits`` by load: requests/s on each prefill instance's lanes, on each decode
        instance's lanes, and over the link in all (#319)."""
        lane = self.prefill._link_bytes_per_s()
        if not math.isfinite(lane) or total <= 0:
            return 0.0, 0.0
        if self._bytes is None:
            self._bytes = self.prefill.handoff_bytes()
        eb, eb2 = self._bytes

        def wait(arrivals: float, bw: float) -> float:
            return mg1_wait(arrivals * eb / bw, eb / bw, eb2 / (bw * bw))

        send = wait(per_prefill, p * lane)
        recv = wait(per_decode, d * lane)
        if self.link_capacity is not None:
            recv += wait(total, self.link_capacity)
        return send, recv

    def mean_ttft(self, p: int, d: int, n_p: int, n_d: int, rate: float) -> tuple[float, float]:
        """Mean TTFT at ``rate`` over ``n_p`` prefill and ``n_d`` decode instances, split into
        what more prefill instances shorten (the prefill queue and the senders' lanes) and
        the rest (prefill, the hand-off alone, the receivers' lanes): returns (that share,
        the total)."""
        return self.ttft_at(p, d, rate / n_p, rate / n_d, rate)

    def ttft_at(self, p: int, d: int, per_prefill: float, per_decode: float,
                total: float) -> tuple[float, float]:  # fmt: skip
        """``mean_ttft`` by load: requests/s on each prefill instance, on each decode instance
        and over the link (#319). Call ``prefill.prefill_pool(p, d)`` first."""
        es, es2 = self.prefill.prefill_moments(p)
        queue = mg1_wait(per_prefill * es, es, es2)
        send, recv = self.waits_at(p, d, per_prefill, per_decode, total)
        if (p, d) not in self._alone:
            self._alone[p, d] = self.prefill.handoff_mean_s(p, d)
        restore = self.prefill.restore_mean(p)
        return queue + send, es + self._alone[p, d] + restore + queue + send + recv

    def prefill_rate(self, p: int, d: int, per_decode: float, total: float) -> float | None:
        """The most requests/s one ``p``-device prefill instance can take within the mean TTFT
        target while each ``d``-device decode instance it hands off to takes ``per_decode`` and
        the link carries ``total`` in all (#319): its pool's rate less the link's queueing.
        None if no load fits."""
        pre = self.prefill.prefill_pool(p, d)
        if pre is None:
            return None
        budget = self.prefill.ttft_budget * (1 + 1e-9)
        if self.ttft_at(p, d, 0.0, per_decode, total)[1] > budget:
            return None
        if self.ttft_at(p, d, pre.rate, per_decode, total)[1] <= budget:
            return pre.rate
        lo, hi = 0.0, pre.rate
        for _ in range(60):
            mid = (lo + hi) / 2
            fits = self.ttft_at(p, d, mid, per_decode, total)[1] <= budget
            lo, hi = (mid, hi) if fits else (lo, mid)
        return lo if lo > 0 else None

    def instances_for(self, pre: Pool, dec: Pool, rate: float, *, most: tuple[int, int]
                      ) -> tuple[int, int] | None:  # fmt: skip
        """The fewest (prefill, decode) instances serving ``rate`` within the mean TTFT target,
        the link's queueing included (#317), at most ``most`` of each; None if none do. Starts
        from what the pools' rates need and adds an instance to the side whose queueing is
        larger, while its machine has room."""
        p, d = pre.devices, dec.devices
        n_p = max(1, math.ceil(rate / pre.rate * (1 - 1e-12)))
        n_d = max(1, math.ceil(rate / dec.rate * (1 - 1e-12)))
        budget = self.prefill.ttft_budget * (1 + 1e-9)
        while n_p <= most[0] and n_d <= most[1]:
            front, total = self.mean_ttft(p, d, n_p, n_d, rate)
            if total <= budget:
                return n_p, n_d
            _, recv = self.link_waits(p, d, n_p, n_d, rate)
            grow_p = front >= recv if n_p < most[0] and n_d < most[1] else n_p < most[0]
            if grow_p:
                n_p += 1
            elif n_d < most[1]:
                n_d += 1
            else:
                return None
        return None

    def paired(self, p: int, d: int, machines: tuple[int, int] = (1, 1)) -> Layout | None:
        """The best paired layout with prefill instances of ``p`` devices and decode instances
        of ``d``: the most requests/s, then the fewest devices on either machine. The link
        caps the rate at what it can carry (``link_rate``), and its queueing counts in the
        mean TTFT (``instances_for``): instances are added to carry it, and the rate is
        lowered only when the machines can't (#317). ``machines``: copies of the prefill and the
        decode machine (one each by default)."""
        dec = self.decode.decode_pool(d)
        pre = self.prefill.prefill_pool(p, d) if dec is not None else None
        if dec is None or pre is None:
            return None
        most = (machines[0] * (self.prefill.n // p), machines[1] * (self.decode.n // d))
        pools_rate = min(most[0] * pre.rate, most[1] * dec.rate)
        rate = min(pools_rate, self.link_rate(*machines))
        got = self.instances_for(pre, dec, rate, most=most)
        if got is None:  # the link's queue doesn't fit at this rate: the highest that fits
            lo, hi = 0.0, rate
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if self.instances_for(pre, dec, mid, most=most) else (lo, mid)
            rate, got = lo, self.instances_for(pre, dec, lo, most=most) if lo > 0 else None
            if got is None:
                return None
        n_p, n_d = got
        return Layout("paired", rate, n_p * p + n_d * d, {"prefill": n_p, "decode": n_d},
                      {"prefill": pre, "decode": dec},
                      link_bound=rate < pools_rate * (1 - 1e-9))  # fmt: skip

    def energy(self, best: Layout | None, separate_rate: float) -> dict[str, Any] | None:
        """Requests/s per kW and joules per output token, paired and separately, over both
        machines; None unless both machine files have power figures. Call after the sizers
        have run (``run``)."""
        pp, pd = energy.power(self.prefill.m), energy.power(self.decode.m)
        if pp is None or pd is None:
            return None
        out, conf = self.prefill.len.output_mean, [pp["source"]["confidence"],
                                                   pd["source"]["confidence"]]  # fmt: skip
        paired = None
        if best is not None:
            w = energy.machine_watts(
                pp, self.prefill.n, energy.role_loads(best, {"prefill"})
            ) + energy.machine_watts(pd, self.decode.n, energy.role_loads(best, {"decode"}))
            paired = energy.figures(w, best.requests_per_s, out, conf)
        w = 0.0
        for s, pw in ((self.prefill_alone, pp), (self.decode, pd)):
            lays = [x for x in s.best.values() if x is not None]
            lay = max(lays, key=lambda x: x.requests_per_s, default=None)
            w += energy.machine_watts(pw, s.n, [] if lay is None else energy.role_loads(lay))
        return {"paired": paired, "separate": energy.figures(w, separate_rate, out, conf)}

    def best_pair(self) -> Layout | None:
        """The best paired layout over every (prefill size, decode size) pair: the most
        requests/s, then the fewest devices in use, then the first pair in size order."""
        pairs = [x for p in self.prefill.sizes() for d in self.decode.sizes()
                 if (x := self.paired(p, d)) is not None]  # fmt: skip
        return max(pairs, key=lambda x: (x.requests_per_s, -x.devices_used), default=None)

    def run(self) -> dict[str, Any]:
        """The best paired layout, each machine's best layout on its own, and the verdict."""
        best = self.best_pair()
        self.best_paired = best
        alone = {"prefill_machine": self.prefill_alone.run(), "decode_machine": self.decode.run()}
        rates = {k: _best_rate(v) for k, v in alone.items()}
        separate = sum(rates.values())
        paired = best.requests_per_s if best else 0.0
        verdict = _hetero_verdict(separate, paired)
        simulation: dict[str, Any] | None = None
        if self.simulate_requests > 0 and best is not None:
            simulation = simulate_paired(self, best, requests=self.simulate_requests)
        p, d = self.prefill, self.decode
        return {
            "schema": "pd-hetero-v1",
            "machines": {"prefill": str(p.machine_path), "decode": str(d.machine_path)},
            "devices": {"prefill": p.n, "decode": d.n},
            "link": self.link_summary(),
            "handoff": asdict(self.handoff),
            "targets": {"ttft_s": p.ttft, "tpot_s": p.tpot},
            "lengths": {"prompt_mean": p.len.prompt_mean, "output_mean": p.len.output_mean},
            "assumptions": {
                "prefill_chunk": p.chunk,
                "colocated_token_budget": p.budget,
                "tie_band": TIE_BAND,
                "queueing": "M/G/1 per prefill instance",
                "kv_transfer": "link latency + bytes / (min(p, d) x link bandwidth), "
                "not overlapped with prefill",
                **p.prefix_assumptions(),
            },
            "paired": None if best is None else asdict(best),
            "separate": {
                "requests_per_s": separate,
                "by_machine": {
                    k: {
                        "requests_per_s": rates[k],
                        "verdict": v["verdict"],
                        "best": _best_layout(v),
                    }
                    for k, v in alone.items()
                },
            },
            "ratio": None if separate == 0 else paired / separate,
            "verdict": verdict,
            "simulation": simulation,
            "energy": self.energy(best, separate),
            "formats": self.formats,
            "kv_conversion": self.kv_conversion,
            "calibrated": {
                "prefill": p.calibration is not None,
                "decode": d.calibration is not None,
            },
        }


def _check_link(link: tuple[float, float], capacity: float | None,
                handoff: Handoff | None) -> None:  # fmt: skip
    if link[1] <= 0 or link[0] < 0:
        raise ValueError("the link needs a positive bandwidth and a non-negative latency")
    over = (handoff or Handoff()).overhead_s
    if not (math.isfinite(over) and over >= 0):
        raise ValueError("the connector overhead must be finite and >= 0")
    if capacity is not None and not (math.isfinite(capacity) and capacity > 0):
        raise ValueError("the link capacity must be > 0")


KV_BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int8": 1.0}


def _kv_conversion(src: str, dst: str, decode: Sizer) -> dict[str, Any]:
    """Check a KV format change from prefill to decode, and describe it."""
    for f in (src, dst):
        if f not in KV_BYTES:
            raise ValueError(f"can't convert KV in {f}: known KV formats are {sorted(KV_BYTES)}")
    holds = [t for t in decode.m["device"]["tiers"]
             if "kv" in t.get("uses", ()) and dst in t.get("kv_formats", ())]  # fmt: skip
    if not holds:
        raise ValueError(f"the decode machine has no tier that holds KV in {dst}")
    return {"from": src, "to": dst, "lossy": KV_BYTES[dst] < KV_BYTES[src]}


def _seconds_per_kv_byte(decode: Sizer, d: int) -> float:
    """Seconds per byte moved through the decode plan's KV tiers, on ``d`` devices."""
    pool = decode.decode_pool(d)
    if pool is None or pool.batch is None:
        return math.inf
    got = decode.decode_plan(d, pool.batch)
    assert got is not None
    paths = {p["id"]: float(p["read_bytes_per_s"]) for p in decode.m["device"]["paths"]}
    tier_path = {t["name"]: t["path"] for t in decode.m["device"]["tiers"]}
    weight, total = 0.0, 0
    for g in got[0]["ir"]["placement"]:
        kv = g["classes"].get("kv")
        if not kv:
            continue
        n = g["layers"]["end"] - g["layers"]["start"]
        weight += sum(n * f / paths[tier_path[t]] for t, f in kv.items())
        total += n
    return weight / total / d if total else 0.0


def _best_rate(r: dict[str, Any]) -> float:
    best = _best_layout(r)
    return 0.0 if best is None else float(best["requests_per_s"])


def _best_layout(r: dict[str, Any]) -> dict[str, Any] | None:
    lays = [r[k] for k in ("colocated", "disaggregated") if r[k] is not None]
    return max(lays, key=lambda x: x["requests_per_s"], default=None)


def _hetero_verdict(separate: float, paired: float) -> str:
    if paired > separate * (1 + TIE_BAND):
        return "pair the machines"
    if separate > 0 or paired > 0:
        return "run each separately"
    return "no layout meets the targets"


def paired_instances(hs: HeteroSizer, lay: Layout, rate: float | None = None, *,
                     queued: bool = True) -> tuple[list[Any], Callable[[int], float]]:  # fmt: skip
    """Simulator instances for a paired layout, each on its own machine's cost model, and its
    KV hand-off time per prompt (layer-wise overlap uses each prompt's own prefill time, on a
    128-token grid). ``queued``: the prefill instances send their KV over a queued link
    (:class:`simulate.Link`, the link's bandwidth per device at each end), so transfers in
    flight together share it; otherwise each hand-off is the delay alone."""
    from lamport import simulate  # noqa: PLC0415

    pre, dec = lay.pools["prefill"], lay.pools["decode"]
    assert dec.batch is not None
    p_plan = hs.prefill.prefill_plan(pre.devices)
    d_plan = hs.decode.decode_plan(dec.devices, dec.batch)
    assert p_plan is not None and d_plan is not None
    p_step, d_step = hs.step_times()
    s, batch = hs.prefill, dec.batch
    pre_s: dict[int, float] = {}

    def prefill_s(prompt: int) -> float | None:
        if not s.handoff.layerwise:
            return None
        key = -(-prompt // 128) * 128
        if key not in pre_s:
            pre_s[key] = prefill_time(s.cm, p_plan[1], key, s.chunk, images=s.images)[0]
        return pre_s[key]

    def xfer(prompt: int) -> float:
        return s.transfer_s(prompt, pre.devices, dec.devices, prefill_s(prompt))

    lane = s._link_bytes_per_s()
    link = None
    if queued and math.isfinite(lane):
        link = simulate.Link(lane, lambda x: s.wire(x, pre.devices, dec.devices, prefill_s(x)))
    rate = lay.requests_per_s if rate is None else rate
    per = rate / lay.instances["prefill"]
    fn = s.prefix_fn(("prefill", pre.devices, 0), per)
    rs = s.restore_fn(("prefill", pre.devices, 0), per)
    insts = [simulate.Instance("prefill", json.dumps(p_plan[1]), 1, s.chunk, step_time=p_step,
                               devices=pre.devices, link=link, prefix=fn, restore=rs)
             for _ in range(lay.instances["prefill"])]  # fmt: skip
    insts += [simulate.Instance("decode", json.dumps(d_plan[1]), batch, 0, step_time=d_step,
                                devices=dec.devices)
              for _ in range(lay.instances["decode"])]  # fmt: skip
    return insts, xfer


def simulate_paired(
    hs: HeteroSizer, lay: Layout, *, requests: int = 1500, seed: int = 0, iterations: int = 7
) -> dict[str, Any]:
    """Check a paired layout by simulation, each instance on its own machine's cost model."""
    from lamport import simulate  # noqa: PLC0415

    s = hs.prefill

    def run(rate: float) -> simulate.SimResult:
        insts, xfer = paired_instances(hs, lay, rate)
        reqs = simulate.arrivals(str(s.workload), rate, requests, seed=seed,
                                 max_model_len=s.max_model_len, images=s.images)  # fmt: skip
        return simulate.simulate(insts[0].step_time or s.cm.step_time, insts, reqs,
                                 transfer_s=xfer, ttft_target_s=s.ttft,
                                 tpot_target_s=s.tpot)  # fmt: skip

    def ok(r: simulate.SimResult) -> bool:
        # A rejected request (too long for an instance's KV) is an infinite TTFT: the mean fails.
        return r.stable and not r.rejected and r.ttft["mean"] <= s.ttft and (
            s.tpot is None or r.tpot["mean"] <= s.tpot)  # fmt: skip

    analytic = lay.requests_per_s
    at = run(analytic)
    lo, hi = 0.0, 2.0 * analytic
    for _ in range(iterations):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(run(mid)) else (lo, mid)
    return {"analytic_requests_per_s": analytic, "simulated_requests_per_s": lo,
            "ratio": lo / analytic if analytic > 0 else None,
            "at_analytic_rate": asdict(at), "requests": requests, "seed": seed}  # fmt: skip


def _handoff_words(h: dict[str, Any]) -> str:
    parts = []
    if h["overhead_s"]:
        parts.append(f"connector {h['overhead_s'] * 1e3:.2f} ms per request")
    if h["relayout"]:
        parts.append("KV re-blocked on arrival")
    if h["layerwise"]:
        parts.append("layer-wise, overlapped with prefill")
    return "; " + ", ".join(parts) if parts else "; hand-off after prefill, no connector cost"


def paired_binding(lay: dict[str, Any], link_requests_per_s: float) -> str:
    """What limits a paired layout (``asdict(Layout)``): ``prefill``, ``decode`` or ``the link``,
    whichever capacity is least. The link's waits can lower the rate slightly below the pools'
    own (``link_bound``) while a pool is still what limits it, so the link is named only when
    its capacity is the least."""
    inst = lay["instances"]
    cap = {k: inst[k] * lay["pools"][k]["rate"] for k in ("prefill", "decode")}
    cap["the link"] = link_requests_per_s
    return min(cap, key=lambda k: cap[k])


def hetero_report(r: dict[str, Any]) -> str:
    """Plain-text summary of a paired-machine sizing."""
    t = r["targets"]
    link = r["link"]
    out = [
        f"prefill machine: {Path(r['machines']['prefill']).stem} ({r['devices']['prefill']} "
        f"devices); decode machine: {Path(r['machines']['decode']).stem} "
        f"({r['devices']['decode']} devices); link {link['bytes_per_s'] / 1e9:.1f} GB/s per "
        f"device, {link['latency_s'] * 1e6:.0f} us, {link['capacity_bytes_per_s'] / 1e9:.0f} "
        f"GB/s in all" + _handoff_words(r["handoff"]),
        f"targets: TTFT {t['ttft_s'] * 1e3:.0f} ms (mean), TPOT "
        + (f"{t['tpot_s'] * 1e3:.0f} ms" if t["tpot_s"] else "none"),
    ]
    fm = r["formats"]
    if fm["prefill"] != fm["decode"]:

        def words(f: dict[str, Any]) -> str:
            return f"weights {f['weight_format']}, KV {f.get('kv_format', 'bf16')}"

        conv = r["kv_conversion"]
        out.append(f"formats: prefill {words(fm['prefill'])}; decode {words(fm['decode'])}"
                   + ("" if conv is None else f"; KV converted {conv['from']} -> {conv['to']} "
                      f"on the decode machine{' (lossy)' if conv['lossy'] else ''}"))  # fmt: skip
    lay = r["paired"]
    if lay is None:
        out.append("paired: no layout meets the targets")
    else:
        inst = lay["instances"]
        cap = {k: inst[k] * lay["pools"][k]["rate"] for k in ("prefill", "decode")}
        bind = paired_binding(lay, link["requests_per_s"])
        if lay.get("link_bound") and bind != "the link":
            # The link's waits trim the rate below the pools' own, but a pool binds.
            bind += " (the link's waits trim the rate)"
        out.append(f"paired: {lay['requests_per_s']:.2f} req/s ({inst['prefill']} prefill "
                   f"instances on the prefill machine, {inst['decode']} decode instances on the "
                   f"decode machine; {bind} binds: prefill {cap['prefill']:.2f}, decode "
                   f"{cap['decode']:.2f}, link {link['requests_per_s']:.2f} req/s of "
                   f"capacity)")  # fmt: skip
        for name, pool in lay["pools"].items():
            s = pool["split"]
            lat = (f"TTFT {pool['ttft_s'] * 1e3:.0f} ms" if pool["ttft_s"] is not None
                   else f"TPOT {pool['tpot_s'] * 1e3:.1f} ms")  # fmt: skip
            out.append(f"  {name}: {pool['devices']} devices (tp={s['tp']} dp={s['dp']} "
                       f"pp={s['pp']}), {pool['rate']:.2f} req/s each; {lat}; "
                       f"{pool['detail']}")  # fmt: skip
    for k, v in r["separate"]["by_machine"].items():
        b = v["best"]
        what = "no layout meets the targets" if b is None else (
            f"{b['requests_per_s']:.2f} req/s ({b['kind']})")  # fmt: skip
        out.append(f"{k.replace('_', ' ')} alone: {what}")
    en = r.get("energy")
    if en:
        for k in ("paired", "separate"):
            if e := energy.line(en[k]):
                out.append(f"{k} (both machines):{e[len('  energy:') :]}")
    sim = r.get("simulation")
    if sim:
        out.append(f"simulated paired: {sim['simulated_requests_per_s']:.2f} req/s meets the "
                   f"targets ({sim['ratio']:.2f}x the analytic rate)")  # fmt: skip
    if not (r["calibrated"]["prefill"] and r["calibrated"]["decode"]):
        out.append("uncalibrated on at least one machine: treat the rates as estimates")
    ratio = r["ratio"]
    out.append(f"verdict: {r['verdict']}"
               + (f" (paired / separate = {ratio:.2f}x)" if ratio is not None else ""))  # fmt: skip
    return "\n".join(out)


# --- Deployment record (deployment-v2, decisions 0015 and 0018) ----------------------------


def _mla_tp_check(sizer: Sizer, pre: Pool, dec: Pool, launches: dict[str, Any]) -> None:
    """Mark launches unrealisable when MLA attention runs at different TP in the two pools."""
    if sizer._mla() and pre.split["tp"] != dec.split["tp"]:
        why = (f"MLA attention with prefill TP {pre.split['tp']} and decode TP "
               f"{dec.split['tp']}: SGLang requires equal attention TP when the KV cache is "
               "sharded, and vLLM's NIXL connector doesn't split MLA heads")  # fmt: skip
        for pool in launches.values():
            for launch in pool.values():
                launch["realisable"] = False
                launch["unrealised"].append(why)


def _ir(got: tuple[dict[str, Any], dict[str, Any]] | None) -> dict[str, Any]:
    if got is None:  # the same search found this plan while sizing
        raise RuntimeError("the sized plan is no longer found")
    ir: dict[str, Any] = got[0]["ir"]
    return ir


def _pool(sizer: Sizer, count: int = 1, pool_id: str | None = None) -> dict[str, Any]:
    """A ``deployment-v2`` pool: ``count`` machines of the sizer's machine file."""
    return {"id": pool_id or Path(sizer.machine_path).stem, "machine_path": str(sizer.machine_path),
            "machine_sha256": _machine_sha(sizer), "count": count}  # fmt: skip


def _role(name: str, sizer: Sizer, pool: Pool, *, instances: int, first: int,
          ir: dict[str, Any], launch: dict[str, Any] | None = None, pool_id: str | None = None,
          per_machine: int | None = None) -> dict[str, Any]:  # fmt: skip
    role: dict[str, Any] = {
        "name": name,
        "kind": name,
        "machine_path": str(sizer.machine_path),
        "pool": pool_id or Path(sizer.machine_path).stem,
        "machine": 0,
        "instances": instances,
        "devices_per_instance": pool.devices,
        "first_device": first,
        "requests_per_s_per_instance": pool.rate,
        "plan": ir,
    }
    if per_machine is not None:
        role["per_machine"] = per_machine
    if pool.batch is not None:
        role["batch"] = pool.batch
    if launch:
        role["launch"] = launch
    if name == "prefill":
        role["prefill_tokens_per_s"] = sizer.prefill_tokens_per_s(pool.devices)
    return role


def _record(kind: str, sizer: Sizer, roles: list[dict[str, Any]], *,
            links: list[dict[str, Any]], rate: float, device_counts: dict[str, int],
            pools: list[dict[str, Any]],
            binding_link: str | None = None) -> dict[str, Any]:  # fmt: skip
    """Assemble a ``deployment-v2`` record and validate it (schema, consistency, and that every
    role fits its pool's machines without overlapping another)."""
    _, wsha = _core.load_workload(str(sizer.workload))
    cap = {r["name"]: r["instances"] * r["requests_per_s_per_instance"] for r in roles}
    targets: dict[str, Any] = {"ttft_s": sizer.ttft}
    if sizer.tpot is not None:
        targets["tpot_s"] = sizer.tpot
    rec = {
        "schema": "deployment-v2",
        "lamport_version": roles[0]["plan"]["provenance"]["lamport_version"],
        "kind": kind,
        "workload": str(sizer.workload),
        "workload_sha256": wsha,
        "targets": targets,
        "pools": pools,
        "roles": roles,
        "links": links,
        "prediction": {"requests_per_s": rate, "binding_role": min(cap, key=lambda k: cap[k])},
    }
    if binding_link is not None:
        rec["prediction"]["binding_link"] = binding_link
    text = _core.validate_deployment(json.dumps(rec), json.dumps(device_counts))
    out: dict[str, Any] = json.loads(text)
    return out


def _machine_sha(sizer: Sizer) -> str:
    _, sha = _core.load_machine(str(sizer.machine_path))
    return str(sha)


def deployment(sizer: Sizer, lay: Layout) -> dict[str, Any]:
    """The ``deployment-v2`` record of a colocated or disaggregated layout on one machine."""
    counts = {_machine_sha(sizer): sizer.n}
    if lay.kind == "colocated":
        pool = lay.pools["colocated"]
        assert pool.batch is not None
        ir = _ir(sizer.decode_plan(pool.devices, pool.batch))
        launch = sizer.colocated_launches(lay)["launch"]["colocated"] if sizer.engines else None
        roles = [
            _role("colocated", sizer, pool, instances=lay.instances["colocated"], first=0, ir=ir,
                  launch=launch)
        ]  # fmt: skip
        return _record("colocated", sizer, roles, links=[], rate=lay.requests_per_s,
                       device_counts=counts, pools=[_pool(sizer)])  # fmt: skip
    pre, dec = lay.pools["prefill"], lay.pools["decode"]
    assert dec.batch is not None
    n_p, n_d = lay.instances["prefill"], lay.instances["decode"]
    ls = sizer.pool_launches(lay)["launch"] if sizer.engines else {}
    roles = [
        _role("prefill", sizer, pre, instances=n_p, first=0,
              ir=_ir(sizer.prefill_plan(pre.devices)), launch=ls.get("prefill")),
        _role("decode", sizer, dec, instances=n_d, first=n_p * pre.devices,
              ir=_ir(sizer.decode_plan(dec.devices, dec.batch)), launch=ls.get("decode")),
    ]  # fmt: skip
    bw = sizer._link_bytes_per_s()
    if not math.isfinite(bw):
        raise ValueError("this machine has no link between devices to carry the KV")
    links = [{"id": "kv", "from": "prefill", "to": "decode", "carries": "kv", "bytes_per_s": bw,
              "latency_s": 0.0, "source": "machine_topology"}]  # fmt: skip
    return _record("disaggregated", sizer, roles, links=links, rate=lay.requests_per_s,
                   device_counts=counts, pools=[_pool(sizer)])  # fmt: skip


def paired_launches(
    hs: HeteroSizer, lay: Layout, engines: Sequence[str], decode_engines: Sequence[str]
) -> dict[str, Any]:
    """Launch settings per role of a paired layout, each on its own machine: ``engines`` for
    the prefill machine, ``decode_engines`` for the decode machine. A role with no engines is
    plan-only (no launch): Lamport doesn't know what runs it."""
    pre, dec = lay.pools["prefill"], lay.pools["decode"]
    assert dec.batch is not None
    p, d = hs.prefill, hs.decode
    out: dict[str, Any] = {"prefill": {}, "decode": {}}
    if engines:
        out["prefill"] = p._launch(p.chunk_state(), pre.devices, {
            "role": "prefill", "prefill_chunk": p.chunk, "instances": lay.instances["prefill"],
            "first_device": 0, "port": PORTS["prefill"]}, engines=engines)  # fmt: skip
    if decode_engines:
        out["decode"] = d._launch(d.batch_state(dec.batch), dec.devices, {
            "role": "decode", "instances": lay.instances["decode"], "first_device": 0,
            "port": PORTS["decode"]}, engines=decode_engines)  # fmt: skip
    _mla_tp_check(p, pre, dec, out)
    return out


def paired_deployment(
    hs: HeteroSizer,
    lay: Layout,
    engines: Sequence[str] = (),
    decode_engines: Sequence[str] = (),
) -> dict[str, Any]:
    """The ``deployment-v2`` record of a paired layout: prefill on one machine, decode on the
    other, the KV over the given link. Each role carries launch settings for its machine's
    engines (``paired_launches``); a role without engines is plan-only."""
    return _paired_record(hs, lay, paired_launches(hs, lay, engines, decode_engines),
                          {"prefill": 1, "decode": 1})  # fmt: skip


def _paired_record(hs: HeteroSizer, lay: Layout, ls: dict[str, Any],
                   machines: dict[str, int]) -> dict[str, Any]:  # fmt: skip
    """A paired record on ``machines[role]`` machines of each type, instances filling them."""
    pre, dec = lay.pools["prefill"], lay.pools["decode"]
    assert dec.batch is not None
    p, d = hs.prefill, hs.decode
    ids = _pool_ids(p, d)
    roles = [
        _role("prefill", p, pre, instances=lay.instances["prefill"], first=0,
              ir=_ir(p.prefill_plan(pre.devices)), launch=ls["prefill"], pool_id=ids[0]),
        _role("decode", d, dec, instances=lay.instances["decode"], first=0,
              ir=_ir(d.decode_plan(dec.devices, dec.batch)), launch=ls["decode"],
              pool_id=ids[1]),
    ]  # fmt: skip
    cap = hs.link_capacity_for(machines["prefill"], machines["decode"])
    link: dict[str, Any] = {"id": "kv", "from": "prefill", "to": "decode", "carries": "kv",
                            "bytes_per_s": hs.link[1], "latency_s": hs.link[0], "source": "given",
                            "capacity_bytes_per_s": cap}  # fmt: skip
    if hs.kv_conversion is not None:
        link["kv_conversion"] = {"from": hs.kv_conversion["from"], "to": hs.kv_conversion["to"]}
    link.update(asdict(hs.handoff))
    links = [link]
    counts = {_machine_sha(p): p.n, _machine_sha(d): d.n}
    if len(counts) == 1:
        raise ValueError("--decode-machine is the same machine file as --machine; drop it")
    pools = [_pool(p, machines["prefill"], ids[0]), _pool(d, machines["decode"], ids[1])]
    return _record("paired", p, roles, links=links, rate=lay.requests_per_s,
                   device_counts=counts, pools=pools,
                   binding_link="kv" if lay.link_bound else None)  # fmt: skip


def _pool_ids(p: Sizer, d: Sizer) -> tuple[str, str]:
    """Pool ids for two machine files: their names, told apart when they are the same."""
    a, b = Path(p.machine_path).stem, Path(d.machine_path).stem
    return (a, b) if a != b else (f"{a}-prefill", f"{b}-decode")


@dataclass(frozen=True)
class Priced:
    """A machine's price file, the cost of one machine from it, and its currency."""

    path: str
    machine_cost: float
    currency: str


def _price(rec: dict[str, Any], machines: dict[str, Priced],
           available: dict[str, int]) -> dict[str, Any]:  # fmt: skip
    """Add prices, availability and the deployment's cost to a record's pools (step 5)."""
    roles = {r["pool"]: r["kind"] for r in rec["roles"]}
    for pool in rec["pools"]:
        kind = roles.get(pool["id"], "colocated")
        machine = "decode" if kind == "decode" else "prefill"
        if len(machines) == 1:
            machine = next(iter(machines))
        pr = machines[machine]
        pool.update(prices=pr.path, machine_cost=pr.machine_cost, currency=pr.currency)
        if machine in available:
            pool["available"] = available[machine]
    total = sum(p["count"] * p["machine_cost"] for p in rec["pools"])
    rate = rec["prediction"].get("requests_per_s")
    rec["cost"] = {"currency": rec["pools"][0]["currency"], "total": total}
    if rate:
        rec["cost"]["per_request_per_s"] = total / rate
    return rec


def mix_deployment(hs: HeteroSizer, opt: MixOption, prices: dict[str, Priced] | None = None,
                   available: dict[str, int] | None = None) -> dict[str, Any]:  # fmt: skip
    """``mix_deployment_unpriced``, with each pool's price and availability and the record's
    cost when ``prices`` (keyed ``"prefill"``, ``"decode"``) are given."""
    rec = mix_deployment_unpriced(hs, opt)
    if prices is None:
        return rec
    used = ({"prefill": prices["prefill"], "decode": prices["decode"]} if opt.kind == "paired"
            else {k: v for k, v in prices.items()
                  if (k == "prefill") == (opt.kind == "prefill_machine_only")})  # fmt: skip
    priced = _price(rec, used, available or {})
    counts = {}
    for m in (hs.prefill, hs.decode) if opt.kind == "paired" else (
            hs.prefill_alone if opt.kind == "prefill_machine_only" else hs.decode,):  # fmt: skip
        counts[_machine_sha(m)] = m.n
    out: dict[str, Any] = json.loads(_core.validate_deployment(json.dumps(priced),
                                                               json.dumps(counts)))  # fmt: skip
    return out


def mix_deployment_unpriced(hs: HeteroSizer, opt: MixOption) -> dict[str, Any]:
    """The ``deployment-v2`` record of a sized mix (``size_mix``): the machine copies it buys as
    pools, each role's instances filling them. Paired mixes keep the KV link; a mix of one
    machine type repeats that machine's best layout on every copy. Plan-only: no launches."""
    if opt.kind == "paired":
        lay = Layout("paired", opt.requests_per_s, 0, dict(opt.instances), dict(opt.pools))
        return _paired_record(hs, lay, {"prefill": {}, "decode": {}}, dict(opt.machines))
    sizer = hs.prefill_alone if opt.kind == "prefill_machine_only" else hs.decode
    k = next(iter(opt.machines.values()))
    per = {name: n // k for name, n in opt.instances.items()}
    counts = {_machine_sha(sizer): sizer.n}
    pools = [_pool(sizer, k)]
    if "colocated" in opt.pools:
        pool = opt.pools["colocated"]
        assert pool.batch is not None
        roles = [_role("colocated", sizer, pool, instances=opt.instances["colocated"], first=0,
                       ir=_ir(sizer.decode_plan(pool.devices, pool.batch)),
                       per_machine=per["colocated"])]  # fmt: skip
        return _record("colocated", sizer, roles, links=[], rate=opt.requests_per_s,
                       device_counts=counts, pools=pools)  # fmt: skip
    pre, dec = opt.pools["prefill"], opt.pools["decode"]
    assert dec.batch is not None
    roles = [
        _role("prefill", sizer, pre, instances=opt.instances["prefill"], first=0,
              ir=_ir(sizer.prefill_plan(pre.devices)), per_machine=per["prefill"]),
        _role("decode", sizer, dec, instances=opt.instances["decode"],
              first=per["prefill"] * pre.devices,
              ir=_ir(sizer.decode_plan(dec.devices, dec.batch)), per_machine=per["decode"]),
    ]  # fmt: skip
    bw = sizer._link_bytes_per_s()
    links = [{"id": "kv", "from": "prefill", "to": "decode", "carries": "kv", "bytes_per_s": bw,
              "latency_s": 0.0, "source": "machine_topology"}]  # fmt: skip
    return _record("disaggregated", sizer, roles, links=links, rate=opt.requests_per_s,
                   device_counts=counts, pools=pools)  # fmt: skip


# --- Sizing a mix (#228): the cheapest count of each machine for a target rate ---------------


@dataclass(frozen=True)
class MixOption:
    """Whole machines of each type, the instances they hold, and what it costs."""

    kind: str  # paired | prefill_machine_only | decode_machine_only
    cost: float
    machines: dict[str, int]  # machine copies: {"prefill": k} and/or {"decode": k}
    instances: dict[str, int]
    pools: dict[str, Pool]
    requests_per_s: float  # what the instances sustain (at least the target)


def _copies(instances: int, devices: int, per_machine: int) -> int:
    """Machine copies to hold ``instances`` instances of ``devices`` devices; an instance
    never spans two copies."""
    per = per_machine // devices
    return math.ceil(instances / per) if per > 0 else 0


def _replicated(kind: str, lays: Sequence[Layout], rate: float, cost: float,
                available: int | None = None) -> MixOption | None:  # fmt: skip
    """The cheapest number of copies of one machine, each running its best single-machine
    layout (colocated, or prefill and decode within the copy), to sustain ``rate``, with at
    most ``available`` copies."""
    best: MixOption | None = None
    for lay in lays:
        if lay.requests_per_s <= 0:
            continue
        k = math.ceil(rate / lay.requests_per_s * (1 - 1e-12))
        if available is not None and k > available:
            continue
        machine = "prefill" if kind.startswith("prefill") else "decode"
        opt = MixOption(kind, k * cost, {machine: k},
                        {n: k * c for n, c in lay.instances.items()}, lay.pools,
                        k * lay.requests_per_s)  # fmt: skip
        if best is None or _mix_key(opt) < _mix_key(best):
            best = opt
    return best


def _mix_key(o: MixOption) -> tuple[float, int]:
    """Cheapest first, then the fewest devices."""
    return o.cost, sum(n * o.pools[k].devices for k, n in o.instances.items())


def _mix_inputs(hs: HeteroSizer) -> tuple[list[tuple[Pool, Pool]], list[Layout], list[Layout]]:
    """Every (prefill pool, decode pool) pairing, and each machine's layouts on its own."""
    p, d = hs.prefill, hs.decode
    pools = []
    for dd in d.sizes():
        dec = d.decode_pool(dd)
        if dec is None:
            continue
        for pp in p.sizes():
            pre = p.prefill_pool(pp, dd)
            if pre is not None:
                pools.append((pre, dec))
    alone_p, alone_d = hs.prefill_alone.layouts(), d.layouts()
    return pools, [*alone_p[0], *alone_p[1]], [*alone_d[0], *alone_d[1]]


MixInputs = tuple[list[tuple[Pool, Pool]], list[Layout], list[Layout]]


# Machines of a type ``size_mix`` may buy when none are said to be available: a bound on the
# instance search only.
MIX_MOST = 1024


def _mix_options(
    hs: HeteroSizer,
    inputs: MixInputs,
    rate: float,
    *,
    prefill_cost: float,
    decode_cost: float,
    available: dict[str, int] | None = None,
) -> dict[str, MixOption | None]:
    """The cheapest paired mix and the cheapest of each machine alone, at ``rate``, buying at
    most ``available[machine]`` copies of each machine (``"prefill"``, ``"decode"``)."""
    avail = available or {}
    if rate <= 0:
        raise ValueError("target rates must be > 0")
    p, d = hs.prefill, hs.decode
    pools, alone_p, alone_d = inputs
    best: MixOption | None = None
    need = rate * hs.kv_bytes_per_request()  # bytes/s of KV the link must carry
    if hs.link_capacity is not None and need > hs.link_capacity * (1 + 1e-12):
        pools = []  # a given link can't carry the KV at this rate, whatever the machines
    for pre, dec in pools:
        # Enough instances for the pools' rates and for the KV's queue on their own devices'
        # lanes within the TTFT target (#317), on at most the machines available.
        most = (avail.get("prefill", MIX_MOST) * (p.n // pre.devices),
                avail.get("decode", MIX_MOST) * (d.n // dec.devices))  # fmt: skip
        got = hs.instances_for(pre, dec, rate, most=most)
        if got is None:
            continue
        n_p, n_d = got
        k_p, k_d = _copies(n_p, pre.devices, p.n), _copies(n_d, dec.devices, d.n)
        if k_p > avail.get("prefill", k_p) or k_d > avail.get("decode", k_d):
            continue
        opt = MixOption("paired", k_p * prefill_cost + k_d * decode_cost,
                        {"prefill": k_p, "decode": k_d}, {"prefill": n_p, "decode": n_d},
                        {"prefill": pre, "decode": dec},
                        min(n_p * pre.rate, n_d * dec.rate, hs.link_rate(k_p, k_d)))  # fmt: skip
        if best is None or _mix_key(opt) < _mix_key(best):
            best = opt
    return {
        "paired": best,
        "prefill_machine_only": _replicated(
            "prefill_machine_only", alone_p, rate, prefill_cost, avail.get("prefill")
        ),
        "decode_machine_only": _replicated(
            "decode_machine_only", alone_d, rate, decode_cost, avail.get("decode")
        ),
    }


def _cheapest(options: dict[str, MixOption | None]) -> str | None:
    priced = {k: v.cost for k, v in options.items() if v is not None}
    return min(priced, key=lambda k: priced[k]) if priced else None


# The outer solve's mix replaces the one-pair options only when it is cheaper beyond rounding.
MIX_GAIN = 1e-9


def mix_graph(
    hs: HeteroSizer,
    *,
    prefill_cost: float,
    decode_cost: float,
    currency: str = "relative",
    available: dict[str, int] | None = None,
) -> Any:
    """``hs``'s two machines as a ``graph.GraphSizer`` priced per machine, for ``mixed``: the
    outer solve may mix instance sizes on each machine and run whole requests on some
    machines while others pair. Without ``available``, ``mixed_option`` bounds the counts."""
    from lamport import graph  # noqa: PLC0415 - graph builds on this module

    avail = available or {}
    gs = graph.GraphSizer.from_hetero(
        hs, counts={k: avail.get(k, 1) for k in ("prefill", "decode")},
        limited={k: k in avail for k in ("prefill", "decode")})  # fmt: skip
    gs.fixed_costs = ({"prefill": prefill_cost, "decode": decode_cost}, currency)
    return gs


def mixed_deployment(
    hs: HeteroSizer,
    row: dict[str, Any],
    prices: dict[str, Priced],
    available: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    """The ``graph`` record of a ``size_mix`` row whose cheapest option is ``mixed``."""
    rate = row["requests_per_s"]
    gs = mix_graph(hs, prefill_cost=prices["prefill"].machine_cost,
                   decode_cost=prices["decode"].machine_cost,
                   currency=prices["prefill"].currency, available=available)  # fmt: skip
    gs.pools = [dataclasses.replace(p, prices=Path(prices[p.id].path)) for p in gs.pools]
    others = [row[k]["cost"] for k in ("paired", "prefill_machine_only", "decode_machine_only")
              if row.get(k)]  # fmt: skip
    if mixed_option(gs, rate, bound_cost=min(others, default=None), available=available) is None:
        return None
    out: dict[str, Any] | None = gs.deployment(rate)
    return out


def bound_mix_pools(gs: Any, rate: float, *, bound_cost: float | None = None,
                    available: dict[str, int] | None = None) -> None:  # fmt: skip
    """Set ``mix_graph``'s machine counts for a solve at ``rate``: ``available`` where given,
    else what its slowest configuration and the link's lanes would need to serve the whole
    rate on that machine (no cheapest fleet uses more), capped by what ``bound_cost`` could
    buy. Without ``bound_cost`` the counts don't depend on price (#544)."""
    avail = available or {}
    costs = gs.fixed_costs[0]
    opts = gs.options()
    need = rate * gs.pairs[("prefill", "decode")].kv_bytes_per_request()
    pools = []
    for p in gs.pools:
        if p.id in avail:
            pools.append(dataclasses.replace(p, count=avail[p.id]))
            continue
        n = gs.sizers[p.id].n
        per = [n // o.devices * o.rate for o in opts if o.pool == p.id and o.devices <= n]
        k = math.ceil(rate / min(per)) if per else 1
        k += math.ceil(need / (gs.links[0].device_bytes_per_s * n))
        if bound_cost is not None and costs[p.id] > 0:
            k = min(k, math.floor(bound_cost / costs[p.id] * (1 + 1e-12)))
        pools.append(dataclasses.replace(p, count=max(k, 1)))
    gs.pools = pools


def mixed_option(
    gs: Any, rate: float, *, bound_cost: float | None, available: dict[str, int] | None = None
) -> dict[str, Any] | None:
    """The outer solve's cheapest deployment of ``mix_graph``'s machines at ``rate``, or None.
    Without an ``available`` count, a pool's machines are bounded by what a deployment no
    dearer than ``bound_cost`` (the cheapest other option) could buy, else by what its slowest
    configuration and the link's lanes would need."""
    bound_mix_pools(gs, rate, bound_cost=bound_cost, available=available)
    sol = gs.solve(rate)
    if sol is None:
        return None
    machines = {p["id"]: p["machines_used"] for p in sol["pools"]}
    return {"kind": "mixed", "cost": sol["cost"], "machines": machines,
            "requests_per_s": rate, "runs": sol["runs"], "links": sol["links"],
            "pools_limited_to": sol["pools_limited_to"],
            "targets_limited_to": sol["targets_limited_to"]}  # fmt: skip


def size_mix(
    hs: HeteroSizer,
    rates: Sequence[float],
    *,
    prefill_cost: float,
    decode_cost: float,
    available: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """For each target rate: the cheapest paired mix (copies of the prefill machine running
    prefill instances, copies of the decode machine running decode instances, the KV over the
    link), and the cheapest way with only one machine type, each copy running that machine's
    best layout. Costs are per machine copy (``sizing.machine_cost``)."""
    inputs = _mix_inputs(hs)
    gs = mix_graph(hs, prefill_cost=prefill_cost, decode_cost=decode_cost, available=available)
    rows = []
    for rate in rates:
        options = _mix_options(hs, inputs, rate, prefill_cost=prefill_cost,
                               decode_cost=decode_cost, available=available)  # fmt: skip
        best = _cheapest(options)
        bound = None if best is None else options[best].cost  # type: ignore[union-attr]
        mixed = mixed_option(gs, rate, bound_cost=bound, available=available)
        if mixed is not None and (bound is None or mixed["cost"] < bound * (1 - MIX_GAIN)):
            best = "mixed"
        rows.append({
            "requests_per_s": rate,
            **{k: None if v is None else asdict(v) for k, v in options.items()},
            "mixed": mixed,
            "cheapest": best,
        })  # fmt: skip
    return rows


def cheapest_mix(
    hs: HeteroSizer,
    rate: float,
    *,
    prefill_cost: float,
    decode_cost: float,
    available: dict[str, int] | None = None,
) -> MixOption | None:
    """The cheapest option ``size_mix`` finds at ``rate``."""
    options = _mix_options(hs, _mix_inputs(hs), rate, prefill_cost=prefill_cost,
                           decode_cost=decode_cost, available=available)  # fmt: skip
    best = _cheapest(options)
    return None if best is None else options[best]


def mix_report(mix: dict[str, Any]) -> str:
    """Plain-text table of a mix sizing."""
    cur = mix["currency"]
    out = [f"machine copies: prefill machine {mix['machine_cost']['prefill']:,.0f} {cur}, "
           f"decode machine {mix['machine_cost']['decode']:,.0f} {cur} each"]  # fmt: skip
    for row in mix["rows"]:
        out.append(f"at {row['requests_per_s']:g} req/s (cheapest: "
                   f"{(row['cheapest'] or 'none').replace('_', ' ')}):")  # fmt: skip
        for kind in ("paired", "prefill_machine_only", "decode_machine_only"):
            o = row[kind]
            if o is None:
                out.append(f"  {kind.replace('_', ' ')}: no layout meets the targets")
                continue
            copies = ", ".join(f"{n} {k} machine{'s' if n != 1 else ''}"
                               for k, n in o["machines"].items())  # fmt: skip
            inst = ", ".join(f"{n} x {o['pools'][k]['devices']}-device {k}"
                             for k, n in o["instances"].items())  # fmt: skip
            out.append(f"  {kind.replace('_', ' ')}: {o['cost']:,.0f} {cur}; {copies}; {inst}; "
                       f"sustains {o['requests_per_s']:.1f} req/s")  # fmt: skip
        m = row.get("mixed")
        if m is not None and row["cheapest"] == "mixed":
            copies = ", ".join(f"{n} {k} machine{'s' if n != 1 else ''}"
                               for k, n in m["machines"].items() if n)  # fmt: skip
            runs = "; ".join(f"{r['instances']} x {r['devices_per_instance']}-device "
                             f"{r['kind']} on the {r['pool']} machine"
                             for r in m["runs"])  # fmt: skip
            out.append(f"  mixed (outer solve): {m['cost']:,.0f} {cur}; {copies}; {runs}")
    return "\n".join(out)
