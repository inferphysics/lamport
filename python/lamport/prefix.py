"""Prefix reuse as a planning input (decision 0019).

Engines keep the KV of recent prompts in free KV memory and serve a new prompt's longest cached
prefix from it, so only the rest is prefilled. How much hits depends on the cache's size, which
depends on the plan: a plan with more free KV per unit of traffic keeps more prefixes. A
workload's ``prefix_cache`` gives either a fixed ``hit_rate``, or a curve measured on a trace
(:func:`curve_from_trace`): per prompt-length bin, the share of its prompt tokens an LRU block
cache serves at each cache size. Bins hold equal numbers of prompts in order of length, and a
prompt is read in the bin of its rank (its quantile in the workload's lengths), not its length:
the workloads' lengths are fitted lognormals, and a lognormal's long tail would put more prompts
in the trace's long-prompt bins than the trace has. On the Mooncake traces, reading by rank
gives the trace's own hit share within 0.015 at every size; reading by length was up to 0.19
low (decision 0019).

Cache sizes are in **seconds of prompt-token traffic**: tokens held over prompt tokens arriving
per second. On the trace that is the cache in tokens over the trace's rate; in a plan it is an
instance's free KV over the prompt tokens per second it serves. The unit assumes more traffic
comes from more sessions of the same kind (each with the trace's own reuse pattern), so the
working set grows with the rate. With a prefix-aware router (Lamport's llm-d and Dynamo exports
route on prefix affinity), each instance serves its own share of the sessions, so an instance
with free KV ``C`` serving ``r`` requests/s of mean prompt ``P`` sees ``C / (r · P)`` seconds.

Helpers here are exact and deterministic; the sizers (``disagg.py``) use :class:`PrefixCache`.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from lamport import eviction as _eviction

# Prompt-length bins and cache sizes of a measured curve.
BINS = 16
SIZES_PER_DOUBLING = 2


@dataclass(frozen=True)
class PrefixCache:
    """A workload's prefix reuse: a fixed share, or a measured curve."""

    hit_rate: float | None = None
    block_tokens: int | None = None
    cache_s: tuple[float, ...] = ()
    hit: tuple[tuple[float, ...], ...] = ()
    source: str | None = None
    # How the curve was measured (decision 0024): the cache's eviction policy and LMCache-style
    # batch eviction (trigger, ratio), if any.
    eviction: str = "lru"
    watermark: tuple[float, float] | None = None
    # Measured with sessions (#364): the same curve with every request waiting delay_s[k]
    # longer than in the trace, as hit_delayed[k].
    delay_s: tuple[float, ...] = ()
    hit_delayed: tuple[tuple[tuple[float, ...], ...], ...] = ()

    @classmethod
    def from_workload(cls, w: dict[str, Any]) -> PrefixCache | None:
        """The ``prefix_cache`` of a parsed workload (validated by the Rust loader), or None."""
        p = w.get("prefix_cache")
        if p is None:
            return None
        return cls(
            hit_rate=p.get("hit_rate"),
            block_tokens=p.get("block_tokens"),
            cache_s=tuple(p.get("cache_s") or ()),
            hit=tuple(tuple(r) for r in p.get("hit") or ()),
            source=p.get("source"),
            eviction=p.get("eviction") or "lru",
            watermark=(None if p.get("watermark") is None
                       else (p["watermark"]["trigger"], p["watermark"]["ratio"])),
            delay_s=tuple(p.get("delay_s") or ()),
            hit_delayed=tuple(tuple(tuple(r) for r in g) for g in p.get("hit_delayed") or ()),
        )  # fmt: skip

    @property
    def fixed(self) -> bool:
        """Whether the share is the same at every cache size (``hit_rate``)."""
        return self.hit_rate is not None

    @property
    def delayed(self) -> bool:
        """Whether the curve says how waiting longer costs hits (#364)."""
        return bool(self.delay_s)

    def share(self, quantile: float, seconds: float, wait_s: float = 0.0) -> float:
        """The share of a prompt at ``quantile`` of the workload's lengths (in ``[0, 1)``) served
        from a cache of ``seconds``, each request waiting ``wait_s`` longer than in the trace.
        Between measured sizes, linear in log size; below the smallest, linear down to 0 at
        size 0; above the largest, the largest's. Between measured waits, linear in the wait;
        past the longest, the last two waits' slope carried on, down to no hits. A curve without
        waits ignores ``wait_s``."""
        if self.hit_rate is not None:
            return self.hit_rate
        if wait_s <= 0 or not self.delay_s:
            return self._share(self.hit, quantile, seconds)
        waits = (0.0, *self.delay_s)
        grids = (self.hit, *self.hit_delayed)
        i = min(len(waits) - 1, bisect.bisect_right(waits, wait_s))
        a = self._share(grids[i - 1], quantile, seconds)
        b = self._share(grids[i], quantile, seconds)
        f = (wait_s - waits[i - 1]) / (waits[i] - waits[i - 1])
        return max(0.0, a + (b - a) * f)

    def _share(self, hit: tuple[tuple[float, ...], ...], quantile: float, seconds: float) -> float:
        bins = len(hit[0])
        row = min(bins - 1, max(0, int(quantile * bins)))
        s = self.cache_s
        if seconds <= 0:
            return 0.0
        if seconds <= s[0]:
            return hit[0][row] * seconds / s[0]
        if seconds >= s[-1]:
            return hit[-1][row]
        i = bisect.bisect_right(s, seconds)
        f = math.log(seconds / s[i - 1]) / math.log(s[i] / s[i - 1])
        a, b = hit[i - 1][row], hit[i][row]
        return a + (b - a) * f

    def shares(self, quantiles: int, seconds: float, wait_s: float = 0.0) -> list[float]:
        """:meth:`share` at each of ``quantiles`` equal-mass quantiles (their midpoints)."""
        return [self.share((i + 0.5) / quantiles, seconds, wait_s) for i in range(quantiles)]

    def saturation_s(self) -> float:
        """The size beyond which the curve stops growing (``inf`` for a fixed share)."""
        return math.inf if self.hit_rate is not None else self.cache_s[-1]


def cached_tokens(prompt: float, share: float) -> int:
    """Tokens of a ``prompt``-token prompt served at ``share``: at least one token is always
    computed (engines recompute the last token of a fully cached prompt)."""
    n = max(1, round(prompt))
    return max(0, min(n - 1, round(share * prompt)))


def solve_rate(capacity_tokens: float, prompt_mean: float, rate_at: Any,
               cache: PrefixCache, *, iterations: int = 200) -> tuple[Any, float]:  # fmt: skip
    """An instance's rate and its cache together: the highest rate the instance sustains when
    its cache holds ``capacity_tokens`` and serves that rate.

    ``rate_at(seconds)`` is what the instance sustains with a cache of ``seconds`` (an object
    with a ``rate`` attribute, or None); it does not fall as ``seconds`` grows. Serving ``r``
    gives a cache of ``capacity / (r · prompt_mean)`` seconds. A size ``s`` is safe when the
    rate it allows still leaves a cache of at least ``s``; safe sizes run from 0 up to a
    crossing, found by bisection in log size. Returns ``(rate_at(s), s)`` at the largest safe
    size found (within a relative 1e-9)."""
    if cache.fixed:
        return rate_at(math.inf), math.inf
    if capacity_tokens <= 0 or prompt_mean <= 0:
        return rate_at(0.0), 0.0

    def safe(s: float) -> tuple[bool, Any]:
        got = rate_at(s)
        if got is None or got.rate <= 0:
            return False, got
        return capacity_tokens / (got.rate * prompt_mean) >= s, got

    top = cache.saturation_s()
    ok, got = safe(top)
    if ok:
        return got, top
    lo = top * 2.0**-60
    ok, best = safe(lo)
    if not ok:
        return rate_at(0.0), 0.0
    hi = top
    for _ in range(iterations):
        if hi / lo - 1 < 1e-9:
            break
        mid = math.sqrt(lo * hi)
        ok, got = safe(mid)
        if ok:
            lo, best = mid, got
        else:
            hi = mid
    return best, lo


# --- Measuring a curve on a trace -----------------------------------------------------------


class _Fenwick:
    def __init__(self, n: int) -> None:
        self.t = [0] * (n + 1)

    def add(self, i: int, v: int) -> None:
        i += 1
        while i < len(self.t):
            self.t[i] += v
            i += i & -i

    def prefix(self, i: int) -> int:
        """Sum over ``[0, i)``."""
        s = 0
        while i > 0:
            s += self.t[i]
            i -= i & -i
        return s


def stack_distances(blocks: Iterable[Sequence[int]]) -> list[list[float]]:
    """LRU stack distance of every block of every request, in arrival order (Mattson's one
    pass): the number of distinct blocks touched since the block was last touched, itself
    included; ``inf`` the first time. A block is in an LRU cache of ``c`` blocks exactly when
    its distance is at most ``c``. A request looks its blocks up against the cache as it was
    before it, then uses them tail first, so its prefix's head is the most recent: engines
    evict a prefix's tail first (vLLM frees a request's blocks in reverse order).
    O(accesses · log accesses)."""
    reqs = [list(b) for b in blocks]
    n = sum(len(b) for b in reqs)
    tree, t, out = _Fenwick(n), 0, []
    last: dict[int, int] = {}
    for b in reqs:
        d: list[float] = []
        for h in b:
            p = last.get(h)
            d.append(math.inf if p is None else float(tree.prefix(t) - tree.prefix(p + 1) + 1))
        for h in reversed(b):
            p = last.get(h)
            if p is not None:
                tree.add(p, -1)
            last[h] = t
            tree.add(t, 1)
            t += 1
        out.append(d)
    return out


def session_distances(requests: Sequence[dict[str, Any]], wait_s: float = 0.0,
                      ) -> list[list[float]]:  # fmt: skip
    """Stack distance of every block of every request (in the given order) in an engine's
    LRU of freed blocks, for requests with ``start_s``, ``complete_s``, ``turn`` (0 for a
    session's first request) and ``blocks``; each request waiting ``wait_s`` more than it did
    in the trace (#364).

    As vLLM caches: a request looks its prefix up when it starts, and a block another running
    request holds is shared (distance 0); when it completes it frees its blocks tail first, so
    they become the most recent and a prefix's head is evicted last. A block is cached in an
    LRU of ``c`` blocks exactly when its distance is at most ``c``, where ``c`` counts blocks no
    running request holds: an instance's free KV beside its batch, as the sizers measure the
    cache (decision 0019). A block in use keeps its place in the LRU until it is freed again:
    an engine takes it out of the free list, which can only keep older blocks longer, so
    against a free list of ``c`` blocks this serves at most what the engine does (a bound that
    keeps the one-pass stack property; the free list itself has none). It is not a bound
    against a pool of ``c`` blocks in all, which running requests also draw on. One pass gives
    every size at one wait; each wait needs its own pass. A session sends
    each turn after the previous one completes, so a wait delays every later turn too: turn
    ``k`` starts and completes ``(k + 1) · wait_s`` later than in the trace.
    O(accesses · log accesses)."""
    ev = []
    for i, r in enumerate(requests):
        shift = (int(r["turn"]) + 1) * wait_s
        ev.append((r["start_s"] + shift, 0, i))
        ev.append((r["complete_s"] + shift, 1, i))
    ev.sort()
    n = sum(len(r["blocks"]) for r in requests)
    tree, t = _Fenwick(n), 0
    mark: dict[int, int] = {}  # block -> its position in the LRU's order (last freed)
    held: dict[int, int] = {}  # block -> running requests holding it
    out: list[list[float]] = [[] for _ in requests]

    def look(blocks: Sequence[int], d: list[float]) -> None:
        for h in blocks:
            p = mark.get(h)
            if held.get(h):
                d.append(0.0)
            elif p is None:
                d.append(math.inf)
                break  # a prefix match stops here at every size
            else:
                d.append(float(tree.prefix(t) - tree.prefix(p + 1) + 1))
        for h in blocks:
            held[h] = held.get(h, 0) + 1

    for _, kind, i in ev:
        blocks = requests[i]["blocks"]
        if kind == 0:
            look(blocks, out[i])
        else:
            for h in reversed(blocks):
                left = held.get(h, 0) - 1
                if left > 0:
                    held[h] = left
                    continue
                if h not in held:  # a block repeated within one prompt is freed once
                    continue
                del held[h]
                p = mark.get(h)
                if p is not None:
                    tree.add(p, -1)
                mark[h] = t
                tree.add(t, 1)
                t += 1
    return out


def hit_tokens(distances: Sequence[float], prompt: int, block_tokens: int,
               capacity_blocks: float) -> int:  # fmt: skip
    """Tokens of one prompt an LRU cache of ``capacity_blocks`` serves: its leading blocks
    that are cached (a prefix match stops at the first miss), at most ``prompt - 1``."""
    k = 0
    for x in distances:
        if x > capacity_blocks:
            break
        k += 1
    return max(0, min(prompt - 1, k * block_tokens))


def reblock(hash_ids: Sequence[int], prompt: int, hash_tokens: int,
            block_tokens: int) -> list[int]:  # fmt: skip
    """A prompt's blocks of ``block_tokens`` from its ``hash_tokens``-token prefix hashes
    (``block_tokens`` a multiple of ``hash_tokens``). A hash names its whole prefix, so a block
    is named by the last hash in it; a part block at the end by the prompt's last hash, which
    no whole block ever ends on (a hash sits at one position in every prompt)."""
    if block_tokens % hash_tokens:
        raise ValueError(
            f"a cache of {block_tokens}-token blocks can't be measured on a trace hashed every "
            f"{hash_tokens} tokens: a block must be a multiple of the trace's (decision 0024)"
        )
    if len(hash_ids) != -(-prompt // hash_tokens):
        raise ValueError(f"{len(hash_ids)} hashes don't cover a {prompt}-token prompt")
    g = block_tokens // hash_tokens
    out = [hash_ids[i] for i in range(g - 1, len(hash_ids), g)]
    if len(hash_ids) % g:
        out.append(hash_ids[-1])
    return out


def replay_hits(blocks: Sequence[Sequence[int]], prompts: Sequence[int], block_tokens: int,
                capacity_blocks: int, *, eviction: str = "lru",
                watermark: tuple[float, float] | None = None) -> list[int]:  # fmt: skip
    """Tokens of each prompt (in arrival order) a cache of ``capacity_blocks`` under
    ``eviction`` serves, replayed request by request: its cached leading blocks are looked
    up, then all its blocks are stored. For ``lru`` without a watermark this equals
    :func:`hit_tokens` over :func:`stack_distances`, which is faster."""
    cache = _eviction.make(eviction, capacity_blocks, watermark)
    out = []
    for b, n in zip(blocks, prompts, strict=True):
        k = cache.match(b)
        cache.touch(b[:k])
        cache.store(b)
        out.append(max(0, min(n - 1, k * block_tokens)))
    return out


def curve_from_trace(requests: Sequence[dict[str, Any]], *, block_tokens: int = 512,
                     hash_tokens: int = 512, eviction: str = "lru",
                     watermark: tuple[float, float] | None = None, bins: int = BINS,
                     source: str | None = None) -> dict[str, Any]:  # fmt: skip
    """A ``prefix_cache`` curve from trace requests with ``timestamp`` (ms), ``input_length``
    and ``hash_ids`` (one per ``hash_tokens``-token prefix block, as the Mooncake traces give
    at 512): per bin of ``len / bins`` prompts in order of length (ties in arrival order), the
    share of its prompt tokens a cache of ``block_tokens``-token blocks under ``eviction``
    (:mod:`lamport.eviction`) serves, at sizes from 1/4 s of the trace's prompt-token traffic up
    to where every bin stops growing, in steps of a half doubling.

    LRU is measured in one pass (stack distances). Other policies are replayed at each size;
    they need not hit more in a bigger cache, so each size's share is taken as the least at it
    or any bigger size (never more than the policy serves there), which keeps the curve
    non-decreasing; ``adjusted`` says by how much at most."""
    reqs = sorted(requests, key=lambda r: r["timestamp"])
    prompts = [int(r["input_length"]) for r in reqs]
    span_s = (reqs[-1]["timestamp"] - reqs[0]["timestamp"]) / 1e3
    if span_s <= 0:
        raise ValueError("the trace spans no time")
    if eviction not in _eviction.POLICIES:
        raise ValueError(f"unknown eviction policy {eviction!r}")
    rate = sum(prompts) / span_s  # prompt tokens per second
    blocks = [reblock(r["hash_ids"], x, hash_tokens, block_tokens) if block_tokens != hash_tokens
              else list(r["hash_ids"]) for r, x in zip(reqs, prompts, strict=True)]  # fmt: skip
    order = sorted(range(len(prompts)), key=lambda i: prompts[i])
    rows = [0] * len(prompts)
    for pos, i in enumerate(order):
        rows[i] = pos * bins // len(prompts)
    totals = [0.0] * bins
    for x, j in zip(prompts, rows, strict=True):
        totals[j] += x
    exact = eviction == "lru" and watermark is None
    dist = stack_distances(blocks) if exact else None

    def at(capacity: float) -> list[float]:
        got = [0.0] * len(totals)
        if dist is not None:
            hits = [
                hit_tokens(d, x, block_tokens, capacity) for d, x in zip(dist, prompts, strict=True)
            ]
        elif math.isinf(capacity):  # nothing is ever evicted
            every = len({b for bl in blocks for b in bl})
            hits = replay_hits(blocks, prompts, block_tokens, every, eviction=eviction)
        else:
            hits = replay_hits(blocks, prompts, block_tokens, int(capacity), eviction=eviction,
                               watermark=watermark)  # fmt: skip
        for h, j in zip(hits, rows, strict=True):
            got[j] += h
        return [g / t if t else 0.0 for g, t in zip(got, totals, strict=True)]

    ideal = at(math.inf)
    sizes, hits, s = [], [], 0.25
    while True:
        h = at(s * rate / block_tokens)
        sizes.append(round(s, 6))
        hits.append([math.floor(v * 1e6) / 1e6 for v in h])
        if all(v >= w - 1e-9 for v, w in zip(h, ideal, strict=True)) or s > span_s:
            break
        s *= 2 ** (1 / SIZES_PER_DOUBLING)
    adjusted = 0.0
    for i in range(len(hits) - 2, -1, -1):
        for j, (a, b) in enumerate(zip(hits[i], hits[i + 1], strict=True)):
            if a > b:
                adjusted = max(adjusted, a - b)
                hits[i][j] = b
    out: dict[str, Any] = {"block_tokens": block_tokens, "cache_s": sizes, "hit": hits}
    if not exact:
        out["eviction"] = eviction
        if watermark is not None:
            out["watermark"] = {"trigger": watermark[0], "ratio": watermark[1]}
        out["adjusted"] = round(adjusted, 6)
    if source is not None:
        out = {"source": source, **out}
    return out


def _rank_bins(prompts: Sequence[int], bins: int) -> tuple[list[int], list[float]]:
    """Each prompt's bin (``len / bins`` prompts per bin in order of length, ties in the given
    order) and each bin's prompt tokens."""
    order = sorted(range(len(prompts)), key=lambda i: prompts[i])
    rows = [0] * len(prompts)
    for pos, i in enumerate(order):
        rows[i] = pos * bins // len(prompts)
    totals = [0.0] * bins
    for x, j in zip(prompts, rows, strict=True):
        totals[j] += x
    return rows, totals


def _monotone(grids: list[list[list[float]]]) -> float:
    """Lower each share, in place, to the least at its size or any bigger one and at its delay
    or any shorter one (``grids[delay][size][bin]``); the most any share moved."""
    adjusted = 0.0
    for g, grid in enumerate(grids):
        for i in range(len(grid) - 1, -1, -1):
            for j, v in enumerate(grid[i]):
                cap = min(grid[i + 1][j] if i + 1 < len(grid) else 1.0,
                          grids[g - 1][i][j] if g else 1.0)  # fmt: skip
                if v > cap:
                    adjusted = max(adjusted, v - cap)
                    grid[i][j] = cap
    return adjusted


def curve_from_sessions(requests: Sequence[dict[str, Any]], *, delays_s: Sequence[float] = (),
                        block_tokens: int = 512, hash_tokens: int = 16, bins: int = BINS,
                        source: str | None = None) -> dict[str, Any]:  # fmt: skip
    """A ``prefix_cache`` curve from a trace with sessions (#364): requests with ``start_s``,
    ``complete_s``, ``session``, ``input_length`` and ``hash_ids`` (one per ``hash_tokens``
    tokens, prefix-chained). Blocks are cached as :func:`session_distances` says, binned and
    sized as :func:`curve_from_trace` does, at sizes in seconds of the trace's prompt-token
    traffic (first start to last completion). With ``delays_s``, ``hit_delayed`` gives the
    same curve with every request waiting that much longer than in the trace; each delay's
    share is taken as the least at it or any shorter delay, and at it or any bigger size, so
    it neither rises with the wait nor falls with the cache (``adjusted`` says by how much
    at most)."""
    reqs = sorted(requests, key=lambda r: (r["start_s"], r["complete_s"]))
    span_s = max(r["complete_s"] for r in reqs) - reqs[0]["start_s"]
    if span_s <= 0:
        raise ValueError("the trace spans no time")
    if any(d <= 0 for d in delays_s) or list(delays_s) != sorted(set(delays_s)):
        raise ValueError("delays must be positive and increasing")
    prompts = [int(r["input_length"]) for r in reqs]
    rate = sum(prompts) / span_s
    turns: dict[Any, int] = {}
    runs = []
    for r, x in zip(reqs, prompts, strict=True):
        k = turns.get(r["session"], 0)
        turns[r["session"]] = k + 1
        runs.append({"start_s": r["start_s"], "complete_s": r["complete_s"], "turn": k,
                     "blocks": reblock(r["hash_ids"], x, hash_tokens, block_tokens)})  # fmt: skip
    rows, totals = _rank_bins(prompts, bins)

    def curve(dist: list[list[float]], capacity: float) -> list[float]:
        got = [0.0] * bins
        for d, x, j in zip(dist, prompts, rows, strict=True):
            got[j] += hit_tokens(d, x, block_tokens, capacity)
        return [g / t if t else 0.0 for g, t in zip(got, totals, strict=True)]

    dist = session_distances(runs)
    ideal = curve(dist, math.inf)
    sizes, s = [], 0.25
    hits = []
    while True:
        h = curve(dist, s * rate / block_tokens)
        sizes.append(round(s, 6))
        hits.append(h)
        if all(v >= w - 1e-9 for v, w in zip(h, ideal, strict=True)) or s > span_s:
            break
        s *= 2 ** (1 / SIZES_PER_DOUBLING)
    grids = [hits]
    for w in delays_s:
        dw = session_distances(runs, w)
        grids.append([curve(dw, c * rate / block_tokens) for c in sizes])
    adjusted = _monotone(grids)
    floor = [[[math.floor(v * 1e6) / 1e6 for v in row] for row in grid] for grid in grids]
    out: dict[str, Any] = {"block_tokens": block_tokens, "cache_s": sizes, "hit": floor[0]}
    if delays_s:
        out["delay_s"] = [float(d) for d in delays_s]
        out["hit_delayed"] = floor[1:]
    out["sessions"] = True
    out["adjusted"] = round(adjusted, 6)
    if source is not None:
        out = {"source": source, **out}
    return out
