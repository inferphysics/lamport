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
        )  # fmt: skip

    @property
    def fixed(self) -> bool:
        """Whether the share is the same at every cache size (``hit_rate``)."""
        return self.hit_rate is not None

    def share(self, quantile: float, seconds: float) -> float:
        """The share of a prompt at ``quantile`` of the workload's lengths (in ``[0, 1)``) served
        from a cache of ``seconds``. Between measured sizes, linear in log size; below the
        smallest, linear down to 0 at size 0; above the largest, the largest's."""
        if self.hit_rate is not None:
            return self.hit_rate
        bins = len(self.hit[0])
        row = min(bins - 1, max(0, int(quantile * bins)))
        s = self.cache_s
        if seconds <= 0:
            return 0.0
        if seconds <= s[0]:
            return self.hit[0][row] * seconds / s[0]
        if seconds >= s[-1]:
            return self.hit[-1][row]
        i = bisect.bisect_right(s, seconds)
        f = math.log(seconds / s[i - 1]) / math.log(s[i] / s[i - 1])
        a, b = self.hit[i - 1][row], self.hit[i][row]
        return a + (b - a) * f

    def shares(self, quantiles: int, seconds: float) -> list[float]:
        """:meth:`share` at each of ``quantiles`` equal-mass quantiles (their midpoints)."""
        return [self.share((i + 0.5) / quantiles, seconds) for i in range(quantiles)]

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
