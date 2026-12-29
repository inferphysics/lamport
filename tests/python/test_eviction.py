"""Engine eviction policies for prefix-block caches (decision 0024): each policy against a plain
reference, the curve and the simulator replaying the same policy, and coarser blocks."""

from __future__ import annotations

import itertools
import json
import random
from pathlib import Path
from typing import Any

import pytest
from lamport import disagg, eviction, prefix, simulate

ROOT = Path(__file__).resolve().parents[2]
H100 = ROOT / "machines" / "h100x8-nvlink.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
CODE = ROOT / "workloads" / "azure-code-2023.yaml"


def _forks(n: int, seed: int = 0) -> list[dict[str, Any]]:
    """A synthetic trace of sessions that extend their last prompt or fork a shared one (a
    system prompt, a tool call branching off a conversation), so caches hold real trees."""
    rng = random.Random(seed)
    live: list[list[int]] = [[]]
    out: list[dict[str, Any]] = []
    nxt, t = 0, 0.0
    for _ in range(n):
        t += rng.expovariate(10.0) * 1e3
        base = rng.choice(live)
        r = rng.random()
        if r < 0.25:  # fork at a random point of a live prompt
            s = base[: rng.randint(0, len(base))]
            live.append(s)
        elif r < 0.3:
            s = []
            live.append(s)
        else:
            s = base
        if len(live) > 30:
            live.pop(0)
        for _ in range(rng.randint(1, 4)):
            s.append(nxt)
            nxt += 1
        out.append({"timestamp": t, "input_length": 512 * len(s) - rng.randint(0, 511),
                    "hash_ids": list(s)})  # fmt: skip
    return out


def _hits(cache: eviction.Cache, reqs: list[dict[str, Any]]) -> list[int]:
    out = []
    for r in reqs:
        b = r["hash_ids"]
        k = cache.match(b)
        cache.touch(b[:k])
        cache.store(b)
        out.append(max(0, min(int(r["input_length"]) - 1, 512 * k)))
    return out


class _BruteLeaves:
    """SGLang's radix eviction written plainly: scan every cached leaf for the lowest key."""

    def __init__(self, capacity: int, key: str) -> None:
        self.capacity, self.key = capacity, key
        self.parent: dict[int, int | None] = {}
        self.count: dict[int, int] = {}
        self.last: dict[int, int] = {}
        self.t = 0

    def match(self, blocks: list[int]) -> int:
        k = 0
        while k < len(blocks) and blocks[k] in self.parent:
            k += 1
        return k

    def touch(self, blocks: list[int]) -> None:
        self.t += 1
        for b in blocks:
            self.last[b] = self.t

    def store(self, blocks: list[int]) -> None:
        self.t += 1
        p = None
        for b in blocks:
            self.count[b] = self.count.get(b, 0) + 1
            self.last[b] = self.t
            self.parent.setdefault(b, p)
            p = b
        while len(self.parent) > self.capacity:
            parents = {p for p in self.parent.values() if p is not None}
            leaves = [b for b in self.parent if b not in parents]

            def rank(b: int) -> tuple[int, int, int]:
                first = self.count[b] if self.key == "lfu" else int(self.count[b] >= 2)
                return first, self.last[b], b

            del self.parent[min(leaves, key=rank)]


@pytest.mark.parametrize("capacity", [1, 5, 30, 150, 10**6])
def test_lru_replays_what_the_stack_distances_say(capacity: int) -> None:
    reqs = _forks(500)
    dist = prefix.stack_distances(r["hash_ids"] for r in reqs)
    want = [prefix.hit_tokens(d, int(r["input_length"]), 512, capacity)
            for d, r in zip(dist, reqs, strict=True)]  # fmt: skip
    assert _hits(eviction.make("lru", capacity), reqs) == want
    # SGLang evicts only leaves; under LRU that is exactly the same cache.

    class LeafLRU(eviction._Leaves):
        def _key(self, b: int) -> tuple[int, int]:
            return 0, self._last[b]

    assert _hits(LeafLRU(capacity), reqs) == want


@pytest.mark.parametrize(
    ("policy", "capacity"), list(itertools.product(("lfu", "slru"), (3, 20, 90)))
)
def test_leaf_policies_match_a_plain_scan(policy: str, capacity: int) -> None:
    reqs = _forks(400, seed=1)
    brute = _BruteLeaves(capacity, policy)
    want = []
    for r in reqs:
        b, n = r["hash_ids"], int(r["input_length"])
        k = brute.match(b)
        brute.touch(b[:k])
        brute.store(b)
        want.append(max(0, min(n - 1, 512 * k)))
    assert _hits(eviction.make(policy, capacity), reqs) == want


def test_lfu_keeps_a_shared_prefix_that_lru_drops() -> None:
    """A system prompt used by many requests outlives a burst of one-off prompts under LFU."""
    shared = [{"timestamp": i, "input_length": 1024, "hash_ids": [0, 100 + i]} for i in range(5)]
    burst = [{"timestamp": 10 + i, "input_length": 512, "hash_ids": [1000 + i]} for i in range(4)]
    again = [{"timestamp": 20, "input_length": 1024, "hash_ids": [0, 999]}]
    lru = _hits(eviction.make("lru", 4), shared + burst + again)
    lfu = _hits(eviction.make("lfu", 4), shared + burst + again)
    assert lru[-1] == 0 and lfu[-1] == 512


def test_arc_resists_a_scan() -> None:
    """Blocks used twice are in ARC's frequent list, so a one-pass scan longer than the cache
    evicts only scan blocks; LRU loses them all."""
    hot = [{"timestamp": i, "input_length": 513, "hash_ids": [i % 3]} for i in range(6)]
    scan = [{"timestamp": 10 + i, "input_length": 512, "hash_ids": [50 + i]} for i in range(6)]
    probe = [{"timestamp": 30 + i, "input_length": 1024, "hash_ids": [i]} for i in range(3)]
    reqs = hot + scan + probe
    assert _hits(eviction.make("arc", 4), reqs)[-3:] == [512, 512, 512]
    assert _hits(eviction.make("lru", 4), reqs)[-3:] == [0, 0, 0]


def test_arc_never_holds_more_than_its_capacity_and_unbounded_is_ideal() -> None:
    reqs = _forks(400, seed=2)
    c = eviction.make("arc", 25)
    assert isinstance(c, eviction.ARC)
    for r in reqs:
        b = r["hash_ids"]
        c.touch(b[: c.match(b)])
        c.store(b)
        assert len(c) <= 25
        assert len(c._t1) + len(c._b1) <= 25 and len(c) + len(c._b1) + len(c._b2) <= 50
    every = len({b for r in reqs for b in r["hash_ids"]})
    assert _hits(eviction.make("arc", every), reqs) == _hits(eviction.make("lru", every), reqs)


def test_a_watermark_evicts_a_batch_least_recent_first() -> None:
    c = eviction.make("lru", 10, (0.8, 0.2))
    c.store(list(range(8)))
    assert len(c) == 8  # at the trigger, not above it
    c.store([8])
    # 9 > 8 held: evict ceil(0.2 * 9) = 2, the least recent (the tail of the first prompt).
    assert len(c) == 7 and 7 not in c and 6 not in c and 0 in c and 8 in c
    with pytest.raises(ValueError, match="watermark"):
        eviction.make("lru", 10, (0.0, 0.2))
    with pytest.raises(ValueError, match="unknown eviction"):
        eviction.make("fifo", 10)


def test_coarser_blocks_group_the_traces_hashes() -> None:
    # 5 hashes of 512 tokens (the last a part block): 1024-token blocks are named by hashes
    # 1 and 3, and the part block at the end by hash 4.
    assert prefix.reblock([10, 11, 12, 13, 14], 2100, 512, 1024) == [11, 13, 14]
    assert prefix.reblock([10, 11, 12, 13], 2048, 512, 1024) == [11, 13]
    assert prefix.reblock([10, 11, 12], 1500, 512, 2048) == [12]
    with pytest.raises(ValueError, match="multiple of the trace"):
        prefix.reblock([10, 11], 1000, 512, 64)
    with pytest.raises(ValueError, match="don't cover"):
        prefix.reblock([10, 11], 2000, 512, 1024)
    # A 1024-token cache serves only whole pairs: a prompt sharing 3 of 4 hashes gets 1024.
    reqs = [{"timestamp": 0, "input_length": 2048, "hash_ids": [1, 2, 3, 4]},
            {"timestamp": 1000, "input_length": 2048, "hash_ids": [1, 2, 3, 9]}]  # fmt: skip
    fine = prefix.curve_from_trace(reqs, bins=1)
    coarse = prefix.curve_from_trace(reqs, bins=1, block_tokens=1024)
    assert fine["hit"][-1][0] == pytest.approx(1536 / 4096, abs=1e-6)
    assert coarse["hit"][-1][0] == pytest.approx(1024 / 4096, abs=1e-6)
    assert coarse["block_tokens"] == 1024


@pytest.mark.parametrize("policy", ["lfu", "slru", "arc"])
def test_a_curve_under_another_policy_is_monotone_and_says_how_it_was_measured(
        policy: str) -> None:  # fmt: skip
    reqs = _forks(600, seed=4)
    c = prefix.curve_from_trace(reqs, eviction=policy)
    assert c["eviction"] == policy and 0 <= c["adjusted"] < 1 and "watermark" not in c
    hit = c["hit"]
    assert all(a <= b for r0, r1 in itertools.pairwise(hit) for a, b in zip(r0, r1, strict=True))
    # LRU curves are unchanged and carry no settings.
    lru = prefix.curve_from_trace(reqs)
    assert set(lru) == {"block_tokens", "cache_s", "hit"}
    # A watermark is recorded, and the unbounded cache it ends at evicts nothing.
    w = prefix.curve_from_trace(reqs, watermark=(0.8, 0.2))
    assert w["eviction"] == "lru" and w["watermark"] == {"trigger": 0.8, "ratio": 0.2}
    assert w["hit"][-1] == lru["hit"][-1]
    pc = prefix.PrefixCache.from_workload({"prefix_cache": w})
    assert pc is not None and pc.eviction == "lru" and pc.watermark == (0.8, 0.2)


@pytest.mark.parametrize(("policy", "watermark"), [("lfu", None), ("arc", None),
                                                    ("lru", (0.8, 0.2))])  # fmt: skip
def test_the_simulator_replays_the_curves_policy(
    policy: str, watermark: tuple[float, float] | None
) -> None:
    """A replay with a block cache under a policy serves exactly what the curve's replay of
    the same policy does (requests spaced so each is cached before the next arrives)."""
    reqs = _forks(300, seed=5)
    s = disagg.Sizer(LLAMA8, H100, CODE, ttft_target_s=2.0, tpot_target_s=0.05)
    got = s.decode_plan(1, 8)
    assert got is not None
    blocks = 40
    sim = [simulate.Req(5.0 * i, int(r["input_length"]), 4, blocks=tuple(r["hash_ids"]))
           for i, r in enumerate(reqs)]  # fmt: skip
    cache = simulate.BlockCache(blocks, 512, eviction=policy, watermark=watermark)
    inst = simulate.Instance("colocated", json.dumps(got[1]), 8, 2048, cache=cache)
    simulate.simulate(simulate.cached(s.cm.step_time), [inst], sim)
    want = prefix.replay_hits([r["hash_ids"] for r in reqs],
                              [int(r["input_length"]) for r in reqs], 512, blocks,
                              eviction=policy, watermark=watermark)  # fmt: skip
    assert [r.cached for r in sim] == want
    with pytest.raises(ValueError, match="tiered"):
        simulate.BlockCache(blocks, 512, fast=10, eviction="lfu")
