"""Prefix reuse as a planning input (decision 0019): the LRU curve from a trace, the share at a
cache size, the rate and cache solved together, cached prefill, and the simulator's cache."""

from __future__ import annotations

import itertools
import json
import random
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pytest
from lamport import disagg, prefix, simulate

ROOT = Path(__file__).resolve().parents[2]
H100 = ROOT / "machines" / "h100x8-nvlink.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
CODE = ROOT / "workloads" / "azure-code-2023.yaml"
AGENT = ROOT / "workloads" / "mooncake-toolagent.yaml"


def _sessions(n: int, seed: int = 0) -> list[dict[str, Any]]:
    """A synthetic trace of multi-turn sessions: each turn's prompt extends the last one's."""
    rng = random.Random(seed)
    live: list[list[int]] = []
    out: list[dict[str, Any]] = []
    nxt, t = 0, 0.0
    for _ in range(n):
        t += rng.expovariate(10.0) * 1e3
        if not live or rng.random() < 0.3:
            live.append([])
            if len(live) > 40:
                live.pop(0)
        s = rng.choice(live)
        for _ in range(rng.randint(1, 6)):
            s.append(nxt)
            nxt += 1
        out.append({"timestamp": t, "input_length": 512 * len(s) - rng.randint(0, 511),
                    "hash_ids": list(s)})  # fmt: skip
    return out


def _brute_lru(reqs: list[dict[str, Any]], capacity: int) -> float:
    """Share of prompt tokens a plain LRU of ``capacity`` blocks serves: each request looks its
    blocks up, then uses them tail first (the head ends most recent, as engines evict)."""
    lru: OrderedDict[int, None] = OrderedDict()
    hit = total = 0
    for r in reqs:
        blocks, n = r["hash_ids"], int(r["input_length"])
        k = 0
        for b in blocks:
            if b not in lru:
                break
            k += 1
        for b in reversed(blocks):
            lru.pop(b, None)
            lru[b] = None
        while len(lru) > capacity:
            lru.popitem(last=False)
        hit += min(n - 1, 512 * k)
        total += n
    return hit / total


@pytest.mark.parametrize("capacity", [1, 8, 40, 200, 10**6])
def test_stack_distances_give_an_lru_caches_hits(capacity: int) -> None:
    reqs = _sessions(600)
    dist = prefix.stack_distances(r["hash_ids"] for r in reqs)
    got = sum(prefix.hit_tokens(d, int(r["input_length"]), 512, capacity)
              for d, r in zip(dist, reqs, strict=True))  # fmt: skip
    total = sum(int(r["input_length"]) for r in reqs)
    assert got / total == pytest.approx(_brute_lru(reqs, capacity), abs=1e-12)


def test_a_curve_grows_with_the_cache_and_reaches_the_ideal() -> None:
    reqs = _sessions(800)
    c = prefix.curve_from_trace(reqs)
    hit = c["hit"]
    assert len(hit) == len(c["cache_s"]) and all(len(r) == prefix.BINS for r in hit)
    assert all(a <= b for r0, r1 in itertools.pairwise(hit) for a, b in zip(r0, r1, strict=True))
    assert all(0 <= x < 1 for r in hit for x in r)
    pc = prefix.PrefixCache.from_workload({"prefix_cache": c})
    assert pc is not None
    # Beyond the last size the share stays at the last; at zero it is zero.
    big = pc.shares(4, 1e9)
    assert big == [pc.share(u, c["cache_s"][-1]) for u in (0.125, 0.375, 0.625, 0.875)]
    assert pc.share(0.5, 0.0) == 0.0
    # The last size serves every bin what an unbounded cache does.
    unbounded = prefix.curve_from_trace(reqs, bins=1)
    total = sum(int(r["input_length"]) for r in reqs)
    assert unbounded["hit"][-1][0] == pytest.approx(_brute_lru(reqs, 10**9), abs=1e-6)
    assert total > 0


def test_the_share_interpolates_in_log_size() -> None:
    pc = prefix.PrefixCache(block_tokens=512, cache_s=(1.0, 4.0), hit=((0.2, 0.1), (0.6, 0.3)))
    assert pc.share(0.25, 2.0) == pytest.approx(0.4)  # halfway in log size, shorter half
    assert pc.share(0.75, 2.0) == pytest.approx(0.2)  # the longer half
    assert pc.share(0.25, 0.5) == pytest.approx(0.1)  # linear to 0 below the first size
    assert pc.share(0.25, 100.0) == pytest.approx(0.6)
    assert prefix.PrefixCache(hit_rate=0.3).share(0.9, 0.0) == 0.3


def test_the_rate_and_the_cache_are_solved_together() -> None:
    pc = prefix.PrefixCache(block_tokens=512, cache_s=(1.0, 10.0, 100.0),
                            hit=((0.1,), (0.5,), (0.8,)))  # fmt: skip

    class R:
        def __init__(self, rate: float) -> None:
            self.rate = rate

    def rate_at(s: float) -> R:  # prefill of the uncached share only
        return R(10.0 / (1.0 - pc.share(0.5, s)))

    cap, mean = 2e5, 1000.0
    got, s = prefix.solve_rate(cap, mean, rate_at, pc)
    # At the answer, serving its rate leaves a cache of (about) the size it assumed.
    assert cap / (got.rate * mean) == pytest.approx(s, rel=1e-6)
    assert 10.0 < got.rate < 50.0
    # More capacity, more hits, more rate; no capacity, no hits.
    assert prefix.solve_rate(4 * cap, mean, rate_at, pc)[0].rate > got.rate
    assert prefix.solve_rate(0.0, mean, rate_at, pc)[0].rate == pytest.approx(10.0)
    # Past saturation the cache is not the limit.
    assert prefix.solve_rate(1e12, mean, rate_at, pc)[0].rate == pytest.approx(50.0)


def test_cached_prefill_runs_the_suffix_only() -> None:
    s = disagg.Sizer(LLAMA8, H100, CODE, ttft_target_s=2.0, tpot_target_s=0.05)
    got = s.prefill_plan(1)
    assert got is not None
    plan = got[1]
    whole, n_whole = disagg.prefill_time(s.cm, plan, 6000, 2048)
    half, n_half = disagg.prefill_time(s.cm, plan, 6000, 2048, cached=3000)
    tail, _ = disagg.prefill_time(s.cm, plan, 6000, 2048, cached=10**6)
    assert n_whole == 3 and n_half == 2
    st = {"contexts": [1.0], "prefill_tokens": 2048, "prefill_context": 3000}
    first = json.loads(s.cm.step(json.dumps(plan), json.dumps(st)))["tpot"]
    assert half > first and half < whole
    # Fully cached, one token is still computed.
    one = json.loads(s.cm.step(json.dumps(plan), json.dumps(
        {"contexts": [1.0], "prefill_tokens": 1, "prefill_context": 5999})))["tpot"]  # fmt: skip
    assert tail == pytest.approx(one)


def _with(tmp_path: Path, src: Path, cache: dict[str, object] | None, name: str) -> Path:
    text = src.read_text(encoding="utf-8").split("# Prefix reuse")[0]
    text = "\n".join(line for line in text.splitlines() if not line.startswith("prefix_cache"))
    if cache is not None:
        text += "\nprefix_cache: " + json.dumps(cache) + "\n"
    p = tmp_path / f"{name}.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_a_zero_hit_rate_changes_nothing(tmp_path: Path) -> None:
    none = _with(tmp_path, CODE, None, "none")
    zero = _with(tmp_path, CODE, {"hit_rate": 0.0}, "zero")
    a = disagg.Sizer(LLAMA8, H100, none, ttft_target_s=2.0, tpot_target_s=0.05).run()
    b = disagg.Sizer(LLAMA8, H100, zero, ttft_target_s=2.0, tpot_target_s=0.05).run()
    for k in ("colocated", "disaggregated"):
        assert a[k]["requests_per_s"] == pytest.approx(b[k]["requests_per_s"], rel=1e-12)


def test_prefill_scales_with_the_hit_rate(tmp_path: Path) -> None:
    rates, means = [], []
    for h in (0.0, 0.25, 0.5, 0.75):
        w = _with(tmp_path, CODE, {"hit_rate": h}, f"h{h}")
        s = disagg.Sizer(LLAMA8, H100, w, ttft_target_s=2.0, tpot_target_s=0.05)
        pool = s.prefill_pool(1, 1)
        assert pool is not None
        means.append(s.prefill_moments(1)[0])
        lay = s.colocated(1)
        assert lay is not None
        rates.append(lay.requests_per_s)
    assert means == sorted(means, reverse=True) and rates == sorted(rates)
    # Prefill is mostly linear in the suffix here: three quarters cached is several times faster.
    assert means[0] / means[3] > 2.5


def test_more_free_kv_keeps_more_prefixes() -> None:
    """The same plan with FP8 KV holds about twice the tokens, so its cache serves more."""
    got = {}
    for kv in ("bf16", "fp8"):
        s = disagg.Sizer(LLAMA8, H100, AGENT, ttft_target_s=2.0, tpot_target_s=0.05,
                         formats={"weight_format": "bf16", "kv_format": kv})  # fmt: skip
        lay = s.colocated(1)
        assert lay is not None
        cap, sec = s.cache[("colocated", 1, lay.pools["colocated"].batch or 0)]
        got[kv] = (cap, s.hit_share(sec))
    assert got["fp8"][0] > 1.8 * got["bf16"][0]
    assert got["fp8"][1] > got["bf16"][1]


def test_the_simulator_starts_after_the_cached_prefix() -> None:
    s = disagg.Sizer(LLAMA8, H100, CODE, ttft_target_s=2.0, tpot_target_s=0.05)
    got = s.decode_plan(1, 8)
    assert got is not None
    pj = json.dumps(got[1])
    step = simulate.cached(s.cm.step_time)

    def run(fn: Any) -> simulate.SimResult:
        reqs = [simulate.Req(i * 0.5, 8000, 16) for i in range(20)]
        inst = simulate.Instance("colocated", pj, 8, 2048, prefix=fn)
        out = simulate.simulate(step, [inst], reqs)
        assert all(r.cached == (0 if fn is None else 6000) for r in reqs)
        return out

    assert run(lambda n: 6000).ttft["mean"] < 0.5 * run(None).ttft["mean"]


def test_a_block_cache_replay_matches_the_curve() -> None:
    """One instance replaying a session trace with an LRU block cache serves exactly what the
    stack distances say, and about what the curve predicts at its size. Requests are spaced so
    each finishes before the next arrives: the replay inserts a prompt's blocks when its
    prefill ends, so under load a session's next turn can arrive before its last turn is
    cached, and it misses as it would on an engine."""
    reqs = _sessions(500, seed=3)
    c = prefix.curve_from_trace(reqs)
    pc = prefix.PrefixCache.from_workload({"prefix_cache": c})
    assert pc is not None
    s = disagg.Sizer(LLAMA8, H100, CODE, ttft_target_s=2.0, tpot_target_s=0.05)
    got = s.decode_plan(1, 8)
    assert got is not None
    span = (reqs[-1]["timestamp"] - reqs[0]["timestamp"]) / 1e3
    rate = sum(int(r["input_length"]) for r in reqs) / span
    for blocks in (30, 300):
        sim = [simulate.Req(5.0 * i, int(r["input_length"]), 4, blocks=tuple(r["hash_ids"]))
               for i, r in enumerate(reqs)]  # fmt: skip
        inst = simulate.Instance("colocated", json.dumps(got[1]), 8, 2048,
                                 cache=simulate.BlockCache(blocks, 512))  # fmt: skip
        simulate.simulate(simulate.cached(s.cm.step_time), [inst], sim)
        replay = sum(r.cached for r in sim) / sum(r.prompt for r in sim)
        seconds = blocks * 512 / rate
        dist = prefix.stack_distances(r["hash_ids"] for r in reqs)
        served = sum(prefix.hit_tokens(d, int(r["input_length"]), 512, blocks)
                     for d, r in zip(dist, reqs, strict=True))  # fmt: skip
        exact = served / sum(r.prompt for r in sim)
        assert replay == pytest.approx(exact, abs=1e-12)
        # And the curve, read at that size (interpolated between measured sizes) by each
        # prompt's rank in length, predicts it.
        ranked = sorted(range(len(sim)), key=lambda i: sim[i].prompt)
        rank = {i: pos / len(sim) for pos, i in enumerate(ranked)}
        predicted = sum(prefix.cached_tokens(r.prompt, pc.share(rank[i], seconds))
                        for i, r in enumerate(sim)) / sum(r.prompt for r in sim)  # fmt: skip
        assert predicted == pytest.approx(replay, abs=0.05)


def test_the_all_miss_rate_bounds_what_a_plan_holds_without_hits(tmp_path: Path) -> None:
    """#364: a cached pool records the most it keeps up with when nothing hits. It is the same
    whatever the hit rate, the plain-prefill saturation rate, and a plan above it is flagged."""
    got = {}
    for h in (0.0, 0.5, 0.8):
        w = _with(tmp_path, CODE, {"hit_rate": h}, f"m{h}")
        s = disagg.Sizer(LLAMA8, H100, w, ttft_target_s=2.0, tpot_target_s=0.05)
        pre, lay = s.prefill_pool(1, 1), s.colocated(1)
        assert pre is not None and lay is not None
        got[h] = (pre, lay.pools["colocated"])
        if h == 0.0:
            assert pre.all_miss_rate == pytest.approx(1 / s.prefill_moments(1)[0], rel=1e-12)
    for h, (pre, col) in got.items():
        for p, base in ((pre, got[0.0][0]), (col, got[0.0][1])):
            assert p.all_miss_rate == pytest.approx(base.all_miss_rate, rel=1e-6)
            flagged = "relies on hits" in p.detail
            assert flagged == (p.rate > (p.all_miss_rate or 0)), (h, p.detail)
    # No hits: the latency target binds below saturation. Most of each prompt cached: the
    # plan's rate is above what the instance keeps up with if the cache stops hitting.
    assert all(p.rate < (p.all_miss_rate or 0) for p in got[0.0])
    assert all(p.rate > (p.all_miss_rate or 0) for p in got[0.8])
    plain = disagg.Sizer(LLAMA8, H100, CODE, ttft_target_s=2.0, tpot_target_s=0.05,
                         prefix_cache=False)  # fmt: skip
    assert (pool := plain.prefill_pool(1, 1)) is not None and pool.all_miss_rate is None


def _session_trace(n: int, seed: int) -> list[dict[str, Any]]:
    """Sessions whose turns extend their own prefix, sharing a few system prompts, with
    overlapping requests and think gaps."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    sessions: list[dict[str, Any]] = []
    nxt, t = 100, 0.0
    for _ in range(n):
        t += rng.expovariate(2.0)
        if not sessions or rng.random() < 0.3:
            sessions.append({"blocks": [rng.randrange(3)], "turn": 0, "free_at": t})
        s = rng.choice(sessions)
        start = max(t, s["free_at"] + rng.expovariate(1.0))
        grow = [nxt + i for i in range(rng.randrange(1, 4))]
        nxt += len(grow)
        s["blocks"] = s["blocks"] + grow
        done = start + rng.uniform(0.1, 2.0)
        out.append({"start_s": start, "complete_s": done, "turn": s["turn"],
                    "blocks": list(s["blocks"])})  # fmt: skip
        s["turn"] += 1
        s["free_at"] = done
    return out


def _brute_free_list(reqs: list[dict[str, Any]], capacity: int, wait: float, *,
                     take: bool = False) -> list[int]:  # fmt: skip
    """Cached leading blocks per request in an LRU of ``capacity`` freed blocks, evicting its
    least recently freed; a block in use stays in it (``take``: leaves it, as an engine's
    free list does)."""
    ev = []
    for i, r in enumerate(reqs):
        shift = (r["turn"] + 1) * wait
        ev += [(r["start_s"] + shift, 0, i), (r["complete_s"] + shift, 1, i)]
    free: OrderedDict[int, None] = OrderedDict()
    held: dict[int, int] = {}
    got = [0] * len(reqs)
    for _, kind, i in sorted(ev):
        b = reqs[i]["blocks"]
        if kind == 0:
            k = 0
            while k < len(b) and (b[k] in free or held.get(b[k])):
                k += 1
            got[i] = k
            for h in b:
                if take:
                    free.pop(h, None)
                held[h] = held.get(h, 0) + 1
        else:
            for h in reversed(b):
                held[h] -= 1
                if not held[h]:
                    del held[h]
                    free.pop(h, None)
                    free[h] = None
                    if len(free) > capacity:
                        free.popitem(last=False)
    return got


@pytest.mark.parametrize("wait", [0.0, 0.7])
def test_session_distances_give_an_engine_free_lists_hits(wait: float) -> None:
    """#364: one pass gives the cached prefix at every free-list size, with each turn's wait
    carried into every later turn of its session."""
    reqs = _session_trace(300, seed=3)
    dist = prefix.session_distances(reqs, wait)
    for c in (1, 3, 8, 20, 60, 10**6):
        want = _brute_free_list(reqs, c, wait)
        got = [prefix.hit_tokens(d, 10**6, 1, c) for d in dist]
        assert got == want, c
        # An engine's free list, which in-use blocks leave, serves at least as much.
        engine = _brute_free_list(reqs, c, wait, take=True)
        assert sum(engine) >= sum(got), c


def test_waiting_costs_a_small_cache_its_session_hits() -> None:
    reqs = _session_trace(400, seed=4)
    hits = []
    for w in (0.0, 1.0, 4.0):
        dist = prefix.session_distances(reqs, w)
        hits.append(sum(prefix.hit_tokens(d, 10**6, 1, 10) for d in dist))
    assert hits[0] > hits[1] > hits[2]


def _delayed(cut: float) -> dict[str, object]:
    """A two-size session curve whose hits fall by ``cut`` of themselves per second waited."""
    sizes, base = [1.0, 64.0], [[0.3] * 4, [0.6] * 4]
    delays = [0.5, 1.0, 2.0]
    grids = [[[round(max(0.0, v * (1 - cut * d)), 6) for v in row] for row in base]
             for d in delays]  # fmt: skip
    return {"block_tokens": 512, "cache_s": sizes, "hit": base, "sessions": True,
            "delay_s": delays, "hit_delayed": grids}  # fmt: skip


def test_a_pools_own_wait_costs_it_hits(tmp_path: Path) -> None:
    """#364: with a curve measured with sessions, each pool's hit rate is read at the wait its
    own queue gives. Hits that fall with waiting lower the rate; the wait recorded is the one
    the pool's rate gives (the TTFT slack for a prefill pool)."""
    flat = _with(tmp_path, CODE, _delayed(0.0), "flat")
    steep = _with(tmp_path, CODE, _delayed(0.4), "steep")
    got = {}
    for name, path in (("flat", flat), ("steep", steep)):
        s = disagg.Sizer(LLAMA8, H100, path, ttft_target_s=2.0, tpot_target_s=0.05)
        pre, lay = s.prefill_pool(1, 1), s.colocated(1)
        assert pre is not None and lay is not None
        got[name] = (s, pre, lay.pools["colocated"])
    s, pre, col = got["steep"]
    w = s.waits[("prefill", 1, 0)]
    es = s.prefill_moments(1)[0]
    assert w > 0 and w == pytest.approx(s.ttft_budget - es - s.restore_mean(1), abs=2e-3)
    assert col.wait_s is not None and col.wait_s > 0
    assert s.waits[("colocated", 1, col.batch or 0)] == pytest.approx(col.wait_s, abs=2e-3)
    # The same curve with no loss to waiting plans as before; a steep loss plans less.
    assert pre.rate < got["flat"][1].rate and col.rate < got["flat"][2].rate
    assert "ms wait" in pre.detail
