"""A prefix cache across tiers (#337): the KV tier first, then a lower tier from the machine
file whose hits wait for their KV to be read back."""

from __future__ import annotations

import json
import random
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pytest
from lamport import disagg, prefix, simulate
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100 = ROOT / "machines" / "h100x8-nvlink.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
AGENT = ROOT / "workloads" / "mooncake-toolagent.yaml"
CODE = ROOT / "workloads" / "azure-code-2023.yaml"


def _sizer(tier: str | None, workload: Path = AGENT, machine: Path = H100) -> disagg.Sizer:
    return disagg.Sizer(LLAMA8, machine, workload, ttft_target_s=2.0, tpot_target_s=0.05,
                        prefix_cache_tier=tier)  # fmt: skip


def test_a_lower_tier_holds_more_and_hits_more() -> None:
    fast, both = _sizer(None), _sizer("host")
    a, b = fast.colocated(1), both.colocated(1)
    assert a is not None and b is not None
    ka = ("colocated", 1, a.pools["colocated"].batch or 0)
    kb = ("colocated", 1, b.pools["colocated"].batch or 0)
    ta, tb = fast.tiers[ka], both.tiers[kb]
    assert ta.slow == 0 and tb.slow > 5 * tb.fast  # 250 GB of host memory per GPU against HBM
    assert both.hit_share(both.cache[kb][1]) > fast.hit_share(fast.cache[ka][1])
    # Reading over PCIe costs far less than recomputing, so the rate rises.
    assert b.requests_per_s > a.requests_per_s
    assert "in host, mean restore" in b.pools["colocated"].detail


def test_the_kv_tier_keeps_what_a_cache_of_its_size_would() -> None:
    """LRU is a stack: the hits beyond a KV-tier-sized cache are the lower tier's, and each is
    read back at the tier's path rate."""
    s = _sizer("host")
    got = s.prefill_plan(1)
    assert got is not None
    tiers = s.cache_capacity(got[1], {"contexts": [float(s.len.prompt_mean)]})
    assert tiers.read_bytes_per_s == pytest.approx(50e9)  # the H100 file's PCIe path
    assert s.prefix is not None
    sec = 20.0
    fast_s = sec * tiers.fast / (tiers.fast + tiers.slow)
    waits = s.restore_s(tiers, sec)
    q = len(s.len.prompts)
    for i, x in enumerate(s.len.prompts):
        u = (i + 0.5) / q
        slow = (prefix.cached_tokens(x, s.prefix.share(u, sec))
                - prefix.cached_tokens(x, s.prefix.share(u, fast_s)))  # fmt: skip
        assert waits[i] == pytest.approx(slow * tiers.bytes_per_token / 50e9)
    assert sum(waits) > 0
    # Without a lower tier nothing waits.
    none = disagg.CacheTiers(tiers.fast, 0.0, tiers.bytes_per_token, float("inf"))
    assert s.restore_s(none, sec) == [0.0] * q


def test_without_a_lower_tier_nothing_waits() -> None:
    s = _sizer(None)
    assert s.prefill_pool(1, 1) is not None
    assert s.restore_mean(1) == 0.0
    t = _sizer("host")
    assert t.prefill_pool(1, 1) is not None
    assert t.restore_mean(1) > 0.0


@pytest.mark.parametrize(("machine", "tier", "why"), [
    (H100, "nvme", "no tier 'nvme'"),
    (ROOT / "machines" / "tpu-v6e-8.yaml", "host", "doesn't hold KV"),
])  # fmt: skip
def test_a_tier_must_exist_and_hold_kv(machine: Path, tier: str, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        _sizer(tier, machine=machine)


def test_a_fixed_hit_rate_cant_split_across_tiers(tmp_path: Path) -> None:
    w = tmp_path / "w.yaml"
    w.write_text(CODE.read_text(encoding="utf-8") + "\nprefix_cache: {hit_rate: 0.5}\n",
                 encoding="utf-8")  # fmt: skip
    with pytest.raises(ValueError, match="measured prefix_cache curve"):
        _sizer("host", workload=w)


def test_a_plan_whose_kv_is_in_that_tier_adds_nothing() -> None:
    """Naming the plan's own KV tier adds no second tier: its cache is already counted."""
    s, t = _sizer(None), _sizer("hbm")
    a, b = s.colocated(1), t.colocated(1)
    assert a is not None and b is not None
    assert a.requests_per_s == b.requests_per_s
    key = ("colocated", 1, b.pools["colocated"].batch or 0)
    assert t.tiers[key].slow == 0


def _sessions(n: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    live: list[list[int]] = []
    out, nxt = [], 0
    for _ in range(n):
        if not live or rng.random() < 0.3:
            live.append([])
            if len(live) > 30:
                live.pop(0)
        s = rng.choice(live)
        for _ in range(rng.randint(1, 5)):
            s.append(nxt)
            nxt += 1
        out.append(list(s))
    return out


def _lru_hits(reqs: list[list[int]], capacity: int) -> list[int]:
    lru: OrderedDict[int, None] = OrderedDict()
    out = []
    for blocks in reqs:
        k = 0
        for b in blocks:
            if b not in lru:
                break
            k += 1
        out.append(k)
        for b in reversed(blocks):  # tail first: the head is the most recent
            lru.pop(b, None)
            lru[b] = None
        while len(lru) > capacity:
            lru.popitem(last=False)
    return out


@pytest.mark.parametrize(("fast", "total"), [(5, 40), (20, 60), (60, 60)])
def test_a_two_level_block_cache_is_one_lru_split_by_recency(fast: int, total: int) -> None:
    reqs = _sessions(400, seed=fast)
    c = simulate.BlockCache(total, 512, fast=fast)
    got = []
    for blocks in reqs:
        got.append(c.lookup(blocks))
        c.insert(blocks)
    assert [k for k, _ in got] == _lru_hits(reqs, total)
    # The KV tier serves exactly what a cache of its size alone would.
    assert [k - slow for k, slow in got] == _lru_hits(reqs, fast)


def test_the_simulator_waits_for_the_restore() -> None:
    s = _sizer(None, workload=CODE)
    got = s.decode_plan(1, 8)
    assert got is not None
    pj = json.dumps(got[1])
    step = simulate.cached(s.cm.step_time)

    def run(restore: Any) -> simulate.SimResult:
        reqs = [simulate.Req(i * 2.0, 8000, 4) for i in range(6)]
        inst = simulate.Instance("colocated", pj, 8, 2048, prefix=lambda n: 6000,
                                 restore=restore)  # fmt: skip
        return simulate.simulate(step, [inst], reqs)

    base, slow = run(None), run(lambda n: 0.25)
    assert slow.ttft["mean"] == pytest.approx(base.ttft["mean"] + 0.25, rel=1e-6)


def test_cli_tiers(capsys: pytest.CaptureFixture[str]) -> None:
    base = ["pd", "--model", str(LLAMA8), "--machine", str(H100), "--workload", str(AGENT),
            "--ttft-target-ms", "2000", "--tpot-target-ms", "50"]  # fmt: skip
    assert main([*base, "--decode-prefix-cache-tier", "ddr"]) == 2
    assert "needs --decode-machine" in capsys.readouterr().err
    graph = ROOT / "graphs" / "h100-a100-sn40l.yaml"
    g = [
        "pd",
        "--model",
        str(LLAMA8),
        "--deployment-graph",
        str(graph),
        "--workload",
        str(AGENT),
        "--ttft-target-ms",
        "2000",
        "--tpot-target-ms",
        "50",
        "--prefix-cache-tier",
        "host",
    ]
    assert main(g) == 2
    assert "sets it per pool" in capsys.readouterr().err
