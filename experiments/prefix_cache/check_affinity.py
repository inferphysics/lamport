"""Check decision 0019's cache assumption on the pinned Mooncake traces.

The sizers read the curve at an instance's free KV over the prompt tokens it serves, which
assumes a prefix-aware router splits sessions so that ``k`` instances of cache ``C`` serve what
one cache of ``k·C`` would. This replays the first requests of a trace through ``k`` simulated
colocated instances (Llama-3.1-8B on one H100 each, its plan's own free KV as an LRU block
cache, routed by least work after the prefix hit) and compares the share of prompt tokens
served with (a) one LRU cache of ``k·C`` over the same requests (exact, stack distances) and
(b) the workload's curve at ``k·C``, each request read at its rank in the trace's lengths.

    uv run python experiments/prefix_cache/check_affinity.py [requests]
"""

from __future__ import annotations

import bisect
import json
import sys
from pathlib import Path

from lamport import disagg, prefix, simulate

ROOT = Path(__file__).resolve().parents[2]
TRACES = ROOT / "data" / "traces"
MODEL, MACHINE = ROOT / "models" / "llama-3.1-8b", ROOT / "machines" / "h100x8-nvlink.yaml"


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    print(
        "| trace | instances | cache per instance (M tokens) | replay | one cache of k·C | curve |"
    )
    print("|---|---|---|---|---|---|")
    for name in ("toolagent", "conversation"):
        wl = ROOT / "workloads" / f"mooncake-{name}.yaml"
        recs = [json.loads(x) for x in (TRACES / f"mooncake_{name}_trace.jsonl")
                .read_text(encoding="utf-8").splitlines() if x]  # fmt: skip
        recs.sort(key=lambda r: r["timestamp"])
        full_span = (recs[-1]["timestamp"] - recs[0]["timestamp"]) / 1e3
        full_rate = sum(r["input_length"] for r in recs) / full_span
        full, recs = recs, recs[:n]
        s = disagg.Sizer(MODEL, MACHINE, wl, ttft_target_s=2.0, tpot_target_s=0.05)
        lay = s.colocated(1)
        assert lay is not None and s.prefix is not None
        pool = lay.pools["colocated"]
        assert pool.batch is not None
        plan = s.decode_plan(1, pool.batch)
        assert plan is not None
        cap, _ = s.cache[("colocated", 1, pool.batch)]
        blocks = int(cap // 512)
        dist = prefix.stack_distances(r["hash_ids"] for r in recs)
        # Each request's rank in length among the full trace's, as the curve's bins are.
        ordered = sorted(r["input_length"] for r in full)
        rank = [bisect.bisect_left(ordered, r["input_length"]) / len(ordered) for r in recs]
        total = sum(r["input_length"] for r in recs)
        span = (recs[-1]["timestamp"] - recs[0]["timestamp"]) / 1e3
        for k in (1, 2, 4, 8):
            # Slow the trace so each instance runs at half the rate it sustains (an LRU's
            # hits depend on the order of requests, not their spacing).
            scale = (len(recs) / span) / (k * 0.5 * pool.rate)
            reqs = [simulate.Req((r["timestamp"] - recs[0]["timestamp"]) / 1e3 * scale,
                                 r["input_length"], max(1, r["output_length"]),
                                 blocks=tuple(r["hash_ids"])) for r in recs]  # fmt: skip
            insts = [simulate.Instance("colocated", json.dumps(plan[1]), pool.batch, s.budget,
                                       cache=simulate.BlockCache(blocks, 512))
                     for _ in range(k)]  # fmt: skip
            simulate.simulate(simulate.cached(s.cm.step_time), insts, reqs)
            replay = sum(r.cached for r in reqs) / total
            one = sum(prefix.hit_tokens(d, r["input_length"], 512, k * blocks)
                      for d, r in zip(dist, recs, strict=True)) / total  # fmt: skip
            sec = k * blocks * 512 / full_rate
            curve = sum(prefix.cached_tokens(r["input_length"], s.prefix.share(rank[i], sec))
                        for i, r in enumerate(recs)) / total  # fmt: skip
            print(
                f"| {name} | {k} | {cap / 1e6:.2f} | {replay:.3f} | {one:.3f} | {curve:.3f} |",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
