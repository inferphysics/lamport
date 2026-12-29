"""How much engine cache settings move the prefix-cache hit share (issue #469, decision 0024).

On the pinned Mooncake traces, at each cache size of the shipped LRU curve, this replays:

- each eviction policy the engines offer (``lamport.eviction``), at 512-token blocks, against
  LRU: SGLang's ``lfu`` and ``slru`` (leaves only), LMCache's ARC, and LRU with LMCache's
  0.8/0.2 batch eviction;
- an **estimate** of what finer blocks (SGLang's 1-token pages, vLLM's 64-token blocks,
  LMCache's 256-token chunks) would add. The traces hash 512-token blocks, so a match can't be
  seen inside a block. The estimate counts one case: the first block a prompt misses has a
  cached sibling that ends an earlier prompt part way (a later turn whose prompt continues
  that one), and the finer cache then serves the earlier prompt's whole blocks. It assumes the
  continuation, which the hashes can't confirm: a prompt that only shares the earlier one's
  leading blocks would be counted too. ``+output`` also counts the earlier turn's output,
  which engines keep cached after decode, as a later turn's prompt would contain it.

It prints one row per size and writes the rows to ``block_policy.json`` beside it.

    uv run python experiments/prefix_cache/block_policy.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from lamport import eviction, prefix

ROOT = Path(__file__).resolve().parents[2]
TRACES = ROOT / "data" / "traces"
FILES = ("mooncake_conversation_trace.jsonl", "mooncake_toolagent_trace.jsonl")
B = 512
POLICIES: tuple[tuple[str, str, tuple[float, float] | None], ...] = (
    ("lfu", "lfu", None),
    ("slru", "slru", None),
    ("arc", "arc", None),
    ("lru 0.8/0.2", "lru", (0.8, 0.2)),
)
FINER = (1, 64, 256)


def _finer(reqs: list[dict[str, Any]], capacity: int) -> dict[str, int]:
    """Tokens the append-case estimate adds over 512-token blocks, in an LRU of ``capacity``."""
    cache = eviction.make("lru", capacity)
    children: dict[int | None, set[int]] = {}
    ends: dict[int, tuple[int, int]] = {}  # part block -> (prompt, output) it ends
    out = {**{str(b): 0 for b in FINER}, "out": 0}
    for r in reqs:
        bl, n = r["hash_ids"], int(r["input_length"])
        k = cache.match(bl)
        if k < len(bl):
            sib = [ends[c] for c in children.get(bl[k - 1] if k else None, ())
                   if c != bl[k] and c in ends and c in cache]  # fmt: skip
            if sib:
                end, gen = max(sib)
                room = n - 1 - k * B
                for b in FINER:
                    out[str(b)] += max(0, min(room, end // b * b - k * B))
                out["out"] += max(0, min(room, end + gen - k * B))
        cache.touch(bl[:k])
        cache.store(bl)
        parent = None
        for h in bl:
            children.setdefault(parent, set()).add(h)
            parent = h
        if n % B:
            ends[bl[-1]] = max(ends.get(bl[-1], (0, 0)), (n, int(r["output_length"])))
    return out


def main() -> int:
    results: dict[str, list[dict[str, Any]]] = {}
    for file in FILES:
        lines = (TRACES / file).read_text(encoding="utf-8").splitlines()
        reqs = sorted((json.loads(x) for x in lines if x), key=lambda r: r["timestamp"])
        prompts = [int(r["input_length"]) for r in reqs]
        blocks = [r["hash_ids"] for r in reqs]
        total = sum(prompts)
        rate = total / ((reqs[-1]["timestamp"] - reqs[0]["timestamp"]) / 1e3)
        dist = prefix.stack_distances(blocks)
        rows = []
        print(file)
        print("  cache_s    lru | " + "  ".join(f"{n:>11}" for n, _, _ in POLICIES)
              + " | " + "  ".join(f"{b:>5}" for b in FINER) + " +output")  # fmt: skip
        for s in prefix.curve_from_trace(reqs)["cache_s"]:
            cap = max(1, int(s * rate / B))
            lru = sum(prefix.hit_tokens(d, x, B, cap) for d, x in zip(dist, prompts, strict=True))
            row: dict[str, Any] = {"cache_s": s, "blocks": cap, "lru": lru / total}
            for name, policy, wm in POLICIES:
                hits = prefix.replay_hits(blocks, prompts, B, cap, eviction=policy, watermark=wm)
                row[name] = sum(hits) / total - row["lru"]
            row["finer"] = {k: v / total for k, v in _finer(reqs, cap).items()}
            rows.append(row)
            print(f"  {s:7.2f} {row['lru']:.4f} | "
                  + "  ".join(f"{row[n]:+11.4f}" for n, _, _ in POLICIES) + " | "
                  + "  ".join(f"{row['finer'][str(b)]:5.3f}" for b in FINER)
                  + f"   {row['finer']['out']:5.3f}", flush=True)  # fmt: skip
        results[file] = rows
    out = Path(__file__).with_name("block_policy.json")
    out.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
