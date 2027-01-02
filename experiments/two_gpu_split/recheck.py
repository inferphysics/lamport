"""Check the results a second way, without analysis.py. Added after the study.

    python collect.py unpack data RESULTS_DIR
    python recheck.py RESULTS_DIR

It recomputes every speed from the raw request times, checks that all setups of a block got the same
requests, reads vLLM's own counters for cache reuse and preemptions, and searches the server logs
for KV blocks that expired. It also measures the ratios over a shorter window: after the first
quarter of the requests has started and before the last one starts, when every user is busy. That
leaves out the slow start and the tail, and it wasn't in the protocol.
"""

from __future__ import annotations

import collections
import gzip
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
POINTS = [(1024, 32), (1024, 64), (1024, 96), (1024, 128), (64, 128), (256, 128), (2048, 128),
          (0, 128)]  # fmt: skip
Runs = dict[tuple[int, str, int, int], dict[str, Any]]


def load(root: Path) -> Runs:
    runs: Runs = {}
    for path in root.glob("block[0-3]/*.json"):
        m = re.fullmatch(r"(.+)-p(\d+)-o\d+-c(\d+)", path.stem)
        if m:
            key = (int(path.parent.name[5:]), m[1], int(m[2]), int(m[3]))
            runs[key] = json.loads(path.read_text("utf-8"))
    return runs


def whole(run: dict[str, Any]) -> float:
    good = [r for r in run["records"] if not r["error"]]
    start = min(r["start_s"] for r in run["records"])
    tokens = sum(r["generated"] for r in good)
    return float(tokens / (max(r["end_s"] for r in good) - start))


def busy(run: dict[str, Any]) -> float:
    good = [r for r in run["records"] if r["first_s"] is not None]
    starts = sorted(r["start_s"] for r in good)
    lo = max(starts[len(starts) // 4], starts[min(run["concurrency"], len(starts) - 1)])
    hi, tokens = starts[-1], 0.0
    for r in good:  # an answer's tokens are spread evenly between its first and its last
        inside = max(0.0, min(hi, r["end_s"]) - max(lo, r["first_s"]))
        tokens += r["generated"] * inside / max(r["end_s"] - r["first_s"], 1e-9)
    return float(tokens / (hi - lo))


def counter(run: dict[str, Any], *parts: str) -> float:
    return float(sum(v for k, v in run["engine"].items() if all(p in k for p in parts)))


def main(root: Path) -> None:
    runs = load(root)
    off = max(abs(whole(r) / r["summary"]["output_tok_s"] - 1) for r in runs.values())
    print(f"{len(runs)} runs; largest gap between recomputed and reported speed: {off:.4%}")
    wrong = sum(x["generated"] != x["output_tokens"] for r in runs.values() for x in r["records"])
    print(f"requests with a wrong number of output tokens: {wrong}")
    sent = collections.defaultdict(set)
    for (block, _, prompt, users), r in runs.items():
        lengths = tuple(sorted((x["prompt_tokens"], x["output_tokens"]) for x in r["records"]))
        sent[block, prompt, users].add((r["seed"], lengths))
    print("points where setups got different requests:", sum(len(v) > 1 for v in sent.values()))
    source = "prompt_tokens_by_source_total"
    reused = max(counter(r, source, "local_cache_hit") / counter(r, source) for r in runs.values())
    print(f"largest share of prompt tokens from a server's own cache: {reused:.2%}")
    paused: dict[str, list[int]] = collections.defaultdict(list)
    for (_, setup, prompt, users), r in sorted(runs.items()):
        if n := counter(r, "num_preemptions_total"):
            paused[f"{setup} {prompt}/{users}"].append(int(n))
    print("preemptions, per block:", dict(paused))
    expired = {}
    for path in sorted((HERE / "data/logs").glob("*.log.gz")):
        n = gzip.decompress(path.read_bytes()).count(b"Potentially invalid KV blocks")
        if n:
            expired[path.name] = n
    print("requests whose KV may have expired before it was read:", expired)

    print("\n| prompt | users | setup | whole run | every user busy | busy, per block |")
    print("|---|---|---|---|---|---|")
    for prompt, users in POINTS:
        for setup in ("dp2", "pp2", "pd-direct"):
            row = []
            for speed in (whole, busy):
                each = [speed(runs[b, setup, prompt, users]) / speed(runs[b, "tp2", prompt, users])
                        for b in range(4)]  # fmt: skip
                row.append((math.exp(sum(map(math.log, each)) / 4), each))
            blocks = " ".join(f"{x:.3f}" for x in row[1][1])
            print(f"| {prompt or 'mix'} | {users} | {setup} | {row[0][0]:.3f} | {row[1][0]:.3f} | "
                  f"{blocks} |")  # fmt: skip


if __name__ == "__main__":
    main(Path(sys.argv[1]))
