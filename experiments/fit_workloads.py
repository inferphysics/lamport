"""Write ``workloads/*.yaml`` (workload-v1) from the pinned public traces in ``data/traces``.

Each length distribution is the trace's own: 1,024 equal-count strata of its sorted lengths,
each written as its mean, so the mean length is the trace's to rounding. (A lognormal through
the median and p99 got the tool-and-agent trace's mean output 2.1x low.)
Concurrency is a planning input the operator sets, not a trace property; 64 is used. Traces
with prefix blocks (Mooncake's ``hash_ids``) also get a ``prefix_cache`` curve: per prompt-length
bin, the share of prompt tokens an LRU block cache serves at each size (``lamport.prefix``,
decision 0019).

``--eviction``, ``--watermark`` and ``--block-tokens`` fit the curve for another engine's cache
(decision 0024) and write to ``--out`` instead, so the shipped workloads stay LRU at 512 tokens.
A block must be a multiple of the trace's 512-token hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from lamport import eviction, prefix

ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "data" / "traces"
OUT = ROOT / "workloads"

AZURE_REV = "Azure/AzurePublicDataset@77ed9f007086c68a9780a2091a1259523fef508d"
MOONCAKE_REV = "kvcache-ai/Mooncake@2e4f2c8fbf63d78d2f9594e59e4504b3d5f488af"
BURSTGPT_REV = "HPMLL/BurstGPT@d895a53bb7b8ec137d0d2fe203b335835a78c10a"
BURSTGPT_V2_REV = "HPMLL/BurstGPT@v2.0"


def _lengths(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if path.suffix == ".csv":
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return (
            np.array([int(r["ContextTokens"]) for r in rows]),
            np.array([int(r["GeneratedTokens"]) for r in rows]),
        )
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return (
        np.array([r["input_length"] for r in recs]),
        np.array([r["output_length"] for r in recs]),
    )


def _burstgpt_lengths(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """BurstGPT rows: Timestamp,Model,Request tokens,Response tokens,Total tokens,Log Type.

    Failed exchanges (a zero response) are dropped, matching the released
    ``BurstGPT_without_fails_1.csv`` row set.
    """
    with path.open(encoding="utf-8") as f:
        rows = [
            (int(r["Request tokens"]), int(r["Response tokens"]))
            for r in csv.DictReader(f)
            if int(r["Response tokens"]) > 0
        ]
    return np.array([p for p, _ in rows]), np.array([o for _, o in rows])


WORKLOADS = [
    ("azure-conv-2023", "AzureLLMInferenceTrace_conv.csv", AZURE_REV,
     "Azure LLM inference, conversation (2023)", _lengths),
    ("azure-code-2023", "AzureLLMInferenceTrace_code.csv", AZURE_REV,
     "Azure LLM inference, coding (2023)", _lengths),
    ("mooncake-conversation", "mooncake_conversation_trace.jsonl", MOONCAKE_REV,
     "Mooncake (Kimi) conversation trace, FAST'25", _lengths),
    ("mooncake-toolagent", "mooncake_toolagent_trace.jsonl", MOONCAKE_REV,
     "Mooncake (Kimi) tool and agent trace, FAST'25", _lengths),
    ("burstgpt-1", "BurstGPT_1.csv", BURSTGPT_REV,
     "BurstGPT, ChatGPT and GPT-4 (first two months)", _burstgpt_lengths),
    ("burstgpt-2", "BurstGPT_2.csv", BURSTGPT_V2_REV,
     "BurstGPT, ChatGPT and GPT-4 (second two months)", _burstgpt_lengths),
]  # fmt: skip


STRATA = 1024


def _dist(x: np.ndarray) -> str:
    """The trace's lengths as ``STRATA`` equal-count strata of the sorted lengths, each its
    mean: derived statistics, not the trace's rows, with the trace's mean to rounding."""
    x = np.sort(x[x > 0]).astype(np.float64)
    edges = np.linspace(0, len(x), min(STRATA, len(x)) + 1).round().astype(int)
    means = [max(1, round(float(x[a:b].mean()))) for a, b in itertools.pairwise(edges) if b > a]
    return f"{{samples: {json.dumps(means, separators=(',', ':'))}}}"


def _prefix_cache(path: Path, source: str, args: argparse.Namespace) -> str:
    """The ``prefix_cache`` block of a trace with ``hash_ids``, or "" for one without."""
    if path.suffix != ".jsonl":
        return ""
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    wm = None if args.watermark is None else tuple(args.watermark)
    c = prefix.curve_from_trace(recs, source=source, block_tokens=args.block_tokens,
                                eviction=args.eviction, watermark=wm)  # fmt: skip
    rows = "".join(f"    - {json.dumps(r)}\n" for r in c["hit"])
    extra = "".join(
        f"  {k}: {json.dumps(c[k])}\n" for k in ("eviction", "watermark", "adjusted") if k in c
    )
    if extra or args.block_tokens != 512:
        head = (
            "# Prefix reuse: per bin of 1/16 of the prompts in order of length, the share of its\n"
            f"# tokens a cache of {args.block_tokens}-token blocks serves under the eviction\n"
            "# below, at cache sizes in seconds of the trace's prompt-token traffic\n"
            "# (lamport.prefix, decisions 0019 and 0024).\n"
        )
    else:
        head = (
            "# Prefix reuse: per bin of 1/16 of the prompts in order of length, the share of its\n"
            "# tokens an LRU cache of 512-token blocks serves, at cache sizes in seconds of the\n"
            "# trace's prompt-token traffic (lamport.prefix, decision 0019).\n"
        )
    return (
        head + "prefix_cache:\n"
        f'  source: "{c["source"]}"\n'
        f"  block_tokens: {c['block_tokens']}\n"
        f"{extra}"
        f"  cache_s: {json.dumps(c['cache_s'])}\n"
        f"  hit:\n{rows}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--eviction", choices=eviction.POLICIES, default="lru")
    ap.add_argument("--watermark", type=float, nargs=2, metavar=("TRIGGER", "RATIO"))
    ap.add_argument("--block-tokens", type=int, default=512)
    ap.add_argument("--out", type=Path, help="directory to write to (required off the defaults)")
    args = ap.parse_args()
    default = args.eviction == "lru" and args.watermark is None and args.block_tokens == 512
    if not default and args.out is None:
        ap.error("--out is required with --eviction, --watermark or --block-tokens, so the "
                 "shipped workloads stay LRU at 512 tokens")  # fmt: skip
    out = args.out or OUT
    out.mkdir(parents=True, exist_ok=True)
    policy = "LRU" if args.eviction == "lru" else args.eviction.upper()
    if args.watermark is not None:
        policy += f" {args.watermark[0]:g}/{args.watermark[1]:g} watermark"
    if args.block_tokens != 512:
        policy += f", {args.block_tokens}-token blocks"
    for name, file, rev, what, reader in WORKLOADS:
        path = TRACES / file
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        prompt, output = reader(path)
        text = (
            "# Generated by experiments/fit_workloads.py; lengths are the trace's own, as\n"
            "# 1,024 equal-count strata each written as its mean. Concurrency is a planning\n"
            "# choice, not a trace property.\n"
            "schema: workload-v1\n"
            f'description: "{what}: {len(prompt)} requests"\n'
            f'source: "{rev} {file} (sha256 {sha[:16]})"\n'
            "concurrency: 64\n"
            f"prompt_tokens: {_dist(prompt)}\n"
            f"output_tokens: {_dist(output)}\n"
        ) + _prefix_cache(path, f"{rev} {file} (sha256 {sha[:16]}), {policy} replay", args)
        (out / f"{name}.yaml").write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {out / name}.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
