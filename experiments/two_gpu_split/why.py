"""Where does TP2 lose its time? Added after seeing the results, so it explains and doesn't test.

    python experiments/two_gpu_split/why.py RESULTS_DIR [OUT.json]

vLLM counts its steps and the prompt tokens it computed. With 128 users and 256 output tokens, only
the prompt length changes between four of the points. This prints, for each setup, the prompt
tokens one server reads per step and the time between two tokens of one answer, as the client saw
it. At one prompt length each GPU reads the same amount of KV cache per output token in TP2 and in
DP2, so the gap between their times comes from reading prompts, joining the two halves of every
layer, and fixed costs per step. The counters can't separate those three.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROMPTS = (64, 256, 1024, 2048)
SETUPS = {"tp2": 1, "tp2-direct": 1, "dp2": 2, "pp2": 1}  # servers that share the users


def total(engine: dict[str, float], name: str) -> float:
    return sum(v for k, v in engine.items() if name in k)


def one(doc: dict[str, Any]) -> dict[str, float]:
    steps = total(doc["engine"], "iteration_tokens_total_count")
    read = total(doc["engine"], 'source="local_compute"')
    return {
        "prompt_tokens_per_step": read / steps,
        "ms_per_token": 1e3 * doc["summary"]["tpot_s"]["mean"],
        "output_tok_s": doc["summary"]["output_tok_s"],
    }


def main(root: Path, out: Path | None) -> None:
    rows: list[dict[str, Any]] = []
    for block in range(4):
        for setup in SETUPS:
            for prompt in PROMPTS:
                path = root / f"block{block}/{setup}-p{prompt}-o256-c128.json"
                if path.exists():
                    doc = json.loads(path.read_text("utf-8"))
                    rows.append({"block": block, "setup": setup, "prompt": prompt, **one(doc)})

    print("| prompt | setup | prompt tokens per step | ms between tokens | blocks |")
    print("|---|---|---|---|---|")
    for prompt in PROMPTS:
        for setup in SETUPS:
            at = [r for r in rows if (r["setup"], r["prompt"]) == (setup, prompt)]
            if at:
                read = statistics.mean(r["prompt_tokens_per_step"] for r in at)
                wait = statistics.mean(r["ms_per_token"] for r in at)
                print(f"| {prompt} | {setup} | {read:.0f} | {wait:.1f} | {len(at)} |")

    gaps: list[dict[str, float]] = []
    print("\n| prompt | ms between tokens, TP2 minus DP2, per block | mean |")
    print("|---|---|---|")
    for prompt in PROMPTS:
        at = {(r["setup"], r["block"]): r["ms_per_token"] for r in rows if r["prompt"] == prompt}
        each = [at["tp2", b] - at["dp2", b] for b in range(4) if ("tp2", b) in at]
        gaps.append({"prompt": prompt, "tp2_minus_dp2_ms": round(statistics.mean(each), 2)})
        blocks = " ".join(f"{x:+.1f}" for x in each)
        print(f"| {prompt} | {blocks} | {statistics.mean(each):+.1f} |")
    if out:
        out.write_text(json.dumps({"rows": rows, "gaps": gaps}, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if sys.argv[2:] else None)
