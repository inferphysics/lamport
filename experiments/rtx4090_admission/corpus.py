"""Build the public-format corpus from unmodified Lamport records."""

import json
import re
from datetime import datetime
from pathlib import Path

from closed_loop import HERE
from design import MODEL, training
from lamport import bench
from server import DEFAULT, check

MACHINE = "rtx4090-admission"
SOURCE = "https://github.com/strongkeep-debug/lamport/blob/"


def check_counts(audit, n, p, o):
    delta = audit["delta"]
    check(delta["request_success"] == n and delta["generation_tokens"] == o, "engine totals")
    check(audit["input_offered"] == p and delta["prompt_tokens"] >= 0, "prompt counts")
    check(delta["num_preemptions"] >= 0 and delta["prefix_cache_hits"] >= 0, "counters")


def check_bench(row, shape, args):
    result = row["bench"]
    p, o, c, n, seed = shape
    check(result["model"] == MODEL and result["schema"] == "bench-result-v1", "model")
    check(result["launch"] == {"args": args, "env": {}, "replicas": 1}, "arm")
    check(result["concurrency"] == result["warmup"] == c and result["seed"] == seed, "workload")
    check(
        len(result["urls"]) == 1 and re.fullmatch(r"http://127\.0\.0\.1:\d+", result["urls"][0]),
        "local URL",
    )
    records = [bench.Record(**r) for r in result["records"]]
    check(
        len(records) == n - c
        and all(
            r.ok
            and r.generated == r.output_tokens == o
            and r.prompt_tokens == p
            and 0 <= r.start_s <= r.first_s <= r.end_s
            for r in records
        ),
        "records",
    )
    check(bench.summarise(records) == result["summary"], "bench summary")
    check(
        datetime.fromisoformat(row["finish"]) >= datetime.fromisoformat(row["start"]), "timestamps"
    )
    check_counts(row["audit"], n, n * p, n * o)
    return result


def corpus(lines, revision):
    check(re.fullmatch("[a-f0-9]{40}", revision), "raw revision")
    points = []
    for i, (row, shape) in enumerate(zip(lines, training(), strict=True), 1):
        result = check_bench(row, shape, DEFAULT)
        p, o, c, _, seed = shape
        url = f"{SOURCE}{revision}/experiments/rtx4090_admission/training.jsonl#L{i}"
        points.append(
            {
                "id": f"admission-{seed}",
                "source": {
                    "kind": "open-benchmark",
                    "date": row["start"][:10],
                    "evidence": "raw-file",
                    "url": url,
                },
                "engine": "vllm",
                "engine_version": "0.36.0",
                "model": "qwen3-0.6b-base",
                "machine": MACHINE,
                "metric": "tpot",
                "statistic": "mean",
                "unit": "s",
                "value": result["summary"]["tpot_s"]["mean"],
                "tp": 1,
                "dp": 1,
                "pp": 1,
                "weight_format": "bf16",
                "kv_format": "bf16",
                "concurrency": c,
                "isl": p,
                "osl": o,
                "single_batch": False,
            }
        )
    return {"points": points}


def load_lines(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("revision", help="commit containing raw training data")
    args = parser.parse_args()
    print(
        json.dumps(
            corpus(load_lines(HERE / "training.jsonl"), args.revision), indent=2, allow_nan=False
        )
    )
