"""Audit both comparisons from raw requests on a CPU. Run inside this experiment."""

from __future__ import annotations

import json
from pathlib import Path

from capture import checked_mean, match
from lamport import bench, serve

SCORE = (8, 192, 64, 256, 40608)


def fields(launch: dict) -> dict:
    return {k: launch[k] for k in ("args", "env", "replicas")}


def replay(run: dict, launch: dict, *, reverse: bool) -> dict:
    c, isl, osl, _, _ = SCORE
    serve.validate(launch)
    if not launch["realisable"] or launch["devices_per_replica"] != 1 or launch["replicas"] != 1:
        raise ValueError("Expected one single-device replica")
    base = bench.baseline_launch(launch)
    if (
        launch["args"].count("--max-num-seqs") != 1
        or int(launch["args"][launch["args"].index("--max-num-seqs") + 1]) != c
    ):
        raise ValueError("Wrong scheduler limit")
    if base["args"] != [
        "--tensor-parallel-size",
        "1",
        "--max-model-len",
        "512",
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
    ]:
        raise ValueError("Unexpected baseline")
    match(run["requests_from"], {"prompt_tokens": isl, "output_tokens": osl})
    a, b = run["baseline"], run["plan"]
    default, planned = (b, a) if reverse else (a, b)
    for result, expected in ((default, base), (planned, launch)):
        checked_mean(result, SCORE)
        match(result["launch"], fields(expected), "launch")
    # bench.ab forwards --seed to the requests but calls compare() with its default seed.
    comparison = bench.compare(a, b)
    if comparison["warnings"]:
        raise ValueError(comparison["warnings"])
    match(run["comparison"], comparison, "comparison")
    return bench.compare(default, planned) if reverse else comparison


def main() -> None:
    launch = serve.load("plan.vllm.json")
    for filename, reverse in (("ab.json", False), ("reverse.json", True)):
        raw = json.loads(Path(filename).read_text(encoding="utf-8"))
        cmp = replay(raw, launch, reverse=reverse)
        print(f"{filename}, normalized to plan / default")
        print(bench.report(cmp))
        first, second = raw["baseline"], raw["plan"]
        default, planned = (second, first) if reverse else (first, second)
        for label, arm in (("default", default), ("plan", planned)):
            stats = arm["summary"]
            print(
                f"  {label}: {stats['duration_s']:.4f} s, "
                f"{stats['output_tok_s']:.4f} output tokens/s"
            )
        seed = SCORE[-1]
        check = bench.compare(default, planned, seed=seed)
        lo, hi = check["metrics"]["output_tok_s"]["ci95"]
        print(f"  throughput ratio CI with resampling seed {seed}: [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
