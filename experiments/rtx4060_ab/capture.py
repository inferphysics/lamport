"""Measure training runs only. The challenge comparison uses the unmodified bench ab CLI."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import subprocess
import time
from itertools import product
from pathlib import Path
from typing import Any

from lamport import bench, serve

PORT = 23617
HOST = "127.0.0.1"
MODEL = "models/Qwen3-0.6B-Base"
URL = f"http://{HOST}:{PORT}"
EXTRA = [
    "--host",
    HOST,
    "--gpu-memory-utilization",
    "0.50",
    "--enforce-eager",
    "--attention-backend",
    "TRITON_ATTN",
]


def settings() -> list[tuple[int, int, int, int, int]]:
    grid = list(product((1, 2, 4, 12), (96, 224, 352)))
    random.Random(4060).shuffle(grid)
    return [(c, isl, 48, max(24, 8 * c), 6100 + i) for i, (c, isl) in enumerate(grid)]


def match(got: Any, want: Any, path: str = "object") -> None:
    """Allow last-place rounding differences in floats and require the full shape."""
    if isinstance(want, dict) and isinstance(got, dict) and got.keys() == want.keys():
        for key, value in want.items():
            match(got[key], value, f"{path}.{key}")
    elif isinstance(want, list) and isinstance(got, list) and len(got) == len(want):
        for i, (actual, expected) in enumerate(zip(got, want, strict=True)):
            match(actual, expected, f"{path}[{i}]")
    elif (
        isinstance(want, float)
        and isinstance(got, (float, int))
        and math.isclose(got, want, rel_tol=1e-10, abs_tol=1e-12)
    ):
        return
    elif got != want:
        raise ValueError(f"{path} differs from replay")


def checked_mean(r: dict[str, Any], config: tuple[int, int, int, int, int]) -> float:
    c, isl, osl, n, seed = config
    if (r["concurrency"], r["seed"], r["warmup"], r["model"]) != (c, seed, c, MODEL):
        raise ValueError("Unexpected workload")
    records = [bench.Record(**row) for row in r["records"]]
    if len(records) != n or any(
        not rec.ok
        or (rec.prompt_tokens, rec.output_tokens, rec.generated) != (isl, osl, osl)
        or rec.first_s is None
        or rec.end_s is None
        or not 0 <= rec.start_s < rec.first_s < rec.end_s
        for rec in records
    ):
        raise ValueError("Missing, incomplete or non-monotonic record")
    measured = bench.summarise(records)
    match(r["summary"], measured, "summary")
    return float(r["summary"]["tpot_s"]["mean"])


def check_port() -> None:
    with socket.socket() as sock:
        sock.settimeout(0.25)
        if sock.connect_ex((HOST, PORT)) == 0:
            raise RuntimeError(f"{URL} already occupied")


def collect(exe: str, output: Path) -> None:
    if output.exists():
        raise FileExistsError(output)
    check_port()
    launch = bench.baseline_launch(serve.load("dry.vllm.json"))
    (cmd,) = serve.commands(launch, MODEL, EXTRA, port=PORT, engine_bin=exe, base_env={})
    results = []
    with output.with_suffix(".log").open("wb") as log:
        p = subprocess.Popen(cmd.argv, env={**os.environ, **cmd.env}, stdout=log, stderr=log)
        try:
            bench.wait_ready(URL, p, 600)
            for config in settings():
                c, isl, osl, n, seed = config
                reqs, _ = bench.requests_from(
                    n + c, seed, prompt_tokens=isl, output_tokens=osl, max_model_len=512
                )
                result = bench.measure([URL], MODEL, reqs, c, seed=seed, timeout=120)
                mean = checked_mean(result, config)
                print(
                    f"seed {seed}   C={c}   in={isl}   n={n}   TPOT {1000 * mean:.3f} ms",
                    flush=True,
                )
                results.append(json.dumps(result, separators=(",", ":"), allow_nan=False))
        finally:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=60)
            time.sleep(2)
            check_port()
    with output.open("xb") as stream:
        stream.write(("\n".join(results) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-bin", required=True)
    parser.add_argument("--output", type=Path, default=Path("training.jsonl"))
    args = parser.parse_args()
    collect(args.engine_bin, args.output)
