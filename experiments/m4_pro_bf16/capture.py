"""Capture one set of synchronized MLX timings on one M4 Pro. Run once per index."""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import mlx.core as mx
from suite import REPEATS, RESTARTS, SEED, WARMUP, Case, order


def command(*args: str) -> str:
    return subprocess.check_output(args, text=True, timeout=45).strip()


def machine() -> dict[str, Any]:
    assert mx.metal.is_available() and mx.default_device() == mx.gpu
    info = mx.device_info(mx.gpu)
    assert info["device_name"] == "Apple M4 Pro"
    devices = json.loads(
        command("/usr/sbin/system_profiler", "SPDisplaysDataType", "SPMemoryDataType", "-json")
    )
    (gpu,) = (
        g for g in devices["SPDisplaysDataType"] if g.get("sppci_model") == info["device_name"]
    )
    (mem,) = devices["SPMemoryDataType"]
    # Copy only an allowlist. Never serialize the full profiler response.
    return {
        "os": command("/usr/bin/sw_vers", "-productVersion"),
        "build": command("/usr/bin/sw_vers", "-buildVersion"),
        "metal": gpu["spdisplays_mtlgpufamilysupport"],
        "mlx": version("mlx"),
        "gpu": info["device_name"],
        "gpu_count": mx.device_count(mx.gpu),
        "gpu_cores": int(gpu["sppci_cores"]),
        "memory_type": mem["dimm_type"],
        "hw_memsize": int(command("/usr/sbin/sysctl", "-n", "hw.memsize")),
        "memory_size": info["memory_size"],
        "recommended": info["max_recommended_working_set_size"],
    }


def operation(c: Case) -> Callable[[], mx.array]:
    def tensor(*shape: int) -> mx.array:
        return mx.random.uniform(-1, 1, shape, dtype=mx.bfloat16)

    if c.group == "read":
        data = mx.random.uniform(-1, 1, c.shape, dtype=mx.float32)
        mx.eval(data)
        return lambda: mx.sum(data)
    if c.group == "attention":
        batch, heads, kv, queries, keys, width = c.shape
        q = tensor(batch, heads, queries, width)
        k = tensor(batch, kv, keys, width)
        v = tensor(batch, kv, keys, width)
        mx.eval(q, k, v)
        return lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=width**-0.5)
    m, k, n = c.shape
    left, right = tensor(m, k), tensor(k, n)
    mx.eval(left, right)
    return lambda: left @ right


def measure(c: Case) -> dict[str, Any]:
    run = operation(c)
    times = []
    for _ in range(WARMUP + REPEATS):
        start = perf_counter_ns()
        result = run()
        mx.eval(result)
        times.append(perf_counter_ns() - start)
    assert result.dtype == (mx.float32 if c.group == "read" else mx.bfloat16)
    if c.group == "read":
        assert result.size == 1
    elif c.group == "attention":
        assert result.shape == (c.shape[0], c.shape[1], c.shape[3], c.shape[5])
    else:
        assert result.shape == (c.shape[0], c.shape[2])
    assert mx.all(mx.isfinite(result)).item()
    return {
        "name": c.name,
        "shape": c.shape,
        "warmup_ns": times[:WARMUP],
        "samples_ns": times[WARMUP:],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int, choices=range(RESTARTS))
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    if args.o.exists():
        raise FileExistsError(args.o)
    host = machine()
    assert host["gpu_cores"] == 20 and host["gpu_count"] == 1
    assert host["hw_memsize"] == host["memory_size"] == 48 * 2**30
    assert host["memory_type"].startswith("LPDDR")
    seed = SEED + args.index
    mx.random.seed(seed)
    start = datetime.now(timezone.utc).isoformat(timespec="seconds")
    timings = [measure(case) for case in order(args.index)]
    doc = {
        "start_utc": start,
        "end_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": host,
        "seed": seed,
        "timings": timings,
    }
    with args.o.open("x", encoding="utf-8") as out:
        json.dump(doc, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
