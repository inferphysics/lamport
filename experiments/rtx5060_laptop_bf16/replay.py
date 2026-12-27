"""Audit the five CUDA sweeps and reproduce every numerical BF16 profile field on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import NamedTuple

import yaml
from protocol import DEVICE, PROBES, SAMPLES, SEEDS, WARM, WEIGHTS, Probe, schedule
from protocol import NAME as CAPTURE_NAME

HERE = Path(__file__).resolve().parent
# Keep the original hashed capture protocol and both sets of logs byte-for-byte.
NAME = f"{CAPTURE_NAME}-1"
MACHINE = HERE.parents[1] / "machines" / f"{NAME}.yaml"
# NVIDIA GeForce RTX 5060 Laptop GPU column, https://www.nvidia.com/en-us/geforce/laptops/50-series/
SPEC_GB_S = 384


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


class Series(NamedTuple):
    capacity: int
    times: dict[Probe, list[int]]
    host: dict
    driver: str
    start: datetime
    finish: datetime

    def check_after(self, pilot: Series) -> None:
        require(self.start >= pilot.finish, "series overlap or reversed")
        require(self.host == pilot.host, "different capture environment")
        require(self.driver == pilot.driver, "changed driver between series")


def load(folder: Path) -> Series:
    times = {p: [] for p in PROBES}
    previous = None
    host = None
    expected = {}
    for name in ("protocol.py", "capture.py"):
        src = (HERE / name).read_text(encoding="utf-8")
        expected[name] = hashlib.sha256(src.encode()).hexdigest()
    driver = None
    for i, seed in enumerate(SEEDS):
        raw = json.loads((folder / f"run-{i}.json").read_text(encoding="utf-8"))
        require(raw["scripts"] == expected, "capture source has changed")
        require(raw["seed"] == seed, "wrong seed")
        start, finish = (datetime.fromisoformat(raw[k]) for k in ("start", "finish"))
        require(bool(start.tzinfo and finish.tzinfo) and start < finish, "invalid interval")
        require(previous is None or start >= previous, "overlapping processes")
        previous = finish
        if i == 0:
            first = start
            host = raw["host"]
            driver = raw["before"]["driver_version"]
        require(raw["host"] == host, "changed GPU or environment")
        for point in ("before", "after"):
            require(raw[point]["driver_version"] == driver, "driver changed")
        for p, row in zip(schedule(i), raw["results"], strict=True):
            require(row["probe"] == p.name, "wrong probe order")
            for field, count in (("ns", SAMPLES), ("warm_ns", WARM)):
                ns = row[field]
                require(len(ns) == count and all(type(t) is int and t > 0 for t in ns), p.name)
            err = row["relative_error"]
            require(
                type(err) in (float, int) and math.isfinite(err) and 0 <= err <= 0.02, "bad output"
            )
            times[p].append(median(row["ns"]))
    require(host["gpu"] == DEVICE and host["count"] == 1 and host["sm"] == [12, 0], "device")
    total = host["property_bytes"]
    require(total == host["cuda_total_bytes"] and 0 < total <= 8 * 2**30, "capacity")
    return Series(total, times, host, driver, first, finish)


def dense_peaks(times: dict) -> list[float]:
    """Each process gets one vote even if different shapes win on different restarts."""
    squares = [p for p in PROBES if p.kind == "dense"]
    return [max(p.work() * 1e9 / times[p][i] for p in squares) for i in range(len(SEEDS))]


def derive(times: dict) -> dict:
    ns = {p: median(times[p]) for p in PROBES if p.kind != "holdout"}
    rates = {p: p.work() * 1e9 / t for p, t in ns.items()}
    # The fastest square shape can change across restarts on a clocked laptop.
    # First find each process's best sustained rate. A single hot process
    # cannot determine the median. Keep all projection and SDPA probes separate.
    peak = median(dense_peaks(times))
    attention = [p for p in ns if p.kind == "causal"]
    useful = sum(p.work() for p in attention) * 1e9 / sum(ns[p] for p in attention)
    eff = {
        "decode": rates[Probe("decode", 128)] / peak,
        "prefill": rates[Probe("prefill", 1024)] / peak,
        "attention": useful / peak,
    }
    require(all(0 < e <= 1 for e in eff.values()), "invalid efficiency; inspect the probes")
    return {
        "read_bytes_per_s": round(rates[Probe("read", 512)], -7),
        "peak_flops_per_s": {"bf16": round(peak, -8)},
        "efficiency": {phase: round(value, 5) for phase, value in eff.items()},
    }


def check(doc, capacity, profile):
    require(doc["schema"] == "machine-v1" and doc["name"] == NAME, "wrong machine")
    require(doc["device_count"] == 1 and doc["cost_kind"] == "layerwise", "device count")
    device = doc["device"]
    (path,) = device["paths"]
    (tier,) = device["tiers"]
    (node,) = doc["topology"]
    require(path["read_bytes_per_s"] == profile["read_bytes_per_s"], "read rate")
    require(tier["path"] == path["id"] and tier["kind"] == "gddr", "memory path")
    require(tier["capacity_bytes"] == capacity, "capacity mismatch")
    require(tier["kv_formats"] == ["bf16"] and tier["uses"] == ["weights", "kv", "scratch"], "KV")
    compute = device["compute"]
    for field in ("peak_flops_per_s", "efficiency"):
        require(compute[field] == profile[field], field)
    require(node["devices"] == 1 and node["hop_ns"] == node["bytes_per_s"] == 0, "peer")
    require(doc["capabilities"] == {"hal_level": 0, "decode_from_host": False}, "offload")
    for obj in (doc, path, tier, compute, node):
        src = obj["source"]
        require(src["confidence"] == "measured" and "rtx5060_laptop_bf16" in src["ref"], "source")


def report(capacity, times, profile):
    print(f"CUDA capacity {capacity} B")
    fixed = max(p.work() / median(times[p]) for p in PROBES if p.kind == "dense") / 1e3
    per_run = median(dense_peaks(times)) / 1e12
    print(f"Best fixed shape {fixed:.6f} vs median of restart peaks {per_run:.6f} TFLOP/s")
    print("Per-process medians and median across processes")
    for p in PROBES:
        if p.kind == "holdout":
            continue
        scale, unit = (1, "GB/s") if p.kind == "read" else (1e3, "TFLOP/s")
        rates = [p.work() / t / scale for t in times[p]]
        row = " ".join(f"{r:7.2f}" for r in rates)
        print(f"{p.name:>14}  {row}  -> {median(rates):6.2f} {unit}")
    print(json.dumps(profile, sort_keys=True))
    bandwidth = profile["read_bytes_per_s"]
    print(f"512 MiB input read vs {SPEC_GB_S} GB/s: {100 * bandwidth / 1e9 / SPEC_GB_S:.2f}%")
    print("Held out: rows    predicted us   observed us   signed error")
    for p in PROBES:
        if p.kind == "holdout":
            phase = "decode" if p.size <= 32 else "prefill"
            flops = profile["peak_flops_per_s"]["bf16"] * profile["efficiency"][phase]
            predicted = max(2 * WEIGHTS / bandwidth, p.work() / flops) * 1e6
            actual = median(times[p]) / 1e3
            print(f"{p.size:14} {predicted:15.2f} {actual:13.2f} {predicted / actual - 1:+13.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=HERE / "raw")
    parser.add_argument("--machine", type=Path, default=MACHINE)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    series = load(args.raw)
    if args.raw.resolve() == HERE / "raw":
        series.check_after(load(HERE / "pilot"))
    values = derive(series.times)
    report(series.capacity, series.times, values)
    if not args.report_only:
        check(yaml.safe_load(args.machine.read_text(encoding="utf-8")), series.capacity, values)
        print(f"Verified {NAME}")
