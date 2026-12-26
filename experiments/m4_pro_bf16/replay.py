"""Recompute the resident BF16 profile and validate the checked-in machine without Metal."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

import yaml
from suite import MACHINE, REPEATS, RESTARTS, SEED, WARMUP, Case, cases, order

HERE = Path(__file__).resolve().parent
APPLE_GB_S = 273  # https://support.apple.com/en-us/121553


def reduce_capture(folder: Path) -> tuple[dict[str, Any], dict[str, list[float]]]:
    suite = cases()
    times: dict[str, list[float]] = {c.name: [] for c in suite}
    host = {}
    previous = None
    for i in range(RESTARTS):
        d = json.loads((folder / f"raw-{i}.json").read_text(encoding="utf-8"))
        start, end = (datetime.fromisoformat(d[k]) for k in ("start_utc", "end_utc"))
        assert start.tzinfo and end.tzinfo and end >= start
        assert previous is None or start >= previous
        previous = end
        assert d["seed"] == SEED + i
        if i == 0:
            host = d["host"]
        assert d["host"] == host
        for c, row in zip(order(i), d["timings"], strict=True):
            assert row["name"] == c.name and row["shape"] == list(c.shape)
            assert len(row["warmup_ns"]) == WARMUP and len(row["samples_ns"]) == REPEATS
            assert all(type(t) is int and t > 0 for t in row["warmup_ns"] + row["samples_ns"])
            times[c.name].append(median(row["samples_ns"]))
    assert host["gpu"] == "Apple M4 Pro" and host["gpu_count"] == 1 and host["gpu_cores"] == 20
    assert host["memory_type"].startswith("LPDDR")
    assert host["memory_size"] == host["hw_memsize"] == 48 * 2**30
    assert 0 < host["recommended"] <= host["memory_size"]
    return host, times


def profile(times: dict[str, list[float]]) -> dict[str, Any]:
    suite = cases()
    ns = {k: median(v) for k, v in times.items()}
    # FLOP/ns = GFLOP/s, and B/ns = GB/s.
    rates = {c.name: c.work() / ns[c.name] for c in suite if c.group != "control"}
    best = max(
        (c for c in suite if c.group not in ("read", "control")), key=lambda c: rates[c.name]
    )
    peak = rates[best.name]
    groups = {}
    for group in ("decode", "prefill", "attention"):
        items = [c for c in suite if c.group == group]
        rate = sum(c.work() for c in items) / sum(ns[c.name] for c in items)
        groups[group] = round(rate / peak, 5)
    return {
        "peak_case": best.name,
        "peak_flops_per_s": float(f"{peak * 1e9:.5g}"),
        "efficiency": groups,
        "read_bytes_per_s": round(rates["read-512"] * 10) * 100_000_000,
        "rate_by_case": rates,
    }


def control(c: Case, times: list[float], values: dict[str, Any]) -> str:
    # As in a dense resident step, overlap streaming the matrix with useful FLOPs.
    # This projection-only check omits KV, activation traffic and launch overhead.
    _, inner, cols = c.shape
    read = 2 * inner * cols / values["read_bytes_per_s"]
    compute = c.work() / (values["peak_flops_per_s"] * values["efficiency"]["decode"])
    estimate = max(read, compute) * 1e6
    measured = median(times) / 1e3
    return (
        f"{c.name:>19} predicted {estimate:.1f} us, measured {measured:.1f} us, "
        f"error {100 * (estimate / measured - 1):+.1f}%"
    )


def check(doc: dict[str, Any], host: dict[str, Any], values: dict[str, Any]) -> None:
    assert doc["name"] == MACHINE and doc["device_count"] == host["gpu_count"]
    (path,) = doc["device"]["paths"]
    (tier,) = doc["device"]["tiers"]
    (topology,) = doc["topology"]
    assert tier["kind"] == "lpddr" and tier["path"] == path["id"]
    assert tier["capacity_bytes"] == host["recommended"]
    assert tier["kv_formats"] == ["bf16"] and tier["uses"] == ["weights", "kv", "scratch"]
    assert doc["capabilities"] == {"hal_level": 0, "decode_from_host": False}
    assert path["read_bytes_per_s"] == values["read_bytes_per_s"]
    compute = doc["device"]["compute"]
    assert compute["peak_flops_per_s"] == {"bf16": values["peak_flops_per_s"]}
    assert compute["efficiency"] == values["efficiency"]
    assert topology["devices"] == 1 and topology["bytes_per_s"] == topology["hop_ns"] == 0
    assert all(
        x["source"]["confidence"] == "measured" for x in (doc, path, tier, compute, topology)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=HERE)
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument(
        "--machine", type=Path, default=HERE.parents[1] / "machines" / (MACHINE + ".yaml")
    )
    args = parser.parse_args()
    host, times = reduce_capture(args.raw)
    values = profile(times)
    for c in cases():
        if c.group == "control":
            print(control(c, times[c.name], values))
            continue
        unit = "GB/s" if c.group == "read" else "GFLOP/s"
        rates = ", ".join(f"{c.work() / ns:.2f}" for ns in times[c.name])
        print(f"{c.name:>19} {rates}  -> {values['rate_by_case'][c.name]:.2f} {unit}")
    print("working set budget (bytes)", host["recommended"])
    print({k: v for k, v in values.items() if k != "rate_by_case"})
    pct = 100 * values["rate_by_case"]["read-512"] / APPLE_GB_S
    print(f"512 MiB input read: {pct:.2f}% of Apple's {APPLE_GB_S} GB/s")
    if not args.summary_only:
        check(yaml.safe_load(args.machine.read_text(encoding="utf-8")), host, values)
        print(f"verified {MACHINE}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to enable the checks")
    main()
