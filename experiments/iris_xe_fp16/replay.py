"""Reduce three raw captures, verify the machine, and print the independent checks."""

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from statistics import median

import yaml
from protocol import ATTN_ATOL, CASES, LANES, MACHINE, MIB, SAMPLES, SEEDS, WARMUP, order

HERE = Path(__file__).resolve().parent
PROFILE = HERE.parents[1] / "machines" / f"{MACHINE}.yaml"
ROOT = "experiments/iris_xe_fp16"
INTEL_MHZ = 1350
INTEL_EUS = 96
INTEL_DDR4_GBS = 2 * 3200 * 8 / 1000
# Cross-check only. Xe-LP lanes per EU per cycle from Intel's Optimization Guide.
INTEL_FP16_LANES = 16
INTEL_FMA_GFLOPS = INTEL_FP16_LANES * 2 * INTEL_EUS * INTEL_MHZ / 1000
BULK = "stream-128"


def require(ok: bool, detail: str) -> None:
    if not ok:
        raise ValueError(detail)


def load(folder: Path) -> list[dict]:
    return [json.loads((folder / f"run-{s}.json").read_bytes()) for s in SEEDS]


def hash_file(filename: str) -> str:
    text = (HERE / filename).read_text(encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate(runs: list[dict]) -> None:
    require([r["seed"] for r in runs] == list(SEEDS), "missing, duplicate or misordered run")
    d = runs[0]["device"]
    require(d["cpu"] == "i7-1185G7" and "Iris(R) Xe Graphics" in d["device"], "device")
    require(d["gpu_count"] == 1 and d["unified"] is True and d["fp16"] is True, "GPU")
    require(d["compute_units"] == INTEL_EUS and d["max_clock_mhz"] == INTEL_MHZ, "Intel SKU")
    require(d["timer_ns"] > 0, "timer")
    require(all(c.work % (16 * LANES) == 0 for c in CASES if c.kind == "read"), "read lanes")
    require(0 < d["max_alloc_bytes"] <= d["global_bytes"], "allocator")
    require(d["kernels_sha256"] == hash_file("kernels.cl"), "changed kernels")
    require(d["protocol_sha256"] == hash_file("protocol.py"), "changed protocol")
    require(bool(d["ddr4"]), "memory modules")
    for kind, rate, bits in d["ddr4"]:
        require(kind == 26 and rate > 0 and bits == 64, "DDR4 configuration")
    for run in runs:
        date.fromisoformat(run["day_utc"])
        require(run["device"] == d, "mixed devices or environments")
        require(run["samples"] == SAMPLES and run["warmups"] == WARMUP, "protocol")
        free = run["available_mib"]
        require(
            len(free) == 2 and all(type(x) is int and x > 0 and x % 64 == 0 for x in free),
            "free memory",
        )
        expected = order(run["seed"])
        require(len(run["results"]) == len(expected), "case count")
        for row, case in zip(run["results"], expected, strict=True):
            require(row["case"] == case._asdict(), "shape or order")
            limit = ATTN_ATOL if case.kind == "attention" else 0.0
            require(0 <= row["max_error"] <= limit, "numerical check")
            for key in ("device_ns", "wall_ns"):
                times = row[key]
                require(len(times) == WARMUP + SAMPLES, "sample count")
                require(all(type(t) is int and t > 0 for t in times), "invalid timing")
    require(capacity(runs) >= max(c.memory for c in CASES), "buffer footprint")


def capacity(runs: list[dict]) -> int:
    """One allocation, limited by the smallest observed available physical memory."""
    d = runs[0]["device"]
    free = min(min(r["available_mib"]) for r in runs) * MIB
    return min(d["global_bytes"], d["max_alloc_bytes"], free)


def times_by_run(runs: list[dict], field: str) -> dict[str, list[int]]:
    out = {c.name: [] for c in CASES}
    for r in runs:
        for row in r["results"]:
            out[row["case"]["name"]].append(median(row[field][WARMUP:]))
    return out


def reduce_rates(times: dict[str, float]) -> dict:
    """Work per ns gives GB/s for streaming and GFLOP/s for products."""
    groups = ("decode", "prefill", "attention")
    operations = [c for c in CASES if c.kind in (*groups, "square")]
    fastest = max(operations, key=lambda c: c.work / times[c.name])
    peak = fastest.work / times[fastest.name]
    efficiencies = {}
    for group in groups:
        cases = [c for c in operations if c.kind == group]
        aggregate = sum(c.work for c in cases) / sum(times[c.name] for c in cases)
        efficiencies[group] = round(aggregate / peak, 6)
    stream = next(c for c in CASES if c.name == BULK)
    return {
        "peak_flops_per_s": {"fp16": float(f"{peak * 1e9:.6g}")},
        "efficiency": efficiencies,
        "read_bytes_per_s": float(f"{stream.work / times[stream.name] * 1e9:.6g}"),
        "best": fastest.name,
    }


def profile(runs: list[dict]) -> dict:
    validate(runs)
    return reduce_rates({k: median(v) for k, v in times_by_run(runs, "device_ns").items()})


def source(detail: str) -> dict:
    return {
        "ref": f"{ROOT}/run-{{572,913,3509}}.json and replay.py. {detail}",
        "confidence": "measured",
    }


def machine(runs: list[dict]) -> dict:
    p = profile(runs)
    d = runs[0]["device"]
    return {
        "schema": "machine-v1",
        "name": MACHINE,
        "description": "Intel Iris Xe, 96 EUs on Core i7-1185G7. Resident FP16, shared DDR4.",
        "cost_kind": "layerwise",
        "device_count": d["gpu_count"],
        "device": {
            "paths": [
                {
                    "id": "shared_bus",
                    "read_bytes_per_s": p["read_bytes_per_s"],
                    "source": source("Logical input bytes of stream-128 per OpenCL device second."),
                }
            ],
            "tiers": [
                {
                    "name": "shared",
                    "kind": "ddr",
                    "path": "shared_bus",
                    "capacity_bytes": capacity(runs),
                    "kv_formats": ["fp16"],
                    "uses": ["weights", "kv", "scratch"],
                    "source": source(
                        "Single-arena ceiling. Minimum of global_bytes, max_alloc_bytes "
                        "and available physical memory before and after each capture."
                    ),
                }
            ],
            "compute": {
                "peak_flops_per_s": p["peak_flops_per_s"],
                "efficiency": p["efficiency"],
                "source": source(
                    f"Highest measured FP16 rate ({p['best']}). Group work over summed device "
                    "times relative to the unrounded peak. Attention includes softmax time."
                ),
            },
        },
        "topology": [
            {
                "level": "package",
                "devices": 1,
                "bytes_per_s": 0,
                "hop_ns": 0,
                "source": source("OpenCL reports one GPU. No inter-device traffic or hops."),
            }
        ],
        "capabilities": {"hal_level": 0, "decode_from_host": False},
        "source": source(
            f"{d['opencl']}, driver {d['driver']}, PyOpenCL {d['pyopencl']}. "
            "One shared pool. See capture.py, kernels.cl and README.md for the experiment."
        ),
    }


def report(runs: list[dict]) -> None:
    p = profile(runs)
    dev = times_by_run(runs, "device_ns")
    wall = times_by_run(runs, "wall_ns")
    d = runs[0]["device"]
    print("Profile", MACHINE, "capacity", capacity(runs), "bytes")
    print(
        "Intel specifications vs device",
        INTEL_EUS,
        d["compute_units"],
        "EUs,",
        INTEL_MHZ,
        d["max_clock_mhz"],
        "MHz",
    )
    print("GB/s for stream, GFLOP/s otherwise. Last column is synchronized wall time.")
    print("case", *SEEDS, "overall", "device_us", "wall_us")
    for c in CASES:
        ns = dev[c.name]
        rates = [c.work / t for t in ns]
        print(
            c.name,
            *(f"{r:.3f}" for r in rates),
            f"{c.work / median(ns):.3f}",
            f"{median(ns) / 1000:.2f}",
            f"{median(wall[c.name]) / 1000:.2f}",
        )
    print(p)
    bw = p["read_bytes_per_s"]
    print(f"Logical input rate vs two DDR4-3200 channels: {bw / 1e9 / INTEL_DDR4_GBS:.2%}")
    achieved = p["peak_flops_per_s"]["fp16"] / 1e9
    print(f"Achieved FP16 vs ideal FMA issue at max clock: {achieved / INTEL_FMA_GFLOPS:.2%}")
    print("Sensitivity to run order, each start reduced independently")
    for i, seed in enumerate(SEEDS):
        single = reduce_rates({name: vals[i] for name, vals in dev.items()})
        print(seed, single)
    compute = p["peak_flops_per_s"]["fp16"] * p["efficiency"]["decode"]
    print("Independent checks, projected and observed kernel time")
    for c in CASES:
        if c.kind != "control":
            continue
        estimate = 1e9 * max(c.memory / bw, c.work / compute)
        actual = median(dev[c.name])
        print(
            c.name,
            f"{estimate / 1000:.2f} us, {actual / 1000:.2f} us, error {estimate / actual - 1:+.1%}",
        )


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--raw", default=HERE, type=Path)
    args.add_argument("--emit", action="store_true", help="Print generated YAML")
    opt = args.parse_args()
    runs = load(opt.raw)
    actual = machine(runs)
    if opt.emit:
        print(yaml.safe_dump(actual, sort_keys=False, width=96), end="")
    else:
        report(runs)
        require(actual == yaml.safe_load(PROFILE.read_bytes()), "machine differs from replay")
        print("Machine exactly matches replay.")


if __name__ == "__main__":
    main()
