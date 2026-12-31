"""Recompute the RTX 5060 Ti rates from run-*.json and compare them with the machine file.

Needs no GPU. Rules are in PROTOCOL.md: the fastest checked sample of each process, the median
of the five processes, three significant figures. The file holds that sample's work per clock at
the 2.57 GHz boost clock, not the rate at the clock the card ran at. README.md says why.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import yaml
from capture import MMA, NAME, RUNS, SMS, TRIALS, order, ptx, work

HERE = Path(__file__).resolve().parent
MACHINE = HERE.parents[1] / "machines/rtx5060ti-16g-1.yaml"
BOOST_HZ = 2.57e9  # NVIDIA's RTX 5060 family page
# Dense FLOPs per SM and clock with FP32 accumulation in NVIDIA's RTX Blackwell whitepaper,
# Table 3: the RTX 5090's 209.5, 209.5, 419 and 1,676 TFLOPS over 170 SMs at 2,407 MHz.
PAPER = {"fp16": 512, "bf16": 512, "fp8": 1024, "fp4": 4096}


def require(condition, why):
    if not condition:
        raise SystemExit(f"replay: {why}")


def load(folder):
    runs = [json.loads((folder / f"run-{i}.json").read_text("utf-8")) for i in range(RUNS)]
    for i, run in enumerate(runs):
        require(run["run"] == i and list(run["cases"]) == list(order(i)), f"run {i}: order")
        for key in ("device", "driver", "kernel", "max_sm_mhz", "power_limit_w"):
            require(run[key] == runs[0][key], f"run {i}: {key} differs")
        for case, data in run["cases"].items():
            digest = hashlib.sha256(ptx(case).encode()).hexdigest()
            require(data["ptx_sha256"] == digest, f"run {i} {case}: kernel changed")
            for key in ("ms", "sm_cycles") if case in MMA else ("ms",):
                good = len(data[key]) == TRIALS and min(data[key]) > 0
                require(good, f"run {i} {case}: samples")
    require(runs[0]["device"] == NAME, "device")
    return runs


def fastest(run, case):
    """Rate in FLOP/s, FLOPs per SM and clock, and SM clock in Hz of the fastest sample."""
    data = run["cases"][case]
    ms = min(data["ms"])
    cycles = data["sm_cycles"][data["ms"].index(ms)]
    return work(case) * 1e3 / ms, work(case) / (SMS * cycles), cycles * 1e3 / ms


def peaks(runs):
    """Print every process and return the machine file's figures, at the boost clock."""
    values = {}
    for case in MMA:
        samples = sorted(fastest(run, case) for run in runs)
        limit = 1.01 * runs[0]["max_sm_mhz"] * 1e6
        for _, per_clock, clock in samples:
            good = per_clock <= 1.01 * PAPER[case]
            require(good, f"{case}: more work per clock than the hardware")
            require(clock <= limit, f"{case}: clock above the card's maximum")
        rate, per_clock, clock = samples[RUNS // 2]
        values[case] = float(f"{per_clock * SMS * BOOST_HZ:.3g}")
        print(
            f"{case}: measured {rate / 1e12:.3g} TFLOP/s at {clock / 1e6:.0f} MHz, processes "
            f"{' '.join(f'{s[0] / 1e12:.2f}' for s in samples)}\n"
            f"      {per_clock:.1f} FLOP per SM and clock (whitepaper {PAPER[case]}), "
            f"{values[case] / 1e12:g} TFLOP/s at 2,570 MHz"
        )
    return values


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--runs", type=Path, default=HERE)
    cli.add_argument("--machine", type=Path, default=MACHINE)
    args = cli.parse_args()
    runs = load(args.runs)
    values = peaks(runs)
    device = yaml.safe_load(args.machine.read_text("utf-8"))["device"]
    rated = float(device["paths"][0]["read_bytes_per_s"].removesuffix("GB/s"))
    read = median(work("read") / 1e6 / median(run["cases"]["read"]["ms"]) for run in runs)
    print(f"read: {read:.1f} GB/s, {read / rated:.1%} of the file's {rated:g} GB/s")
    filed = device["compute"]["peak_flops_per_s"]
    require({k: float(v) for k, v in filed.items()} == values, f"machine file has {filed}")
    print(f"{args.machine.name}: compute peaks match")


if __name__ == "__main__":
    main()
