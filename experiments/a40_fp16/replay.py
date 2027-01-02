"""Rebuild the A40 efficiencies and compare with disjoint Vidur operator timings."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import median

from lamport import machine

from experiments.a40_fp16.vidur import FFN, HERE, HIDDEN, load

MACHINE = HERE.parents[1] / "machines" / "a40-fp16-1.yaml"
PEAK = 149_700_000_000_000  # dense FP16 reference, NVIDIA A40 datasheet p. 1
BANDWIDTH = 696_000_000_000
# QKV (3h), output (h), fused gate + up (2f), down (f). One Llama-2-7B layer.
WEIGHTS = 4 * HIDDEN**2 + 3 * HIDDEN * FFN


def causal_flops(tokens: int) -> int:
    """QK and PV, two FLOPs per multiply-add, including the diagonal."""
    return 4 * HIDDEN * (tokens * (tokens + 1) // 2)


def derive(linear_ms, attention_ms):
    def fraction(work, ms):
        return round(work * 1000 / (ms * PEAK), 6)

    return {
        "decode": fraction(2 * WEIGHTS * 128, linear_ms[128]),
        "prefill": fraction(2 * WEIGHTS * 1024, linear_ms[1024]),
        "attention": fraction(causal_flops(1024), attention_ms[1024]),
    }


def check_profile(doc, efficiency):
    """Check the planner's parsed SI values rather than the YAML spelling."""
    device = doc["device"]
    (path,) = device["paths"]
    (tier,) = device["tiers"]
    (node,) = doc["topology"]
    if doc["name"] != MACHINE.stem or doc["cost_kind"] != "layerwise":
        raise ValueError("wrong machine or cost model")
    if (doc["device_count"], node["devices"], node["bytes_per_s"], node["hop_ns"]) != (1, 1, 0, 0):
        raise ValueError("expected a single device with no peer path")
    if tier["path"] != path["id"] or path["read_bytes_per_s"] != BANDWIDTH:
        raise ValueError("wrong local path or bandwidth")
    if tier["kind"] != "gddr" or tier["capacity_bytes"] != 48_000_000_000:
        raise ValueError("expected 48 GB decimal GDDR6")
    if tier["kv_formats"] != ["fp16"] or doc["capabilities"]["decode_from_host"]:
        raise ValueError("expected resident FP16 KV")
    if device["compute"]["peak_flops_per_s"] != {"fp16": PEAK}:
        raise ValueError("wrong dense FP16 peak")
    if device["compute"]["efficiency"] != efficiency:
        raise ValueError("machine efficiencies differ from the published operator timings")


def compare(efficiency, linear_ms, attention_ms, *, sweep=False):
    """Component checks in ms, independent of engine overhead and model placement."""
    prompts, batches = [512, 2048], [1, 32]
    if sweep:
        common = linear_ms.keys() & attention_ms.keys()
        prompts = sorted(t for t in common if t > 128 and t != 1024)
        batches = sorted(t for t in linear_ms if t < 128)
    for n in prompts:
        projections = 2 * WEIGHTS * n * 1000 / (PEAK * efficiency["prefill"])
        causal = causal_flops(n) * 1000 / (PEAK * efficiency["attention"])
        yield n, "projections", projections, linear_ms[n]
        yield n, "causal", causal, attention_ms[n]
        yield n, "sum", projections + causal, linear_ms[n] + attention_ms[n]

    # Separate diagnostic for small batches. Read each FP16 projection weight once.
    read_ms = 2 * WEIGHTS * 1000 / BANDWIDTH
    for n in batches:
        compute_ms = 2 * WEIGHTS * n * 1000 / (PEAK * efficiency["decode"])
        yield n, "decode linear", max(read_ms, compute_ms), linear_ms[n]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    verify = parser.add_mutually_exclusive_group()
    verify.add_argument("--upstream", action="store_true", help="fetch and verify both Vidur CSVs")
    verify.add_argument("--source-dir", type=Path, help="verify against original CSVs on disk")
    args = parser.parse_args()
    linear = load("mlp", verify=args.upstream, folder=args.source_dir)
    attention = load("attention", verify=args.upstream, folder=args.source_dir)
    if args.upstream or args.source_dir:
        print("Both source hashes and all excerpt rows match Vidur.")
    efficiency = derive(linear, attention)
    check_profile(machine.load(MACHINE).data, efficiency)
    print(MACHINE.stem, efficiency)
    print("  rows  component      predicted ms   Vidur ms   signed error")
    for n, part, pred, obs in compare(efficiency, linear, attention):
        print(f"{n:6}  {part:14} {pred:12.6f} {obs:10.6f} {pred / obs - 1:+13.2%}")
    if args.upstream or args.source_dir:
        print("Distinct non-fit sizes in the full tables (absolute relative error):")
        results = list(compare(efficiency, linear, attention, sweep=True))
        for label in ("projections", "causal", "sum", "decode linear"):
            errors = [(abs(p / v - 1), n) for n, part, p, v in results if part == label]
            worst, n = max(errors)
            center = median(e for e, _ in errors)
            print(f"{label:14} n={len(errors)} median {center:.2%}, max {worst:.2%} at {n} rows")


if __name__ == "__main__":
    main()
