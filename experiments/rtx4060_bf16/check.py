"""CPU-only replay of the desktop RTX 4060 measurements and cross-checks.

From the repository root run python experiments/rtx4060_bf16/check.py.
Use --timings other.json for a fresh run without checking the shipped constants.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from lamport import _core

HERE = Path(__file__).resolve().parent
CARD = HERE.parents[1] / "machines" / "rtx4060-bf16-1.yaml"
SNAPSHOT = HERE / "timings.json"
# Bytes of BF16 weights for stream, bytes read + written for the independent copy.
# Dense GEMMs cost 2MKN. Causal attention uses Lamport's T²/2 pairs, 16 heads of width 128.
WORK = {
    "stream": 2 * 8192**2,
    "square": 2 * 4096**3,
    "decode": 2 * 256 * 2048 * 8192,
    "prefill": 2 * 2048 * 2048 * 8192,
    "attention": 2 * 2048**2 * 16 * 128,
    "check_copy": 4 * 8192**2,
    "check_decode": 2 * 128 * 2048 * 8192,
    "check_prefill": 2 * 1024 * 2048 * 8192,
    "check_attention": 2 * 1024**2 * 16 * 128,
}
KINDS = ("decode", "prefill", "attention")


def rates(groups: dict[str, list[float]], inner: int) -> dict[str, float]:
    if inner <= 0 or groups.keys() != WORK.keys():
        raise ValueError("incomplete capture")
    out = {}
    for name, samples in groups.items():
        if len(samples) != 9 or not all(math.isfinite(t) and t > 0 for t in samples):
            raise ValueError(f"invalid CUDA event times for {name}")
        out[name] = WORK[name] * 1000 * inner / median(samples)
    return out


def verify(r: dict[str, float], memory: int) -> None:
    """Only the calibration shapes enter the machine. Leave all check_* rows out."""
    d = json.loads(_core.load_machine(str(CARD))[0])["device"]
    if d["tiers"][0]["capacity_bytes"] != memory:
        raise ValueError("capacity differs from CUDA")
    peak = max(r[name] for name in ("square", "decode", "prefill"))
    compute = d["compute"]
    # Round exactly as in the YAML, including the decimal GB/s and TFLOP/s conversions.
    expected = {
        "stream": (round(r["stream"] / 1e9, 3) * 1e9, d["paths"][0]["read_bytes_per_s"]),
        "bf16": (round(peak / 1e12, 3) * 1e12, compute["peak_flops_per_s"]["bf16"]),
        **{k: (round(r[k] / peak, 6), compute["efficiency"][k]) for k in KINDS},
    }
    for name, (want, got) in expected.items():
        if not math.isclose(want, got, rel_tol=1e-12):
            raise ValueError(f"{name} expected {want}, found {got}")


def report(r: dict[str, float]) -> None:
    peak = max(r[name] for name in ("square", "decode", "prefill"))
    print(f"BF16 peak {peak / 1e12:.3f} TFLOP/s, stream {r['stream'] / 1e9:.3f} GB/s")
    print("Holdouts (isolated kernel time in us, predicted vs recorded)")
    for kind in KINDS:
        check = "check_" + kind
        pred, actual = (1e6 * WORK[check] / r[name] for name in (kind, check))
        print(
            f"{kind:10s} eff {r[kind] / peak:.6f} "
            f"   {pred:8.2f} {actual:8.2f} {pred / actual - 1:+.1%}"
        )

    # 32 MiB device-to-device row, NVIDIA CUDA bandwidthTest under Nanos.
    # https://lyd.im/archives/accelerating-nanos-unikernel-applications-with-nvidia-gpu-drivers
    # The log says MB/s. The source revision is unknown, so show both unit conventions.
    print(f"Local 128 MiB copy {r['check_copy'] / 1e9:.3f} GB/s (read + write)")
    for units, byte_count in (("MB", 10**6), ("MiB", 2**20)):
        external = 232091.7 * byte_count
        print(
            f"Published 32 MiB copy as {units}/s = {external / 1e9:.3f} GB/s, "
            f"stream {r['stream'] / external - 1:+.1%}, "
            f"local copy {r['check_copy'] / external - 1:+.1%}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", type=Path)
    args = parser.parse_args()
    raw = json.loads((args.timings or SNAPSHOT).read_text(encoding="utf-8"))
    r = rates(raw["group_ms"], raw["inner"])
    if args.timings is None:
        verify(r, raw["memory_bytes"])
    report(r)


if __name__ == "__main__":
    main()
