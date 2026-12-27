"""Measure gathering FP8 row bytes and copying them to one GPU, or replay the public sample."""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

LAB = Path(__file__).resolve().parent
VOCAB, WIDTH, BATCH, RANKS = 128_256, 8192, 32, 8
TABLE, PAYLOAD = VOCAB * WIDTH, BATCH * WIDTH
WARMUP, COUNT = 64, 256
PILOT = (183, 184, 185)
CONFIRM = (186, 187, 188)
SEEDS = PILOT + CONFIRM
RING_BPS = 176.4e9
HOST_BPS = 12e9
TARGET_US = 10_000.0


def forward_us(packet: int, rate: float = RING_BPS) -> float:
    """Seven store-and-forward hops. The first device already has the packet."""
    return (RANKS - 1) * (0.2 + 1e6 * packet / rate)


def output_us() -> float:
    """One sharded BF16 logits gather, assuming a streamable consumer."""
    return forward_us(BATCH * VOCAB * 2 // RANKS)


def capture_block(seeds: tuple[int, ...]) -> dict:
    """Optional. Needs PyTorch with CUDA, a GPU, and just over 1 GiB of host memory."""
    import numpy as np
    import torch

    torch.set_num_threads(1)
    # Random opaque bytes, not a model. Touch the full table outside the timed region.
    table = np.random.default_rng(404).integers(0, 256, (VOCAB, WIDTH), dtype=np.uint8)
    stage = torch.empty((BATCH, WIDTH), dtype=torch.uint8, pin_memory=True)
    view = stage.numpy()
    device = torch.empty_like(stage, device="cuda")
    stream = torch.cuda.current_stream()
    stream.synchronize()
    runs = []
    for seed in seeds:
        idx = np.random.default_rng(seed).integers(VOCAB, size=(WARMUP + COUNT, BATCH))
        elapsed = []
        for i, ids in enumerate(idx):
            start = perf_counter_ns()
            np.take(table, ids, axis=0, out=view, mode="clip")
            device.copy_(stage, non_blocking=True)
            stream.synchronize()
            ns = perf_counter_ns() - start
            # Independent indexing and the return trip are outside the timed region.
            if not np.array_equal(device.cpu().numpy(), table[ids]):
                raise RuntimeError(f"incorrect rows in seed {seed}, iteration {i}")
            if i >= WARMUP:
                elapsed.append(ns)
        runs.append(dict(seed=seed, elapsed_ns=elapsed, verified=True))
    return dict(
        schema="host-rows-v2",
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        cuda=str(torch.version.cuda),
        numpy=np.__version__,
        python=platform.python_version(),
        warmup=WARMUP,
        runs=runs,
    )


def capture(destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    doc = capture_block(PILOT)
    append_block(doc, capture_block(CONFIRM))
    write_sample(doc, destination)


def append_block(doc: dict, second: dict) -> None:
    if {k: v for k, v in doc.items() if k != "runs"} != {
        k: v for k, v in second.items() if k != "runs"
    }:
        raise ValueError("environment changed between blocks")
    doc["runs"].extend(second["runs"])


def write_sample(doc: dict, destination: Path) -> None:
    with destination.open("x", encoding="utf8", newline="\n") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")


def measurements(path: Path) -> list[list[int]]:
    doc = json.loads(path.read_text(encoding="utf8"))
    if doc["schema"] != "host-rows-v2" or doc["warmup"] != WARMUP:
        raise ValueError("unexpected measurement protocol")
    rows = []
    for run, seed in zip(doc["runs"], SEEDS, strict=True):
        values = run["elapsed_ns"]
        if run["seed"] != seed or run["verified"] is not True:
            raise ValueError("missing seed or verification")
        if len(values) != COUNT or any(type(x) is not int or x <= 0 for x in values):
            raise ValueError("expected positive integer nanoseconds")
        rows.append(values)
    return rows


def quantile_ns(values: list[int], q: float) -> int:
    """Nearest-rank percentile, 0 < q <= 1."""
    if not values or not 0 < q <= 1:
        raise ValueError("nonempty data and q in (0, 1] required")
    return sorted(values)[math.ceil(q * len(values)) - 1]


def winning_point(path: Path) -> tuple[float, float]:
    best = json.loads(path.read_text(encoding="utf8"))["results"][0]["best"]
    return best["cost"], best["tpot_s"] * 1e6


def report(path: Path) -> None:
    data = measurements(path)
    cost, step = winning_point(LAB / "grid.json")
    control, _ = winning_point(LAB.parent / "paired_banks/ring-grid.json")
    print(f"FP8 table {TABLE:,} B, row packet {PAYLOAD:,} B, model {step:.3f} us")
    print(f"Chip-only saving versus #404 ${control - cost:.6f}")
    print(f"Break-even versus #404 {(control - cost) * 2**30 / TABLE:.4f} USD/GiB")
    # Recomputed outside this script in test_silicon_host_lookup.py.
    for label, other in [
        ("#414", 661.9963751323684),
        ("924-bank capacity control", 640.2804758953539),
    ]:
        print(f"Break-even versus {label} {(other - cost) * 2**30 / TABLE:.4f} USD/GiB")
    for rate in (0, 8, 9, 30, 31):
        print(f"At {rate} USD/GiB, chips plus table {cost + rate * TABLE / 2**30:.2f} USD")
    link = 1 + 1e6 * PAYLOAD / HOST_BPS
    fwd = forward_us(PAYLOAD)
    print(f"Modeled first link {link:.3f} us, ring broadcast {fwd:.3f} us")
    print(f"Extra BF16 logits gather alone {output_us():.3f} us")
    # Replace the modeled first link with a *different* real machine's host + copy
    # timing. This is a sensitivity test, not a bound or a measured eight-device step.
    allowance = TARGET_US - step - fwd - output_us()
    print(f"Budget for host gather, first copy and other unpriced work {allowance:.3f} us")
    groups = [(str(seed), xs) for seed, xs in zip(SEEDS, data, strict=True)]
    for label, block in (
        ("pilot", data[: len(PILOT)]),
        ("confirmation", data[len(PILOT) :]),
    ):
        groups.append((label, [t for xs in block for t in xs]))
    for label, xs in groups:
        p95, p99 = (quantile_ns(xs, q) / 1000 for q in (0.95, 0.99))
        print(
            f"{label} n={len(xs)} median={median(xs) / 1000:.3f} p95={p95:.3f} "
            f"p99={p99:.3f} max={max(xs) / 1000:.3f} us "
            f"over budget={sum(t > allowance * 1000 for t in xs)}"
        )
        if label in ("pilot", "confirmation"):
            print(f"  Step + two ring transfers + p95: {TARGET_US - allowance + p95:.3f} us")
            for extra in (50, 100, 200):
                misses = sum(t > (allowance - extra) * 1000 for t in xs)
                print(f"  With {extra} us more unmodeled work: {misses}/{len(xs)} over budget")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="collect into a new file on a CUDA host")
    parser.add_argument("--replay", type=Path, default=LAB / "timings.json")
    args = parser.parse_args()
    if args.capture:
        capture(args.capture)
    report(args.capture or args.replay)
