"""Dense FP16 matmul and streaming reads. Only acquisition needs MLX and Metal."""

import json
import statistics
from pathlib import Path
from time import perf_counter_ns

# About 100 GFLOP per trial, with enough work to amortize command submission.
DENSE = {1024: 48, 2048: 6, 3072: 2, 4096: 1}
READ_MIB = (96, 192, 288)
TRIALS = 11


def rates(rows, sizes, work):
    """One time for every (size, trial). Report work/s without rounding intermediate values."""
    grouped = {}
    if set(rows) != {str(n) for n in sizes}:
        raise ValueError("wrong probe sizes")
    for n in sizes:
        samples = rows[str(n)]
        if len(samples) != TRIALS or any(type(v) is not int or v <= 0 for v in samples):
            raise ValueError(f"expected {TRIALS} positive integer times in ns for {n}")
        grouped[n] = [work(n) * 1e9 / t for t in samples]
    return grouped


def dense_peak(data):
    """Best median dense FLOP/s, including result stores and synchronization."""
    dense = rates(data["gemm_ns"], DENSE, lambda n: DENSE[n] * 2 * n**3)
    return max(map(statistics.median, dense.values()))


def read_samples(data):
    """Count input bytes only. Use all samples in Lamport's bandwidth fit."""
    times = data["read_ns"]
    rates(times, READ_MIB, lambda n: n * 2**20)
    return [
        {"tier": "unified", "bytes": n * 2**20, "seconds": t / 1e9}
        for n in READ_MIB
        for t in times[str(n)]
    ]


def collect():
    import mlx.core as mx
    import numpy as np

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("requires an MLX Metal GPU")
    rng = np.random.default_rng(20261221)

    def sample(operation, rounds, check):
        for _ in range(3):
            result = operation()
            mx.eval(result)
        times = []
        for _ in range(TRIALS):
            start = perf_counter_ns()
            for _ in range(rounds):
                result = operation()
                mx.eval(result)
            times.append(perf_counter_ns() - start)
            check(result)
        return times

    def gemm(n):
        # Small exact integers keep the reference independent of reduction order.
        lhs, rhs = (rng.integers(-1, 2, (n, n), dtype=np.int8) for _ in range(2))
        reference = lhs[::251].astype(np.float32) @ rhs[:, ::257].astype(np.float32)
        a, b = mx.array(lhs, mx.float16), mx.array(rhs, mx.float16)
        mx.eval(a, b)

        def check(result):
            np.testing.assert_array_equal(np.asarray(result[::251, ::257]), reference)

        return sample(lambda: a @ b, DENSE[n], check)

    def read(mib):
        source = rng.integers(-8, 9, (mib * 64, 4096), dtype=np.int8)
        reference = source.sum(axis=1, dtype=np.int32)
        values = mx.array(source, mx.float32)
        mx.eval(values)

        def check(result):
            np.testing.assert_array_equal(np.asarray(result), reference)

        return sample(lambda: mx.sum(values, axis=1), 1, check)

    return {
        "gemm_ns": {str(n): gemm(n) for n in DENSE},
        "read_ns": {str(n): read(n) for n in READ_MIB},
    }


if __name__ == "__main__":
    captured = collect()
    print(f"Dense FP16 (TFLOP/s): {dense_peak(captured) / 1e12:.3f}")
    print(
        "Bandwidth (GB/s):",
        statistics.mean(row["bytes"] / row["seconds"] for row in read_samples(captured)) / 1e9,
    )
    with Path("probe.json").open("x", encoding="ascii") as out:
        json.dump(captured, out, indent=2)
        out.write("\n")
