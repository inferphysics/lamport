"""Independent BF16 compute proxy, run before fitting or measuring service."""

from __future__ import annotations

import json
from statistics import median
from time import perf_counter_ns

import mlx.core as mx


def main() -> None:
    assert mx.metal.is_available() and mx.default_device() == mx.gpu
    mx.random.seed(32)
    sizes = (1024, 2048, 3072, 4096)
    samples: dict[str, list[int]] = {str(n): [] for n in sizes}
    for n in sizes:
        a = mx.random.uniform(-1, 1, (n, n), dtype=mx.bfloat16)
        b = mx.random.uniform(-1, 1, (n, n), dtype=mx.bfloat16)
        mx.eval(a, b)
        for i in range(14):
            start = perf_counter_ns()
            c = a @ b
            mx.eval(c)
            elapsed = perf_counter_ns() - start
            if i >= 3:
                samples[str(n)].append(elapsed)
        assert c.dtype == mx.bfloat16 and mx.all(mx.isfinite(c)).item()
    flops = max(2 * int(k) ** 3 * 1e9 / median(v) for k, v in samples.items())
    print(json.dumps({"bf16_ns": samples, "proxy_flops_per_s": float(f"{flops:.3g}")}))


if __name__ == "__main__":
    main()
