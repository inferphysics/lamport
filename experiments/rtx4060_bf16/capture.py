"""Short optional CUDA run for the resident RTX 4060 profile. Writes JSON to stdout only."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from collections.abc import Callable

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

SEED = 4060
WARMUP, ROUNDS, INNER = 4, 9, 7
CARD = "NVIDIA GeForce RTX 4060"
Op = Callable[[], torch.Tensor]


def tensor(*shape: int) -> torch.Tensor:
    return torch.randn(shape, device="cuda", dtype=torch.bfloat16)


def projection(m: int, k: int, n: int) -> Op:
    x, w = tensor(m, k), tensor(n, k)
    out = torch.empty((m, n), device="cuda", dtype=x.dtype)
    return lambda: torch.mm(x, w.T, out=out)


def attention(tokens: int) -> Op:
    q, k, v = (tensor(1, 16, tokens, 128) for _ in range(3))
    return lambda: scaled_dot_product_attention(q, k, v, is_causal=True)


def copy() -> Op:
    x = tensor(8192, 8192)
    out = torch.empty_like(x)
    return lambda: out.copy_(x)


def run(ops: dict[str, Op]) -> dict[str, list[float]]:
    """Rotate the starting kernel. Time each group on the same CUDA stream."""
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times: dict[str, list[float]] = {name: [] for name in ops}
    for op in ops.values():
        for _ in range(WARMUP):
            x = op()
        if not torch.isfinite(x).all().item():
            raise ValueError("nonfinite warmup")
    torch.cuda.synchronize()
    names = list(ops)
    for i in range(ROUNDS):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            op = ops[name]
            start.record()
            for _ in range(INNER):
                op()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end))
        time.sleep(0.05)
    return times


def main() -> None:
    if torch.cuda.device_count() != 1:
        raise SystemExit("Expected one visible CUDA device")
    p = torch.cuda.get_device_properties(0)
    if p.name != CARD or (p.major, p.minor) != (8, 9) or p.multi_processor_count != 24:
        raise SystemExit("Expected a desktop RTX 4060")
    if torch.cuda.mem_get_info()[0] < 2 * 1024**3:
        raise SystemExit("Need 2 GiB free for buffers and runtime")
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip()
    torch.cuda.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.inference_mode(), sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        times = run(
            {
                "stream": projection(1, 8192, 8192),
                "square": projection(4096, 4096, 4096),
                "decode": projection(256, 2048, 8192),
                "prefill": projection(2048, 2048, 8192),
                "attention": attention(2048),
                "check_copy": copy(),
                "check_decode": projection(128, 2048, 8192),
                "check_prefill": projection(1024, 2048, 8192),
                "check_attention": attention(1024),
            }
        )
    print(
        json.dumps(
            {
                "device": p.name,
                "sm_count": p.multi_processor_count,
                "memory_bytes": p.total_memory,
                "memory_clock_khz": p.memory_clock_rate,
                "memory_bus_bits": p.memory_bus_width,
                "nominal_clock_khz": p.clock_rate,
                "driver": driver,
                "os": platform.system(),
                "python": platform.python_version(),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "seed": SEED,
                "warmup": WARMUP,
                "inner": INNER,
                "group_ms": times,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
