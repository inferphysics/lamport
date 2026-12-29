"""One fixed Qwen3-0.6B layer workload. Time is in nanoseconds and sizes in bytes."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONFIG = ROOT / "models/qwen3-0.6b-base/config.json"
MACHINE = ROOT / "machines/raphael-fp16-1.yaml"
BLOCK = 128 * 1024**2
COUNT = 16
BUDGET = COUNT * BLOCK
SEEDS = (731, 1103, 1879)
WARM = 3
SAMPLES = 11
BATCH, QUERY, KV, WIDTH = 4, 16, 8, 128
CONTEXTS = (256, 512, 1024, 2048)
LAYERS = 28
KV_GROWTH = BATCH * LAYERS * 2 * KV * WIDTH * 2
PROJECTIONS = {
    "qkv": (1024, 4096),
    "out": (2048, 1024),
    "gate_up": (1024, 6144),
    "down": (3072, 1024),
}
SHAPES = {
    "stream": (BLOCK,),
    "probe": (256, 1024, 2048),
    **{f"m{m}_{tag}": (m, *kn) for m in (BATCH, 96, 48) for tag, kn in PROJECTIONS.items()},
    "half_stream": (BLOCK // 2,),
    **{f"attn_{n}": (BATCH, QUERY, KV, n, WIDTH) for n in CONTEXTS},
}
FILES = ("plan.py", "kernels.cl", "capture.py", "PROTOCOL.md")


def case_order(session):
    names = list(SHAPES)
    cut = 5 * session
    return names[cut:] + names[:cut]


def salt(seed, index):
    return (seed * 0x45D9F3B + (index + 1) * 0x9E3779B9) & 0xFFFFFFFF


def flops(name):
    dims = SHAPES[name]
    if len(dims) == 5:
        batch, heads, _, length, width = dims
        return 4 * batch * heads * length * width
    m, k, n = dims
    return 2 * m * k * n


def outputs(name):
    shape = SHAPES[name]
    if len(shape) == 1:
        return shape[0] // (4 * 64)
    if len(shape) == 5:
        return BATCH * QUERY * WIDTH
    return shape[0] * shape[2]


def pattern(start, count, key):
    """Generate word indices in bounded blocks. uint32 arithmetic wraps by design."""
    import numpy as np

    x = np.arange(start, start + count, dtype=np.uint32) ^ np.uint32(key)
    return x * np.uint32(0x85EBCA6B) + np.uint32(0xC2B2AE35)
