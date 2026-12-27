"""Protocol for resident FP16 kernels. Sizes and reductions do not depend on timings."""

import random
from typing import NamedTuple

MIB = 1 << 20
LANES = 65_536
WARMUP = 3
SAMPLES = 15
SEEDS = (572, 913, 3509)
MACHINE = "iris-xe-96-fp16-1"
ATTN_ATOL = 0.004


class Case(NamedTuple):
    name: str
    kind: str
    rows: int
    depth: int
    cols: int
    heads: int = 1

    @property
    def work(self) -> int:
        """Logical bytes for a read, useful multiply-add FLOPs otherwise."""
        if self.kind == "read":
            return self.rows * MIB
        factor = 4 if self.kind == "attention" else 2
        return factor * self.heads * self.rows * self.depth * self.cols

    @property
    def memory(self) -> int:
        """Bytes of simultaneously allocated OpenCL buffers in this case."""
        if self.kind == "read":
            return self.work + LANES * 16
        m, k, n = self.rows, self.depth, self.cols
        if self.kind == "attention":
            return 2 * self.heads * (2 * m * k + 2 * k * n + m * n)
        return 2 * (m * k + k * n + m * n)


# Attention dimensions are query count, head width, key count, head count.
# Controls are scored only after the profile parameters have been reduced.
CASES = (
    Case("stream-32", "read", 32, 0, 0),
    Case("stream-128", "read", 128, 0, 0),
    Case("square-768", "square", 768, 768, 768),
    Case("square-1536", "square", 1536, 1536, 1536),
    Case("decode-qkv", "decode", 64, 1024, 3072),
    Case("decode-out", "decode", 64, 1024, 1024),
    Case("decode-up", "decode", 64, 1024, 4096),
    Case("decode-down", "decode", 64, 2048, 1024),
    Case("prefill-qkv", "prefill", 512, 1024, 3072),
    Case("prefill-out", "prefill", 512, 1024, 1024),
    Case("prefill-up", "prefill", 512, 1024, 4096),
    Case("prefill-down", "prefill", 512, 2048, 1024),
    Case("attention-short", "attention", 64, 64, 512, 8),
    Case("attention-long", "attention", 128, 64, 1024, 8),
    Case("check-1", "control", 1, 2048, 8192),
    Case("check-16", "control", 16, 2048, 8192),
    Case("check-64", "control", 64, 2048, 8192),
)


def order(seed: int) -> list[Case]:
    items = list(CASES)
    random.Random(seed).shuffle(items)
    return items
