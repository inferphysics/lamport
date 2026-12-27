"""Pre-specified, resident BF16 workloads. All sizes are independent of the timings."""

from __future__ import annotations

from typing import NamedTuple

NAME = "rtx5060-laptop-bf16"
DEVICE = "NVIDIA GeForce RTX 5060 Laptop GPU"
SEEDS = (50601, 50602, 50603, 50604, 50605)
WARM = 6
SAMPLES = 21
# models/llama-3.2-1b/config.json: hidden 2048, 32 query and 8 KV heads of width 64.
H, Q, KV, D, FFN = 2048, 32, 8, 64, 8192
# A sweep of resident linear layers, not an autoregressive forward pass.
LINEARS = ((H, (Q + 2 * KV) * D), (H, H), (H, 2 * FFN), (FFN, H))
WEIGHTS = sum(k * n for k, n in LINEARS)


class Probe(NamedTuple):
    kind: str
    size: int

    @property
    def name(self) -> str:
        return f"{self.kind}-{self.size}"

    def work(self) -> int:
        """Logical input bytes for reductions, useful FLOPs otherwise."""
        n = self.size
        if self.kind == "read":
            return n * 2**20
        if self.kind == "dense":
            return 2 * n**3
        if self.kind == "causal":
            return 4 * Q * D * (n * (n + 1) // 2)
        return 2 * n * WEIGHTS


PROBES = tuple(
    Probe(kind, n)
    for kind, sizes in (
        ("read", [128, 256, 512]),
        ("dense", [2048, 4096, 6144]),
        ("decode", [128]),
        ("prefill", [1024]),
        ("causal", [512, 1024, 2048]),
        ("holdout", [1, 8, 32, 256, 512]),
    )
    for n in sizes
)


def schedule(run: int) -> tuple[Probe, ...]:
    """Reverse alternate sweeps and vary which family runs on a cold card."""
    if not 0 <= run < len(SEEDS):
        raise ValueError("run must be 0 to 4")
    items = PROBES[::-1] if run % 2 else PROBES
    pivot = (0, 0, 6, 4, 10)[run]
    return items[pivot:] + items[:pivot]
