"""Fixed shapes and operation counts shared by capture and offline replay."""

from __future__ import annotations

from typing import NamedTuple

RESTARTS = 3
WARMUP = 4
REPEATS = 21
SEED = 3600
MACHINE = "m4-pro-20-bf16"


class Case(NamedTuple):
    name: str
    group: str
    shape: tuple[int, ...]

    def work(self) -> int:
        """Input bytes for reads, useful matrix FLOPs for compute."""
        if self.group == "read":
            return self.shape[0] * 4
        if self.group == "attention":
            batch, heads, _, queries, keys, width = self.shape
            return 4 * batch * heads * queries * keys * width
        rows, inner, cols = self.shape
        return 2 * rows * inner * cols


def cases() -> list[Case]:
    suite = [Case(f"read-{mib}", "read", (mib * 2**18,)) for mib in (128, 256, 512)]
    suite.extend(Case(f"gemm-{n}", "square", (n, n, n)) for n in (1024, 2048, 3072, 4096))
    projections = {
        "qkv": (2048, 4096),
        "out": (2048, 2048),
        "gate-up": (2048, 12288),
        "down": (6144, 2048),
    }
    for group, rows in (("decode", 128), ("prefill", 1024)):
        suite.extend(
            Case(f"{group}-{k}", group, (rows, *shape)) for k, shape in projections.items()
        )
    for q, k in ((256, 1024), (1024, 2048)):
        suite.append(Case(f"attention-{q}-{k}", "attention", (1, 16, 8, q, k, 128)))
    # Fresh shapes for a check of the two-term roofline. Keep out of every estimate.
    for rows in (1, 8, 32):
        suite.append(Case(f"control-{rows}", "control", (rows, 4096, 16384)))
    return suite


def order(i: int) -> list[Case]:
    items = cases()
    if i == 1:
        return items[::-1]
    if i == 2:
        split = len(items) // 2
        return items[split:] + items[:split]
    if i == 0:
        return items
    raise ValueError("restart must be 0, 1 or 2")
