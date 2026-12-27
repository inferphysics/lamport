"""Public, fixed split and deterministic run order. No CUDA imports."""

from __future__ import annotations

import hashlib
import itertools
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = "rtx5060-laptop-bf16"
CARD = "NVIDIA GeForce RTX 5060 Laptop GPU"
MODEL = "qwen3-0.6b-base"
REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
WEIGHTS = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
FILES = ("plan.py", "capture.py")
RUNS = 7
STEPS = 64
GRID = {
    "fit": ((8, 16, 24), (512, 768, 1152)),
    "heldout": ((10, 12, 14, 18, 20, 22), (640, 896, 1024)),
    "boundary": ((4, 26), (384, 1280)),
}
CHECKS = ((3, 77), (6, 193))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def fingerprints() -> dict[str, str]:
    return {name: digest(HERE / name) for name in FILES}


def order(split: str, process: int) -> list[tuple[int, int]]:
    if not 0 <= process < RUNS or split not in GRID:
        raise ValueError("unknown split or process index")
    cases = list(itertools.product(*GRID[split]))
    random.Random(5060 + 101 * process + 1009 * list(GRID).index(split)).shuffle(cases)
    return cases


def seed(batch: int, prompt: int, process: int) -> int:
    return 50_602_612 + process * 1_000_003 + batch * 4093 + prompt


def kv_bytes(batch: int, prompt: int) -> int:
    # Qwen3: 28 layers, K and V, eight heads of 128 BF16 elements.
    return batch * (prompt + STEPS) * 28 * 2 * 8 * 128 * 2


FROZEN = (
    *FILES,
    "replay.py",
    "protocol.md",
    "fit.json",
    "measurements.yaml",
    NAME + ".calib.yaml",
    "check.json",
)


def freeze_files():
    return {name: digest(HERE / name) for name in FROZEN} | {
        "machine": digest(ROOT / "machines" / (NAME + ".yaml")),
        "model_config": digest(ROOT / "models" / MODEL / "config.json"),
    }
