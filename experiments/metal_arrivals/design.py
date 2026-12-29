"""Frozen treatments. Every scheduled stream is finite and independent of completions."""

import hashlib
import json
import random
from itertools import accumulate
from pathlib import Path

from lamport import bench

HERE = Path(__file__).resolve().parent
MODEL = "Qwen3-0.6B-Base"
CONFIG = "qwen3-0.6b-base"
MACHINE = "m4-pro-16"
KV = 1 << 30
EXTRA = ["--host", "127.0.0.1", "--kv-cache-memory-bytes", str(KV)]
C, PROMPT, OUTPUT, LENGTH = 4, 128, 64, 1024
CLOSED, CLOCK = 128, 96
SHORT, LONG = 20_000, 1_350_000  # microseconds
PAIRS = ("DP", "PD", "DD", "PD", "DP", "PD", "DP", "DD", "DP", "PD")
CELLS = {"A": "DS", "B": "PS", "C": "DB", "D": "PB"}
# Williams squares. Shuffle whole rows per square, preserving balance in each epoch.
SQUARE = ("ABDC", "BCAD", "CDBA", "DACB")
SHAMS = (0, 13)
# Design points held out from the fit. No calibration data from C=4 or prompt=128.
TRAIN = ((1, 64), (6, 192), (2, 512), (8, 64), (1, 512), (6, 64), (2, 192), (8, 512))
CHECK = ((1, 192), (6, 512), (2, 64), (8, 192))
CAL = (
    TRAIN[0],
    TRAIN[1],
    CHECK[0],
    TRAIN[2],
    TRAIN[3],
    CHECK[1],
    TRAIN[4],
    TRAIN[5],
    CHECK[2],
    TRAIN[6],
    TRAIN[7],
    CHECK[3],
)


def blocks():
    """Each row gets a fresh seed. The two outer rows run D in all four slots."""
    rng = random.Random(32161227)
    rows = ["ABDC"]
    for _ in range(3):
        order = list(SQUARE)
        rng.shuffle(order)
        rows.extend(order)
    rows.append("CDBA")
    return rows


def slots(block):
    for label in blocks()[block]:
        arm, pattern = CELLS[label]
        yield label, "D" if block in SHAMS else arm, pattern


def offsets(pattern):
    """Last gap is long in both periodic trains. Drop it from both finite windows."""
    if pattern not in ("S", "B"):
        raise ValueError(pattern)
    cycle = [SHORT, SHORT, SHORT, LONG] * 4 if pattern == "S" else [SHORT] * 12 + [LONG] * 4
    gaps = cycle * (CLOCK // len(cycle))
    return list(accumulate(gaps[:-1], initial=0))


def prompts(seed, count, length=PROMPT):
    rng = random.Random(seed ^ 0x5EED)  # same generator as bench.measure
    return [[rng.randrange(*bench.TOKEN_IDS) for _ in range(length)] for _ in range(count)]


def digest(value):
    data = json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def closed_seed(pair):
    return 321600 + pair


def clock_seed(block):
    return 322600 + block


def cal_seed(cell):
    return 323600 + cell


def manifest():
    rows = []
    for k in range(len(blocks())):
        seed = clock_seed(k)
        rows.append(
            {
                "seed": seed,
                "slots": list(slots(k)),
                "sham": k in SHAMS,
                "prompt_sha256": digest(prompts(seed, C + CLOCK)),
            }
        )
    return {
        "closed": [
            {
                "order": order,
                "seed": closed_seed(k),
                "prompt_sha256": digest(prompts(closed_seed(k), C + CLOSED)),
            }
            for k, order in enumerate(PAIRS)
        ],
        "clock": rows,
        "offsets_us": {pattern: offsets(pattern) for pattern in ("S", "B")},
        "calibration": [
            {"seed": cal_seed(k), "clients": c, "prompt": p, "fit": (c, p) in TRAIN}
            for k, (c, p) in enumerate(CAL)
        ],
    }


if __name__ == "__main__":
    print(json.dumps(manifest(), indent=2))
