"""Fixed inputs for the M5 Ultra experiment. Only the standard library is needed."""

import hashlib
import json
import random
import socket
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent / "m4_pro_bf16"
ARRIVALS = HERE.parent / "metal_arrivals"
MODEL = "Qwen3-0.6B-Base"
CONFIG = MODEL.lower()
MACHINE = "m5-ultra-80"
MACHINE_FILE = Path("machines") / f"{MACHINE}.yaml"
CALIBRATION = Path("calibrations/public") / f"{MACHINE}.vllm.calib.yaml"
KV_BYTES = 1 << 30
EXTRA = ["--host", "127.0.0.1", "--kv-cache-memory-bytes", str(KV_BYTES)]
CAP = {"D": 1024, "R": 4, "S": 16}
LAUNCH = {"D": "default.vllm.json", "R": "plan.vllm.json", "S": "sequences.vllm.json"}
PAIRS = ["DR", "RD", "DD", "DR", "RD", "RD", "DR", "DD", "DR", "RD"]
ORDERS = [
    "DRS",
    "RSD",
    "DSR",
    "SRD",
    "DRS",
    "RDS",
    "SDR",
    "SRD",
    "RDS",
    "DRS",
    "SDR",
    "DSR",
    "RSD",
    "SDR",
]
SHAMS = {0, 13}
SHAPES = ("G1", "G2", "G4", "U4")
C, PROMPT, OUTPUT, COUNT = 4, 128, 64, 96
# Interleave the four held-out checks with the eight c0 training points.
CAL = (
    (3, 64),
    (8, 192),
    (1, 192),
    (12, 64),
    (2, 64),
    (6, 192),
    (1, 64),
    (2, 192),
    (6, 64),
    (3, 192),
    (8, 64),
    (12, 192),
)
CHECK = {2, 8}


def stage_model(root):
    """The prior experiment pins the exact bytes. No weights are checked into git."""
    for item in read(ARRIVALS / "checkpoint.json"):
        if item["Path"] == "LICENSE":
            continue
        f = root / MODEL / item["Path"]
        assert f.stat().st_size == item["Size"]
        digest = hashlib.sha256()
        with f.open("rb") as fp:
            while buf := fp.read(1 << 20):
                digest.update(buf)
        assert digest.hexdigest() == item["Sha256"]
    assert (root / MODEL / "config.json").read_bytes() == (
        root / "models" / CONFIG / "config.json"
    ).read_bytes()


def plan_args(limit):
    return [
        "lamport",
        "plan",
        "--model",
        f"models/{CONFIG}",
        "--machine",
        str(MACHINE_FILE),
        "--devices",
        "1",
        "--concurrency",
        str(limit),
        "--context",
        str(PROMPT + OUTPUT),
        "--engine",
        "vllm",
        "--max-model-len",
        "2048",
    ]


def schedule(block):
    # A Williams square balances position and first-order carryover within a launch.
    orders = ("0132", "1203", "2310", "3021")
    for rep in range(-1, 4):
        for k in orders[(block + rep) % 4]:
            yield rep, SHAPES[int(k)]


def prompts(block, rep, shape):
    """Use distinct prompt families except for the matched G4/U4 pair."""
    index = (5 * block + rep + 1) * 10 + int(shape[-1])
    rng = random.Random(2_071_000 + index)
    for group in range(C):
        ids = [rng.randrange(500, 22000) for _ in range(PROMPT)]
        seed = 8_110_000 + 32 * index + 4 * group
        if shape == "U4":
            for child in range(4):
                yield group, child, ids, seed + child, 1
        else:
            yield group, 0, ids, seed, int(shape[-1])


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value, *, pretty=False):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    opts = {"indent": 2} if pretty else {"separators": (",", ":")}
    data = json.dumps(value, allow_nan=False, **opts)
    with p.open("x", encoding="utf-8") as f:
        f.write(data + "\n")


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")
