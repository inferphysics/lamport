"""Fixed inputs for the M5 Ultra experiment. Only the standard library is needed."""

import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUITE = HERE.parent / "m4_pro_bf16"
ARRIVALS = HERE.parent / "metal_arrivals"
MODEL = "Qwen3-0.6B-Base"
CONFIG = MODEL.lower()
MACHINE = "m5-ultra-80"
MACHINE_FILE = Path("machines") / f"{MACHINE}.yaml"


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


BLOCKS = 12
STEPS = 64
WARM = 8
STRIDE = 256
GRID = {"fit": ((11, 15), (512, 1024, 1536)), "test": ((12, 13, 14), (768, 1280))}
PERM = {"fit": ("WX", "XW"), "test": ("WXR", "WRX", "XWR", "XRW", "RWX", "RXW")}


def pairs(split):
    batches, bounds = GRID[split]
    return [(b, t) for b in batches for t in bounds]


def order(split, block):
    assert 0 <= block < BLOCKS
    data = pairs(split)
    perms = PERM[split]
    for delta in (0, 1, 5, 2, 4, 3):
        i = (block + delta) % len(data)
        for arm in perms[(block + i) % len(perms)]:
            yield (*data[i], arm)


def live(t, arm):
    assert arm in ("W", "X", "R")
    return t - STEPS + int(arm != "W")


def inputs(block, batch, t, arm):
    # Fresh seed per row, so W is the row-wise prefix of X even in a batch.
    n = live(t, arm) - WARM
    rows = []
    for row in range(batch):
        rng = random.Random(f"growth.1.{block}.{batch}.{t}.{row}")
        rows.append([rng.randrange(500, 22000) for _ in range(n)])
    return rows


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("ascii")).hexdigest()


def verify_weights(path):
    manifest = read(ARRIVALS / "checkpoint.json")
    for item in manifest:
        file = path / item["Path"]
        assert file.stat().st_size == item["Size"], file.name
        with file.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == item["Sha256"], file.name
    config = HERE.parents[1] / "models" / CONFIG / "config.json"
    assert (path / "config.json").read_bytes() == config.read_bytes()
    assert {f.name for f in path.glob("*.safetensors")} == {"model.safetensors"}
    return next(item["Sha256"] for item in manifest if item["Path"] == "model.safetensors")
