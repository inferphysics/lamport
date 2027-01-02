"""Experimental design and CPU checks for the desktop SmolLM3 run."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MACHINE = "rtx4090-1"
MODEL = "smollm3-3b"
GPU = "NVIDIA GeForce RTX 4090"
DRIVER = "616.92"
ENV = f"Windows x64, NVIDIA {DRIVER}, llama.cpp b13708 CUDA 12.4, SmolLM3 F16, F16 KV, FA"
PROFILE = ROOT / "machines" / f"{MACHINE}.yaml"
CONFIG = ROOT / "models" / MODEL / "config.json"
CAL = f"{MACHINE}.calib.yaml"
PROBE = HERE.parent / "rtx5070ti_laptop" / "probe.py"
WEIGHTS = "8e6ad54cf7426bd8318df06597357deef1bd758e27fbed2ed87ef39ed96e6f74"
ENGINE = "8e09b835020e2147dfed02ee4d19ecd3b64a6c28807bcc651f8fa627dc34f387"
SLAB = "b97a8750d1bb283168041fcd8e4c8713da4dce24e3d8d3eff316a60842322ee6"
SIZES = (384, 512, 768)
STEPS, WARM, CAP = 128, 32, 1536
GRID = {
    "pilot": ((3,), (256,)),
    "fit": ((18, 24, 30), (384, 896, 1408)),
    "evaluation": ((16, 20, 22, 26, 28, 32), (640, 1152)),
}
BOUNDARY = {16, 32}
BLOCKS = {k: len(c) * len(n) for k, (c, n) in GRID.items()}
FLAG_TEXT = (
    "-dev CUDA0 -ngl 99 -fa on -ctk f16 -ctv f16 -kvo -no-kvu -t 2 -tb 2 "
    "--poll 0 --poll-batch 0 -b 2048 -ub 512 --output-format jsonl "
    "--log-verbosity 4 --no-log-timestamps --log-colors off"
)
FLAGS = FLAG_TEXT.split()
FIXED = {
    "n_batch": 2048,
    "n_ubatch": 512,
    "flash_attn": 1,
    "is_pp_shared": 0,
    "n_gpu_layers": 99,
    "n_threads": 2,
    "n_threads_batch": 2,
    "tg": STEPS,
}


def require(ok: bool, why: str) -> None:
    if not ok:
        raise ValueError(why)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(8 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def fingerprint(values: dict) -> str:
    raw = json.dumps(values, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def stamp(value: str) -> datetime:
    t = datetime.fromisoformat(value)
    require(t.tzinfo == timezone.utc, "expected UTC timestamp")
    return t


def design(phase: str, block: int):
    cs, ps = GRID[phase]
    require(type(block) is int and 0 <= block < BLOCKS[phase], "block outside grid")
    i, j = divmod(block, len(cs))
    return cs[j:] + cs[:j], (WARM, *ps[i:], *ps[:i])


def flags(phase: str, block: int):
    batch, prompts = design(phase, block)
    return [
        *FLAGS,
        "-c",
        str(max(batch) * CAP),
        "-npp",
        ",".join(map(str, prompts)),
        "-npl",
        ",".join(map(str, batch)),
        "-ntg",
        str(STEPS),
    ]


def check_row(row: dict, context: int, batch: int, prompt: int):
    fixed = FIXED | {
        "n_kv_max": context,
        "pl": batch,
        "pp": prompt,
        "n_kv": batch * (prompt + STEPS),
    }
    keys = {"t", "t_pp", "t_tg", "speed", "speed_pp", "speed_tg"}
    require(row.keys() == keys | fixed.keys(), "unexpected JSONL fields")
    for k, v in fixed.items():
        require(type(row[k]) is int and row[k] == v, f"wrong benchmark field {k}")
    for k in keys:
        require(type(row[k]) in (int, float) and math.isfinite(row[k]) and row[k] > 0, k)
    for suffix, count in (("_pp", prompt), ("_tg", STEPS), ("", prompt + STEPS)):
        tokens = row["t" + suffix] * row["speed" + suffix]
        require(
            math.isclose(tokens, batch * count, rel_tol=2e-5), "rate disagrees with token count"
        )
    require(
        math.isclose(row["t"], row["t_pp"] + row["t_tg"], abs_tol=3e-6, rel_tol=1e-6),
        "phase times disagree",
    )


def observations(phase: str, block: int, rows: list[dict]):
    cs, ps = design(phase, block)
    require(len(rows) == len(cs) * len(ps), "missing or extra rows")
    scores = {}
    for row, (p, c) in zip(rows, product(ps, cs), strict=True):
        check_row(row, max(cs) * CAP, c, p)
        if p != WARM:
            scores[c, p] = row["t_tg"] / STEPS
    return scores


def check_sensor(sample: dict):
    require(sample["gpu"] == GPU and sample["driver"] == DRIVER, "wrong hardware or driver")
    require(0 <= sample["load_pct"] <= 100 and 0 < sample["temp_c"] < 100, "sensor range")
    require(0 < sample["free_mib"] <= sample["total_mib"] <= 24576, "VRAM range")
    require(
        0 < sample["power_w"] < 1000 and sample["sm_mhz"] > 0 and sample["mem_mhz"] > 0,
        "clock or power range",
    )
    return stamp(sample["utc"])


def ready(sample: dict):
    check_sensor(sample)
    return sample["free_mib"] >= 16 * 1024 and sample["temp_c"] <= 60 and sample["load_pct"] <= 10


def check_device(dev: dict):
    require(dev["name"] == GPU and (dev["cc_major"], dev["cc_minor"]) == (8, 9), "device mismatch")
    require(dev["sm"] == 128 and dev["warp"] == 32 and dev["bus_bits"] == 384, "device attributes")
    require(
        dev["l2_bytes"] == 72 * (1 << 20) and 24_000_000_000 <= dev["visible_bytes"] <= 24 << 30,
        "cache or device capacity",
    )
    require(dev["cuda_driver_api"] >= 12040, "CUDA API")


def bandwidth(data: dict):
    check_device(data["device"])
    require(
        ready(data["before"]) and check_sensor(data["before"]) < check_sensor(data["after"]),
        "probe telemetry",
    )
    require(data["checked"] == 45 and data["slab_sha256"] == SLAB, "probe checks")
    require(data["readings"].keys() == {str(m) for m in SIZES}, "wrong bandwidth sizes")
    runs = []
    for mib in SIZES:
        row = data["readings"][str(mib)]
        require(len(row["warm_ms"]) == 4 and len(row["timed_ms"]) == 11, "sample count")
        require(
            all(type(t) in (int, float) and 0 < t < 250 for t in row["warm_ms"] + row["timed_ms"]),
            "invalid event time",
        )
        runs.extend(
            {"tier": "gddr", "bytes": mib << 20, "seconds": ms / 1000} for ms in row["timed_ms"]
        )
    return runs


def evidence(log: str, phase: str) -> list[str]:
    largest = max(GRID[phase][0])
    # Keep only matched device/shape fragments, never paths or a machine identifier.
    conditions = (
        rf"using device CUDA0 \({re.escape(GPU)}\)",
        r"offloaded 37/37 layers to GPU",
        r"CUDA0 KV buffer size\s*=\s*[\d.]+ MiB",
        r"K \(f16\):\s*[\d.]+ MiB, V \(f16\):\s*[\d.]+ MiB",
        r"flash_attn\s*=\s*(?:enabled|1|on)\b",
        r"kv_unified\s*=\s*(?:false|0)\b",
        r"file type\s*=\s*F16\b",
        rf"n_ctx_seq\s*=\s*{CAP}\b",
        rf"n_seq_max\s*=\s*{largest}\b",
    )
    matched = []
    for pattern in conditions:
        found = re.search(pattern, log)
        if not found:
            raise ValueError(f"missing engine log evidence {pattern}")
        matched.append(found[0])
    return matched


def check_block(record: dict, phase: str, block: int):
    require(record["phase"] == phase and record["block"] == block, "unexpected block")
    require(record["args"] == flags(phase, block), "flags changed")
    require(record["engine"] == ENGINE and record["weights"] == WEIGHTS, "inputs changed")
    require(ready(record["before"]), "GPU in use")
    elapsed = check_sensor(record["after"]) - check_sensor(record["before"])
    times = observations(phase, block, record["rows"])
    require(sum(r["t"] for r in record["rows"]) <= elapsed.total_seconds() + 0.01, "elapsed")
    fragments = record["log"]
    require(evidence("\n".join(fragments), phase) == fragments, "log check")
    return times
