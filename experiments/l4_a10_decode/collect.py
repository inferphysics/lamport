"""Collect paired CUDA decode blocks (C=8..20, ISL=1536..2560) on one rented card.

Adapted from ../rtx5060ti/collect.py and kit.py (#513), which adapt ../rtx4060_laptop (#356).
The held-out grid, block order, engine options and checks are theirs. Standard library only.
It never prints a timing. See PROTOCOL.md.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import itertools
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

from cards import Card

HERE = Path(__file__).resolve().parent
GRID = {
    "fit": ([1536, 2048, 2560], [8, 11, 13, 16]),
    "heldout": ([1792, 2304], [10, 12, 14, 18, 20]),
}
# Above 16 columns llama.cpp b13708 multiplies F16 matrices with cuBLAS instead of its own kernel.
# The main score is the held-out points up to here. The others are scored and reported apart.
MAIN_MAX_BATCH = 16
# Practice runs only: no prompt length or batch size of the held-out split appears here.
PRACTICE = {
    "practice": {
        "practice_fit": ([1536, 2560], [8, 16, 24]),
        "practice": ([2048], [9, 11, 13, 17, 21]),
    },
    # Batches in multiples of 8 against other even ones, at the same three prompts.
    "practice2": {
        "practice2_eights": ([1536, 2048, 2560], [8, 16, 24, 32]),
        "practice2_evens": ([1536, 2048, 2560], [22, 26, 28, 30]),
    },
    # Does studying batches that are not multiples of 8 predict new ones? Fixed before it ran.
    "practice3": {
        "practice3_fit": ([1536, 2560], [9, 13, 17, 22]),
        "practice3": ([2048], [11, 15, 19, 21]),
    },
    # The last one: study both kinds of batch. Fixed before it ran.
    "practice4": {
        "practice4_fit": ([1536, 2560], [8, 11, 16, 22, 24]),
        "practice4": ([2048], [9, 13, 15, 17, 19, 21]),
    },
}
SPLITS = {**GRID, **{k: v for grid in PRACTICE.values() for k, v in grid.items()}}
# llama.cpp rounds cached context up to a multiple of 256, so every prompt above is one.
CELLS = 2816  # per-sequence KV cells: max prompt 2560 + 64 steps, rounded up to 256
BLOCKS, PRACTICE_BLOCKS = 12, 4
WARM, STEPS = 32, 64
OPTIONS = (
    "-dev CUDA0 -ngl 99 -fa on -ctk f16 -ctv f16 -kvo -no-kvu -t 2 -tb 2 "
    "--poll 0 --poll-batch 0 -b 2048 -ub 512 --output-format jsonl "
    "--log-verbosity 4 --no-log-timestamps --log-colors off"
)
EXPECTED = {
    "n_batch": 2048,
    "n_ubatch": 512,
    "flash_attn": 1,
    "is_pp_shared": 0,
    "n_gpu_layers": 99,
    "n_threads": 2,
    "n_threads_batch": 2,
    "tg": STEPS,
}
EXPECTED_KV_MAX = {split: CELLS * max(batches) for split, (_, batches) in SPLITS.items()}
MAX_TEMP_C, MIN_FREE_MIB, MAX_UTIL_PCT = 72, 11000, 10
IDLE_SAMPLES = 3
TIME_LIMIT_S = 55 * 60  # stop after block 1 if 12 blocks would not fit in this
FIELDS = ["block", "pp", "tg", "pl", "n_kv", "t_pp", "speed_pp", "t_tg", "speed_tg", "t", "speed"]
GPU_FIELDS = [
    "temp_c",
    "power_w",
    "sm_mhz",
    "mem_mhz",
    "mem_free_mib",
    "util_pct",
    "pstate",
    "throttle",
]
TELEMETRY_FIELDS = ["utc", "phase", "split", "block", *GPU_FIELDS]
FROZEN_CODE = ["PROTOCOL.md", "cards.py", "collect.py", "probe.py", "replay.py", "vm_run.sh"]
HASHED = ("fit.csv", "heldout.csv", "probe.json", "run.json")


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(4 * 1024**2):
            digest.update(buf)
    return digest.hexdigest()


def save_json(path: Path, doc: object) -> None:
    path.write_text(json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="ascii")


def design(split: str, block: int) -> tuple[list[int], list[int]]:
    def rotate(values: list[int]) -> list[int]:
        pos = (block - 1) % len(values)
        return values[pos:] + values[:pos]

    prompts, batches = SPLITS[split]
    return [WARM, *rotate(prompts)], rotate(batches)


def check_rows(rows, split: str, block: int) -> None:
    expected = list(itertools.product(*design(split, block)))
    if [(int(r["pp"]), int(r["pl"])) for r in rows] != expected:
        raise ValueError(f"{split} {block}: incomplete or unordered grid")
    for r in rows:
        pp, pl = int(r["pp"]), int(r["pl"])
        if int(r["block"]) != block or int(r["tg"]) != STEPS or int(r["n_kv"]) != pl * (pp + STEPS):
            raise ValueError("invalid block or token count")
        for length, phase in ((STEPS, "tg"), (pp, "pp")):
            seconds = float(r[f"t_{phase}"])
            count = seconds * float(r[f"speed_{phase}"])
            if seconds <= 0 or not math.isclose(count, pl * length, rel_tol=2e-5):
                raise ValueError("inconsistent time and throughput")


def query_gpu() -> dict[str, str]:
    fields = (
        "name,driver_version,temperature.gpu,power.draw,"
        "clocks.current.graphics,clocks.current.memory,memory.free,utilization.gpu,"
        "pstate,clocks_event_reasons.active"
    )
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"], text=True
    ).strip()
    if "\n" in info:
        raise RuntimeError("expected one GPU")
    return dict(zip(["name", "driver", *GPU_FIELDS], map(str.strip, info.split(",")), strict=True))


def refusal(g: dict[str, str]) -> list[str]:
    """Why a process must not start now. Empty means go."""
    temp, free, util = (float(g[k]) for k in ("temp_c", "mem_free_mib", "util_pct"))
    return [
        why
        for bad, why in (
            (temp > MAX_TEMP_C, f"{temp:.0f} C"),
            (free < MIN_FREE_MIB, f"{free:.0f} MiB free"),
            (util > MAX_UTIL_PCT, f"{util:.0f}% busy"),
        )
        if bad
    ]


def wait_gpu_ready(card: Card, driver: str | None = None, max_wait_s: int = 600) -> dict[str, str]:
    """Return once IDLE_SAMPLES readings in a row, 2 s apart, pass every gate."""
    deadline = time.monotonic() + max_wait_s
    passed = 0
    while True:
        time.sleep(2)
        g = query_gpu()
        if g["name"] != card.gpu or driver not in (None, g["driver"]):
            raise RuntimeError(f"unexpected card or driver: {g['name']}, {g['driver']}")
        why = refusal(g)
        passed = 0 if why else passed + 1
        if passed >= IDLE_SAMPLES:
            return g
        if time.monotonic() >= deadline:
            raise RuntimeError("GPU not idle: " + ", ".join(why))


def log_telemetry(out: Path, phase: str, split: str, block: int, g: dict[str, str]) -> None:
    path = out / "telemetry.csv"
    new = not path.exists()
    with path.open("a", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, TELEMETRY_FIELDS, lineterminator="\n")
        if new:
            writer.writeheader()
        state = {k: g[k] for k in GPU_FIELDS}
        writer.writerow({"utc": utc(), "phase": phase, "split": split, "block": block, **state})


def verify_engine_log(log: str, card: Card) -> None:
    for required in (
        rf"using device CUDA0 \({re.escape(card.gpu)}\)",
        r"offloaded 29/29 layers to GPU",
        r"CUDA0 KV buffer size",
        r"K \(f16\).+V \(f16\)",
        r"flash_attn\s*=\s*(enabled|1|on)",
        r"kv_unified\s*=\s*(false|0)",
        r"file type\s*=\s*F16",
    ):
        if not re.search(required, log):
            raise RuntimeError(f"missing engine evidence: {required}")


def parse(stdout: str, split: str, block: int) -> list[dict[str, object]]:
    rows = []
    for line in filter(str.strip, stdout.splitlines()):
        data = json.loads(line, parse_float=str)
        wrong = {k: data[k] for k, v in EXPECTED.items() if data[k] != v}
        if wrong or data["n_kv_max"] != EXPECTED_KV_MAX[split]:
            raise RuntimeError(f"unexpected engine settings: {wrong or data['n_kv_max']}")
        rows.append({"block": block, **{key: data[key] for key in FIELDS[1:]}})
    check_rows(rows, split, block)
    return rows


def collect_half(card: Card, bench: Path, model: Path, out: Path, split: str, block: int,
                 driver: str) -> None:  # fmt: skip
    """One fresh process for one split. Writes its rows only if all of them are valid."""
    log_telemetry(out, "pre", split, block, wait_gpu_ready(card, driver))
    pp, pl = (",".join(map(str, x)) for x in design(split, block))
    cmd = [str(bench), "-m", str(model), *OPTIONS.split()]
    cmd += ["-c", str(EXPECTED_KV_MAX[split]), "-npp", pp, "-npl", pl, "-ntg", str(STEPS)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900, check=False)
    (out / "engine.log").write_text(proc.stderr, encoding="utf-8")
    proc.check_returncode()
    log_telemetry(out, "post", split, block, query_gpu())
    verify_engine_log(proc.stderr, card)
    rows = parse(proc.stdout, split, block)
    path = out / f"{split}.csv"
    with path.open("a", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
        if block == 1:
            writer.writeheader()
        writer.writerows(rows)


def run_all(card: Card, bench: Path, model: Path, out: Path, saved=lambda: None,
            practice: str = "", host: str = "Modal") -> None:  # fmt: skip
    """One whole run on one card, in one go. ``saved`` runs after every block."""
    grid, blocks = (PRACTICE[practice], PRACTICE_BLOCKS) if practice else (GRID, BLOCKS)
    if (out / "run.json").exists():
        raise SystemExit(f"{out} already holds a run; see PROTOCOL.md, Single shot")
    out.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    driver = query_gpu()["driver"]
    save_json(out / "run.json", {
        "card": card.gpu,
        "practice": practice,
        "host": host,
        "driver": driver,
        "started_utc": utc(),
        "model_sha256": sha256_file(model),
        "kit_sha256": {name: sha256_file(HERE / name) for name in FROZEN_CODE},
    })  # fmt: skip
    saved()
    wait_gpu_ready(card, driver)
    probe = subprocess.run(
        [sys.executable, "-B", str(HERE / "probe.py"), card.key],
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode:
        raise RuntimeError(f"probe failed: {probe.stderr[-500:]}")
    save_json(out / "probe.json", json.loads(probe.stdout))
    for block in range(1, blocks + 1):
        start = time.monotonic()
        for split in list(grid)[:: 1 if block % 2 else -1]:
            try:
                collect_half(card, bench, model, out, split, block, driver)
            except (RuntimeError, ValueError, subprocess.SubprocessError) as first:
                with (out / "failures.txt").open("a", encoding="ascii") as f:
                    f.write(f"{utc()} {split} block {block}: {type(first).__name__}\n")
                collect_half(card, bench, model, out, split, block, driver)  # once more, then stop
        saved()
        print(f"{card.key}: block {block} of {blocks} recorded", flush=True)
        if block == 1:
            need = time.monotonic() - began + (blocks - 1) * (time.monotonic() - start)
            if need > TIME_LIMIT_S:
                raise RuntimeError(f"{blocks} blocks would take {need / 60:.0f} minutes: stopped")
    save_json(out / "hashes.json", {
        name: sha256_file(out / name) for name in HASHED if (out / name).exists()
    })  # fmt: skip
    saved()
