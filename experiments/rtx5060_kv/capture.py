"""Two disjoint llama-batched-bench sweeps. Run from the repository root, see protocol.md."""

from __future__ import annotations

import argparse
import csv
import ctypes
import itertools
import json
import math
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from experiments.rtx5060ti import collect as bench

HERE = Path(__file__).resolve().parent
CARD = "NVIDIA GeForce RTX 5060 Laptop GPU"
DRIVER = "596.36"
MODEL_FILE = "Qwen3-0.6B-Base-BF16.gguf"
EXE_SHA = "fdf855c3f9d0fb3893e7606591f20273af84df6bb30b3f256354419226afde94"
RUNS, CELLS = 8, 1792
WARM, STEPS = bench.WARM, bench.STEPS
# Prompts, then concurrent sequences. Each process visits the full Cartesian product.
GRID = {
    "fit": ([512, 1024, 1536], [4, 8, 12]),
    "heldout": ([704, 736, 768, 1216, 1248, 1280], [5, 7, 9, 11]),
    # Follow-up only. No batches from either scored split, see protocol.md.
    "control": ([640, 704, 768, 832, 1152, 1216, 1280, 1344], [6, 10]),
}
FLAGS = bench.OPTIONS.replace("-ctk f16 -ctv f16", "-ctk bf16 -ctv bf16")
SENSORS = ["block", "phase", "utc", *bench.TELEMETRY_FIELDS[4:]]


def design(split, block):
    """Rotate each adjacent pair of runs and reverse both axes in the second run."""

    def order(values):
        i = (block // 2) % len(values)
        rotated = values[i:] + values[:i]
        return rotated if block % 2 == 0 else rotated[::-1]

    prompts, batches = GRID[split]
    return [WARM, *order(prompts)], order(batches)


def check_rows(rows, split, block):
    expected = list(itertools.product(*design(split, block)))
    if [(int(r["pp"]), int(r["pl"])) for r in rows] != expected:
        raise ValueError(f"{split} block {block}: missing, repeated or reordered work")
    for r, (prompt, batch) in zip(rows, expected, strict=True):
        if int(r["block"]) != block or int(r["tg"]) != STEPS:
            raise ValueError("wrong block or decode length")
        if int(r["n_kv"]) != (prompt + STEPS) * batch:
            raise ValueError("wrong logical KV size")
        for suffix, count in (("_pp", prompt), ("_tg", STEPS), ("", prompt + STEPS)):
            seconds, rate = float(r["t" + suffix]), float(r["speed" + suffix])
            if seconds <= 0 or not math.isclose(seconds * rate, count * batch, rel_tol=2e-5):
                raise ValueError("time and token rate disagree")
        if not math.isclose(float(r["t"]), float(r["t_pp"]) + float(r["t_tg"]), abs_tol=2e-6):
            raise ValueError("prefill and decode do not sum to total time")


def check_log(log, sequences):
    for pattern in (
        rf"using device CUDA0 \({re.escape(CARD)}\)",
        r"offloaded 29/29 layers to GPU",
        r"file type\s*=\s*BF16",
        r"flash_attn\s*=\s*enabled",
        r"kv_unified\s*=\s*false",
        rf"n_ctx_seq\s*=\s*{CELLS}\b",
        rf"n_seq_max\s*=\s*{sequences}\b",
        r"CUDA0 KV buffer size",
        r"K \(bf16\).+V \(bf16\)",
    ):
        if not re.search(pattern, log):
            raise ValueError(f"missing engine evidence: {pattern}")


def ready(gpu):
    return (
        float(gpu["temp_c"]) <= 63
        and float(gpu["mem_free_mib"]) >= 4700
        and float(gpu["util_pct"]) <= 20
    )


def sample(wait=False):
    deadline = time.monotonic() + 300
    while True:
        # First byte of SYSTEM_POWER_STATUS is ACLineStatus (1 means online).
        power = ctypes.create_string_buffer(12)
        if not ctypes.windll.kernel32.GetSystemPowerStatus(power) or power.raw[0] != 1:
            raise RuntimeError("AC power required")
        gpu = bench.query_gpu()
        if (gpu.pop("name"), gpu.pop("driver")) != (CARD, DRIVER):
            raise ValueError("unexpected GPU or driver")
        if not wait or ready(gpu):
            return {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), **gpu}
        if time.monotonic() > deadline:
            raise TimeoutError("GPU busy, hot or low on free memory")
        time.sleep(3)


def run(exe, model, split, block, out):
    prompts, batches = design(split, block)
    capacity = CELLS * max(batches)
    cmd = [str(exe), "-m", str(model), *FLAGS.split(), "-c", str(capacity)]
    cmd += ["-npp", ",".join(map(str, prompts)), "-npl", ",".join(map(str, batches))]
    cmd += ["-ntg", str(STEPS)]
    proc = subprocess.run(cmd, capture_output=True, check=True, timeout=300)
    # Preserve the original JSONL locally even if a later validation fails.
    with (out / f"{split}-{block}.jsonl").open("xb") as stream:
        stream.write(proc.stdout)
    check_log(proc.stderr.decode(errors="replace"), max(batches))
    return parse(proc.stdout, split, block, capacity)


def parse(stdout, split, block, capacity):
    rows = []
    for raw in stdout.splitlines():
        if not raw.strip():  # b13708 ends its JSONL output with a blank line.
            continue
        row = json.loads(raw, parse_float=str)
        if row["n_kv_max"] != capacity or any(row[k] != v for k, v in bench.EXPECTED.items()):
            raise ValueError("unexpected engine configuration")
        rows.append({"block": block, **{k: row[k] for k in bench.FIELDS[1:]}})
    check_rows(rows, split, block)
    return rows


def append(path, fields, rows, first):
    with path.open("x" if first else "a", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        if first:
            writer.writeheader()
        writer.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=GRID)
    cli.add_argument("assets", type=Path, help="model and build/ with the two extracted ZIPs")
    cli.add_argument("out", type=Path, help="keep local captures outside the source tree")
    args = cli.parse_args()
    split, out = args.split, args.out
    out.mkdir(exist_ok=True, parents=True)
    raw, sensors = out / f"{split}.csv", out / f"{split}-gpu.csv"
    if raw.exists() or sensors.exists() or any(out.glob(f"{split}-*.jsonl")):
        cli.error("refusing to overwrite a capture")
    if split == "heldout" and not (out / "forecast.csv").is_file():
        cli.error("run the fit and freeze its forecast first")
    if split == "control" and not (out / "results.csv").is_file():
        cli.error("complete the scored experiment before the follow-up")
    exe = args.assets / "build" / "llama-batched-bench.exe"
    model = args.assets / MODEL_FILE
    sources = json.loads((HERE / "downloads.json").read_text(encoding="utf-8"))
    if (
        bench.sha256_file(exe) != EXE_SHA
        or bench.sha256_file(model) != sources[MODEL_FILE]["sha256"]
    ):
        cli.error("benchmark or GGUF digest mismatch")
    for block in range(RUNS):
        before = sample(wait=True)
        print(f"{split} {block + 1}/{RUNS} {before['utc']}", flush=True)
        rows = run(exe, model, split, block, out)
        after = sample()
        append(raw, bench.FIELDS, rows, block == 0)
        append(
            sensors,
            SENSORS,
            [
                {"block": block, "phase": "pre", **before},
                {"block": block, "phase": "post", **after},
            ],
            block == 0,
        )


if __name__ == "__main__":
    main()
