"""Collect one paired block on the specified card. Output is separate from the checkout."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
import subprocess
import time
from pathlib import Path

GRID = {
    "fit": ([128, 512, 1024], [1, 4, 8]),
    "heldout": ([256, 768], [2, 3, 5, 6, 7]),
}
BLOCKS = 8
WARM, STEPS = 32, 64
OPTIONS = (
    "-dev Vulkan0 -ngl 99 -fa on -ctk f16 -ctv f16 -kvo -no-kvu -t 2 -tb 2 "
    "--poll 0 --poll-batch 0 -c 14336 -b 2048 -ub 512 --output-format jsonl "
    "--log-verbosity 4 --no-log-timestamps --log-colors off"
)
EXPECTED = {
    "n_kv_max": 14336,
    "n_batch": 2048,
    "n_ubatch": 512,
    "flash_attn": 1,
    "is_pp_shared": 0,
    "n_gpu_layers": 99,
    "n_threads": 2,
    "n_threads_batch": 2,
    "tg": STEPS,
}
# Each data row preserves the numbers from stdout. No host names or paths.
FIELDS = ["block", "pp", "tg", "pl", "n_kv", "t_pp", "speed_pp", "t_tg", "speed_tg", "t", "speed"]


def design(split, block):
    def rotate(values):
        pos = (block - 1) % len(values)
        return values[pos:] + values[:pos]

    prompts, batches = GRID[split]
    return [WARM, *rotate(prompts)], rotate(batches)


def check_rows(rows, split, block):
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


def check_gpu():
    # Let the driver's utilization sample roll past the preceding invocation.
    time.sleep(2)
    fields = "name,driver_version,temperature.gpu,memory.free,utilization.gpu"
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"], text=True
    )
    name, driver, temp, avail, util = info.strip().split(", ")
    if (name, driver) != ("NVIDIA GeForce RTX 4060", "610.88"):
        raise RuntimeError("check card and driver against the published run")
    if int(temp) > 66 or int(avail) < 4400 or int(util) > 35:
        raise RuntimeError("busy GPU or insufficient free VRAM")


def collect(args, split):
    check_gpu()
    pp, pl = (",".join(map(str, x)) for x in design(split, args.block))
    cmd = [str(args.bench), "-m", str(args.model), *OPTIONS.split()]
    cmd += ["-npp", pp, "-npl", pl, "-ntg", str(STEPS)]
    proc = subprocess.run(cmd, capture_output=True, timeout=180, check=True)
    log = proc.stderr.decode(errors="replace")
    for required in (
        r"using device Vulkan0 \(NVIDIA GeForce RTX 4060\)",
        r"offloaded 29/29 layers to GPU",
        r"Vulkan0 KV buffer size",
        r"K \(f16\).+V \(f16\)",
        r"flash_attn += enabled",
        r"kv_unified += false",
        r"file type += F16",
        r"type +f16: +197 tensors",
        r"type +f32: +113 tensors",
    ):
        if not re.search(required, log):
            raise RuntimeError(f"missing engine evidence: {required}")
    rows = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        data = json.loads(line, parse_float=str)
        if any(data[key] != value for key, value in EXPECTED.items()):
            raise RuntimeError("unexpected engine settings")
        rows.append({"block": args.block, **{key: data[key] for key in FIELDS[1:]}})
    check_rows(rows, split, args.block)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("block", type=int, choices=range(1, BLOCKS + 1))
    args = parser.parse_args()
    digest = hashlib.sha256()
    with args.model.open("rb") as f:
        while buf := f.read(4 * 1024**2):
            digest.update(buf)
    if digest.hexdigest() != "656a1542265095cfdf639fc351e886f1376155de4cb8c76ffdb6b0d3d34a897e":
        raise ValueError("unexpected model digest")
    args.directory.mkdir(parents=True, exist_ok=True)
    for split in list(GRID)[:: 1 if args.block % 2 else -1]:
        path = args.directory / f"{split}.csv"
        if path.exists():
            with path.open(encoding="ascii", newline="") as f:
                old = list(csv.DictReader(f))
            seen = {int(r["block"]) for r in old}
            if seen == set(range(1, args.block + 1)):
                check_rows([r for r in old if int(r["block"]) == args.block], split, args.block)
                continue
            if seen != set(range(1, args.block)):
                raise ValueError("out of sequence")
        elif args.block != 1:
            raise ValueError("start with block 1")
        rows = collect(args, split)
        with path.open("a", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
            if args.block == 1:
                writer.writeheader()
            writer.writerows(rows)
        print(f"Recorded {split} block {args.block} including warm-up", flush=True)


if __name__ == "__main__":
    main()
