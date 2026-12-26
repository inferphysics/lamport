"""Collect paired pure-DRAM CUDA decode blocks (C=8..24, ISL=512..1536) on RTX 4060 Laptop."""

from __future__ import annotations

import argparse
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

EXPECTED_GPU = "NVIDIA GeForce RTX 4060 Laptop GPU"
EXPECTED_DRIVER = "610.88"

GRID = {
    "fit": ([512, 1024, 1536], [8, 16, 24]),
    "heldout": ([768, 1280], [10, 12, 14, 18, 20]),
}
BLOCKS = 8
WARM, STEPS = 32, 64
OPTIONS = (
    "-dev CUDA0 -ngl 99 -fa on -ctk f16 -ctv f16 -kvo -no-kvu -t 2 -tb 2 "
    "--poll 0 --poll-batch 0 -c 43008 -b 2048 -ub 512 --output-format jsonl "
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
EXPECTED_KV_MAX = {"fit": 43008, "heldout": 46080}
FIELDS = ["block", "pp", "tg", "pl", "n_kv", "t_pp", "speed_pp", "t_tg", "speed_tg", "t", "speed"]
TELEMETRY_FIELDS = [
    "utc",
    "phase",
    "split",
    "block",
    "temp_c",
    "power_w",
    "sm_mhz",
    "mem_mhz",
    "mem_free_mib",
    "util_pct",
]


def design(split: str, block: int):
    def rotate(values):
        pos = (block - 1) % len(values)
        return values[pos:] + values[:pos]

    prompts, batches = GRID[split]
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


def check_ac_power() -> None:
    if sys.platform != "win32":
        return
    ps_cmd = (
        "(Get-CimInstance Win32_Battery | Select-Object -ExpandProperty BatteryStatus) -join ','"
    )
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        text=True,
    ).strip()
    if "1" in {s.strip() for s in out.split(",") if s.strip()}:
        raise RuntimeError("Laptop is on battery; plug in AC power.")


def query_gpu() -> dict[str, str]:
    fields = (
        "name,driver_version,temperature.gpu,power.draw,"
        "clocks.current.graphics,clocks.current.memory,memory.free,utilization.gpu"
    )
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    keys = ["name", "driver", "temp_c", "power_w", "sm_mhz", "mem_mhz", "mem_free_mib", "util_pct"]
    return dict(zip(keys, [p.strip() for p in info.split(",")], strict=True))


def wait_gpu_ready(max_temp: int = 68, max_wait_s: int = 120) -> dict[str, str]:
    deadline = time.monotonic() + max_wait_s
    while True:
        time.sleep(2)
        g = query_gpu()
        if (g["name"], g["driver"]) != (EXPECTED_GPU, EXPECTED_DRIVER):
            raise RuntimeError(f"Unexpected card/driver: {g}")
        temp, avail, util = (
            int(float(g["temp_c"])),
            int(float(g["mem_free_mib"])),
            int(float(g["util_pct"])),
        )
        if temp <= max_temp and avail >= 6500 and util <= 35:
            return g
        if time.monotonic() >= deadline:
            raise RuntimeError(f"GPU not ready: temp={temp}C free={avail}MiB util={util}%")
        print(
            f"[cooldown] temp={temp}C free={avail}MiB util={util}% ...", file=sys.stderr, flush=True
        )
        time.sleep(4)


def log_telemetry(directory: Path, phase: str, split: str, block: int, g: dict[str, str]) -> None:
    path = directory / "telemetry.csv"
    write_header = not path.exists()
    with path.open("a", encoding="ascii", newline="") as f:
        writer = csv.DictWriter(f, TELEMETRY_FIELDS, lineterminator="\n")
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "phase": phase,
                "split": split,
                "block": block,
                **{k: g[k] for k in TELEMETRY_FIELDS[4:]},
            }
        )


def verify_engine_log(log: str) -> None:
    for required in (
        r"using device CUDA0 \(NVIDIA GeForce RTX 4060 Laptop GPU\)",
        r"offloaded 29/29 layers to GPU",
        r"CUDA0 KV buffer size",
        r"K \(f16\).+V \(f16\)",
        r"flash_attn\s*=\s*(enabled|1|on)",
        r"kv_unified\s*=\s*(false|0)",
        r"file type\s*=\s*F16",
    ):
        if not re.search(required, log):
            raise RuntimeError(f"missing engine evidence: {required}")


def collect_half(args, split: str) -> list[dict[str, object]]:
    if not args.allow_battery:
        check_ac_power()
    pre = wait_gpu_ready(max_temp=args.max_temp)
    log_telemetry(args.directory, "pre", split, args.block, pre)

    pp, pl = (",".join(map(str, x)) for x in design(split, args.block))
    cmd = [str(args.bench), "-m", str(args.model), *OPTIONS.split()]
    cmd += ["-npp", pp, "-npl", pl, "-ntg", str(STEPS)]
    proc = subprocess.run(cmd, capture_output=True, timeout=300, check=True)

    post = query_gpu()
    log_telemetry(args.directory, "post", split, args.block, post)
    verify_engine_log(proc.stderr.decode(errors="replace"))

    rows = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        data = json.loads(line, parse_float=str)
        if (
            any(data[key] != value for key, value in EXPECTED.items())
            or data["n_kv_max"] != EXPECTED_KV_MAX[split]
        ):
            raise RuntimeError(f"unexpected engine settings: {data}")
        rows.append({"block": args.block, **{key: data[key] for key in FIELDS[1:]}})
    check_rows(rows, split, args.block)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(4 * 1024**2):
            digest.update(buf)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bench", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("block", type=int, choices=range(1, BLOCKS + 1))
    parser.add_argument("--expected-sha256", type=str, required=True)
    parser.add_argument("--max-temp", type=int, default=68)
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args()

    if sha256_file(args.model).lower() != args.expected_sha256.lower():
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
        rows = collect_half(args, split)
        with path.open("a", encoding="ascii", newline="") as f:
            writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
            if args.block == 1:
                writer.writeheader()
            writer.writerows(rows)
        print(f"Recorded {split} block {args.block} including warm-up", flush=True)


if __name__ == "__main__":
    main()
