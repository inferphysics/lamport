"""Rebuild one pair's observation files from private client and monitor logs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import phases
import replay
from client import MATRIX, REQUESTS, validate
from kv_account import ROLES, extract
from lamport import serve
from replay import require

DEVICE = (
    "role",
    "index",
    "from_ns",
    "to_ns",
    "busy_cores",
    "cpu_a",
    "cpu_b",
    "used_MiB",
    "gpu_pct",
    "temp_C",
    "graphics_MHz",
    "watts",
)
SERVER = (
    *phases.KEY,
    "num_requests_running",
    "num_requests_waiting",
    "kv_cache_usage_perc",
    "num_preemptions_total",
    "prefix_cache_hits_total",
    "prefix_cache_queries_total",
    "prompt_tokens_total",
    "generation_tokens_total",
    "request_success_total",
)


def monitor(path: Path) -> list[tuple[int, int, tuple[float, ...]]]:
    """Pair each driver reading with the CPU interval ending just after it."""
    lines = path.read_text(encoding="utf-8").splitlines()
    require(bool(lines) and lines[-1].startswith("END 0 "), "interrupted monitor")
    devices = [row for row in lines if row.startswith("DEVICE ")]
    require(
        len(devices) == 1
        and re.fullmatch(r"DEVICE \d+ NVIDIA GeForce RTX 3090 W 250\.0", devices[0]) is not None,
        "device or power limit",
    )
    require(sum(s.startswith("END ") for s in lines) == 1, "concatenated runs")
    samples = []
    pending = None
    for line in lines:
        require(not line.startswith("YIELD "), "interrupted pair")
        if line.startswith("SAMPLE "):
            require(pending is None, "duplicate sample")
            # Older monitors included a list of process IDs before the gauges.
            pending = tuple(map(float, line.rsplit("] ", 1)[-1].split()))
            require(
                len(pending) == 5 and all(math.isfinite(x) and x >= 0 for x in pending),
                "driver sample",
            )
        elif line.startswith("CLOCK "):
            require(pending is not None, "missing sample")
            _, index, start, end, heat, a, b = line.split()
            left, right = int(start), int(end)
            require(int(index) == len(samples) and left < right, "clock sequence")
            require(not samples or samples[-1][1] == left, "missing interval")
            require(
                0 <= float(heat) < 19.85 and all(0 <= float(x) <= 0.75 for x in (a, b)),
                "CPU reserve",
            )
            samples.append((left, right, (float(heat), float(a), float(b), *pending)))
            pending = None
    require(pending is None and bool(samples), "incomplete monitor")
    if lines[-1].startswith("END 0 samples "):
        require(lines[-1] == f"END 0 samples {len(samples)}", "truncated monitor")
    return samples


def values(fields: tuple[str, ...], row: tuple[Any, ...]) -> dict[str, str]:
    return dict(zip(fields, map(str, row), strict=True))


def write_json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as fp:
        fp.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def export(raw: Path, log: Path, dest: Path, seed: int, attempt: str, plan: Path) -> None:
    require(re.fullmatch("[a-z]+", attempt) is not None, "attempt label")
    pair = json.loads((raw / "pair.json").read_bytes())
    validate(pair, serve.load(plan), seed)
    trace = monitor(log)
    info = dict(
        order=pair["order"],
        seed=seed,
        attempt=attempt,
        sample_count=len(trace),
        peak_host_core_load=max(v[0] for _, _, v in trace),
    )
    devices = []
    servers = []
    durations = []
    memory = {}
    pressure = []
    covered = []
    bounds = {}
    for role in ROLES:
        engine = raw / f"{role}.0.log"
        codes = re.findall(
            r'POST /v1/completions HTTP/1\.1" (\d{3}) ',
            engine.read_text(encoding="utf-8", errors="replace"),
        )
        require(codes == ["200"] * REQUESTS, "HTTP completion count")
        memory[role] = extract(engine)
        command = json.loads((raw / f"{role}.command").read_bytes())
        require(
            command == pair[role]["launch"]["args"] + ["--port", "8231"] + pair["extra"],
            "unexpected launch",
        )
        start, end = bounds[role] = json.loads((raw / f"{role}.clock").read_bytes())
        require(trace[0][0] < start < end < trace[-1][1], "missing bracket")
        require(
            max(r["end_s"] for r in pair[role]["records"]) <= (end - start) / replay.NS,
            "short client interval",
        )
        active = [
            values(DEVICE, (role, i, left - start, right - start, *v))
            for i, (left, right, v) in enumerate(trace)
            if left < end and right > start
        ]
        events = [
            json.loads(s) for s in (raw / f"{role}.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        stamps = [r["clock_ns"] for r in events]
        require(stamps == sorted(set(stamps)), "server clock order")
        polls = []
        times = []
        for event in events:
            if start <= event["clock_ns"] <= end:
                key = (role, len(polls), event["clock_ns"] - start)
                for table, columns in ((polls, SERVER), (times, phases.FIELDS)):
                    nums = tuple(event[k] for k in columns[3:])
                    require(
                        all(type(x) in (int, float) and math.isfinite(x) for x in nums),
                        "nonnumeric poll",
                    )
                    table.append(values(columns, (*key, *nums)))
        details = dict(
            launch_tail=command,
            http_200=len(codes),
            elapsed_ns=end - start,
            active_intervals=len(active),
            metrics=len(polls),
        )
        info[role] = details
        pressure.append(replay.device(active, details))
        covered.append(replay.server(polls, details)["coverage"])
        phases.collect(times, polls, MATRIX[seed][1], end - start)
        devices.extend(active)
        servers.extend(polls)
        durations.extend(times)
    first, second = reversed(ROLES) if pair["order"] == "PD" else ROLES
    require(bounds[first][1] < bounds[second][0], "arm order")
    diff = max(abs(a - b) for a, b in zip(pressure[0][0], pressure[1][0], strict=True))
    info.update(quiet=all(p[1] for p in pressure) and diff <= 0.05, coverage=all(covered))
    dest.mkdir()
    write_json(dest / f"{seed}.json", info)
    write_json(dest / f"{seed}-memory.json", memory)
    for name, fields, rows in (
        ("device", DEVICE, devices),
        ("server", SERVER, servers),
        ("phases", phases.FIELDS, durations),
    ):
        with (dest / f"{seed}-{name}.tsv").open("x", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fields, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("monitor", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--seed", type=int, choices=tuple(MATRIX), required=True)
    parser.add_argument("--attempt", required=True)
    cfg = parser.parse_args()
    export(cfg.raw, cfg.monitor, cfg.dest, cfg.seed, cfg.attempt, cfg.plan)
