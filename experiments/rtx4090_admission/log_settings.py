"""Extract only numeric settings, counts and shutdown indicators. No raw server logs."""

import argparse
import json
import re
from pathlib import Path

from closed_loop import HERE
from corpus import load_lines
from design import ORDERS
from prefill_grid import grid_values
from server import check


def fields(data):
    memory = re.findall(rb"Graph capturing finished in \d+ secs, took ([0-9.]+) GiB", data)
    check(len(memory) == 1, "capture memory")
    return {
        "prefill": grid_values(data, b"prefill_cudagraph_capture_token_sizes"),
        "decode": grid_values(data, b"decode_cudagraph_capture_request_sizes"),
        "graph_gib": float(memory[0]),
        "flash2": b"Using FlashAttention version 2" in data,
        "pageable": b"Pinned host memory is not available" in data,
        "engine_stop": b"force killing remaining process EngineCore" in data,
        "cleanup": b"1 leaked semaphore objects to clean up at shutdown" in data,
        "stopped": b"Application shutdown complete" in data,
    }


def extract(folder):
    for i, order in enumerate(ORDERS, 1):
        for j, arm in enumerate(order, 1):
            data = (folder / f"pair-{i:02}" / str(j) / "server.log").read_bytes()
            yield {"pair": i, "slot": j, "arm": arm, **fields(data)}


def check_grids(obs, rows):
    expected = [(i, j, arm) for i, order in enumerate(ORDERS, 1) for j, arm in enumerate(order, 1)]
    groups = {"D": set(), "P": set()}
    for row, (i, j, arm) in zip(rows, expected, strict=True):
        check((row["pair"], row["slot"], row["arm"]) == (i, j, arm), "log sequence")
        host = load_lines(obs / f"run-{i:02}-{j}.jsonl")[0]
        # Look for changes *within* each arm before giving one summary per arm.
        data = {k: v for k, v in row.items() if k not in ("pair", "slot", "arm")}
        data["kv_tokens"] = host["kv_tokens"]
        groups[arm].add(json.dumps(data, sort_keys=True))
    for arm, settings in groups.items():
        print(arm, "distinct launch settings", len(settings))
        for item in sorted(settings):
            print(item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-logs", type=Path)
    opt = parser.parse_args()
    if opt.from_logs:
        for row in extract(opt.from_logs):
            print(json.dumps(row, separators=(",", ":")))
    else:
        check_grids(HERE / "observations", load_lines(HERE / "settings.jsonl"))
