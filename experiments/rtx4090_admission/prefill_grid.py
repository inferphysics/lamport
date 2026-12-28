"""Post hoc prefill intervention. Kept separate from the original A/B experiment."""

import argparse
import json
import re
import time
from collections import Counter
from contextlib import contextmanager
from itertools import permutations
from pathlib import Path
from statistics import median

import server as engine
from closed_loop import HERE, verify_files, write
from corpus import load_lines
from delivery import trial
from design import Cell
from lamport import serve
from server import check, server
from streaming import probe

PLAN = [1, 2, 4, 8, 16]
GRIDS = {"A": PLAN, "B": [*PLAN, 64, 70], "C": [*PLAN, 64, 70, 72]}
ORDERS = ["ABC", "CBA"]
LOG_PERIOD = 10


def schedule(block):
    orders = [(6, 7, 8), *permutations((6, 7, 8))]
    for i, ns in enumerate(orders):
        for n in ns:
            yield i, Cell(n, 32), 420000 + 1000 * block + 10 * i + n


def extra(grid):
    config = json.dumps(
        {"prefill_cudagraph_capture_token_sizes": GRIDS[grid]}, separators=(",", ":")
    )
    return ["--cudagraph-metrics", "--compilation-config", config]


@contextmanager
def options(grid):
    # Only used in a separate collector process. Never change the frozen files.
    common = engine.EXTRA
    try:
        engine.EXTRA = [*common, *extra(grid)]
        yield
    finally:
        engine.EXTRA = common


def grid_values(log, name):
    sizes = re.findall(name + rb"': \[([0-9, ]+)\]", log)
    # With an override both the CLI input and resolved config can appear.
    check(len(set(sizes)) == 1, "grid log")
    return [int(n) for n in sizes[0].split(b",")]


def dispatches(log):
    counts = Counter()
    for tokens, padded, delta, mode, count in re.findall(
        rb"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([A-Z_a-z.]+)\s*\|\s*(\d+)\s*\|", log
    ):
        check(int(padded) == int(tokens) + int(delta), "dispatch padding")
        name = mode.decode().split(".")[-1]
        check(name in {"NONE", "FULL", "PIECEWISE"}, "dispatch mode")
        counts[int(tokens), int(padded), name] += int(count)
    return [[*key, count] for key, count in sorted(counts.items())]


def gather(block, grid, root):
    verify_files()
    plan = serve.load(HERE / "plan.vllm.json")
    folder = root / f"{block}-{grid}"
    folder.mkdir(mode=0o700)
    path = folder / "engine.log"
    with options(grid), server(plan, path) as (port, key, host):
        print(block, grid, "ready", flush=True)
        for i, (_, cell, seed) in enumerate(schedule(block)):
            row = probe(port, key, cell, True, block, seed)
            write(folder / f"{i:02}.json", row)
            trial(row, block, cell, True, seed)
        # vLLM periodically emits aggregate CUDA-graph statistics.
        time.sleep(LOG_PERIOD + 2)
    write(folder / "host.json", host)
    print(block, grid, "complete", flush=True)


def export(root, block, grid):
    folder = root / f"{block}-{grid}"
    log = (folder / "engine.log").read_bytes()
    host = json.loads((folder / "host.json").read_bytes())
    rows = [
        json.loads((folder / f"{i:02}.json").read_bytes()) for i, _ in enumerate(schedule(block))
    ]
    summary = {
        "block": block,
        "grid": grid,
        "prefill": grid_values(log, b"prefill_cudagraph_capture_token_sizes"),
        "decode": grid_values(log, b"decode_cudagraph_capture_request_sizes"),
        "counts": dispatches(log),
    }
    return [summary, host, *rows]


def observations(rows, block, grid):
    summary, host, *probes = rows
    check(summary["block"] == block and summary["grid"] == grid, "label")
    check(summary["prefill"] == GRIDS[grid] and summary["decode"] == [1, 2, 4, 8], "grid settings")
    check(host["extra"] == engine.EXTRA + extra(grid) and host["returncode"] == 0, "flags")
    check(host["kv_tokens"] > 9 * 1024, "capacity")
    cells = {n: [] for n in (6, 7, 8)}
    for row, (iteration, cell, seed) in zip(probes, schedule(block), strict=True):
        v = trial(row, block, cell, True, seed)
        if iteration:
            cells[cell.n].append(v)
    return cells


def publish(root, out):
    out.mkdir()
    for block, order in enumerate(ORDERS, 1):
        for grid in order:
            rows = export(root, block, grid)
            observations(rows, block, grid)
            with (out / f"grid-{block}-{grid}.jsonl").open("x", encoding="utf-8") as f:
                for item in rows:
                    f.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")


def replay(folder):
    for block, order in enumerate(ORDERS, 1):
        times = {}
        for grid in order:
            rows = load_lines(folder / f"grid-{block}-{grid}.jsonl")
            cells = observations(rows, block, grid)
            print(
                block,
                grid,
                "KV",
                rows[1]["kv_tokens"],
                "dispatches near cutoff",
                [r for r in rows[0]["counts"] if 64 <= r[0] <= 72],
            )
            times[grid] = {}
            for n, repeats in cells.items():
                result = [median(r[k] for r in repeats) for k in ("service", "ttft", "queue")]
                times[grid][n] = result[0]
                print(
                    " ",
                    n,
                    "service/ttft/queue",
                    *(round(x, 3) for x in result),
                    "in flight",
                    sum(r["active"] == n for r in repeats),
                )

        delta = {n: times["C"][n] - times["B"][n] for n in (6, 7)}

        print("seven minus six on C minus B", round(delta[7] - delta[6], 3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["collect", "pack", "report"])
    p.add_argument("--raw", type=Path, default=Path("grid-runs"))
    p.add_argument("--data", type=Path, default=Path("grids"))
    opt = p.parse_args()
    if opt.mode == "collect":
        opt.raw.mkdir(mode=0o700)
        for block, order in enumerate(ORDERS, 1):
            for grid in order:
                gather(block, grid, opt.raw)
    elif opt.mode == "pack":
        publish(opt.raw, opt.data)
    else:
        replay(opt.data)
