"""Copy only measured JSON into a fresh evidence directory. Keep server logs local."""

import hashlib
import json
from pathlib import Path

from corpus import check_bench
from delivery import trial
from design import ORDERS, stock, training, trials
from server import DEFAULT, PLANNED, check


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pack(src, dst, paths):
    """One row per capture file, byte for byte. Reject any extra file content."""
    with dst.open("xb") as out:
        for name in paths:
            raw = (src / name).read_bytes()
            clean = json.dumps(json.loads(raw), allow_nan=False, separators=(",", ":")) + "\n"
            check(raw == clean.encode(), "unexpected data in record")
            out.write(raw)
    return sha(dst.read_bytes())


def export_training(src, out):
    for i, shape in enumerate(training()):
        check_bench(json.loads((src / f"train-{i}.json").read_bytes()), shape, DEFAULT)
    out.mkdir()
    pack(src, out / "training.jsonl", [f"train-{i}.json" for i, _ in enumerate(training())])
    pack(src, out / "training-host.json", ["training-host.json"])


def check_launch(rows, pair, slot):
    host, closed, *probes = rows
    arm = ORDERS[pair - 1][slot - 1]
    check(host["kv_tokens"] > 0 and host["returncode"] == 0, "launch record")
    result = check_bench(closed, stock(pair), PLANNED if arm == "P" else DEFAULT)
    cells = {}
    for row, (cell, arrival, seed) in zip(probes, trials(pair), strict=True):
        cells[cell.label, arrival] = trial(row, pair, cell, arrival, seed)
    return result, cells


def export_launch(src, out, pair, slot):
    from corpus import load_lines

    suffix = f"{pair:02}-{slot}"
    name = f"run-{suffix}.jsonl"
    paths = [
        "host.json",
        "closed.json",
        *[f"trial-{i:02}.json" for i, _ in enumerate(trials(pair))],
    ]
    digest = pack(src / str(slot), out / name, paths)
    rows = load_lines(out / name)
    check_launch(rows, pair, slot)
    return name, digest


def export_pairs(src, out):
    out.mkdir()
    for pair in range(1, len(ORDERS) + 1):
        for slot in (1, 2):
            name, digest = export_launch(src / f"pair-{pair:02}", out, pair, slot)
            print(f"{digest}  {name}")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["training", "pairs"])
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    action = export_training if args.mode == "training" else export_pairs
    action(args.source, args.output)
