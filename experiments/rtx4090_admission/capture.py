"""Collect both fresh launches of one pair in protocol order, preserving partial attempts."""

import argparse
from pathlib import Path

from closed_loop import HERE, measure, verify_files, write
from design import ORDERS, stock, trials
from lamport import bench, serve
from server import check, command, now, server
from streaming import probe


def capture(pair, output):
    verify_files()
    plan = serve.load(HERE / "plan.vllm.json")
    arms = {"D": bench.baseline_launch(plan), "P": plan}
    for launch in arms.values():
        command(launch, 9001)
    check(arms["D"]["args"] != arms["P"]["args"], "expected intervention")
    output.mkdir(mode=0o700)
    for slot, arm in enumerate(ORDERS[pair - 1], 1):
        launch = arms[arm]
        folder = output / str(slot)
        folder.mkdir()
        with server(launch, folder / "server.log") as (port, key, audit):
            timed = measure(port, key, launch, *stock(pair))
            write(folder / "closed.json", timed)
            print(now(), pair, slot, "closed", flush=True)
            for i, (cell, arrival, seed) in enumerate(trials(pair)):
                row = probe(port, key, cell, arrival, pair, seed)
                write(folder / f"trial-{i:02}.json", row)
                print(now(), pair, slot, "trial", i + 1, flush=True)
        write(folder / "host.json", audit)
    print(now(), pair, "complete", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pair", type=int, choices=range(1, len(ORDERS) + 1))
    cli.add_argument("output", type=Path, help="fresh output folder outside the source tree")
    args = cli.parse_args()
    capture(args.pair, args.output)
