"""Matched length controls specified after the scored run. No calibration or scoring."""

import argparse
from itertools import product
from pathlib import Path
from statistics import median

from experiments.rtx5060_kv import capture as cap
from experiments.rtx5060_kv.replay import load


def contrasts(times):
    for batch, boundary in product(cap.GRID["control"][1], (768, 1280)):
        series = [times[batch, boundary + offset] for offset in (-128, -64, 0, 64)]
        observations = []
        for a, b, c, d in zip(*series, strict=True):
            before, across, after = b - a, c - b, d - c
            observations.append((before, across, after, across - (before + after) / 2))
        medians = [median(col) for col in zip(*observations, strict=True)]
        positive = sum(row[-1] > 0 for row in observations)
        yield batch, boundary, medians, positive


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", nargs="?", type=Path, default=cap.HERE)
    folder = cli.parse_args().folder
    times, start, _ = load(folder, "control")
    if start <= load(folder, "heldout")[2]:
        raise ValueError("controls must follow held-out measurements")
    print("batch  B    before    across     after    excess (ms)   positive")
    for batch, boundary, medians, positive in contrasts(times):
        values = " ".join(f"{v * 1000:9.4f}" for v in medians)
        print(f"{batch:5} {boundary:4} {values}      {positive}/{cap.RUNS}")


if __name__ == "__main__":
    main()
