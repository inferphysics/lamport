"""Fresh singleton waves. Use the environment and plan files in RUN.md."""

import sys
from pathlib import Path

from choice_engine import verify_backend
from choice_fit import verify_launches
from choices_design import read, stage_model
from decision import LAUNCHES, requests, schedule, where
from order_collect import collect


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    start, stop = map(int, sys.argv[1:])
    assert 1 <= start < stop <= len(LAUNCHES) + 1
    stage_model(Path.cwd())
    verify_launches(Path.cwd())
    verify_backend(Path.cwd(), read("backend.json"))
    for b in range(start, stop):
        for arm in LAUNCHES[b - 1]:
            collect(b, arm, path=where, plan=schedule, inputs=requests)


if __name__ == "__main__":
    main()
