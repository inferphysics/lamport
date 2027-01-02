"""Check the grid intervention separately from replay.py (no GPU needed)."""

from collections import Counter
from pathlib import Path

from closed_loop import HERE
from corpus import load_lines
from log_settings import check_grids
from prefill_grid import GRIDS, ORDERS, observations, replay
from replay import manifest, read, timeline
from server import EXTRA


def cutoff(counts, grid):
    """Compare all dispatches in the 64 to 72 window, including the warm-up cycle.

    Incumbent prefills are at least 128 tokens and decodes have at most
    eight streams. A newcomer can prefill alone or alongside active decodes.
    """
    actual = [tuple(row) for row in counts if 64 <= row[0] <= 72]
    expected = []
    for n in (64, 70, 71):
        pad = next((p for p in GRIDS[grid] if p >= n), None)
        expected.append((n, pad or n, "PIECEWISE" if pad else "NONE", 7))
    return sorted(actual) == expected


def inspect(folder: Path, previous: str):
    totals = Counter()
    lag = []
    for block, order in enumerate(ORDERS, 1):
        for grid in order:
            rows = load_lines(folder / f"grid-{block}-{grid}.jsonl")
            cells = observations(rows, block, grid)
            summary, host, *requests = rows
            # observations checked the specific extra flags. Reuse the
            # original health and time checks on the common part.
            previous = timeline([{**host, "extra": EXTRA}, *requests], previous)
            print(block, grid, "dispatches match simple case", cutoff(summary["counts"], grid))
            for row in requests:
                totals.update(row["audit"]["delta"])
                totals["offered"] += row["audit"]["input_offered"]
                totals["cached"] += sum(r["cached"] for r in row["streams"])
            for repeats in cells.values():
                lag.extend(v["lag"] for v in repeats)
    print("engine totals (includes grid warm-ups)", dict(totals))
    print("measured arrivals", len(lag), "max lag ms", max(lag))
    replay(folder)


def published():
    paths = {"settings.jsonl"} | {f"grids/grid-{i}-{grid}.jsonl" for i in (1, 2) for grid in "ABC"}
    manifest(HERE / "supplement.sha256", HERE, paths)
    check_grids(HERE / "observations", load_lines(HERE / "settings.jsonl"))
    cli = read("cli-host.json")
    inspect(HERE / "grids", cli["post"]["utc"])


if __name__ == "__main__":
    published()
