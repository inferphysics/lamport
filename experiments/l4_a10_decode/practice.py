"""Print the result of every practice run. They were made before PROTOCOL.md was fixed.

None of them contains a held-out prompt length or batch size. Two runs hit their 12-minute limit,
so only the rounds that are complete in both files of a run are used.
"""

from __future__ import annotations

import csv
import statistics
import tempfile
from pathlib import Path

import replay
from cards import CARDS, Card
from collect import HERE, PRACTICE, STEPS, WARM, check_rows
from lamport import _core, public

LONG, ENDS = (1536, 2048, 2560), (1536, 2560)
# Run, card, studied prompts, studied batches, tested batches. Every test is at prompt 2048.
AS_PLANNED = [
    ("practice", "l4", ENDS, [8, 16, 24], [9, 11, 13, 17, 21]),
    ("practice", "a10", ENDS, [8, 16, 24], [9, 11, 13, 17, 21]),
    ("practice2", "l4", LONG, [16, 24, 32], [22, 26, 28, 30]),
    ("practice2", "a10", LONG, [16, 24, 32], [22, 26, 28, 30]),
    ("practice3", "l4", ENDS, [9, 13, 17, 22], [11, 15, 19, 21]),
    ("practice4", "l4", ENDS, [8, 11, 16, 22, 24], [9, 13, 15, 17, 19, 21]),
]
# The same timings again, after reading llama.cpp's code: one side of its switch at 16 columns.
UP_TO_16 = [
    ("practice", "l4", ENDS, [8, 16], [9, 11, 13]),
    ("practice3", "l4", ENDS, [9, 13], [11, 15]),
    ("practice4", "l4", ENDS, [8, 11, 16], [9, 13, 15]),
    ("practice", "a10", ENDS, [8, 16], [9, 11, 13]),
]
ABOVE_16 = [
    ("practice2", "l4", ENDS, [24, 32], [26, 28, 30]),
    ("practice2", "l4", ENDS, [22, 30], [24, 26, 28]),
    ("practice2", "a10", ENDS, [24, 32], [26, 28, 30]),
    ("practice2", "a10", ENDS, [22, 30], [24, 26, 28]),
]


def medians(run: str, data: Path) -> tuple[dict[tuple[int, int], float], int]:
    rows = {}
    for split in PRACTICE[run]:
        with (data / f"{split}.csv").open(encoding="ascii", newline="") as f:
            rows[split] = list(csv.DictReader(f))
    rounds = min(max(int(r["block"]) for r in part) for part in rows.values())
    times: dict[tuple[int, int], list[float]] = {}
    for split, part in rows.items():
        for block in range(1, rounds + 1):
            current = [r for r in part if int(r["block"]) == block]
            check_rows(current, split, block)
            for r in current:
                if int(r["pp"]) != WARM:
                    key = int(r["pp"]), int(r["pl"])
                    times.setdefault(key, []).append(float(r["t_tg"]) / STEPS)
    return {key: statistics.median(t) for key, t in times.items()}, rounds


def score(card: Card, run: str, prompts, studied, tested) -> None:
    data = HERE / f"{run}-{card.key}"
    times, rounds = medians(run, data)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)

        def points(keys):
            rows = [replay.point(card, run, *key, [times[key]], data) for key in keys]
            replay.save(tmp / "points.yaml", {"points": rows})
            return public.load_corpus(tmp / "points.yaml")

        train = points([(p, c) for p in prompts for c in studied])
        replay.save(tmp / "m.yaml", replay.kit(card, train, tmp, data))
        calib = tmp / "x.calib.yaml"
        calib.write_text(_core.calibrate_fit(str(tmp / "m.yaml")), encoding="utf-8")
        errors = {
            p.concurrency: replay.predict(card, str(calib), p)[1] / p.value - 1
            for p in points([(2048, c) for c in tested])
        }
    each = " ".join(f"{c}:{e:+.2%}" for c, e in errors.items())
    middle = statistics.median(map(abs, errors.values()))
    print(f"{card.key:3} {run:9} {rounds} rounds, studied {studied}: median {middle:.2%} ({each})")


def main() -> None:
    for title, cases in (
        ("As planned before each run", AS_PLANNED),
        ("Looked at afterwards, batch up to 16 only", UP_TO_16),
        ("Looked at afterwards, batch above 16 only", ABOVE_16),
    ):
        print(title)
        for run, key, *rest in cases:
            score(CARDS[key], run, *rest)


if __name__ == "__main__":
    main()
