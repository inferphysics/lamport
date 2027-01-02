"""Leave out the same block on each side and refit, main points. Descriptive, writes nothing.

Adapted from ../rtx5060ti/sensitivity.py (#513). Refuses unless the card's freeze still matches.
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
from pathlib import Path

import replay
from cards import CARDS, Card
from collect import BLOCKS, HERE, MAIN_MAX_BATCH
from lamport import _core, public


def reduced(card: Card, groups, split: str, omit: int, tmp: Path, data: Path):
    rows = [
        replay.point(card, split, *key, times[:omit] + times[omit + 1 :], data)
        for key, times in groups.items()
    ]
    path = tmp / f"{split}.yaml"
    replay.save(path, {"points": rows})
    return public.load_corpus(path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", choices=list(CARDS))
    parser.add_argument("--data", type=Path)
    args = parser.parse_args(argv)
    card = CARDS[args.card]
    data = (args.data or HERE / card.key).resolve()
    replay.check_freeze(card, data, data)
    fit, held = replay.observations("fit", data), replay.observations("heldout", data)
    held = {key: times for key, times in held.items() if key[1] <= MAIN_MAX_BATCH}
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        measurements, calib = tmp / "inputs.yaml", tmp / "subset.calib.yaml"
        for omit in range(BLOCKS):
            train = reduced(card, fit, "fit", omit, tmp, data)
            replay.save(measurements, replay.kit(card, train, tmp, data))
            calib.write_text(_core.calibrate_fit(str(measurements)), encoding="utf-8")
            test = reduced(card, held, "heldout", omit, tmp, data)
            errors = [abs(replay.predict(card, str(calib), p)[1] / p.value - 1) for p in test]
            print(f"omit block {omit + 1}   median {statistics.median(errors):.3%}")


if __name__ == "__main__":
    main()
