"""Leave out the same block on each side and refit. Never writes to the submission."""

from __future__ import annotations

import statistics
import tempfile
from pathlib import Path

import replay
from collect import BLOCKS
from lamport import _core, public


def reduced(points, split: str, omit: int, tmp: Path):
    rows = [
        replay.point(split, pp, pl, times[:omit] + times[omit + 1 :])
        for (pp, pl), times in points.items()
    ]
    path = tmp / f"{split}.yaml"
    replay.save(path, {"points": rows})
    return public.load_corpus(path)


def main() -> None:
    fit, held = replay.observations("fit"), replay.observations("heldout")
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        measurements, calib = tmp / "inputs.yaml", tmp / "subset.calib.yaml"
        for omit in range(BLOCKS):
            train = reduced(fit, "fit", omit, tmp)
            replay.save(measurements, replay.kit(train, tmp))
            calib.write_text(_core.calibrate_fit(str(measurements)), encoding="utf-8")
            test = reduced(held, "heldout", omit, tmp)
            errors = [abs(replay.predict(str(calib), p)[1] / p.value - 1) for p in test]
            print(f"omit block {omit + 1}   median {statistics.median(errors):.3%}")


if __name__ == "__main__":
    main()
