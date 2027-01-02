"""Can one RTX 4090 calibration transfer to smaller dense models? No fitting or downloads."""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from evaluate import CORPUS, ROOT, _stats
from lamport import machine, pooled, public

sys.path.insert(0, str(ROOT))
from experiments.hackathon.score import _FilePredictor

NAME = "rtx4090x4"
TEST = CORPUS / "serveroofline-4090-test.yaml"
CARD = ROOT / "experiments/rtx4090x4_calib/rtx4090x4.vllm.calib.yaml"


def predictions(points: list[public.Point]) -> dict[str, np.ndarray]:
    """Use the scorer's standard loader, including its nonnegative host terms."""
    base = machine.load(ROOT / "machines" / f"{NAME}.yaml").data
    sources = pooled.pool(ROOT, exclude=[NAME], directory=ROOT / "calibrations/public")
    pool = pooled.build(ROOT, base, sources)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "pooled.yaml"
        public.write_calibration(pooled.document(base, pool, sources), path)
        results = {}
        for label, file in (("default", None), ("pooled", path), ("card", CARD)):
            predictor = _FilePredictor(base, file, NAME)
            # Fail on any infeasible point, so all columns have the same denominator.
            results[label] = np.array([predictor.predict(p, np.empty(0)) for p in points])
        return results


def main() -> None:
    points = public.load_corpus(TEST)
    actual = np.array([p.value for p in points])
    values = predictions(points)
    print("Median TPOT (ms): measured", *values)
    for i, point in enumerate(points):
        cells = [actual[i], *(v[i] for v in values.values())]
        print(point.id, point.model, *(f"{1000 * v:.3f}" for v in cells))

    print("\nAbsolute relative error (median / p90), then signed median:")
    groups = {
        "all": points,
        "C=1": [p for p in points if p.concurrency == 1],
        "C>1": [p for p in points if p.concurrency > 1],
    }
    for model in sorted({p.model for p in points}):
        groups[model] = [p for p in points if p.model == model]
    for name, group in groups.items():
        mask = [p in group for p in points]
        print(name, f"n={len(group)}")
        for label, pred in values.items():
            stats = _stats((pred[mask] / actual[mask] - 1).tolist())
            print(
                f"  {label}: {stats['median_abs']:.2%} / {stats['p90_abs']:.2%}, "
                f"{stats['bias']:+.2%}"
            )


if __name__ == "__main__":
    main()
