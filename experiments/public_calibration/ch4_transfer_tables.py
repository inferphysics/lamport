"""Per-model fold and 2026-04-01 post-cutoff tables for the Challenge 4 transfer machines.

Run from a checkout root with ``python experiments/public_calibration/ch4_transfer_tables.py``.
``--root`` selects another checkout when this file is run from outside it.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from lamport import machine, public

PARAMS = ("bw", "hop", "c0")
MACHINES = ("b200x8-nvlink", "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi")
METRICS = ("tpot", "itl", "e2e")
HELD_MODEL = "gpt-oss-120b"
CUTOFF = "2026-04-01"


def _usable(
    root: Path, base: dict[str, Any], sp: public.Space, pts: list[public.Point]
) -> list[public.Point]:
    pr = public.Predictor(root, base, sp)
    out = []
    for p in pts:
        try:
            pr.predict(p, sp.start)
        except ValueError:
            continue
        out.append(p)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.cwd())
    root = ap.parse_args().root.resolve()
    pts = public.load_corpus(root / "calibrations/public/corpus/inferencemax.yaml")
    folds = []
    post = []
    for name in MACHINES:
        base = machine.load(root / "machines" / f"{name}.yaml").data
        sp = public.space(base, PARAMS)
        mine = [p for p in pts if p.machine == name and p.engine == "vllm" and p.metric in METRICS]
        usable = _usable(root, base, sp, mine)
        for model in sorted({p.model for p in usable}):
            train = [p for p in usable if p.model != model]
            if not train:
                continue
            fit = public.fit_points(root, name, train, PARAMS)
            x = np.array([e.value for e in fit.estimates])
            pr = public.Predictor(root, base, public.space(base, PARAMS))
            err = [pr.predict(p, x) / p.value - 1 for p in usable if p.model == model]
            folds.append((name, model, float(np.median(np.abs(err))), len(err)))
        train = [p for p in usable if p.model != HELD_MODEL]
        fit = public.fit_points(root, name, train, PARAMS)
        x = np.array([e.value for e in fit.estimates])
        pr = public.Predictor(root, base, public.space(base, PARAMS))
        err = [
            pr.predict(p, x) / p.value - 1
            for p in usable
            if p.model == HELD_MODEL and p.source.date >= CUTOFF
        ]
        post.append((name, len(err), float(np.median(np.abs(err)))))
    print("Per-model folds (median absolute error, n):\n")
    print("| Machine | Model fold | Median abs error | n |")
    print("|---|---|---:|---:|")
    for name, model, med, n in folds:
        print(f"| {name} | {model} | {100 * med:.3f}% | {n} |")
    print(
        "\nPost-cutoff generalisation (held-out gpt-oss-120b rows dated >= "
        f"{CUTOFF}, fit on Llama):\n"
    )
    print("| Machine | Post-cutoff points | Median abs error |")
    print("|---|---:|---:|")
    for name, n, med in post:
        print(f"| {name} | {n} | {100 * med:.3f}% |")


if __name__ == "__main__":
    main()
