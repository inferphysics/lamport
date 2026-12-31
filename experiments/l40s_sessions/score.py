"""Leave a whole server session or model out, then test both logs and clients."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
NAME = "l40sx2-pcie"
CORPUS = ROOT / "calibrations/public/corpus/l40s-sessions.yaml"


def controls(points: list[public.Point], column: str) -> list[public.Point]:
    lookup = {}
    for p in points:
        stamp = p.source.url.rsplit("/", 1)[1][9:13]
        if stamp in lookup:
            ref = lookup[stamp]
            if (ref.source, ref.tp, ref.model) != (p.source, p.tp, p.model):
                raise ValueError("ambiguous source")
        lookup[stamp] = p
    out = []
    with Path(__file__).with_name("client.csv").open() as f:
        for i, d in enumerate(csv.DictReader(f)):
            ref = lookup[d["session"]]
            out.append(
                replace(
                    ref,
                    id=f"client-{i}",
                    metric="tpot",
                    statistic="mean",
                    concurrency=1,
                    isl=int(d["isl"]),
                    osl=int(d["osl"]),
                    value=float(d[column]) / 1000,
                    single_batch=False,
                    notes=f"{d['arm']}/levels/{d['level']}.parquet",
                )
            )
    return out


def describe(label: str, pairs: list[tuple[float, float]]) -> None:
    before, after = zip(*pairs, strict=True)
    print(
        f"{label:32} {len(pairs):4d}    {median(before):6.2%} {median(after):6.2%}"
        f"    {np.percentile(before, 90):6.2%} {np.percentile(after, 90):6.2%}"
        f"    {sum(b < a for a, b in pairs)}/{len(pairs)}"
    )


def main() -> None:
    pts = public.load_corpus(CORPUS)
    tests = {
        "steps": pts,
        "clients": controls(pts, "tpot_ms"),
        "skip first": controls(pts, "skip_first_ms"),
    }
    base = machine.load(ROOT / "machines" / f"{NAME}.yaml").data
    params = public.DECODE_PARAMS
    space = public.space(base, params, engine="sglang")
    pr = public.Predictor(ROOT, base, space)

    def group(p: public.Point, by: str) -> str:
        if by == "model":
            return p.model
        if by == "tp":
            return f"TP{p.tp}"
        return p.source.url

    print("Holdout and measurement            n      median errors       p90 errors    improved")
    for by in ("session", "model", "tp"):
        all_pairs: dict[str, list[tuple[float, float]]] = {k: [] for k in tests}
        for key in sorted({group(p, by) for p in pts}):
            train = [p for p in pts if group(p, by) != key]
            fit = public.fit_points(ROOT, NAME, train, params, engine="sglang")
            x = np.array([e.value for e in fit.estimates])
            for label, test in tests.items():
                pairs = [
                    (
                        abs(pr.predict(p, space.start) / p.value - 1),
                        abs(pr.predict(p, x) / p.value - 1),
                    )
                    for p in test
                    if group(p, by) == key
                ]
                all_pairs[label].extend(pairs)
                if by != "session" and label != "skip first" and pairs:
                    describe(f"{key} / {label}", pairs)
        for k, v in all_pairs.items():
            if len(v) != len(tests[k]):
                raise ValueError(f"incomplete {by} holdout")
            describe(f"by {by} / {k}", v)


if __name__ == "__main__":
    main()
