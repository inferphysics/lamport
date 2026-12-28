"""Evaluate matched, single-GPU vLLM measurements. No downloads or file writes.

All decode points have a single measurement URL. Holding out the source leaves
no training points. Additional group holdouts test within-publisher transfer.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from statistics import median

import numpy as np
from evaluate import CORPUS, PARAMS, ROOT, evaluate
from lamport import machine, public

DEVICES = ("l40sx8-pcie", "h100x8-nvlink")
Group = Callable[[public.Point], str]


def workload(p: public.Point) -> str:
    # Same nominal shape and concurrency on every model in a machine's test fold.
    return p.id.rsplit("-", 2)[-2]


def shape(p: public.Point) -> str:
    return workload(p).split("_")[0]


def family(p: public.Point) -> str:
    return p.model.split("-")[0]


def streams(p: public.Point) -> str:
    return "C=1" if p.concurrency == 1 else "C>1"


def checkpoint(p: public.Point) -> str:
    return p.model


def folds(
    pts: Sequence[public.Point], group: Group
) -> Iterator[tuple[str, list[public.Point], list[public.Point]]]:
    for key in sorted({group(p) for p in pts}):
        train = [p for p in pts if group(p) != key and p.metric == "tpot"]
        test = [p for p in pts if group(p) == key]
        if not train:
            raise ValueError("holdout leaves no training data")
        yield key, train, test


def score(name: str, pts: list[public.Point]) -> None:
    # Stock experiment with a single source, no prefill refit and no changes to shipped files.
    official = evaluate(name, pts, [], ship=False)
    if official["dropped_infeasible"] or official["sources"] != 1:
        raise ValueError("unexpected changes to feasibility or source grouping")
    base = machine.load(ROOT / "machines" / f"{name}.yaml").data
    sp = public.space(base, PARAMS, engine="vllm")
    pr = public.Predictor(ROOT, base, sp)
    one = dict(
        base, device_count=1, topology=[dict(level, devices=1) for level in base["topology"]]
    )
    single = public.Predictor(ROOT, one, sp)

    def error(p: public.Point, x: np.ndarray) -> float:
        prediction = pr.predict(p, x)
        if prediction != single.predict(p, x):
            raise ValueError(f"node-size dependence: {p.id}")
        return abs(prediction / p.value - 1)

    baseline = {p.id: error(p, sp.start) for p in pts}

    def report(label: str, data: list[public.Point], errs: dict[str, float]) -> float:
        values = [errs[p.id] for p in data]
        before = median(baseline[p.id] for p in data)
        print(
            f"  {label:<22} n={len(values):2}  {before:.2%} -> {median(values):.2%}"
            f"  p90={np.percentile(values, 90):.2%}"
        )
        return median(values)

    print(name, "median absolute relative error: default -> held out")
    print(f"  source (fallback) {official['leave_one_source_out']['median_abs']:.2%}")
    decoded = [p for p in pts if p.metric == "tpot"]
    for group in (checkpoint, family, shape, workload, streams):
        errors = {}
        for key, train, test in folds(pts, group):
            fit = public.fit_points(ROOT, name, train, PARAMS, engine="vllm")
            x = np.array([e.value for e in fit.estimates])
            targets = test if group is checkpoint else [p for p in test if p.metric == "tpot"]
            errors.update({p.id: error(p, x) for p in targets})
            if group is not workload:
                report("  " + key, [p for p in targets if p.metric == "tpot"], errors)
        if not set(b.id for b in decoded).issubset(errors):
            raise ValueError("a fold lost a decode point")
        result = report(group.__name__, decoded, errors)
        if group is checkpoint:
            if not math.isclose(
                result, official["leave_one_model_out"]["median_abs"], abs_tol=1e-10
            ):
                raise ValueError("checkpoint holdout differs from evaluate.py")
            report("  C=1 subset", [p for p in decoded if p.concurrency == 1], errors)
            for metric in ("ttft", "throughput"):
                report("  " + metric, [p for p in pts if p.metric == metric], errors)


if __name__ == "__main__":
    data = public.load_corpus(CORPUS / "serveroofline-vllm.yaml")
    for name in DEVICES:
        score(name, [p for p in data if p.machine == name])
