"""Held-out fixed batches and transfer to another publisher."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np
from lamport import public

from experiments.pipeweave import extract
from experiments.public_calibration import evaluate as ev


def trace_replay(points: list[public.Point], traces: dict[str, list[int]]) -> None:
    """Compare two scalar reductions against a median over every actual context vector."""
    _, sp, pr = ev._predictor(points[0].machine, "sglang")
    vector, mean, longest, measured = [], [], [], []
    print("id                             measured    trace     mean      max  (ms)")
    for p in points:
        lens = traces[p.id.rsplit("-", 1)[1]]
        plan = public._plan(p, sp.tier, pr.base)
        cm = pr._cm(p.model, sp.start)
        times = []
        for k in range(1, p.osl):
            step = dict(
                contexts=[n + k for n in lens],
                prefill_tokens=0,
                prefill_context=0,
                source_engine=p.engine,
            )
            out = json.loads(cm.step(plan, json.dumps(step)))
            if not out["feasible"]:
                raise ValueError(f"infeasible trace: {p.id}")
            times.append(out["cycle"])
        vector.append(median(times))
        mean.append(pr.predict(p, sp.start))
        longest.append(pr.predict(replace(p, isl=max(lens)), sp.start))
        measured.append(p.value)
        print(
            f"{p.id:32} {1000 * p.value:6.3f}  {1000 * vector[-1]:7.3f} "
            f" {1000 * mean[-1]:7.3f}  {1000 * longest[-1]:7.3f}"
        )
    for name, y in (("trace", vector), ("mean", mean), ("max", longest)):
        delta = np.abs(np.array(y) / vector - 1)
        error = np.abs(np.array(y) / measured - 1)
        print(
            f"{name:5} vs trace median/max {np.median(delta):.4%}/{max(delta):.4%}"
            f" vs measurements median {np.median(error):.2%}"
        )


def report(label: str, train: list[public.Point], check: list[public.Point]) -> None:
    if {p.id for p in train} & {p.id for p in check}:
        raise ValueError("reused measurement")
    sources = {p.source.url for p in train}
    result = ev.evaluate(train[0].machine, train, check, "sglang", ship=False)
    if result["dropped_infeasible"] or result["external_dropped_infeasible"]:
        raise ValueError("infeasible point")
    print(f"{label} ({result['points']} points, {result['sources']} files)")
    for name in ("uncalibrated", "in_sample", "leave_one_source_out", "leave_one_model_out"):
        v = result[name]
        if name.startswith("leave_one") and result["sources"] == 1:
            continue
        print(f"  {name:24} {v['median_abs']:7.2%} p90 {v['p90_abs']:7.2%} n={v['n']}")
    for url, stats in result["external"].items():
        code = url.rsplit("/", 1)[1]
        group = "matched" if url in sources else "external"
        raw = stats["uncalibrated"]
        fit = stats["calibrated"]
        print(
            f"  {group:8} {code:21} {raw['median_abs']:7.2%} -> {fit['median_abs']:7.2%}"
            f" p90 {raw['p90_abs']:.2%} -> {fit['p90_abs']:.2%} n={fit['n']}"
        )


def hold_workload(points: list[public.Point]) -> None:
    """Hold out an entire dataset family across both models."""
    machine = points[0].machine
    _, _, pr = ev._predictor(machine, "sglang")
    errors: list[float] = []
    for family in ("-arxiv_", "-splitwise_"):
        train = [p for p in points if family not in p.id]
        fit = public.fit_points(ev.ROOT, machine, train, ev.PARAMS, engine="sglang")
        x = ev._x(fit)
        errors.extend(abs(pr.predict(p, x) / p.value - 1) for p in points if family in p.id)
    print(
        f"  leave_one_dataset_out    {median(errors):7.2%} p90 {np.percentile(errors, 90):7.2%}"
        f" n={len(errors)}"
    )


def export(directory: Path, label: str, points: list[public.Point]) -> None:
    """Save a diagnostic fit for the hackathon file scorer, outside the public index."""
    machine = points[0].machine
    base, _, _ = ev._predictor(machine, "sglang")
    fit = public.fit_points(ev.ROOT, machine, points, ev.PARAMS, engine="sglang")
    public.write_calibration(public.to_calibration(fit, base), directory / f"{label}.calib.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="also check the raw logs and replay the full traces"
    )
    parser.add_argument("--export", type=Path, help="new scratch directory for diagnostic fits")
    args = parser.parse_args()
    if args.export:
        args.export.mkdir()
    traces: dict[str, list[int]] = {}
    if args.source:
        corpus, traces = extract.collect(args.source)
        if extract.OUT.read_text() != corpus:
            raise ValueError("corpus drift")
    all_points = public.load_corpus(extract.OUT)
    for machine, filename in (
        ("a100x8-nvlink", "sglang.yaml"),
        ("h100x8-nvlink", "serveroofline-test.yaml"),
    ):
        points = [p for p in all_points if p.machine == machine]
        primary = [p for p in points if p.id.rsplit("-", 1)[1] in extract.PAPER[p.tp]]
        matched = [p for p in points if p not in primary]
        other = [
            p
            for p in public.load_corpus(extract.OUT.with_name(filename))
            if p.machine == machine and p.engine == "sglang" and ev._decode(p)
        ]
        print(machine)
        report("Table IX", primary, matched + other)
        hold_workload(primary)
        if args.export:
            export(args.export, machine.split("x")[0], primary)
        if filename == "sglang.yaml":
            report("Table IX + Cookbook", primary + other, matched)
            report("Cookbook only", other, primary)
            if args.export:
                export(args.export, "a100-cookbook", other)
                export(args.export, "a100-combined", primary + other)
        if traces:
            trace_replay(points, traces)


if __name__ == "__main__":
    main()
