"""Regenerate the device profiles used only by the default vLLM serving replay.

Run after evaluate.py. Training is limited to pre-cutoff TPOT and low-load
median TTFT. The ordinary point calibrations remain separate. Input files must
be local. No throughput measurements enter either fit.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import evaluate
import serving
from lamport import public
from serving_data import assemble, documented, launch_evidence, normalize_formats, training_points
from serving_efficiency import refine
from serving_fit import Data, Example
from serving_schedule import select
from serving_surface import Probe
from serving_trace import trace


def baseline(name, points):
    """Refit both stages, including the bandwidth and held-out-run guards."""
    base, sp, predictor = evaluate._predictor(name)
    tp, _ = evaluate._usable([p for p in points if evaluate._decode(p)], predictor, sp)
    first = public.fit_points(serving.ROOT, name, tp, evaluate.PARAMS)
    held = public.leave_one_source_out(serving.ROOT, name, tp, evaluate.PARAMS)
    limit = evaluate._med([p.error for p in held])
    second, info = evaluate._stage2(name, base, points, tp, first, [], limit)
    values = evaluate._fixed(evaluate._shipped_decode(base, first, info))
    values["prefill"] = (
        evaluate._fixed(second)["prefill"]
        if second
        else base["device"]["compute"]["efficiency"]["prefill"]
    )
    values["t0"] = info["estimates"]["t0"]["value"]
    return base, values, limit


def collect(base, points, *, lookahead=False):
    """Do all tracing on training data, never on a held-out row."""
    hardware = Probe(serving.ROOT, base)
    evidence = launch_evidence(Path(__file__).with_name("serving_launches.json"))
    tt = {p.id: p for p in points if public.prefill_point(p)}
    found = set()
    examples = []
    for p in sorted(points, key=lambda p: p.id):
        if p.metric != "tpot":
            continue
        target = tt.get(p.id + "-ttft")
        if target is not None:
            if (
                target.source != p.source
                or serving.profile_key(p) != serving.profile_key(target)
                or (p.tp, p.isl, p.osl, p.concurrency)
                != (target.tp, target.isl, target.osl, target.concurrency)
            ):
                raise ValueError("unpaired prefill and decode measurements")
            found.add(target.id)
        plan = public._plan(p, hardware.sp.tier)
        cm = hardware.fast._cm(p.model, hardware.fast.sp.start)
        ticks = trace(serving.ROOT, base, p, cm, plan, lookahead=lookahead)
        surface = hardware.surface(p, ticks.states)
        examples.append(
            Example(
                p,
                surface.aggregate(ticks.weights),
                None if lookahead else hardware.analytical(p),
                surface.paths(ticks) if target else None,
                target.value if target else None,
                documented(p, evidence),
            )
        )
    if set(tt) != found:
        raise ValueError("missing TPOT partner for a TTFT measurement")
    return examples


def train(pair):
    name, points = pair
    if {bool(p.expert_format) for p in points} != {True, False}:
        return name, None
    print(f"{name} fitting baseline on {len(points)} points", flush=True)
    base, values, limit = baseline(name, points)
    print(f"{name} tracing training runs", flush=True)
    ordinary = collect(base, points)
    data = Data(base, ordinary, values, limit)
    print(f"{name} fitting profiles", flush=True)
    selected = select(data, ordinary, collect(base, points, lookahead=True))
    if not selected:
        return name, None
    solution, schedule, observations, queued = selected
    field = refine(data, observations, queued, solution, schedule)
    groups = solution["values"]
    shared = {}
    for col in ("hop", "c0", "t0"):
        (value,) = {v.pop(col) for v in groups.values()}
        shared[col] = value
    profile = dict(
        method=solution["kind"],
        scheduler=schedule,
        field=field,
        points=data.size,
        training_sha256=public.corpus_sha256(points),
        sources=len(data.clusters),
        shared=shared,
        formats=groups,
    )
    return name, profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=serving.CORPUS)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument(
        "--output", type=Path, default=serving.ROOT / "calibrations/public/index.json"
    )
    args = parser.parse_args()
    source = serving.ROOT / "calibrations/public/index.json"
    index = json.loads(source.read_bytes())
    grouped = defaultdict(list)
    for point in training_points(normalize_formats(public.load_corpus(args.corpus))):
        if point.machine + ".vllm" in index:
            grouped[point.machine].append(point)
    if not grouped:
        raise ValueError("no eligible vLLM training points")
    tasks = sorted(grouped.items())
    if args.jobs == 1:
        profiles = list(map(train, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            profiles = list(pool.map(train, tasks))
    for name, result in profiles:
        print(name, result["method"] if result else "point calibration")
    # A partial refit must not retain a profile learned from an omitted device.
    profiles.extend(
        (key.removesuffix(".vllm"), None)
        for key, entry in index.items()
        if key.endswith(".vllm")
        and "serving_profile" in entry
        and key.removesuffix(".vllm") not in grouped
    )
    updated = assemble(index, profiles)
    encoded = (json.dumps(updated, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    args.output.write_bytes(encoded)


if __name__ == "__main__":
    main()
