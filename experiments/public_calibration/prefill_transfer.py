"""Leave one InferenceX sweep out of the extra prefill fit. Diagnostic only.

Run from the checkout with a saved corpus as the first argument. Only low-load
TTFT rows are used. Never export profiles or write the challenge replay file.
"""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple

import serving
from lamport import public


class Error(NamedTuple):
    """Signed TTFT errors, in percent of each measured value."""

    machine: str
    model: str
    sources: int
    base: float
    profile: float
    weight: str


def folds(
    points: list[public.Point],
) -> Iterator[tuple[str, list[public.Point], list[public.Point]]]:
    """Hold all attempts of the same run together, regardless of workload or machine."""
    grouped: dict[str, list[public.Point]] = defaultdict(list)
    for p in points:
        if p.engine != "vllm" or not public.prefill_point(p) or p.statistic != "median":
            continue
        source = serving._run_id(p)
        if not source:
            raise ValueError(f"missing InferenceX run for {p.id}")
        grouped[source].append(p)
    if len(grouped) < 2:
        raise ValueError("need at least two separate InferenceX sweeps")
    for source, held in sorted(grouped.items()):
        train = [p for other, rows in grouped.items() if source != other for p in rows]
        yield source, train, held


def evaluate(
    train: list[public.Point], held: list[public.Point], index: dict[str, Any]
) -> tuple[list[Error], int]:
    """Pair the same requests and overhead, keeping unmatched rows visible."""
    errors: list[Error] = []
    skipped = 0
    groups = serving.profile_groups(train, held)
    with tempfile.TemporaryDirectory() as tmp:
        profiles = serving.fit_profiles(train, held, index, Path(tmp))
        for point in held:
            # Use the same request seed as the TPOT record of this run.
            p = replace(point, id=point.id.removesuffix("-ttft"))
            k = serving.profile_key(p)
            path = serving.ROOT / "calibrations" / "public" / f"{p.machine}.vllm.calib.yaml"
            overhead = index[f"{p.machine}.vllm"]["ttft"]["serving_overhead_s"]
            try:
                base = serving.replay(p, path)["ttft"] + overhead
                test = serving.replay(p, profiles[k])["ttft"] + overhead if k in profiles else base
            except ValueError as exc:
                if "infeasible at a simulated batch" not in str(exc):
                    raise
                skipped += 1
                continue
            sources = len({serving._run_id(x) for x in groups[k]}) if k in profiles else 0
            errors.append(
                Error(
                    p.machine,
                    p.model,
                    sources,
                    100 * (base / p.value - 1),
                    100 * (test / p.value - 1),
                    p.weight_format,
                )
            )
    return errors, skipped


def summary(rows: list[Error]) -> str:
    if not rows:
        return "n/a"
    return " / ".join(
        f"{statistics.median(abs(x) for x in values):.2f}%"
        for values in ([r.base for r in rows], [r.profile for r in rows])
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", type=Path)
    args = ap.parse_args()
    index = json.loads((serving.ROOT / "calibrations/public/index.json").read_text())
    # This diagnostic compares point calibrations. Keep their original host delays.
    for entry in index.values():
        if entry.get("serving_profile"):
            entry["ttft"]["serving_overhead_s"] = public.point_overhead_s(entry)
    table = []
    paired: list[Error] = []
    for run, train, held in folds(public.load_corpus(args.corpus)):
        rows, skipped = evaluate(train, held, index)
        paired.extend(rows)
        matched = [r for r in rows if r.sources]
        table.append(
            f"| {run} | {len(rows)} | {len(matched)} | {skipped} | "
            f"{summary(rows)} | {summary(matched)} |"
        )
    print("Low-load TTFT, median absolute relative error: shipped / profile.")
    print("The extra fit excludes the entire sweep. Shipped calibration is fixed.")
    print("| Held-out run | Paired | Profiled | Skipped | All | Profiled only |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    print(*table, sep="\n")
    print()
    print("| Machine | Model | Weights | Paired | Profiled | All |")
    print("| --- | --- | --- | ---: | ---: | ---: |")
    groups: dict[tuple[str, str, str], list[Error]] = defaultdict(list)
    for row in paired:
        groups[row.machine, row.model, row.weight].append(row)
    for (machine, model, weight), rows in sorted(groups.items()):
        n = sum(r.sources > 0 for r in rows)
        print(f"| {machine} | {model} | {weight} | {len(rows)} | {n} | {summary(rows)} |")
    print(f"All {len(paired)} rows: {summary(paired)}")
    profiled = [r for r in paired if r.sources]
    print(f"Profiled {len(profiled)} rows: {summary(profiled)}")


if __name__ == "__main__":
    main()
