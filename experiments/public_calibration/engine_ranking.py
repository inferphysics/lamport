"""Score engine choices on held-out, exactly matched public workloads.

Usage: ``python experiments/public_calibration/engine_ranking.py`` after
``fetch_inferencemax.py``.

For each engine and machine, a benchmark source is held out from that engine's calibration.
The predicted and measured best TPOT among the observed tensor-parallel configurations are
then compared across engines for identical machine, model, formats, workload and concurrency.
This tests engine ranking on measured configurations; it does not score unmeasured plans.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations" / "public" / "corpus"
RESULT = ROOT / "results" / "public_calibration" / "engine_ranking.json"
ENGINES = ("vllm", "sglang")
PARAMS = ("bw", "hop", "c0")
TIE_BAND = 0.10


def _key(p: Any) -> tuple[Any, ...]:
    return (
        p.machine,
        p.model,
        p.weight_format,
        p.expert_format,
        p.kv_format,
        p.concurrency,
        p.isl,
        p.osl,
    )


def _held_out_predictions(
    points: Sequence[Any],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from lamport import machine, public

    rows: list[dict[str, Any]] = []
    excluded = {"infeasible_points": 0, "held_out_prediction_failures": 0}
    for name in sorted({p.machine for p in points}):
        base = machine.load(ROOT / "machines" / f"{name}.yaml").data
        space = public.space(base, PARAMS)
        for engine in ENGINES:
            selected = [
                p for p in points if p.machine == name and p.engine == engine and p.metric == "tpot"
            ]
            predictor = public.Predictor(ROOT, base, space)
            usable = []
            for point in selected:
                try:
                    predictor.predict(point, space.start)
                except ValueError:
                    excluded["infeasible_points"] += 1
                else:
                    usable.append(point)
            sources = sorted({p.source.url for p in usable})
            if len(sources) < 2:
                continue
            for held_source in sources:
                training = [p for p in usable if p.source.url != held_source]
                held = [p for p in usable if p.source.url == held_source]
                if not training or not held:
                    continue
                fit = public.fit_points(ROOT, name, training, PARAMS)
                values = np.asarray([estimate.value for estimate in fit.estimates])
                for point in held:
                    try:
                        predicted = predictor.predict(point, values)
                    except ValueError:
                        excluded["held_out_prediction_failures"] += 1
                        continue
                    rows.append(
                        {
                            "key": _key(point),
                            "engine": engine,
                            "source": point.source.url,
                            "measured_tpot_s": point.value,
                            "predicted_tpot_s": predicted,
                            "tp": point.tp,
                            "engine_version": point.engine_version,
                        }
                    )
    return rows, excluded


def _best(rows: Sequence[dict[str, Any]], field: str) -> list[str]:
    best: dict[str, float] = {}
    for row in rows:
        engine = row["engine"]
        best[engine] = min(best.get(engine, math.inf), float(row[field]))
    if not best:
        return []
    minimum = min(best.values())
    return sorted(engine for engine, value in best.items() if value <= minimum * (1.0 + TIE_BAND))


def _raw_key(p: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        p["machine"],
        p["model"],
        p.get("weight_format", "bf16"),
        p.get("expert_format"),
        p.get("kv_format", "bf16"),
        p["concurrency"],
        p["isl"],
        p["osl"],
    )


def _matched_workloads(points: Sequence[Mapping[str, Any]]) -> set[tuple[Any, ...]]:
    engines_by_workload: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for point in points:
        engine = point.get("engine")
        if point.get("metric") == "tpot" and engine in ENGINES:
            engines_by_workload[_raw_key(point)].add(engine)
    return {key for key, engines in engines_by_workload.items() if engines == set(ENGINES)}


def evaluate(points: Sequence[Any], matched: set[tuple[Any, ...]]) -> dict[str, Any]:
    predicted, excluded = _held_out_predictions(points)
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in predicted:
        groups[tuple(row["key"])].append(row)

    comparisons: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items(), key=lambda item: repr(item[0])):
        if {row["engine"] for row in rows} != set(ENGINES):
            continue
        measured = _best(rows, "measured_tpot_s")
        prediction = _best(rows, "predicted_tpot_s")
        correct = measured == prediction
        comparisons.append(
            {
                "machine": key[0],
                "model": key[1],
                "weight_format": key[2],
                "expert_format": key[3],
                "kv_format": key[4],
                "concurrency": key[5],
                "isl": key[6],
                "osl": key[7],
                "measured_best": measured,
                "predicted_best": prediction,
                "correct": correct,
                "miss": not correct,
                "points": rows,
            }
        )

    n = len(comparisons)
    return {
        "tie_band": TIE_BAND,
        "definition": (
            "Best measured versus held-out predicted TPOT among observed TPs, grouped by exact "
            "machine, model, formats, concurrency, ISL and OSL. Ties are all engines within 10% "
            "of the minimum; unequal best sets are misses."
        ),
        "matched_workloads": len(matched),
        "scored_groups": n,
        "excluded": excluded,
        "hits": sum(row["correct"] for row in comparisons),
        "misses": sum(row["miss"] for row in comparisons),
        "hit_rate": sum(row["correct"] for row in comparisons) / n if n else None,
        "comparisons": comparisons,
        "note": None
        if n
        else (
            "No exactly matched workload produced two held-out predictions; "
            "a cross-engine hit rate cannot be estimated."
        ),
    }


def main() -> int:
    paths = (CORPUS / "inferencemax.yaml", CORPUS / "sglang.yaml")
    raw_points = [
        point
        for path in paths
        if path.is_file()
        for point in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("points", [])
    ]
    matched = _matched_workloads(raw_points)
    if matched:
        from lamport import public

        points = [
            point
            for path in paths
            if path.is_file()
            for point in public.load_corpus(path)
            if point.engine in ENGINES and point.metric == "tpot"
        ]
        result = evaluate(points, matched)
    else:
        same_model_machine = {
            (point.get("machine"), point.get("model"))
            for point in raw_points
            if point.get("engine") in ENGINES and point.get("metric") == "tpot"
        }
        result = {
            "tie_band": TIE_BAND,
            "matched_workloads": 0,
            "same_model_machine_pairs": sum(
                1
                for machine_model in same_model_machine
                if {
                    point.get("engine")
                    for point in raw_points
                    if point.get("metric") == "tpot"
                    and (point.get("machine"), point.get("model")) == machine_model
                }
                >= set(ENGINES)
            ),
            "scored_groups": 0,
            "excluded": {"infeasible_points": 0, "held_out_prediction_failures": 0},
            "hits": 0,
            "misses": 0,
            "hit_rate": None,
            "comparisons": [],
            "note": (
                "No exactly matched vLLM/SGLang workloads in this corpus; a cross-engine hit rate "
                "cannot be estimated."
            ),
        }
    RESULT.parent.mkdir(parents=True, exist_ok=True)
    RESULT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
