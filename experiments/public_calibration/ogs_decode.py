"""Check the decode-only hypothesis on the Challenge 4 folds. No scorer output is written.

Run alongside evaluate.py, after fetch_inferencemax.py. Use the same script and raw data
in both checkouts. The auxiliary median ITLs never enter a shipped calibration.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean, median
from typing import Any

import evaluate as ev
import fetch_inferencemax as api
from lamport import public

MACHINES = ("b200x8-nvlink", "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi")
MODELS = ("Llama-3.3-70B-Instruct-FP8", "gpt-oss-120b")
IMAGE = "vllm/vllm-openai-rocm:v0.22.0"


def records(path: Path) -> list[dict[str, Any]]:
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data)


def itl(p: public.Point, raw: dict[str, Any]) -> public.Point:
    row = raw[p.id]
    if (p.source.url, p.value, p.concurrency) != (
        row["run_url"],
        row["metrics"]["mean_tpot"],
        row["conc"],
    ):
        raise ValueError(f"snapshot mismatch for {p.id}")
    value = float(row["metrics"]["median_itl"])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"missing median ITL for {p.id}")
    return replace(p, id=p.id + "-itl", metric="itl", statistic="median", value=value)


def paired(p: public.Point) -> tuple[int, ...]:
    return p.tp, p.isl, p.osl, p.concurrency


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", nargs=2, type=Path, help="local snapshot JSON files: Llama then GPT")
    ap.add_argument("--early", type=Path, help="optional earlier GPT snapshot for matched ITLs")
    args = ap.parse_args()
    inputs = [records(f) for f in args.raw] if args.raw else [api.fetch(m) for m in MODELS]
    raw = {f"imax-{r['id']}": r for rows in inputs for r in rows}
    pts = public.load_corpus(ev.CORPUS / "inferencemax.yaml")
    metrics: dict[tuple[str, str], list[float]] = defaultdict(list)
    residual: dict[tuple[str, int], list[float]] = defaultdict(list)
    target = []
    for name in MACHINES:
        _, sp, pr = ev._predictor(name)
        mine = [p for p in pts if p.machine == name and p.engine == "vllm" and ev._decode(p)]
        rows, dropped = ev._usable(mine, pr, sp)
        print(name, len(rows), "eligible,", dropped, "infeasible")
        target.extend(
            p
            for p in rows
            if public._gfx942_triton(p)
            and p.engine_version == IMAGE
            and p.weight_format == "bf16"
            and p.expert_format == "mxfp4"
            and not p.expert_parallel
        )
        for split, key in (("model", lambda p: p.model), ("run", ev._run_key)):
            for label in ("TPOT", "ITL"):
                errors = []
                for fold in sorted({key(p) for p in rows}):
                    # Split once, before joining in a different statistic from each run.
                    train = [p for p in rows if key(p) != fold]
                    if label == "ITL":
                        train = [itl(p, raw) for p in train]
                    fit = public.fit_points(ev.ROOT, name, train, ev.PARAMS, engine=ev.ENGINE)
                    x = ev._x(fit)
                    for p in rows:
                        if key(p) == fold:
                            errors.append(abs(pr.predict(p, x) / p.value - 1))
                            if split == "model" and p in target:
                                q = itl(p, raw)
                                residual[label, p.tp].append(1000 * (q.value - pr.predict(q, x)))
                metrics[label, split].append(100 * median(errors))
    for (label, split), devices in metrics.items():
        print(f"fit {label}, hold {split}: mean of TPOT medians {mean(devices):.4f}%")
    for (label, tp), values in sorted(residual.items()):
        print(f"fit {label}, TP{tp}, n={len(values)}: ITL shortfall {median(values):+.3f} ms")

    if args.early:
        early = records(args.early)
        selected = api.select(MODELS[1], early)
        ids = {
            (r["tp"], r["isl"], r["osl"], r["concurrency"]): r["id"]
            for r in selected
            if r["machine"] == "mi325x8-xgmi"
            and r["metric"] == "tpot"
            and r["engine_version"] == "vllm/vllm-openai-rocm:v0.17.0"
        }
        older = {f"imax-{r['id']}": r for r in early}
        changes: dict[int, list[float]] = defaultdict(list)
        for p in target:
            if p.machine == "mi325x8-xgmi" and paired(p) in ids:
                row = older[ids[paired(p)]]
                changes[p.tp].append(1000 * (itl(p, raw).value - row["metrics"]["median_itl"]))
        for tp, values in sorted(changes.items()):
            print(f"TP{tp} n={len(values)}: median paired change {median(values):+.3f} ms")


if __name__ == "__main__":
    main()
