"""Show per-model errors and compare the measured link with the PCIe line rate."""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import tempfile
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np
import replay
from lamport import machine, public

PARAMS = ("bw", "hop", "c0")
NAME = replay.MACHINE
PROFILE = Path("machines") / f"{NAME}.yaml"


def by_model(root: Path, points: list[public.Point]) -> list[public.HeldOut]:
    """Refit all three parameters per model. Both Qwen3-32B precisions leave together."""
    base = machine.load(root / PROFILE).data
    sp = public.space(base, PARAMS, engine="sglang")
    pr = public.Predictor(root, base, sp)
    out = []
    for model in sorted({p.model for p in points}):
        train = [p for p in points if p.model != model]
        fit = public.fit_points(root, NAME, train, PARAMS, engine="sglang")
        x = np.array([e.value for e in fit.estimates])
        for p in points:
            if p.model == model:
                out.append(public.HeldOut(p, pr.predict(p, x), pr.predict(p, sp.start)))
    return out


def show(label: str, held: list[public.HeldOut]) -> None:
    plain = [abs(h.error_uncalibrated) for h in held]
    tuned = [abs(h.error) for h in held]
    print(
        f"{label:31} {len(held):3}  {statistics.median(plain):6.2%} -> "
        f"{statistics.median(tuned):6.2%}   p90 {np.percentile(tuned, 90):6.2%}"
    )


def precision_pairs(held: list[public.HeldOut]) -> tuple[list[float], list[float]]:
    """Compare BF16 / FP8 token times in the same Qwen3-32B model holdout."""
    pairs: dict[tuple[int, int, int], dict[str, public.HeldOut]] = {}
    for h in held:
        p = h.point
        if p.model != "qwen3-32b":
            continue
        pair = pairs.setdefault((p.isl, p.osl, p.concurrency), {})
        if p.weight_format in pair:
            raise ValueError("duplicate precision in pair")
        pair[p.weight_format] = h
    if not pairs or any(set(pair) != {"bf16", "fp8"} for pair in pairs.values()):
        raise ValueError("incomplete precision pair")
    ordered = [pairs[key] for key in sorted(pairs)]
    observed = [p["bf16"].point.value / p["fp8"].point.value for p in ordered]
    predicted = [p["bf16"].predicted / p["fp8"].predicted for p in ordered]
    return observed, predicted


def compare(root: Path, points: list[public.Point], label: str) -> None:
    print(label)
    files = public.leave_one_source_out(root, NAME, points, PARAMS, engine="sglang")
    models = by_model(root, points)
    show("hold out raw file", files)
    show("hold out model", models)
    for model in sorted({p.model for p in points}):
        show(model, [h for h in models if h.point.model == model])
    observed, predicted = precision_pairs(models)
    agree = sum(a > 1 and b > 1 for a, b in zip(observed, predicted, strict=True))
    print(
        f"Qwen3-32B, {len(observed)} BF16 / FP8 pairs, median observed "
        f"{statistics.median(observed):.3f}x, predicted {statistics.median(predicted):.3f}x, "
        f"both favour FP8 in {agree}"
    )
    for c in sorted({p.concurrency for p in points}):
        show(f"concurrency {c}", [h for h in models if h.point.concurrency == c])
    worst = max(models, key=lambda h: abs(h.error))
    print(
        f"worst model holdout {worst.point.id}, predicted {1000 * worst.predicted:.3f} ms, "
        f"observed {1000 * worst.point.value:.3f} ms"
    )


def line_rate(root: Path, points: list[public.Point]) -> None:
    """Isolate bandwidth. Keep the same intercept, priors, observations and model families."""
    for model in {p.model for p in points}:
        src = Path("models") / model / "config.json"
        (root / src).parent.mkdir(parents=True)
        shutil.copyfile(replay.ROOT / src, root / src)
    base = machine.load(replay.ROOT / PROFILE).data
    base["topology"][0]["bytes_per_s"] = 16e9 * 16 * (128 / 130) / 8
    (root / PROFILE).parent.mkdir(parents=True)
    (root / PROFILE).write_text(json.dumps(base), encoding="utf-8")
    compare(root, points, "median TPOT, Gen4 x16 theoretical line rate")


def ttft_by_queue(
    tpot: list[public.Point], ttft: list[public.Point], audit: list[replay.Row]
) -> None:
    """Stratify the original file holdouts after fitting. Never filter on queue observations."""
    queued = {row["id"] + "-ttft": row["prefill_queue"] > 0 for row in audit if row["accepted"]}

    @cache
    def without(url: str) -> dict[str, float]:
        train = [p for p in tpot if p.source.url != url]
        fit = public.fit_points(replay.ROOT, NAME, train, PARAMS, engine="sglang")
        return {e.name: e.value for e in fit.estimates}

    for names in (("t0",), public.PREFILL_PARAMS):
        held = public.leave_one_source_out(
            replay.ROOT, NAME, ttft, names, fixed_for=without, robust=True, engine="sglang"
        )
        print(f"mean TTFT, file holdout, {names}")
        show("all low-concurrency settings", held)
        for flag, label in ((False, "no observed prefill queue"), (True, "observed prefill queue")):
            group = [h for h in held if queued[h.point.id] == flag]
            show(label, group)
            print(
                "  settings by client count:",
                dict(sorted(Counter(h.point.concurrency for h in group).items())),
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="include mean TPOT and prefill queue checks")
    args = parser.parse_args()
    corpus = public.load_corpus(replay.OUTPUT)
    points = [p for p in corpus if p.metric == "tpot"]
    compare(replay.ROOT, points, "median TPOT, default custom all-reduce fit")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        line_rate(root, points)
        if args.source:
            replay.fetch_or_verify(args.source, fetch=False)
            rows, audit = replay.convert(args.source, statistic="mean")
            path = root / "mean.yaml"
            path.write_text(replay.document(rows), encoding="utf-8")
            mean = [p for p in public.load_corpus(path) if p.metric == "tpot"]
            if [p.id for p in mean] != [p.id for p in points]:
                raise ValueError("statistics cover different workloads")
            compare(replay.ROOT, mean, "mean TPOT, same settings and link")
            ttft_by_queue(points, [p for p in corpus if public.prefill_point(p)], audit)


if __name__ == "__main__":
    main()
