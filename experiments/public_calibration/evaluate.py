"""Fit public calibrations and measure their held-out accuracy.

Usage: ``python experiments/public_calibration/evaluate.py [--vllm-only]``

Use --vllm-only to leave other engines and their calibration files untouched.

For each machine with vLLM points in the InferenceMAX corpus (and each machine with multi-model
SGLang points across InferenceMAX and ``sglang.yaml``):
1. fit PARAMS on every usable point and write ``calibrations/public/<machine>.<engine>.calib.yaml``
   for shipped configurations (``SGLANG_SHIPPED`` gates SGLang shipping; others stay reproducible);
2. leave-one-source-out (each benchmark run predicted by a fit to the others);
3. leave-one-model-out (each model predicted by a fit to the other models: the honest test for
   a deployment of a model nobody has measured);
4. external validation (vLLM), never fitted: NVIDIA's NIM benchmarking page (engine not stated;
   includes Llama-3.1-8B, a model absent from the fit set) and AMD's ROCm blog (an older vLLM,
   and Llama-3.1-405B).

Results: ``results/public_calibration/summary.json`` (vLLM), ``summary_sglang.json`` (SGLang),
``calibrations/public/index.json`` and Markdown tables on stdout. Points the uncalibrated model
can't fit in memory (the engine queues requests instead) are excluded from every fit and every
score, and counted.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations" / "public" / "corpus"
RESULTS = ROOT / "results" / "public_calibration"
PARAMS = ("bw", "hop", "c0")
MACHINES = (
    "h100x8-nvlink", "h200x8-nvlink", "b200x8-nvlink",
    "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi",
)  # fmt: skip
SGLANG_MACHINES = (
    "a100x8-nvlink", "b200x8-nvlink", "h200x8-nvlink",
    "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi",
)  # fmt: skip
# B200 ships since Qwen3-235B-A22B joined its corpus (13 non-DeepSeek TPOT points of 40):
# held-out-model error 25%, against 55% with only four non-DeepSeek points.
# H200 ships since Gemma 4 (12B, 26B-A4B, 31B) joined DeepSeek-R1 (21 TPOT points, 4 models):
# held-out-run error 9%, held-out-model error 18% (against 38% uncalibrated).
# MI325X: Qwen3.5 and DeepSeek-R1, 45 TPOT points from 8 runs (27% run, 27% model).
# MI355X: Qwen3.5 and DeepSeek-R1, 55 TPOT points from 8 runs (22% run, 13% model).
SGLANG_SHIPPED = frozenset(
    {"b200x8-nvlink", "h200x8-nvlink", "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi"}
)
# A100 has one SGLang model (Llama-3.1-70B, one source), so no held-out test: reproducible only. Its
# external check is NVIDIA NIM's A100 rows (engine not stated), never fitted.
SGLANG_EXTERNAL = frozenset({"a100x8-nvlink"})
ENGINE = "vllm"


def _predictor(name: str) -> tuple[dict[str, Any], public.Space, public.Predictor]:
    base = machine.load(ROOT / "machines" / f"{name}.yaml").data
    sp = public.space(base, PARAMS)
    return base, sp, public.Predictor(ROOT, base, sp)


def _usable(
    pts: Sequence[public.Point], pr: public.Predictor, sp: public.Space
) -> tuple[list[public.Point], int]:
    out, dropped = [], 0
    for p in pts:
        try:
            pr.predict(p, sp.start)
        except ValueError:
            dropped += 1
            continue
        out.append(p)
    return out, dropped


def _stats(err: Sequence[float]) -> dict[str, float | int]:
    e = np.asarray(err, dtype=float)
    if e.size == 0:
        return {"n": 0}
    a = np.abs(e)
    return {"n": int(e.size), "median_abs": float(np.median(a)),
            "p90_abs": float(np.percentile(a, 90)), "bias": float(np.median(e)),
            "within_20pct": float(np.mean(a <= 0.20))}  # fmt: skip


def _x(f: public.Fit) -> np.ndarray:
    return np.array([e.value for e in f.estimates])


def _decode(p: public.Point) -> bool:
    """The decode fit's points: TPOT (the external sources' ITL and end-to-end latency are
    scored with it; throughput points are left to ``serving.py``)."""
    return p.metric in ("tpot", "itl", "e2e")


def _prefill(p: public.Point) -> bool:
    return public.prefill_point(p)


def _fixed(f: public.Fit) -> dict[str, float]:
    return {e.name: e.value for e in f.estimates}


def _ttft_scores(
    name: str, base: dict[str, Any], ttft: list[public.Point], tpot: list[public.Point],
    f1: public.Fit, names: tuple[str, ...],
) -> tuple[public.Fit, list[float], list[float]]:  # fmt: skip
    """Fit ``names`` to the TTFT points (decode held at stage 1) and score it held out by run
    and by model; when a run or model is held out, stage 1 is refitted without it too. The TTFT
    fits are robust (Huber); the stage-1 TPOT refits are not."""
    f2 = public.fit_points(ROOT, name, ttft, names, fixed=_fixed(f1), robust=True)

    def stage1_without(url: str) -> dict[str, float]:
        rest = [p for p in tpot if p.source.url != url]
        return _fixed(public.fit_points(ROOT, name, rest, PARAMS))

    held = public.leave_one_source_out(ROOT, name, ttft, names, fixed_for=stage1_without,
                                       robust=True)  # fmt: skip
    loso = [h.error for h in held]
    lomo: list[float] = []
    for model in sorted({p.model for p in ttft}):
        rest1 = [p for p in tpot if p.model != model]
        rest2 = [p for p in ttft if p.model != model]
        if not rest1 or not rest2:
            continue
        fx = _fixed(public.fit_points(ROOT, name, rest1, PARAMS))
        g = public.fit_points(ROOT, name, rest2, names, fixed=fx, robust=True)
        prm = public.Predictor(ROOT, base, public.space(base, names, fx))
        lomo += [prm.predict(p, _x(g)) / p.value - 1 for p in ttft if p.model == model]
    return f2, loso, lomo


def _med(e: list[float]) -> float:
    return float(np.median(np.abs(e))) if e else math.inf


def _shipped_predictor(base: dict[str, Any], f2: public.Fit | None) -> public.Predictor:
    """Use the supplied decode parameters and the prefill efficiency from f2, if any."""
    final = {} if f2 is None else {"prefill": _fixed(f2)["prefill"]}
    return public.Predictor(ROOT, base, public.space(base, PARAMS, final))


def _refit_bandwidth(
    base: dict[str, Any], f1: public.Fit, f2: public.Fit, tpot_loso: float,
) -> dict[str, Any]:  # fmt: skip
    """One conditional TPOT fit. Preserve both the low-load predictions and the original guard.

    Mean TPOT includes mixed steps. Once prefill compute is known, the bandwidth that
    explained those steps with default compute may no longer describe pure decode.
    A changed TTFT would invalidate the prefill fit, so reject that case outright.
    """
    fixed = _fixed(f1)
    del fixed["bw"]
    fixed["prefill"] = _fixed(f2)["prefill"]
    refit = public.fit_points(ROOT, f1.machine, f1.points, ("bw",), fixed=fixed)
    (bw,) = refit.estimates
    sp = public.space(base, (), _fixed(f1) | _fixed(f2) | {"bw": bw.value})
    pr = public.Predictor(ROOT, base, sp)
    unchanged = all(
        pr.predict(p, sp.start) == pred for p, pred in zip(f2.points, f2.predicted, strict=True)
    )
    error = _med(list(refit.errors()))
    return {
        "estimate": asdict(bw),
        "tpot": error,
        "ttft_unchanged": unchanged,
        "accepted": bw.identified
        and unchanged
        and error <= tpot_loso
        and error < _med(list(f1.errors())),
    }


def _improves_each_model(
    ttft: list[public.Point], errors: list[float], baseline: list[float]
) -> bool:
    """Both holdouts append one block per model in sorted model order."""
    if len(ttft) != len(errors) or len(ttft) != len(baseline) or _med(errors) >= _med(baseline):
        return False
    offset = 0
    for model in sorted({p.model for p in ttft}):
        end = offset + sum(p.model == model for p in ttft)
        if not _med(errors[offset:end]) < _med(baseline[offset:end]):
            return False
        offset = end
    return True


def _mixed_prefill(
    name: str,
    base: dict[str, Any],
    tpot: list[public.Point],
    ttft: list[public.Point],
    limit: float,
    stage1: float,
    overhead_run: float,
    overhead_model: list[float],
) -> tuple[public.Fit, public.Fit, list[float], list[float]] | None:
    """Separate GPU time from request overhead when mixed steps identify prefill.

    Use within-run variation in mean TPOT to identify bandwidth without
    absorbing a launch-specific constant. Estimate hop, step overhead and
    prefill from absolute TPOT at that bandwidth. TTFT only estimates
    request overhead. Refit all three fits inside each holdout. For this
    alternative estimator, require improvement for every held-out model
    as well as the two pooled medians. Unequal sweep sizes can hide a loss.
    """
    if (
        not tpot
        or len({p.model for p in ttft}) < 2
        or not all(
            p.engine == "vllm"
            and p.metric == "tpot"
            and p.statistic == "mean"
            and not p.single_batch
            for p in tpot
        )
    ):
        return None

    # The comparison fit holds out URLs and models. Require matching folds:
    # no run shared between models, or split across multiple attempts.
    sources: dict[str, tuple[str, str]] = {}
    for p in (*tpot, *ttft):
        run = p.source.url.partition("/attempts/")[0].rstrip("/")
        pair = p.source.url, p.model
        if sources.setdefault(run, pair) != pair:
            return None

    def gpu(points: list[public.Point]) -> public.Fit:
        slope = public.fit_points(ROOT, name, points, ("bw", "hop", "prefill"), within_source=True)
        bw = next(v for v in slope.estimates if v.name == "bw")
        absolute = public.fit_points(
            ROOT, name, points, ("hop", "c0", "prefill"), fixed={"bw": bw.value}
        )
        return replace(absolute, estimates=(bw, *absolute.estimates))

    def host(points: list[public.Point], fit: public.Fit) -> public.Fit:
        return public.fit_points(ROOT, name, points, ("t0",), fixed=_fixed(fit), robust=True)

    device = gpu(tpot)
    error = _med(list(device.errors()))
    if not (error < stage1 and error <= limit and all(p.identified for p in device.estimates)):
        return None
    serving = host(ttft, device)
    if not serving.estimates[0].identified:
        return None

    def held(by_model: bool) -> list[float]:
        def key(p: public.Point) -> str:
            return p.model if by_model else p.source.url

        errors = []
        for group in sorted({key(p) for p in ttft}):
            test = [p for p in ttft if key(p) == group]
            train1 = [p for p in tpot if key(p) != group]
            train2 = [p for p in ttft if key(p) != group]
            if not train1 or not train2:
                return []
            f = gpu(train1)
            t = host(train2, f)
            sp = public.space(base, (), _fixed(f) | _fixed(t))
            pr = public.Predictor(ROOT, base, sp)
            errors.extend(pr.predict(p, sp.start) / p.value - 1 for p in test)
        return errors

    runs, models = held(False), held(True)
    if not (
        runs and _med(runs) < overhead_run and _improves_each_model(ttft, models, overhead_model)
    ):
        return None
    prefill = next(e for e in device.estimates if e.name == "prefill")
    tt = replace(serving, estimates=(prefill, *serving.estimates), prefill_from_tpot=True)
    return device, tt, runs, models


def _shipped_decode(base: dict[str, Any], f1: public.Fit, info: dict[str, Any]) -> public.Fit:
    """Use the accepted refit in the calibration file and the external predictions."""
    mixed = info.get("mixed_decode")
    refit = info.get("bandwidth_refit")
    if mixed:
        estimates = tuple(public.Estimate(**mixed[e.name]) for e in f1.estimates)
    elif refit and refit["accepted"]:
        bw = public.Estimate(**refit["estimate"])
        estimates = tuple(bw if e.name == "bw" else e for e in f1.estimates)
    else:
        return f1
    fixed = {e.name: e.value for e in estimates} | {
        "prefill": info["estimates"]["prefill"]["value"]
    }
    sp = public.space(base, (), fixed)
    pr = public.Predictor(ROOT, base, sp)
    predictions = tuple(pr.predict(p, sp.start) for p in f1.points)
    return replace(f1, estimates=estimates, predicted=predictions)


def _stage2(
    name: str, base: dict[str, Any], pts: list[public.Point], tpot: list[public.Point],
    f1: public.Fit, ext: list[public.Point], tpot_loso: float,
) -> tuple[public.Fit | None, dict[str, Any]]:  # fmt: skip
    """Start with prefill efficiency and serving overhead from TTFT at the stage-1 fit.

    After a failed bandwidth correction, a mixed-step estimate needs fresh
    held-out TTFT tests and must improve the in-sample TPOT as well.

    The prefill efficiency ships only if it beats the overhead alone (default efficiency, the
    serving overhead fitted) on both held-out tests: a published TTFT always carries serving
    overhead, so that, not the bare uncalibrated model, is the baseline it must beat. It must
    also be identified, and the file as shipped must not push stage 1's in-sample TPOT median
    |error| (on ``tpot``, the points ``f1`` was fitted to) past stage 1's own held-out-run TPOT
    error (``tpot_loso``): mean TPOT mixes in prefill steps, so prefill efficiency moves it."""
    sp = public.space(base, public.PREFILL_PARAMS, _fixed(f1))
    pr = public.Predictor(ROOT, base, sp)
    ttft, dropped = _usable([p for p in pts if _prefill(p)], pr, sp)
    if len({p.source.url for p in ttft}) < 2:
        return None, {"points": len(ttft)}
    f2, loso, lomo = _ttft_scores(name, base, ttft, tpot, f1, public.PREFILL_PARAMS)
    _, b_loso, b_lomo = _ttft_scores(name, base, ttft, tpot, f1, ("t0",))
    beats = _med(loso) < _med(b_loso) and (not lomo or _med(lomo) < _med(b_lomo))
    identified = next(e.identified for e in f2.estimates if e.name == "prefill")
    # The same two numbers ``evaluate`` reports as in_sample and in_sample_as_shipped.
    tpot_stage1 = _med(list(f1.errors()))
    fpr = _shipped_predictor(base, f2)
    tpot_shipped = _med([fpr.predict(p, _x(f1)) / p.value - 1 for p in tpot])
    ship = beats and identified and tpot_shipped <= tpot_loso
    initial = tpot_shipped
    refit = None
    mixed_decode = None
    # Unlike the ordinary gate, require actual evidence on both splits
    # before trying to recover a blocked fit (including single-model corpora).
    if loso and lomo and beats and identified and not ship:
        refit = _refit_bandwidth(base, f1, f2, tpot_loso)
        if refit["accepted"]:
            ship = True
            tpot_shipped = refit["tpot"]
            fixed = _fixed(f1) | {"bw": refit["estimate"]["value"]}
            sp = public.space(base, public.PREFILL_PARAMS, fixed)
            pr = public.Predictor(ROOT, base, sp)
        else:
            mixed = _mixed_prefill(
                name, base, tpot, ttft, tpot_loso, tpot_stage1, _med(b_loso), b_lomo
            )
            if mixed is not None:
                device, f2, loso, lomo = mixed
                mixed_decode = {e.name: asdict(e) for e in device.estimates if e.name in PARAMS}
                fixed = {k: v["value"] for k, v in mixed_decode.items()}
                sp = public.space(base, public.PREFILL_PARAMS, fixed)
                pr = public.Predictor(ROOT, base, sp)
                ship = True
                tpot_shipped = _med(list(device.errors()))
    unc_sp = public.space(base, ())
    unc = public.Predictor(ROOT, base, unc_sp)
    ext_pts, _ = _usable([p for p in ext if p.machine == name and _prefill(p)], pr, sp)
    by_source: dict[str, dict[str, list[float]]] = {}
    for p in ext_pts:
        d = by_source.setdefault(p.source.url, {"cal": [], "uncal": []})
        d["cal"].append(pr.predict(p, _x(f2)) / p.value - 1)
        d["uncal"].append(unc.predict(p, unc_sp.start) / p.value - 1)
    return (f2 if ship else None), {
        "points": len(ttft),
        "dropped_infeasible": dropped,
        "shipped": ship,
        "bandwidth_refit": refit,
        "mixed_decode": mixed_decode,
        "tpot_guard": {
            "beats_overhead_only": beats,
            "prefill_identified": identified,
            "tpot_in_sample": tpot_stage1,
            "tpot_before_refit": initial,
            "tpot_as_shipped_with_prefill": tpot_shipped,
            "tpot_held_out_run": tpot_loso,
        },
        "estimates": {
            e.name: {"value": e.value, "lo": e.lo, "hi": e.hi, "identified": e.identified}
            for e in f2.estimates
        },
        "uncalibrated": _stats([unc.predict(p, unc_sp.start) / p.value - 1 for p in ttft]),
        "in_sample": _stats(list(f2.errors())),
        "leave_one_source_out": _stats(loso),
        "leave_one_model_out": _stats(lomo),
        "overhead_only": {
            "leave_one_source_out": _stats(b_loso),
            "leave_one_model_out": _stats(b_lomo),
        },
        "external": {
            url: {"calibrated": _stats(d["cal"]), "uncalibrated": _stats(d["uncal"])}
            for url, d in by_source.items()
        },
    }


def _require_sglang_models(name: str, points: Sequence[public.Point]) -> None:
    models = {p.model for p in points if p.machine == name and p.engine == "sglang" and _decode(p)}
    if len(models) < 2:
        raise ValueError(
            f"{name}: need two SGLang models for held-out scoring. "
            "Refresh the corpus with python experiments/public_calibration/fetch_inferencemax.py."
        )


def evaluate(
    name: str,
    fit_pts: list[public.Point],
    ext: list[public.Point],
    engine: str = ENGINE,
    ship: bool = True,
) -> dict[str, Any]:
    base, sp, pr = _predictor(name)
    mine = [p for p in fit_pts if p.machine == name and p.engine == engine]
    pts, dropped = _usable([p for p in mine if _decode(p)], pr, sp)
    if ship and engine == "sglang":
        _require_sglang_models(name, pts)
    f = public.fit_points(ROOT, name, pts, PARAMS)
    loso = public.leave_one_source_out(ROOT, name, pts, PARAMS)
    f2, ttft = _stage2(name, base, mine, pts, f, ext, _med([h.error for h in loso]))
    shipped = _shipped_decode(base, f, ttft)
    guard = ttft.get("tpot_guard")
    if guard is None:
        print(f"{name} ({engine}): stage 2 not fitted ({ttft['points']} TTFT points, < 2 sources)")
    else:
        print(f"{name} ({engine}): prefill identified={guard['prefill_identified']} "
              f"tpot_stage1={100 * guard['tpot_in_sample']:.1f}% "
              f"tpot_as_shipped={100 * guard['tpot_as_shipped_with_prefill']:.1f}% "
              f"tpot_held_out_run={100 * guard['tpot_held_out_run']:.1f}% "
              f"prefill_ships={ttft['shipped']}")  # fmt: skip
    if ship:
        doc = public.to_calibration(shipped, base, f2)
        public.write_calibration(
            doc, ROOT / "calibrations" / "public" / f"{name}.{engine}.calib.yaml"
        )
    uncal = [u / p.value - 1 for u, p in zip(f.uncalibrated, pts, strict=True)]
    lomo: list[float] = []
    for model in sorted({p.model for p in pts}):
        rest = [p for p in pts if p.model != model]
        if not rest:
            continue
        g = public.fit_points(ROOT, name, rest, PARAMS)
        lomo += [pr.predict(p, _x(g)) / p.value - 1 for p in pts if p.model == model]
    # Keep the stage-1 held-out tests separate. Score in-sample and external
    # predictions with exactly the parameters exported, including a conditional bw.
    fpr = _shipped_predictor(base, f2)
    ext_pts, ext_dropped = _usable([p for p in ext if p.machine == name and _decode(p)], pr, sp)
    by_source: dict[str, dict[str, Any]] = {}
    for p in ext_pts:
        key = p.source.url
        d = by_source.setdefault(key, {"cal": [], "uncal": []})
        d["cal"].append(fpr.predict(p, _x(shipped)) / p.value - 1)
        d["uncal"].append(pr.predict(p, sp.start) / p.value - 1)
    return {
        "machine": name,
        "engine": engine,
        "points": len(pts),
        "dropped_infeasible": dropped,
        "sources": f.sources,
        "models": sorted({p.model for p in pts}),
        "estimates": {
            e.name: {"value": e.value, "lo": e.lo, "hi": e.hi, "identified": e.identified}
            for e in shipped.estimates
        },
        "stage1_estimates": {e.name: asdict(e) for e in f.estimates},
        "uncalibrated": _stats(uncal),
        "in_sample": _stats(list(f.errors())),
        "in_sample_as_shipped": _stats([fpr.predict(p, _x(shipped)) / p.value - 1 for p in pts]),
        "leave_one_source_out": _stats([h.error for h in loso]),
        "leave_one_model_out": _stats(lomo),
        "external": {
            url: {"calibrated": _stats(d["cal"]), "uncalibrated": _stats(d["uncal"])}
            for url, d in by_source.items()
        },
        "external_dropped_infeasible": ext_dropped,
        "ttft": ttft,
    }


EXTERNAL_NAMES = {
    "docs.nvidia.com": "NVIDIA NIM",
    "rocm.blogs.amd.com": "AMD ROCm blog",
}


def _ttft_index(t: dict[str, Any]) -> dict[str, Any] | None:
    if "in_sample" not in t:
        return None
    ext = []
    for url, d in t["external"].items():
        name = next((v for k, v in EXTERNAL_NAMES.items() if k in url), url)
        ext.append({"source": name, "points": d["calibrated"]["n"],
                    "median_abs": d["calibrated"]["median_abs"]})  # fmt: skip
    return {
        "points": t["points"],
        "held_out_run": t["leave_one_source_out"]["median_abs"],
        "held_out_model": t["leave_one_model_out"].get("median_abs"),
        "uncalibrated": t["uncalibrated"]["median_abs"],
        "serving_overhead_s": t["estimates"]["t0"]["value"],
        "prefill_shipped": t["shipped"],
        "external": ext,
    }


def write_index(
    rows: Sequence[dict[str, Any]], points: list[public.Point], *, vllm_only: bool = False
) -> None:
    """``calibrations/public/index.json``: each shipped calibration's measured accuracy, printed
    by ``--calibration public``."""
    index = {}
    for r in rows:
        ext = []
        for url, d in r["external"].items():
            name = next((v for k, v in EXTERNAL_NAMES.items() if k in url), url)
            ext.append({"source": name, "points": d["calibrated"]["n"],
                        "median_abs": d["calibrated"]["median_abs"]})  # fmt: skip
        index[f"{r['machine']}.{r['engine']}"] = {
            "points": r["points"],
            "sources": r["sources"],
            "held_out_run": r["leave_one_source_out"]["median_abs"],
            "held_out_model": r["leave_one_model_out"].get("median_abs"),
            "uncalibrated": r["uncalibrated"]["median_abs"],
            "external": ext,
            "ttft": _ttft_index(r["ttft"]),
        }
    path = ROOT / "calibrations" / "public" / "index.json"
    if path.exists():
        from serving_data import retain_profiles

        previous = json.loads(path.read_bytes())
        retain_profiles(index, previous, points)
        if vllm_only:
            index.update({k: v for k, v in previous.items() if not k.endswith(".vllm")})
    path.write_bytes((json.dumps(index, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _pct(s: dict[str, Any], key: str = "median_abs") -> str:
    return "—" if not s.get("n") else f"{100 * s[key]:.0f}%"


def _print_tables(rows: Sequence[dict[str, Any]], label: str | None = None) -> None:
    if label:
        print(f"\n{label}")
    print("| Machine | Points | Uncalibrated | In sample | Held-out run | Held-out model |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['machine']} | {r['points']} | {_pct(r['uncalibrated'])} "
              f"(bias {100 * r['uncalibrated']['bias']:+.0f}%) | {_pct(r['in_sample'])} | "
              f"{_pct(r['leave_one_source_out'])} | {_pct(r['leave_one_model_out'])} "
              f"(p90 {_pct(r['leave_one_model_out'], 'p90_abs')}) |")  # fmt: skip
    print(f"\nTTFT (concurrency <= {public.TTFT_MAX_CONCURRENCY}): median |error|")
    print("| Machine | Points | Uncalibrated | Held-out run (overhead only) | Held-out model "
          "(overhead only) | Prefill efficiency | Serving overhead | Shipped |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        t = r["ttft"]
        if "in_sample" not in t:
            print(f"| {r['machine']} | {t['points']} | — | — | — | — | — | — |")
            continue
        e = t["estimates"]
        o = t["overhead_only"]
        print(f"| {r['machine']} | {t['points']} | {_pct(t['uncalibrated'])} | "
              f"{_pct(t['leave_one_source_out'])} ({_pct(o['leave_one_source_out'])}) | "
              f"{_pct(t['leave_one_model_out'])} ({_pct(o['leave_one_model_out'])}) | "
              f"{e['prefill']['value']:.2f} [{e['prefill']['lo']:.2f}, "
              f"{e['prefill']['hi']:.2f}] | {e['t0']['value'] * 1e3:.0f} ms | "
              f"{'yes' if t['shipped'] else 'no'} |")  # fmt: skip
        for url, d in t["external"].items():
            print(f"  - external {url}: n={d['calibrated']['n']} {_pct(d['calibrated'])} vs "
                  f"{_pct(d['uncalibrated'])} uncalibrated")  # fmt: skip


def main(*, vllm_only: bool = False) -> int:
    fit_pts = public.load_corpus(CORPUS / "inferencemax.yaml")
    sglang_pts = []
    if not vllm_only:
        sglang_pts = fit_pts + public.load_corpus(CORPUS / "sglang.yaml")
        # Catch stale downloads before overwriting vLLM files. Check feasibility again later.
        for name in sorted(SGLANG_SHIPPED):
            _require_sglang_models(name, sglang_pts)
    from serving_data import normalize_formats, training_points

    fit_pts = training_points(normalize_formats(fit_pts))
    ext = public.load_corpus(CORPUS / "nim.yaml") + public.load_corpus(CORPUS / "amd.yaml")
    rows = [evaluate(m, fit_pts, ext, ENGINE) for m in MACHINES]
    sglang_rows = [
        evaluate(
            m,
            sglang_pts,
            ext if m in SGLANG_EXTERNAL else [],
            "sglang",
            ship=m in SGLANG_SHIPPED,
        )
        for m in SGLANG_MACHINES
        if not vllm_only
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_bytes(json.dumps(rows, indent=2).encode("utf-8"))
    if not vllm_only:
        (RESULTS / "summary_sglang.json").write_bytes(
            json.dumps(sglang_rows, indent=2).encode("utf-8")
        )
    shipped = rows + [r for r in sglang_rows if r["machine"] in SGLANG_SHIPPED]
    write_index(shipped, fit_pts, vllm_only=vllm_only)
    _print_tables(rows)
    print("\nExternal (never fitted): median |error|, calibrated vs uncalibrated")
    for r in rows:
        for url, d in r["external"].items():
            print(
                f"- {r['machine']} {url}: n={d['calibrated']['n']} "
                f"{_pct(d['calibrated'])} (bias {100 * d['calibrated']['bias']:+.0f}%) vs "
                f"{_pct(d['uncalibrated'])} (bias {100 * d['uncalibrated']['bias']:+.0f}%)"
            )
    if vllm_only:
        return 0
    _print_tables(sglang_rows, "SGLang:")
    for r in sglang_rows:
        for url, d in r["external"].items():
            print(
                f"- external {r['machine']} {url}: n={d['calibrated']['n']} "
                f"{_pct(d['calibrated'])} (bias {100 * d['calibrated']['bias']:+.0f}%) vs "
                f"{_pct(d['uncalibrated'])} (bias {100 * d['uncalibrated']['bias']:+.0f}%)"
            )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-only", action="store_true", help="refit only the vLLM engine")
    sys.exit(main(vllm_only=parser.parse_args().vllm_only))
