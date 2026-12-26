"""Fit public calibrations and measure their held-out accuracy.

Usage: ``python experiments/public_calibration/evaluate.py``

For each machine with vLLM points across InferenceMAX and ``serveroofline-a100-train.yaml``
(and each machine with multi-model
SGLang points across InferenceMAX, ``sglang.yaml``, ``maxq.yaml``, ``sglang_maxq_tp2.yaml``
and ``l40s-sessions.yaml``,
and each machine with TensorRT-LLM points in the InferenceMAX corpus):
1. fit PARAMS on every usable point and write ``calibrations/public/<machine>.<engine>.calib.yaml``
   for shipped configurations (``SGLANG_SHIPPED`` and ``TRTLLM_SHIPPED`` gate shipping; others
   stay reproducible);
2. leave-one-source-out (each benchmark run predicted by a fit to the others);
3. leave-one-model-out (each model predicted by a fit to the other models: the honest test for
   a deployment of a model nobody has measured);
4. external validation (vLLM), never fitted: NVIDIA's NIM benchmarking page (engine not stated;
   includes Llama-3.1-8B, a model absent from the fit set) and AMD's ROCm blog (an older vLLM,
   and Llama-3.1-405B).

Results: ``results/public_calibration/summary.json`` (vLLM), ``summary_sglang.json`` (SGLang),
``summary_trtllm.json`` (TensorRT-LLM), ``calibrations/public/index.json`` and Markdown tables
on stdout. Points the uncalibrated model can't fit in memory (the engine queues requests instead)
are excluded from every fit and every score, and counted.
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations" / "public" / "corpus"
RESULTS = ROOT / "results" / "public_calibration"
PARAMS = ("bw", "hop", "c0")
JOINT_OVERHEAD_PARAMS = ("bw", "hop", "c0", "t0")
MACHINES = (
    "a100x8-nvlink",
    "h100x8-nvlink", "h200x8-nvlink", "b200x8-nvlink",
    "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi",
)  # fmt: skip
SGLANG_MACHINES = (
    "a100x8-nvlink", "b200x8-nvlink", "h200x8-nvlink",
    "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi",
    "rtx-pro-6000-maxq-1",
    "rtx-pro-6000-maxq-x2-pcie",
    "l40sx2-pcie",
)  # fmt: skip
# B200 ships since Qwen3-235B-A22B joined its corpus (13 non-DeepSeek TPOT points of 40):
# held-out-model error 25%, against 55% with only four non-DeepSeek points.
# H200 ships since Gemma 4 (12B, 26B-A4B, 31B) joined DeepSeek-R1 (21 TPOT points, 4 models):
# held-out-run error 9%, held-out-model error 18% (against 38% uncalibrated).
# MI325X: Qwen3.5 and DeepSeek-R1, 45 TPOT points from 8 runs (27% run, 27% model).
# MI355X: Qwen3.5 and DeepSeek-R1, 55 TPOT points from 8 runs (22% run, 13% model).
# Max-Q: five FlashInfer configurations, 64 TPOT points (13% run, 14% model).
# Max-Q: 82 TP2 median TPOT points, 6 sweeps and 5 models. See experiments/sglang_tp2.
# L40S: 28 decode-window ITL points on two FP8 Qwen models. See experiments/l40s_sessions.
SGLANG_SHIPPED = frozenset(
    {
        "b200x8-nvlink",
        "h200x8-nvlink",
        "mi300x8-xgmi",
        "mi325x8-xgmi",
        "mi355x8-xgmi",
        "rtx-pro-6000-maxq-1",
        "rtx-pro-6000-maxq-x2-pcie",
        "l40sx2-pcie",
    }
)
# A100 has one SGLang model (Llama-3.1-70B, one source), so no held-out test: reproducible only. Its
# external check is NVIDIA NIM's A100 rows (engine not stated), never fitted.
SGLANG_EXTERNAL = frozenset({"a100x8-nvlink"})
# B200: DeepSeek-R1, gpt-oss-120b and Llama-3.1-70B, 201 TPOT points from 7 runs (11% run,
# 14% model). H200: gpt-oss-120b and Llama-3.1-70B, 84 TPOT points from 5 runs (10% run, 18%
# model).
TRTLLM_MACHINES = ("b200x8-nvlink", "h200x8-nvlink")
TRTLLM_SHIPPED = frozenset({"b200x8-nvlink", "h200x8-nvlink"})
# The shipped B200 and MI300X SGLang fits leave out the runs on newer SGLang engine images: with
# them B200 predicts DeepSeek-V4-Pro at TP8, concurrency 1, 29.7% below its published 9.84 ms
# (limit 20%). The points stay in the evaluation tables and their errors are scored under the
# shipped fit.
SGLANG_SHIPPED_EXCLUDE = {
    "b200x8-nvlink": frozenset(
        {
            "lmsysorg/sglang:nightly-dev-20260216-d3bae71e",
            "lmsysorg/sglang:v0.5.14-cu130",
            "lmsysorg/sglang:nightly-dev-cu13-20260918-20518d85",
        }
    ),
    "mi300x8-xgmi": frozenset(
        {
            "lmsysorg/sglang:v0.5.9-rocm720-mi30x",
            "lmsysorg/sglang:v0.5.12-rocm720-mi30x",
        }
    ),
}
ENGINE = "vllm"


def _predictor(
    name: str, engine: str = ENGINE
) -> tuple[dict[str, Any], public.Space, public.Predictor]:
    base = machine.load(ROOT / "machines" / f"{name}.yaml").data
    sp = public.space(base, PARAMS, engine=engine)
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


def _run_key(p: public.Point) -> str:
    """Leave-one-run-out key: ``source.url``, or server ID for ServeRoofline-Bench A100 vLLM
    (40 rows from 7 servers stored in one pinned parquet file)."""
    if p.machine == "a100x8-nvlink" and p.engine == ENGINE and p.id.startswith("srb-a100-"):
        return f"{p.source.url}#server={p.id.split('-')[2]}"
    return p.source.url


def _prefill(p: public.Point) -> bool:
    return public.prefill_point(p)


def _fixed(f: public.Fit) -> dict[str, float]:
    return {e.name: e.value for e in f.estimates}


def _ttft_scores(
    name: str, base: dict[str, Any], ttft: list[public.Point], tpot: list[public.Point],
    f1: public.Fit, names: tuple[str, ...], engine: str = ENGINE,
) -> tuple[public.Fit, list[float], list[float]]:  # fmt: skip
    """Fit ``names`` to the TTFT points (decode held at stage 1) and score it held out by run
    and by model; when a run or model is held out, stage 1 is refitted without it too. The TTFT
    fits are robust (Huber); the stage-1 TPOT refits are not."""
    f2 = public.fit_points(ROOT, name, ttft, names, fixed=_fixed(f1), robust=True, engine=engine)

    def stage1_without(url: str) -> dict[str, float]:
        rest = [p for p in tpot if p.source.url != url]
        return _fixed(public.fit_points(ROOT, name, rest, PARAMS, engine=engine))

    held = public.leave_one_source_out(
        ROOT, name, ttft, names, fixed_for=stage1_without, robust=True, engine=engine
    )
    loso = [h.error for h in held]
    lomo: list[float] = []
    for model in sorted({p.model for p in ttft}):
        rest1 = [p for p in tpot if p.model != model]
        rest2 = [p for p in ttft if p.model != model]
        if not rest1 or not rest2:
            continue
        fx = _fixed(public.fit_points(ROOT, name, rest1, PARAMS, engine=engine))
        g = public.fit_points(ROOT, name, rest2, names, fixed=fx, robust=True, engine=engine)
        prm = public.Predictor(ROOT, base, public.space(base, names, fx, engine=engine))
        lomo += [prm.predict(p, _x(g)) / p.value - 1 for p in ttft if p.model == model]
    return f2, loso, lomo


def _ttft_scores_split(
    name: str, base: dict[str, Any], ttft: list[public.Point],
    fit_ttft: list[public.Point], tpot: list[public.Point], fit_tpot: list[public.Point],
    f1: public.Fit, names: tuple[str, ...], engine: str = ENGINE,
) -> tuple[public.Fit, list[float], list[float], list[float], list[float]]:  # fmt: skip
    """Fit ``names`` to ``fit_ttft`` (decode held at ``f1``) and score every point in ``ttft``
    held out by run and by model; each fold refits stage 1 and stage 2 on the fit sets with that
    run or model (and any excluded engine image) left out. Returns the fit and the all-point and
    fit-point held-out errors."""
    f2 = public.fit_points(
        ROOT, name, fit_ttft, names, fixed=_fixed(f1), robust=True, engine=engine
    )
    fit_ids = {id(p) for p in fit_ttft}

    def stage1_without(url: str) -> dict[str, float]:
        rest = [p for p in fit_tpot if p.source.url != url]
        return _fixed(public.fit_points(ROOT, name, rest, PARAMS, engine=engine))

    loso: list[float] = []
    loso_fit: list[float] = []
    for url in sorted({p.source.url for p in ttft}):
        held = [p for p in ttft if p.source.url == url]
        rest = [p for p in fit_ttft if p.source.url != url]
        if not any(id(p) in fit_ids for p in held):
            fx = _fixed(f1)
            x = _x(f2)
        else:
            fx = stage1_without(url)
            sp = public.space(base, names, fx, engine=engine)
            if rest:
                g = public.fit_points(ROOT, name, rest, names, fixed=fx, robust=True, engine=engine)
                x = _x(g)
            else:
                x = sp.start
        pr = public.Predictor(ROOT, base, public.space(base, names, fx, engine=engine))
        for p in held:
            err = pr.predict(p, x) / p.value - 1
            loso.append(err)
            if id(p) in fit_ids:
                loso_fit.append(err)
    lomo: list[float] = []
    lomo_fit: list[float] = []
    fit_models = {p.model for p in fit_ttft}
    for model in sorted({p.model for p in ttft}):
        rest1 = [p for p in fit_tpot if p.model != model]
        rest2 = [p for p in fit_ttft if p.model != model]
        if not rest1 or not rest2:
            continue
        if model in fit_models:
            fx = _fixed(public.fit_points(ROOT, name, rest1, PARAMS, engine=engine))
            g = public.fit_points(ROOT, name, rest2, names, fixed=fx, robust=True, engine=engine)
            gx = _x(g)
        else:
            fx = _fixed(f1)
            gx = _x(f2)
        prm = public.Predictor(ROOT, base, public.space(base, names, fx, engine=engine))
        for p in ttft:
            if p.model == model:
                err = prm.predict(p, gx) / p.value - 1
                lomo.append(err)
                if model in fit_models:
                    lomo_fit.append(err)
    return f2, loso, lomo, loso_fit, lomo_fit


def _med(e: list[float]) -> float:
    return float(np.median(np.abs(e))) if e else math.inf


def _shipped_predictor(
    base: dict[str, Any], f2: public.Fit | None, engine: str = ENGINE
) -> public.Predictor:
    """Stage-1 parameters (``_x`` of the stage-1 fit) on the file as shipped: prefill
    efficiency from ``f2`` if given, else the default."""
    final = {} if f2 is None else {"prefill": _fixed(f2)["prefill"]}
    return public.Predictor(ROOT, base, public.space(base, PARAMS, final, engine=engine))


def _stage2(
    name: str, base: dict[str, Any], pts: list[public.Point], tpot: list[public.Point],
    f1: public.Fit, ext: list[public.Point], tpot_loso: float, engine: str = ENGINE,
    exclude: frozenset[str] = frozenset(),
) -> tuple[public.Fit | None, dict[str, Any]]:  # fmt: skip
    """Prefill efficiency and serving overhead from TTFT, decode held at the stage-1 fit.

    The shipped fit leaves out ``exclude`` engine images; ``fit_ttft`` and ``fit_tpot`` are their
    fit points, while ``ttft`` keeps every point for the evaluation tables. The prefill efficiency
    ships only if it beats the overhead alone (default efficiency, the serving overhead fitted)
    on both held-out tests: a published TTFT always carries serving overhead, so that, not the
    bare uncalibrated model, is the baseline it must beat. It must also be identified, and the
    file as shipped must not push stage 1's in-sample TPOT median |error| (on ``tpot``, the
    points ``f1`` was fitted to) past stage 1's own held-out-run TPOT error (``tpot_loso``):
    mean TPOT mixes in prefill steps, so prefill efficiency moves it."""
    sp = public.space(base, public.PREFILL_PARAMS, _fixed(f1), engine=engine)
    pr = public.Predictor(ROOT, base, sp)
    ttft, dropped = _usable([p for p in pts if _prefill(p)], pr, sp)
    fit_ttft, fit_dropped = _usable(
        [p for p in pts if _prefill(p) and p.engine_version not in exclude], pr, sp
    )
    fit_tpot = [p for p in tpot if p.engine_version not in exclude]
    if len({p.source.url for p in fit_ttft}) < 2 or len({p.source.url for p in ttft}) < 2:
        return None, {"points": len(ttft)}

    def scores3(
        names: tuple[str, ...],
    ) -> tuple[public.Fit, list[float], list[float]]:
        if engine == ENGINE:
            return _ttft_scores(name, base, ttft, tpot, f1, names)
        return _ttft_scores(name, base, ttft, tpot, f1, names, engine)

    if exclude:
        f2, loso, lomo, loso_fit, lomo_fit = _ttft_scores_split(
            name, base, ttft, fit_ttft, tpot, fit_tpot, f1, public.PREFILL_PARAMS, engine
        )
        _, b_loso, b_lomo, b_loso_fit, b_lomo_fit = _ttft_scores_split(
            name, base, ttft, fit_ttft, tpot, fit_tpot, f1, ("t0",), engine
        )
    else:
        f2, loso, lomo = scores3(public.PREFILL_PARAMS)
        _, b_loso, b_lomo = scores3(("t0",))
        loso_fit, lomo_fit = loso, lomo
        b_loso_fit, b_lomo_fit = b_loso, b_lomo
    beats = _med(loso_fit) < _med(b_loso_fit) and (
        not lomo_fit or _med(lomo_fit) < _med(b_lomo_fit)
    )
    identified = next(e.identified for e in f2.estimates if e.name == "prefill")
    # The same two numbers ``evaluate`` reports as in_sample and in_sample_as_shipped.
    tpot_stage1 = _med(list(f1.errors()))
    fpr = _shipped_predictor(base, f2, engine)
    tpot_shipped = _med([fpr.predict(p, _x(f1)) / p.value - 1 for p in fit_tpot])
    ship = beats and identified and tpot_shipped <= tpot_loso
    unc_sp = public.space(base, (), engine=engine)
    unc = public.Predictor(ROOT, base, unc_sp)
    pr2 = public.Predictor(ROOT, base, sp)
    ext_pts, _ = _usable([p for p in ext if p.machine == name and _prefill(p)], pr, sp)
    by_source: dict[str, dict[str, list[float]]] = {}
    for p in ext_pts:
        d = by_source.setdefault(p.source.url, {"cal": [], "uncal": []})
        d["cal"].append(pr.predict(p, _x(f2)) / p.value - 1)
        d["uncal"].append(unc.predict(p, unc_sp.start) / p.value - 1)

    def block(
        n_points: int,
        n_dropped: int,
        in_sample: list[float],
        uncalibrated: list[float],
        loso_e: list[float],
        lomo_e: list[float],
        b_loso_e: list[float],
        b_lomo_e: list[float],
    ) -> dict[str, Any]:
        return {
            "points": n_points,
            "dropped_infeasible": n_dropped,
            "shipped": ship,
            "tpot_guard": {
                "beats_overhead_only": beats,
                "prefill_identified": identified,
                "tpot_in_sample": tpot_stage1,
                "tpot_as_shipped_with_prefill": tpot_shipped,
                "tpot_held_out_run": tpot_loso,
            },
            "estimates": {
                e.name: {"value": e.value, "lo": e.lo, "hi": e.hi, "identified": e.identified}
                for e in f2.estimates
            },
            "uncalibrated": _stats(uncalibrated),
            "in_sample": _stats(in_sample),
            "leave_one_source_out": _stats(loso_e),
            "leave_one_model_out": _stats(lomo_e),
            "overhead_only": {
                "leave_one_source_out": _stats(b_loso_e),
                "leave_one_model_out": _stats(b_lomo_e),
            },
            "external": {
                url: {"calibrated": _stats(d["cal"]), "uncalibrated": _stats(d["uncal"])}
                for url, d in by_source.items()
            },
        }

    all_in = [pr2.predict(p, _x(f2)) / p.value - 1 for p in ttft]
    all_uncal = [unc.predict(p, unc_sp.start) / p.value - 1 for p in ttft]
    ttft_all = block(len(ttft), dropped, all_in, all_uncal, loso, lomo, b_loso, b_lomo)
    if exclude:
        fit_in = list(f2.errors())
        fit_uncal = [unc.predict(p, unc_sp.start) / p.value - 1 for p in fit_ttft]
        ttft_all["fit"] = block(
            len(fit_ttft), fit_dropped, fit_in, fit_uncal, loso_fit, lomo_fit,
            b_loso_fit, b_lomo_fit,
        )  # fmt: skip
    return (f2 if ship else None), ttft_all


def _require_models(name: str, points: Sequence[public.Point], engine: str, label: str) -> None:
    models = {p.model for p in points if p.machine == name and p.engine == engine and _decode(p)}
    if len(models) < 2:
        raise ValueError(
            f"{name}: need two {label} models for held-out scoring. "
            "Refresh the corpus with python experiments/public_calibration/fetch_inferencemax.py."
        )


def _joint_scores(
    name: str,
    base: dict[str, Any],
    tpot: list[public.Point],
    ttft: list[public.Point],
    names: tuple[str, ...],
    engine: str = ENGINE,
) -> tuple[public.Fit, list[float], list[float], list[float], list[float]]:
    """Heteroscedastic Huber joint MAP fit on TPOT + low-concurrency TTFT, with strict
    held-out-run and held-out-model scoring (both metrics of the held-out fold are excluded)."""
    all_pts = tpot + ttft
    f = public.fit_points(ROOT, name, all_pts, names, robust=True, engine=engine)
    sp = public.space(base, names, engine=engine)
    pr = public.Predictor(ROOT, base, sp)
    loso_tpot: list[float] = []
    loso_ttft: list[float] = []
    for url in sorted({p.source.url for p in all_pts}):
        rest = [p for p in all_pts if p.source.url != url]
        if not rest:
            continue
        g = public.fit_points(ROOT, name, rest, names, robust=True, engine=engine)
        xg = _x(g)
        loso_tpot += [pr.predict(p, xg) / p.value - 1 for p in tpot if p.source.url == url]
        loso_ttft += [pr.predict(p, xg) / p.value - 1 for p in ttft if p.source.url == url]
    lomo_tpot: list[float] = []
    lomo_ttft: list[float] = []
    for model in sorted({p.model for p in all_pts}):
        rest = [p for p in all_pts if p.model != model]
        if not rest:
            continue
        g = public.fit_points(ROOT, name, rest, names, robust=True, engine=engine)
        xg = _x(g)
        lomo_tpot += [pr.predict(p, xg) / p.value - 1 for p in tpot if p.model == model]
        lomo_ttft += [pr.predict(p, xg) / p.value - 1 for p in ttft if p.model == model]
    return f, loso_tpot, lomo_tpot, loso_ttft, lomo_ttft


def _evaluate_joint(
    name: str,
    base: dict[str, Any],
    sp: public.Space,
    pr: public.Predictor,
    mine: list[public.Point],
    pts: list[public.Point],
    dropped: int,
    ext: list[public.Point],
    engine: str,
    ship: bool,
) -> dict[str, Any]:
    """Heteroscedastic Huber joint MAP evaluation of (bw, hop, c0|layer, prefill, t0)."""
    sp_j = public.space(base, public.JOINT_PARAMS, engine=engine)
    pr_j = public.Predictor(ROOT, base, sp_j)
    ttft_pts, ttft_dropped = _usable([p for p in mine if _prefill(p)], pr_j, sp_j)
    f, loso_tpot, lomo_tpot, loso_ttft, lomo_ttft = _joint_scores(
        name, base, pts, ttft_pts, public.JOINT_PARAMS, engine
    )
    _, _, _, b_loso_ttft, b_lomo_ttft = _joint_scores(
        name, base, pts, ttft_pts, JOINT_OVERHEAD_PARAMS, engine
    )
    beats = _med(loso_ttft) < _med(b_loso_ttft)
    identified = next(e.identified for e in f.estimates if e.name == "prefill")
    xf = _x(f)
    in_sample_tpot = [pr_j.predict(p, xf) / p.value - 1 for p in pts]
    in_sample_ttft = [pr_j.predict(p, xf) / p.value - 1 for p in ttft_pts]
    tpot_in_sample = _med(in_sample_tpot)
    tpot_loso = _med(loso_tpot)
    tpot_lomo = _med(lomo_tpot)
    stage1_loso = _med(
        [h.error for h in public.leave_one_source_out(ROOT, name, pts, PARAMS, engine=engine)]
    )
    stage1_lomo_errs: list[float] = []
    for model in sorted({p.model for p in pts}):
        rest = [p for p in pts if p.model != model]
        if not rest:
            continue
        xg = _x(public.fit_points(ROOT, name, rest, PARAMS, engine=engine))
        stage1_lomo_errs += [pr.predict(p, xg) / p.value - 1 for p in pts if p.model == model]
    stage1_lomo = _med(stage1_lomo_errs)
    lomo_ok = not lomo_tpot or tpot_lomo <= stage1_lomo
    ship_prefill = (
        beats
        and identified
        and tpot_in_sample <= tpot_loso
        and tpot_loso <= stage1_loso
        and lomo_ok
    )
    if not ship_prefill:
        return _evaluate_two_stage(name, base, sp, pr, mine, pts, dropped, ext, engine, ship)
    print(
        f"{name} ({engine}): joint prefill identified={identified} "
        f"tpot_in_sample={100 * tpot_in_sample:.1f}% "
        f"tpot_held_out_run={100 * tpot_loso:.1f}% (stage1 {100 * stage1_loso:.1f}%) "
        f"tpot_held_out_model={100 * tpot_lomo:.1f}% (stage1 {100 * stage1_lomo:.1f}%) "
        f"prefill_ships={ship_prefill}"
    )
    if ship:
        doc = public.to_calibration(f, base)
        public.write_calibration(
            doc, ROOT / "calibrations" / "public" / f"{name}.{engine}.calib.yaml"
        )
    unc_sp = public.space(base, (), engine=engine)
    unc_pr = public.Predictor(ROOT, base, unc_sp)
    uncal_tpot = [unc_pr.predict(p, unc_sp.start) / p.value - 1 for p in pts]
    uncal_ttft = [unc_pr.predict(p, unc_sp.start) / p.value - 1 for p in ttft_pts]
    ext_tpot, ext_dropped = _usable(
        [p for p in ext if p.machine == name and _decode(p)], pr_j, sp_j
    )
    ext_by_src: dict[str, dict[str, list[float]]] = {}
    for p in ext_tpot:
        d = ext_by_src.setdefault(p.source.url, {"cal": [], "uncal": []})
        d["cal"].append(pr_j.predict(p, xf) / p.value - 1)
        d["uncal"].append(unc_pr.predict(p, unc_sp.start) / p.value - 1)
    ext_ttft, _ = _usable([p for p in ext if p.machine == name and _prefill(p)], pr_j, sp_j)
    ext_ttft_by_src: dict[str, dict[str, list[float]]] = {}
    for p in ext_ttft:
        d = ext_ttft_by_src.setdefault(p.source.url, {"cal": [], "uncal": []})
        d["cal"].append(pr_j.predict(p, xf) / p.value - 1)
        d["uncal"].append(unc_pr.predict(p, unc_sp.start) / p.value - 1)
    ttft_estimates = {
        e.name: {"value": e.value, "lo": e.lo, "hi": e.hi, "identified": e.identified}
        for e in f.estimates
        if e.name in public.PREFILL_PARAMS
    }
    ttft_info = {
        "points": len(ttft_pts),
        "dropped_infeasible": ttft_dropped,
        "shipped": True,
        "tpot_guard": {
            "beats_overhead_only": beats,
            "prefill_identified": identified,
            "tpot_in_sample": tpot_in_sample,
            "tpot_as_shipped_with_prefill": tpot_in_sample,
            "tpot_held_out_run": tpot_loso,
            "tpot_held_out_model": tpot_lomo,
            "stage1_tpot_held_out_run": stage1_loso,
            "stage1_tpot_held_out_model": stage1_lomo,
        },
        "estimates": ttft_estimates,
        "uncalibrated": _stats(uncal_ttft),
        "in_sample": _stats(in_sample_ttft),
        "leave_one_source_out": _stats(loso_ttft),
        "leave_one_model_out": _stats(lomo_ttft),
        "overhead_only": {
            "leave_one_source_out": _stats(b_loso_ttft),
            "leave_one_model_out": _stats(b_lomo_ttft),
        },
        "external": {
            url: {"calibrated": _stats(d["cal"]), "uncalibrated": _stats(d["uncal"])}
            for url, d in ext_ttft_by_src.items()
        },
    }
    return {
        "machine": name,
        "engine": engine,
        "points": len(pts),
        "dropped_infeasible": dropped,
        "sources": len({p.source.url for p in pts}),
        "models": sorted({p.model for p in pts}),
        "estimates": {
            e.name: {"value": e.value, "lo": e.lo, "hi": e.hi, "identified": e.identified}
            for e in f.estimates
            if e.name != "t0"
        },
        "uncalibrated": _stats(uncal_tpot),
        "in_sample": _stats(in_sample_tpot),
        "in_sample_as_shipped": _stats(in_sample_tpot),
        "leave_one_source_out": _stats(loso_tpot),
        "leave_one_model_out": _stats(lomo_tpot),
        "external": {
            url: {"calibrated": _stats(d["cal"]), "uncalibrated": _stats(d["uncal"])}
            for url, d in ext_by_src.items()
        },
        "external_dropped_infeasible": ext_dropped,
        "ttft": ttft_info,
    }


def evaluate(
    name: str,
    fit_pts: list[public.Point],
    ext: list[public.Point],
    engine: str = ENGINE,
    ship: bool = True,
    exclude: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    base, sp, pr = _predictor(name, engine)
    mine = [p for p in fit_pts if p.machine == name and p.engine == engine]
    pts, dropped = _usable([p for p in mine if _decode(p)], pr, sp)
    cal_pts = [p for p in pts if p.engine_version not in exclude]
    if ship and engine == ENGINE:
        _require_models(name, cal_pts, ENGINE, "vLLM")
    if engine == ENGINE and not exclude and len({p.source.url for p in mine if _prefill(p)}) >= 2:
        return _evaluate_joint(name, base, sp, pr, mine, pts, dropped, ext, engine, ship)
    return _evaluate_two_stage(name, base, sp, pr, mine, pts, dropped, ext, engine, ship, exclude)


def _evaluate_two_stage(
    name: str,
    base: dict[str, Any],
    sp: public.Space,
    pr: public.Predictor,
    mine: list[public.Point],
    pts: list[public.Point],
    dropped: int,
    ext: list[public.Point],
    engine: str,
    ship: bool,
    exclude: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    cal_pts = [p for p in pts if p.engine_version not in exclude]
    if ship and engine == "sglang":
        _require_models(name, cal_pts, "sglang", "SGLang")
    if ship and engine == "trtllm":
        _require_models(name, cal_pts, "trtllm", "TensorRT-LLM")
    f = public.fit_points(ROOT, name, cal_pts, PARAMS, engine=engine)
    fx = _x(f)
    cal_ids = {id(p) for p in cal_pts}
    cal_models = {p.model for p in cal_pts}
    loso: list[float] = []
    loso_fit: list[float] = []
    for run in sorted({_run_key(p) for p in pts}):
        held = [p for p in pts if _run_key(p) == run]
        rest = [p for p in cal_pts if _run_key(p) != run]
        if not any(id(p) in cal_ids for p in held):
            x = fx
        else:
            x = _x(public.fit_points(ROOT, name, rest, PARAMS, engine=engine)) if rest else sp.start
        for p in held:
            err = pr.predict(p, x) / p.value - 1
            loso.append(err)
            if id(p) in cal_ids:
                loso_fit.append(err)
    lomo: list[float] = []
    lomo_fit: list[float] = []
    for model in sorted({p.model for p in pts}):
        rest = [p for p in cal_pts if p.model != model]
        if not rest:
            continue
        if model in cal_models:
            x = _x(public.fit_points(ROOT, name, rest, PARAMS, engine=engine))
        else:
            x = fx
        for p in pts:
            if p.model == model:
                err = pr.predict(p, x) / p.value - 1
                lomo.append(err)
                if id(p) in cal_ids:
                    lomo_fit.append(err)
    f2, ttft = _stage2(name, base, mine, pts, f, ext, _med(loso_fit), engine, exclude)
    ttft_fit = ttft.get("fit", ttft)
    guard = ttft.get("tpot_guard")
    if guard is None:
        print(f"{name} ({engine}): stage 2 not fitted ({ttft['points']} TTFT points, < 2 sources)")
    else:
        print(f"{name} ({engine}): prefill identified={guard['prefill_identified']} "
              f"tpot_stage1={100 * guard['tpot_in_sample']:.1f}% "
              f"tpot_as_shipped={100 * guard['tpot_as_shipped_with_prefill']:.1f}% "
              f"tpot_held_out_run={100 * guard['tpot_held_out_run']:.1f}% "
              f"prefill_ships={ttft['shipped']}")  # fmt: skip
    shipped_f2 = f2
    if ship:
        doc = public.to_calibration(f, base, shipped_f2)
        if exclude:
            doc["environment"] += f"; excluded engine images: {', '.join(sorted(exclude))}"
        public.write_calibration(
            doc, ROOT / "calibrations" / "public" / f"{name}.{engine}.calib.yaml"
        )
    x = _x(f)
    fpr = _shipped_predictor(base, shipped_f2, engine)
    uncal = [pr.predict(p, sp.start) / p.value - 1 for p in pts]
    uncal_fit = [pr.predict(p, sp.start) / p.value - 1 for p in cal_pts]
    in_sample = [pr.predict(p, x) / p.value - 1 for p in pts]
    in_sample_fit = list(f.errors())
    in_sample_as_shipped = [fpr.predict(p, x) / p.value - 1 for p in pts]
    in_sample_as_shipped_fit = [fpr.predict(p, x) / p.value - 1 for p in cal_pts]
    excluded: dict[str, dict[str, Any]] = {}
    for model in sorted({p.model for p in pts if p.engine_version in exclude}):
        mp = [p for p in pts if p.model == model and p.engine_version in exclude]
        if mp:
            excluded[model] = {
                "points": len(mp),
                "sources": len({p.source.url for p in mp}),
                "in_sample_as_shipped": _stats([fpr.predict(p, x) / p.value - 1 for p in mp]),
            }
    ext_pts, ext_dropped = _usable([p for p in ext if p.machine == name and _decode(p)], pr, sp)
    by_source: dict[str, dict[str, Any]] = {}
    for p in ext_pts:
        key = p.source.url
        d = by_source.setdefault(key, {"cal": [], "uncal": []})
        d["cal"].append(fpr.predict(p, x) / p.value - 1)
        d["uncal"].append(pr.predict(p, sp.start) / p.value - 1)
    return {
        "machine": name,
        "engine": engine,
        "points": len(pts),
        "sources": len({p.source.url for p in pts}),
        "fit_points": len(cal_pts),
        "fit_sources": f.sources,
        "excluded": excluded,
        "dropped_infeasible": dropped,
        "models": sorted({p.model for p in pts}),
        "estimates": {
            e.name: {"value": e.value, "lo": e.lo, "hi": e.hi, "identified": e.identified}
            for e in f.estimates
        },
        "uncalibrated": _stats(uncal),
        "in_sample": _stats(in_sample),
        "in_sample_as_shipped": _stats(in_sample_as_shipped),
        "leave_one_source_out": _stats(loso),
        "leave_one_model_out": _stats(lomo),
        "external": {
            url: {"calibrated": _stats(d["cal"]), "uncalibrated": _stats(d["uncal"])}
            for url, d in by_source.items()
        },
        "external_dropped_infeasible": ext_dropped,
        "ttft": ttft,
        "shipped_fit": {
            **({"decode_metric": "ITL"} if {p.metric for p in cal_pts} == {"itl"} else {}),
            "points": len(cal_pts),
            "sources": f.sources,
            "uncalibrated": _stats(uncal_fit),
            "in_sample": _stats(in_sample_fit),
            "in_sample_as_shipped": _stats(in_sample_as_shipped_fit),
            "leave_one_source_out": _stats(loso_fit),
            "leave_one_model_out": _stats(lomo_fit),
            "ttft": ttft_fit,
        },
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


def write_index(rows: Sequence[dict[str, Any]]) -> None:
    """``calibrations/public/index.json``: each shipped calibration's measured accuracy, printed
    by ``--calibration public``."""
    index = {}
    for r in rows:
        s = r.get("shipped_fit", r)
        ext = []
        for url, d in r["external"].items():
            name = next((v for k, v in EXTERNAL_NAMES.items() if k in url), url)
            ext.append({"source": name, "points": d["calibrated"]["n"],
                        "median_abs": d["calibrated"]["median_abs"]})  # fmt: skip
        index[f"{r['machine']}.{r['engine']}"] = {
            **({"decode_metric": s["decode_metric"]} if "decode_metric" in s else {}),
            "points": s["points"],
            "sources": s["sources"],
            "held_out_run": s["leave_one_source_out"]["median_abs"],
            "held_out_model": s["leave_one_model_out"].get("median_abs"),
            "uncalibrated": s["uncalibrated"]["median_abs"],
            "external": ext,
            "ttft": _ttft_index(s["ttft"]),
        }
    path = ROOT / "calibrations" / "public" / "index.json"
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
    for r in rows:
        for model, d in r.get("excluded", {}).items():
            e = d["in_sample_as_shipped"]
            print(f"  - {r['machine']} {model}: {d['points']} points from {d['sources']} "
                  f"sources, median |error| {100 * e['median_abs']:.2f}% "
                  f"(bias {100 * e['bias']:+.2f}%) under the shipped fit")  # fmt: skip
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


def main() -> int:
    fit_pts = public.load_corpus(CORPUS / "inferencemax.yaml")
    vllm_pts = fit_pts + public.load_corpus(CORPUS / "serveroofline-a100-train.yaml")
    sglang_pts = fit_pts + public.load_corpus(CORPUS / "sglang.yaml")
    sglang_pts += public.load_corpus(CORPUS / "maxq.yaml")
    sglang_pts += public.load_corpus(CORPUS / "sglang_maxq_tp2.yaml")
    sglang_pts += public.load_corpus(CORPUS / "l40s-sessions.yaml")
    # Catch stale downloads before overwriting any vLLM files. Recheck after feasibility filtering.
    for name in sorted(MACHINES):
        _require_models(name, vllm_pts, ENGINE, "vLLM")
    for name in sorted(SGLANG_SHIPPED):
        _require_models(name, sglang_pts, "sglang", "SGLang")
    for name in sorted(TRTLLM_SHIPPED):
        _require_models(name, fit_pts, "trtllm", "TensorRT-LLM")
    ext = public.load_corpus(CORPUS / "nim.yaml") + public.load_corpus(CORPUS / "amd.yaml")
    rows = [evaluate(m, vllm_pts, ext, ENGINE) for m in MACHINES]
    sglang_rows = [
        evaluate(
            m,
            sglang_pts,
            ext if m in SGLANG_EXTERNAL else [],
            "sglang",
            ship=m in SGLANG_SHIPPED,
            exclude=SGLANG_SHIPPED_EXCLUDE.get(m, frozenset()),
        )
        for m in SGLANG_MACHINES
    ]
    trtllm_rows = [
        evaluate(m, fit_pts, [], "trtllm", ship=m in TRTLLM_SHIPPED) for m in TRTLLM_MACHINES
    ]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_bytes(json.dumps(rows, indent=2).encode("utf-8"))
    (RESULTS / "summary_sglang.json").write_bytes(json.dumps(sglang_rows, indent=2).encode("utf-8"))
    (RESULTS / "summary_trtllm.json").write_bytes(json.dumps(trtllm_rows, indent=2).encode("utf-8"))
    write_index(
        rows
        + [r for r in sglang_rows if r["machine"] in SGLANG_SHIPPED]
        + [r for r in trtllm_rows if r["machine"] in TRTLLM_SHIPPED]
    )
    _print_tables(rows)
    print("\nExternal (never fitted): median |error|, calibrated vs uncalibrated")
    for r in rows:
        for url, d in r["external"].items():
            print(
                f"- {r['machine']} {url}: n={d['calibrated']['n']} "
                f"{_pct(d['calibrated'])} (bias {100 * d['calibrated']['bias']:+.0f}%) vs "
                f"{_pct(d['uncalibrated'])} (bias {100 * d['uncalibrated']['bias']:+.0f}%)"
            )
    _print_tables(sglang_rows, "SGLang:")
    for r in sglang_rows:
        for url, d in r["external"].items():
            print(
                f"- external {r['machine']} {url}: n={d['calibrated']['n']} "
                f"{_pct(d['calibrated'])} (bias {100 * d['calibrated']['bias']:+.0f}%) vs "
                f"{_pct(d['uncalibrated'])} (bias {100 * d['uncalibrated']['bias']:+.0f}%)"
            )
    _print_tables(trtllm_rows, "TensorRT-LLM:")
    return 0


if __name__ == "__main__":
    sys.exit(main())
