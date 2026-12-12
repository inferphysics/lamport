"""Fit public calibrations and measure their held-out accuracy.

Usage: ``python experiments/public_calibration/evaluate.py``

For each machine with vLLM points in the InferenceMAX corpus:
1. fit PARAMS on every usable point and write ``calibrations/public/<machine>.vllm.calib.yaml``;
2. leave-one-source-out (each benchmark run predicted by a fit to the others);
3. leave-one-model-out (each model predicted by a fit to the other models: the honest test for
   a deployment of a model nobody has measured);
4. external validation, never fitted: NVIDIA's NIM benchmarking page (engine not stated; includes
   Llama-3.1-8B, a model absent from the fit set) and AMD's ROCm blog (an older vLLM, and
   Llama-3.1-405B).

Results: ``results/public_calibration/summary.json`` and a Markdown table on stdout. Points the
uncalibrated model can't fit in memory (the engine queues requests instead) are excluded from
every fit and every score, and counted.
"""

from __future__ import annotations

import json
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
MACHINES = (
    "h100x8-nvlink", "h200x8-nvlink", "b200x8-nvlink",
    "mi300x8-xgmi", "mi325x8-xgmi", "mi355x8-xgmi",
)  # fmt: skip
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


def evaluate(name: str, fit_pts: list[public.Point], ext: list[public.Point]) -> dict[str, Any]:
    base, sp, pr = _predictor(name)
    pts, dropped = _usable([p for p in fit_pts if p.machine == name and p.engine == ENGINE], pr, sp)
    f = public.fit_points(ROOT, name, pts, PARAMS)
    doc = public.to_calibration(f, base)
    public.write_calibration(doc, ROOT / "calibrations" / "public" / f"{name}.{ENGINE}.calib.yaml")
    uncal = [u / p.value - 1 for u, p in zip(f.uncalibrated, pts, strict=True)]
    loso = public.leave_one_source_out(ROOT, name, pts, PARAMS)
    lomo: list[float] = []
    for model in sorted({p.model for p in pts}):
        rest = [p for p in pts if p.model != model]
        if not rest:
            continue
        g = public.fit_points(ROOT, name, rest, PARAMS)
        lomo += [pr.predict(p, _x(g)) / p.value - 1 for p in pts if p.model == model]
    ext_pts, ext_dropped = _usable([p for p in ext if p.machine == name], pr, sp)
    by_source: dict[str, dict[str, Any]] = {}
    for p in ext_pts:
        key = p.source.url
        d = by_source.setdefault(key, {"cal": [], "uncal": []})
        d["cal"].append(pr.predict(p, _x(f)) / p.value - 1)
        d["uncal"].append(pr.predict(p, sp.start) / p.value - 1)
    return {
        "machine": name,
        "engine": ENGINE,
        "points": len(pts),
        "dropped_infeasible": dropped,
        "sources": f.sources,
        "models": sorted({p.model for p in pts}),
        "estimates": {
            e.name: {"value": e.value, "lo": e.lo, "hi": e.hi, "identified": e.identified}
            for e in f.estimates
        },
        "uncalibrated": _stats(uncal),
        "in_sample": _stats(list(f.errors())),
        "leave_one_source_out": _stats([h.error for h in loso]),
        "leave_one_model_out": _stats(lomo),
        "external": {
            url: {"calibrated": _stats(d["cal"]), "uncalibrated": _stats(d["uncal"])}
            for url, d in by_source.items()
        },
        "external_dropped_infeasible": ext_dropped,
    }


EXTERNAL_NAMES = {
    "docs.nvidia.com": "NVIDIA NIM",
    "rocm.blogs.amd.com": "AMD ROCm blog",
}


def write_index(rows: Sequence[dict[str, Any]]) -> None:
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
        }
    path = ROOT / "calibrations" / "public" / "index.json"
    path.write_bytes((json.dumps(index, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _pct(s: dict[str, Any], key: str = "median_abs") -> str:
    return "—" if not s.get("n") else f"{100 * s[key]:.0f}%"


def main() -> int:
    fit_pts = public.load_corpus(CORPUS / "inferencemax.yaml")
    ext = public.load_corpus(CORPUS / "nim.yaml") + public.load_corpus(CORPUS / "amd.yaml")
    rows = [evaluate(m, fit_pts, ext) for m in MACHINES]
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_bytes(json.dumps(rows, indent=2).encode("utf-8"))
    write_index(rows)
    print("| Machine | Points | Uncalibrated | In sample | Held-out run | Held-out model |")
    print("|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['machine']} | {r['points']} | {_pct(r['uncalibrated'])} "
              f"(bias {100 * r['uncalibrated']['bias']:+.0f}%) | {_pct(r['in_sample'])} | "
              f"{_pct(r['leave_one_source_out'])} | {_pct(r['leave_one_model_out'])} "
              f"(p90 {_pct(r['leave_one_model_out'], 'p90_abs')}) |")  # fmt: skip
    print("\nExternal (never fitted): median |error|, calibrated vs uncalibrated")
    for r in rows:
        for url, d in r["external"].items():
            print(
                f"- {r['machine']} {url}: n={d['calibrated']['n']} "
                f"{_pct(d['calibrated'])} (bias {100 * d['calibrated']['bias']:+.0f}%) vs "
                f"{_pct(d['uncalibrated'])} (bias {100 * d['uncalibrated']['bias']:+.0f}%)"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
