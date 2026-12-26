"""Do calibrated parameter brackets cover held-out public runs? (#361, the bracket's first gate)

Usage: ``python experiments/robust_fleet/coverage.py``

Leave-one-model-out on the vLLM TPOT corpus, per machine. For each held-out model, a fit to the
other models gives a nominal prediction and two brackets:

- **box**: the min and max prediction over the 2^k corners of the fit's 95% parameter intervals
  (``bw``, ``hop``, ``c0``), the calibration file's own ``lo``/``hi``;
- **residual**: the nominal prediction times the 5th and 95th percentiles of measured/predicted
  on the *other* models, each predicted by a fit that saw neither it nor the held-out model
  (strictly nested, so no held-out point informs its own band).

Reports per machine: coverage of each bracket (share of held-out points inside), its median width
(slow/fast), and the median held-out error. Writes ``results.json`` next to this file.
"""

from __future__ import annotations

import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "public_calibration"))
import evaluate as ev  # noqa: E402
from lamport import public  # noqa: E402

Q = (0.05, 0.95)
Z90 = 1.6449


def _cov(
    name: str, pts: list[public.Point], g: public.Fit
) -> tuple[public.Predictor, np.ndarray, np.ndarray]:
    """The fit's parameter covariance in log space, as ``public._estimates`` builds it (model or
    cluster-robust, whichever is larger), with the residual scale at the fit."""
    from lamport import machine

    base = machine.load(ROOT / "machines" / f"{name}.yaml").data
    sp = public.space(base, ev.PARAMS, engine="vllm")
    pr = public.Predictor(ROOT, base, sp)
    x = ev._x(g)
    z = np.log(x / sp.start)
    k = z.size
    r, _ = public._residuals(pr, pts, z)
    s = public._sigma(r, k)
    jr = public._jacobian(lambda zz: public._residuals(pr, pts, zz)[0], z, r, sp)
    prior = np.eye(k) / math.log(public.PRIOR_FACTOR) ** 2
    bread = np.linalg.inv(jr.T @ jr / s**2 + prior)
    cl: dict[str, np.ndarray] = {}
    for i, p in enumerate(pts):
        cl[p.source.url] = cl.get(p.source.url, np.zeros(k)) + jr[i] * r[i] / s**2
    n_c = len(cl)
    meat = sum((np.outer(v, v) for v in cl.values()), np.zeros((k, k))) * (n_c / max(n_c - 1, 1))
    cov = np.maximum(bread, bread @ meat @ bread + bread @ prior @ bread) if n_c > 1 else bread
    return pr, z, cov


def _joint(
    pr: public.Predictor, p: public.Point, z: np.ndarray, cov: np.ndarray
) -> tuple[float, float]:
    """90% band from the delta method on log prediction: one draw moves every parameter."""
    f0 = math.log(pr.predict(p, public._from_z(pr.sp, z)))
    grad = np.empty(z.size)
    for j in range(z.size):
        dz = np.zeros_like(z)
        dz[j] = 1e-4
        grad[j] = (math.log(pr.predict(p, public._from_z(pr.sp, z + dz))) - f0) / 1e-4
    sd = math.sqrt(max(float(grad @ cov @ grad), 0.0))
    return math.exp(f0 - Z90 * sd), math.exp(f0 + Z90 * sd)


def _fit(name: str, pts: list[public.Point]) -> public.Fit:
    return public.fit_points(ROOT, name, pts, ev.PARAMS, engine="vllm")


def machine_row(name: str) -> dict[str, Any]:
    pts_all = public.load_corpus(ev.CORPUS / "inferencemax.yaml")
    _, sp, pr = ev._predictor(name, "vllm")
    mine = [p for p in pts_all if p.machine == name and p.engine == "vllm" and ev._decode(p)]
    pts, _ = ev._usable(mine, pr, sp)
    models = sorted({p.model for p in pts})
    rows: list[dict[str, Any]] = []
    for m in models:
        rest = [p for p in pts if p.model != m]
        if not {p.model for p in rest}:
            continue
        g = _fit(name, rest)
        x = ev._x(g)
        prc, zc, cov = _cov(name, rest, g)
        corners = [np.array(c) for c in itertools.product(*[(e.lo, e.hi) for e in g.estimates])]
        # Nested residuals: each other model predicted by a fit without it and without m.
        logr: list[float] = []
        for m2 in sorted({p.model for p in rest}):
            inner = [p for p in rest if p.model != m2]
            if not inner:
                continue
            h = ev._x(_fit(name, inner))
            logr += [math.log(p.value / pr.predict(p, h)) for p in rest if p.model == m2]
        lo_q, hi_q = np.quantile(logr, Q) if logr else (math.nan, math.nan)
        for p in (p for p in pts if p.model == m):
            nom = pr.predict(p, x)
            box = [pr.predict(p, c) for c in corners]
            rows.append({"model": m, "measured": p.value, "nominal": nom,
                         "box": (min(box), max(box)), "joint": _joint(prc, p, zc, cov),
                         "residual": (nom * math.exp(lo_q), nom * math.exp(hi_q))})  # fmt: skip

    def cover(key: str) -> dict[str, float]:
        ok = [r for r in rows if not math.isnan(r[key][0])]
        inside = [r[key][0] <= r["measured"] <= r[key][1] for r in ok]
        width = [r[key][1] / r[key][0] for r in ok]
        return {"points": len(ok), "coverage": float(np.mean(inside)) if ok else math.nan,
                "median_width": float(np.median(width)) if ok else math.nan}  # fmt: skip

    out_rows = rows
    err = [abs(r["nominal"] / r["measured"] - 1) for r in rows]
    return {"machine": name, "models": models, "points": len(rows),
            "held_out_model_median": float(np.median(err)) if err else math.nan,
            "box": cover("box"), "joint": cover("joint"), "residual": cover("residual"),
            "rows": out_rows}  # fmt: skip


def _pooled(out: list[dict[str, Any]]) -> None:
    """Residual band for each machine from the other machines' held-out-model log errors."""
    for r in out:
        logr = [
            math.log(x["measured"] / x["nominal"]) for o in out if o is not r for x in o["rows"]
        ]
        lo, hi = np.quantile(logr, Q)
        rows = r["rows"]
        inside = [
            x["nominal"] * math.exp(lo) <= x["measured"] <= x["nominal"] * math.exp(hi)
            for x in rows
        ]
        r["pooled"] = {
            "points": len(rows),
            "coverage": float(np.mean(inside)),
            "median_width": float(math.exp(hi - lo)),
            "log_q": [float(lo), float(hi)],
        }


def main() -> int:
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(machine_row, ev.MACHINES))
    _pooled(out)
    print("| machine | models | points | held-out | box | joint 90% | pooled 90% |")
    print("|---|---|---|---|---|---|---|")

    def c(d: dict[str, Any]) -> str:
        return f"{100 * d['coverage']:.0f}% ({d['median_width']:.2f}x)"

    for r in out:
        print(
            f"| {r['machine']} | {len(r['models'])} | {r['points']} | "
            f"{100 * r['held_out_model_median']:.0f}% | {c(r['box'])} | {c(r['joint'])} | "
            f"{c(r['pooled'])} |"
        )
    # Summaries only: per-point measurements stay out (InferenceMAX data is not redistributed).
    summary = [{k: v for k, v in r.items() if k != "rows"} for r in out]
    (Path(__file__).parent / "results.json").write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
