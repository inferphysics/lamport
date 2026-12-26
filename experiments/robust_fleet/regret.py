"""Realised regret of a robust pick on public runs (#361, the regret pick's gate).

Usage: ``python experiments/robust_fleet/regret.py``

A decision is one model on one machine at one prompt and output length (vLLM TPOT corpus) and a
TPOT target. Its candidates are the measured configurations (devices and concurrency); its value
is output tokens/s per device, ``concurrency / (TPOT x devices)``, within the target. Lamport never
saw the model: every prediction is from a fit to the machine's other models (leave-one-model-out).

Scenarios are one slow-down factor shared by every candidate (the error on an unmeasured model is
systematic), at the 5th..95th percentiles of measured/predicted on the *other* machines' held-out
models. Policies:

- **nominal**: the best predicted candidate within the target;
- **slow**: the best candidate at the 95th-percentile factor (the residual bracket's slow end);
- **regret**: the candidate with the smallest worst-case shortfall over the scenarios, a candidate
  that misses the target in a scenario counting as a full loss there.

Each pick is scored on the measurements: regret = 1 - value / best measured value within the
target, and 1 if the pick's measured TPOT misses the target. Writes ``regret.json`` (summaries).
"""

from __future__ import annotations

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

TARGETS_S = (0.015, 0.020, 0.030, 0.050, 0.080)
# The shipped scenarios (calibrations/public/robust.json): five quantiles do as well as 19 here
# (``grids`` in regret.json), and each is one fleet solve.
SHIPPED = (0.05, 0.275, 0.5, 0.725, 0.95)


UNITS = tuple([(m, "vllm") for m in ev.MACHINES] + [(m, "sglang") for m in ev.SGLANG_MACHINES]
              + [(m, "trtllm") for m in ev.TRTLLM_MACHINES])  # fmt: skip


def held_out(unit: tuple[str, str]) -> list[dict[str, Any]]:
    """Every usable TPOT point of one machine and engine with its leave-one-model-out
    prediction (none for a unit with one model)."""
    name, engine = unit
    pts_all = public.load_corpus(ev.CORPUS / "inferencemax.yaml")
    if engine == "sglang":
        pts_all += public.load_corpus(ev.CORPUS / "sglang.yaml")
    _, sp, pr = ev._predictor(name, engine)
    mine = [p for p in pts_all if p.machine == name and p.engine == engine and ev._decode(p)]
    pts, _ = ev._usable(mine, pr, sp)
    out = []
    for m in sorted({p.model for p in pts}):
        rest = [p for p in pts if p.model != m]
        if not rest:
            continue
        x = ev._x(public.fit_points(ROOT, name, rest, ev.PARAMS, engine=engine))
        for p in (p for p in pts if p.model == m):
            out.append({"machine": f"{name}.{engine}", "model": m, "isl": p.isl, "osl": p.osl,
                        "devices": p.tp * p.dp * p.pp, "concurrency": p.concurrency,
                        "measured": p.value, "predicted": pr.predict(p, x)})  # fmt: skip
    return out


def _value(c: dict[str, Any], tpot: float) -> float:
    return c["concurrency"] / (tpot * c["devices"])


def _pick_at(cands: list[dict[str, Any]], k: float, target: float) -> int | None:
    best, arg = -1.0, None
    for i, c in enumerate(cands):
        t = c["predicted"] * k
        if t <= target and _value(c, t) > best:
            best, arg = _value(c, t), i
    return arg


def _pick_regret(cands: list[dict[str, Any]], ks: np.ndarray, target: float) -> int | None:
    worst = np.zeros(len(cands))
    for k in ks:
        vals = [(_value(c, c["predicted"] * k) if c["predicted"] * k <= target else 0.0)
                for c in cands]  # fmt: skip
        top = max(vals)
        if top <= 0:
            continue  # nothing fits in this scenario: it can't rank the candidates
        worst = np.maximum(worst, [1 - v / top for v in vals])
    if not any(c["predicted"] * ks[0] <= target for c in cands):
        return None
    return int(np.argmin(worst))


def _realised(cands: list[dict[str, Any]], i: int | None, target: float) -> float | None:
    ok = [_value(c, c["measured"]) for c in cands if c["measured"] <= target]
    if not ok:
        return None  # no measured candidate meets the target: not a decision
    if i is None:
        return 1.0  # the policy found nothing it believed fits
    c = cands[i]
    return 1.0 if c["measured"] > target else 1 - _value(c, c["measured"]) / max(ok)


def _vendor(name: str) -> str:
    return "amd" if name.startswith("mi") else "nvidia"


def sweep(rows: list[dict[str, Any]], pool: str, names: list[str]) -> list[dict[str, Any]]:
    """Pick at each quantile factor: the cost of each level of protection (mean regret, misses)."""
    out = []
    for q in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        res: list[float] = []
        for name in names:
            logr = [math.log(r["measured"] / r["predicted"]) for r in rows if r["machine"] != name
                    and (pool == "all" or _vendor(r["machine"]) == _vendor(name))]  # fmt: skip
            k = float(np.exp(np.quantile(logr, q)))
            groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
            for r in rows:
                if r["machine"] == name:
                    groups.setdefault((r["model"], r["isl"], r["osl"]), []).append(r)
            for cands in groups.values():
                for target in TARGETS_S:
                    if _realised(cands, _pick_at(cands, 1.0, target), target) is None:
                        continue
                    res.append(float(_realised(cands, _pick_at(cands, k, target), target)))  # type: ignore[arg-type]
        a = np.asarray(res)
        met = a[a < 1.0]
        out.append({"pool": pool, "quantile": q, "mean_regret": float(a.mean()),
                    "missed": float(np.mean(a == 1.0)),
                    "loss_when_met": float(met.mean()) if met.size else math.nan})  # fmt: skip
    return out


GRID = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def _decide(rows: list[dict[str, Any]], name: str, q: float, without: set[str]) -> list[float]:
    """Realised regret on ``name`` picking at quantile ``q`` of the residuals of machines not in
    ``without`` (nor ``name``)."""
    logr = [math.log(r["measured"] / r["predicted"]) for r in rows
            if r["machine"] != name and r["machine"] not in without]  # fmt: skip
    k = float(np.exp(np.quantile(logr, q)))
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in rows:
        if r["machine"] == name:
            groups.setdefault((r["model"], r["isl"], r["osl"]), []).append(r)
    out = []
    for cands in groups.values():
        for target in TARGETS_S:
            if _realised(cands, _pick_at(cands, 1.0, target), target) is None:
                continue
            out.append(float(_realised(cands, _pick_at(cands, k, target), target)))  # type: ignore[arg-type]
    return out


def nested(rows: list[dict[str, Any]], names: list[str]) -> dict[str, Any]:
    """The quantile chosen without the held-out machine: for each machine, the grid point with
    the lowest mean regret on the other five (their residual pools also exclude it), applied to
    it. The honest estimate of what a fixed rule would do on a new machine."""
    per, chosen, base, keys = [], {}, [], []
    for m in names:
        others = [n for n in names if n != m]
        score = {q: np.mean([v for n in others for v in _decide(rows, n, q, {m})]) for q in GRID}
        q = min(score, key=score.__getitem__)
        chosen[m] = q
        got = _decide(rows, m, q, set())
        per += got
        base += _nominal(rows, m)
        keys += _keys(rows, m)
    a = np.asarray(per)
    met = a[a < 1.0]
    # Cluster bootstrap over (machine, model): decisions on one model share its error.
    b, keys_a = np.asarray(base), np.asarray(keys)
    ids = sorted(set(keys))
    rng = np.random.default_rng(0)
    cut = []
    for _ in range(4000):
        pick = rng.choice(len(ids), len(ids))
        idx = np.concatenate([np.flatnonzero(keys_a == ids[i]) for i in pick])
        cut.append(1 - a[idx].mean() / b[idx].mean())
    factors = {
        m: float(
            np.exp(
                np.quantile(
                    [math.log(r["measured"] / r["predicted"]) for r in rows if r["machine"] != m],
                    chosen[m],
                )
            )
        )
        for m in names
    }
    return {"chosen": chosen, "factors": factors, "mean_regret": float(a.mean()),
            "nominal_mean_regret": float(b.mean()), "missed": float(np.mean(a == 1.0)),
            "nominal_missed": float(np.mean(b == 1.0)), "loss_when_met": float(met.mean()),
            "relative_cut": float(1 - a.mean() / b.mean()),
            "relative_cut_90ci": [float(np.quantile(cut, 0.05)), float(np.quantile(cut, 0.95))],
            "clusters": len(ids)}  # fmt: skip


def _nominal(rows: list[dict[str, Any]], name: str) -> list[float]:
    return [float(_realised(c, _pick_at(c, 1.0, t), t)) for c, t in _decisions(rows, name)]  # type: ignore[arg-type]


def _keys(rows: list[dict[str, Any]], name: str) -> list[str]:
    return [f"{name}/{c[0]['model']}" for c, _ in _decisions(rows, name)]


def _decisions(rows: list[dict[str, Any]], name: str) -> list[tuple[list[dict[str, Any]], float]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for r in rows:
        if r["machine"] == name:
            groups.setdefault((r["model"], r["isl"], r["osl"]), []).append(r)
    return [
        (c, t)
        for c in groups.values()
        for t in TARGETS_S
        if _realised(c, _pick_at(c, 1.0, t), t) is not None
    ]


def main() -> int:
    with ProcessPoolExecutor() as ex:
        rows = [r for rs in ex.map(held_out, UNITS) for r in rs]
    names = sorted({r["machine"] for r in rows})
    frontier = sweep(rows, "all", names) + sweep(rows, "vendor", names)
    nest = nested(rows, names)
    grids = {}
    for grid in (
        tuple(np.linspace(0.05, 0.95, 19)),
        (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95),
        SHIPPED,
    ):
        res = []
        for name in names:
            logr = [math.log(r["measured"] / r["predicted"]) for r in rows if r["machine"] != name]
            ks = np.exp(np.quantile(logr, grid))
            res += [_realised(c, _pick_regret(c, ks, t), t) for c, t in _decisions(rows, name)]
        a = np.asarray(res, dtype=float)
        grids[len(grid)] = {"mean_regret": float(a.mean()), "missed": float(np.mean(a == 1.0))}
        print(
            f"{len(grid)} scenarios: mean regret {100 * a.mean():.1f}%, "
            f"missed {100 * np.mean(a == 1.0):.1f}%"
        )
    print(
        f"nested choice: {nest['chosen']} -> mean regret {100 * nest['mean_regret']:.1f}%, "
        f"missed {100 * nest['missed']:.0f}%, loss when met {100 * nest['loss_when_met']:.1f}%; "
        f"cut {100 * nest['relative_cut']:.0f}% "
        f"(90% CI {100 * nest['relative_cut_90ci'][0]:.0f} to "
        f"{100 * nest['relative_cut_90ci'][1]:.0f}%, {nest['clusters']} model-machine clusters); "
        f"factors {min(nest['factors'].values()):.2f}-{max(nest['factors'].values()):.2f}"
    )
    print("| pool | quantile | mean regret | missed | loss when met |")
    print("|---|---|---|---|---|")
    for f in frontier:
        print(
            f"| {f['pool']} | {f['quantile']:.2f} | {100 * f['mean_regret']:.1f}% | "
            f"{100 * f['missed']:.0f}% | {100 * f['loss_when_met']:.1f}% |"
        )
    policies = ("nominal", "slow", "regret")
    per: dict[str, dict[str, list[float]]] = {}
    clusters: list[str] = []
    same = {"slow": 0, "regret": 0}
    decisions = 0
    for name in names:
        logr = [math.log(r["measured"] / r["predicted"]) for r in rows if r["machine"] != name]
        ks = np.exp(np.quantile(logr, SHIPPED))
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for r in rows:
            if r["machine"] == name:
                groups.setdefault((r["model"], r["isl"], r["osl"]), []).append(r)
        d = per.setdefault(name, {p: [] for p in policies})
        for cands in groups.values():
            for target in TARGETS_S:
                picks = {"nominal": _pick_at(cands, 1.0, target),
                         "slow": _pick_at(cands, float(ks[-1]), target),
                         "regret": _pick_regret(cands, ks, target)}  # fmt: skip
                got = {p: _realised(cands, picks[p], target) for p in policies}
                if got["nominal"] is None:
                    continue
                decisions += 1
                for p in policies:
                    d[p].append(float(got[p]))  # type: ignore[arg-type]
                clusters.append(f"{name}/{cands[0]['model']}")
                same["slow"] += picks["slow"] == picks["nominal"]
                same["regret"] += picks["regret"] == picks["nominal"]

    def stats(x: list[float]) -> dict[str, float]:
        a = np.asarray(x)
        return {"mean_regret": float(a.mean()), "missed": float(np.mean(a == 1.0)),
                "median_regret": float(np.median(a))}  # fmt: skip

    summary: dict[str, Any] = {"decisions": decisions,
                               "same_as_nominal": {k: v / decisions for k, v in same.items()},
                               "machines": {}, "all": {}, "frontier": frontier,
                               "nested": nest, "grids": grids}  # fmt: skip
    print(
        f"{decisions} decisions; same pick as nominal: slow {100 * same['slow'] / decisions:.0f}%, "
        f"regret {100 * same['regret'] / decisions:.0f}%"
    )
    print("| machine | decisions | nominal mean (missed) | slow | regret |")
    print("|---|---|---|---|---|")
    for name, d in per.items():
        s = {p: stats(d[p]) for p in policies}
        summary["machines"][name] = {"decisions": len(d["nominal"]), **s}
        print(
            f"| {name} | {len(d['nominal'])} | "
            + " | ".join(
                f"{100 * s[p]['mean_regret']:.0f}% ({100 * s[p]['missed']:.0f}%)" for p in policies
            )
            + " |"
        )
    for p in policies:
        summary["all"][p] = stats([v for d in per.values() for v in d[p]])
    # Minimax against nominal, cluster bootstrap over (machine, model): 90% intervals.
    nom = np.array([v for d in per.values() for v in d["nominal"]])
    reg = np.array([v for d in per.values() for v in d["regret"]])
    ck = np.array(clusters)
    ids = sorted(set(clusters))
    rng = np.random.default_rng(0)
    dm, dr = [], []
    for _ in range(4000):
        idx = np.concatenate([np.flatnonzero(ck == ids[i]) for i in rng.choice(len(ids), len(ids))])
        dm.append(np.mean(nom[idx] == 1.0) - np.mean(reg[idx] == 1.0))
        dr.append(reg[idx].mean() - nom[idx].mean())
    summary["regret_vs_nominal"] = {
        "missed_cut_points": float(np.mean(nom == 1.0) - np.mean(reg == 1.0)),
        "missed_cut_90ci": [float(np.quantile(dm, 0.05)), float(np.quantile(dm, 0.95))],
        "mean_regret_change_points": float(reg.mean() - nom.mean()),
        "mean_regret_change_90ci": [float(np.quantile(dr, 0.05)), float(np.quantile(dr, 0.95))],
        "clusters": len(ids),
    }
    rv = summary["regret_vs_nominal"]
    print(
        f"minimax vs nominal: misses -{100 * rv['missed_cut_points']:.1f} pts (90% CI "
        f"{100 * rv['missed_cut_90ci'][0]:.1f} to {100 * rv['missed_cut_90ci'][1]:.1f}); "
        f"mean regret {100 * rv['mean_regret_change_points']:+.1f} pts "
        f"(90% CI {100 * rv['mean_regret_change_90ci'][0]:+.1f} "
        f"to {100 * rv['mean_regret_change_90ci'][1]:+.1f}), {len(ids)} clusters"
    )
    print(
        "all: "
        + ", ".join(
            f"{p} {100 * summary['all'][p]['mean_regret']:.1f}% "
            f"(missed {100 * summary['all'][p]['missed']:.0f}%)"
            for p in policies
        )
    )
    (Path(__file__).parent / "regret.json").write_text(json.dumps(summary, indent=1) + "\n")
    allr = [math.log(r["measured"] / r["predicted"]) for r in rows]
    shipped = {
        "schema": "robust-scenarios-v1",
        "source": "experiments/robust_fleet/regret.py: measured/predicted mean TPOT on held-out "
                  "models (leave-one-model-out), every machine and engine of the public corpus",
        "units": len(names), "clusters": rv["clusters"], "points": len(allr),
        "quantiles": list(SHIPPED),
        "tpot_factors": [float(x) for x in np.exp(np.quantile(allr, SHIPPED))],
        "evidence": {"decisions": decisions,
                     "missed_nominal": float(np.mean(nom == 1.0)),
                     "missed_robust": float(np.mean(reg == 1.0)),
                     "missed_cut_90ci": rv["missed_cut_90ci"],
                     "mean_regret_nominal": float(nom.mean()),
                     "mean_regret_robust": float(reg.mean()),
                     "mean_regret_change_90ci": rv["mean_regret_change_90ci"]},
    }  # fmt: skip
    (ROOT / "calibrations" / "public" / "robust.json").write_text(
        json.dumps(shipped, indent=1) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
