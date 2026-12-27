"""Evaluate a vLLM 0.32.0 fit for ``a100x8-nvlink`` from ServeRoofline-Bench (train split).

Fits ``(bw, hop, c0)`` on the 40 clean BF16 ``NVIDIA A100-SXM4-80GB`` rows in
``calibrations/public/corpus/serveroofline-a100-train.yaml`` (4 model families, TP1 and TP2,
strictly separate from ``serveroofline-test.yaml``), reports leave-one-model-out and
leave-one-server-out errors, checks node-size invariance, and evaluates the fit on the
untouched NVIDIA NIM A100 ``llama-3.1-70b`` BF16 TP8 ITL rows in ``nim.yaml``.

Run from the repository root with ``uv run python experiments/public_calibration/a100_vllm.py``.
"""

from __future__ import annotations

from pathlib import Path
from statistics import median

import numpy as np
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations" / "public" / "corpus"
A100 = "a100x8-nvlink"
PARAMS = ("bw", "hop", "c0")


def _p90(values: list[float]) -> float:
    return sorted(values)[int(0.9 * (len(values) - 1))]


def _server_id(point: public.Point) -> str:
    return point.id.split("-")[2]


def main() -> int:
    points = public.load_corpus(CORPUS / "serveroofline-a100-train.yaml")
    if len(points) != 40:
        raise ValueError(f"Expected 40 A100 vLLM points, got {len(points)}")
    if any(p.machine != A100 or p.engine != "vllm" for p in points):
        raise ValueError("Unexpected machine or engine in A100 vLLM corpus")

    base = machine.load(ROOT / "machines" / f"{A100}.yaml").data
    space = public.space(base, PARAMS, engine="vllm")
    pred = public.Predictor(ROOT, base, space)

    fit = public.fit_points(ROOT, A100, points, PARAMS, engine="vllm")
    values = np.array([est.value for est in fit.estimates])
    calib = public.to_calibration(fit, base)

    print(f"Loaded {len(points)} BF16 A100 vLLM points ({len({p.model for p in points})} models)")
    print(f"data_sha256: {calib['data_sha256']}")
    for est in fit.estimates:
        print(
            f"  {est.name:<4}: {est.value:.8g} "
            f"CI=[{est.lo:.8g}, {est.hi:.8g}] identified={est.identified}"
        )

    in_u = [abs(pred.predict(p, space.start) / p.value - 1) for p in points]
    in_f = [abs(pred.predict(p, values) / p.value - 1) for p in points]
    print(f"\nIn-sample median abs error: {median(in_u):.2%} -> {median(in_f):.2%}")

    print("\nLeave-one-model-out:")
    lomo_u: list[float] = []
    lomo_f: list[float] = []
    for held in sorted({p.model for p in points}):
        train = [p for p in points if p.model != held]
        test = [p for p in points if p.model == held]
        fold_fit = public.fit_points(ROOT, A100, train, PARAMS, engine="vllm")
        fv = np.array([est.value for est in fold_fit.estimates])
        eu = [abs(pred.predict(p, space.start) / p.value - 1) for p in test]
        ef = [abs(pred.predict(p, fv) / p.value - 1) for p in test]
        lomo_u.extend(eu)
        lomo_f.extend(ef)
        print(f"  {held:<18} (n={len(test):2d}): {median(eu):.2%} -> {median(ef):.2%}")
    print(
        f"  pooled LOMO        (n={len(lomo_f):2d}): {median(lomo_u):.2%} -> {median(lomo_f):.2%}"
    )

    print("\nLeave-one-server-out:")
    loso_u: list[float] = []
    loso_f: list[float] = []
    for hsid in sorted({_server_id(p) for p in points}):
        train = [p for p in points if _server_id(p) != hsid]
        test = [p for p in points if _server_id(p) == hsid]
        fold_fit = public.fit_points(ROOT, A100, train, PARAMS, engine="vllm")
        fv = np.array([est.value for est in fold_fit.estimates])
        eu = [abs(pred.predict(p, space.start) / p.value - 1) for p in test]
        ef = [abs(pred.predict(p, fv) / p.value - 1) for p in test]
        loso_u.extend(eu)
        loso_f.extend(ef)
        print(
            f"  server {hsid:>2} ({test[0].model:<16} TP{test[0].tp}, n={len(test):2d}): "
            f"{median(eu):.2%} -> {median(ef):.2%}"
        )
    print(
        f"  pooled LOSO        (n={len(loso_f):2d}): {median(loso_u):.2%} -> {median(loso_f):.2%}"
    )

    print("\nNode-size invariance:")
    for tp in (1, 2):
        sub = [p for p in points if p.tp == tp]
        smaller = dict(
            base,
            device_count=tp,
            topology=[dict(level, devices=tp) for level in base["topology"]],
        )
        sp = public.Predictor(ROOT, smaller, space)
        for p in sub:
            got = (pred.predict(p, space.start), pred.predict(p, values))
            want = (sp.predict(p, space.start), sp.predict(p, values))
            if got != want:
                raise ValueError(f"Unexpected node-size dependence on {p.id}")
        print(f"  TP{tp} (n={len(sub)}): 0 mismatches")

    nim_itl = [
        p
        for p in public.load_corpus(CORPUS / "nim.yaml")
        if p.machine == A100 and p.metric == "itl"
    ]
    nu: list[float] = []
    nf: list[float] = []
    skipped = 0
    for p in nim_itl:
        try:
            pu = pred.predict(p, space.start)
            pf = pred.predict(p, values)
        except ValueError:
            skipped += 1
            continue
        nu.append(abs(pu / p.value - 1))
        nf.append(abs(pf / p.value - 1))
    print("\nExternal NVIDIA NIM A100 ITL (TP8, llama-3.1-70b BF16, never fitted):")
    print(f"  feasible {len(nf)}/{len(nim_itl)} (skipped OOM: {skipped})")
    print(f"  median abs error: {median(nu):.2%} -> {median(nf):.2%}")
    print(f"  p90 abs error:    {_p90(nu):.2%} -> {_p90(nf):.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
