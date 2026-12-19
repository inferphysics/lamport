"""Stage-2 prefill: the robust (Huber) fit and the guard that keeps stage-1 TPOT intact."""

from __future__ import annotations

import importlib.util
import itertools
import math
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from lamport import machine, public

ROOT = Path(__file__).resolve().parents[2]
H100 = "h100x8-nvlink"
DECODE = {"bw": 0.8, "hop": 2e-5, "c0": 1e-3}
TRUTH = {"prefill": 0.35, "t0": 0.03}


def _src(i: int) -> public.Source:
    return public.Source(f"https://example.org/run{i}", "open-benchmark", "", "raw-file")


def _point(i: int, **kw: Any) -> public.Point:
    base = public.Point(
        id=f"p{i}", source=_src(0), engine="vllm", model="llama-3.1-8b", machine=H100, tp=1,
        metric="tpot", statistic="mean", value=1.0, concurrency=8, isl=900, osl=900,
    )  # fmt: skip
    return replace(base, **kw)


def _base() -> dict[str, Any]:
    return machine.load(ROOT / "machines" / f"{H100}.yaml").data


def _ttft(outlier: float = 1.0) -> list[public.Point]:
    """Noise-free stage-2 TTFT points at TRUTH (decode held at DECODE); the first point, a short
    prompt on the small model where t0 dominates, is multiplied by ``outlier``."""
    sp = public.space(_base(), public.PREFILL_PARAMS, DECODE)
    pr = public.Predictor(ROOT, _base(), sp)
    truth = np.array([TRUTH[n] for n in sp.names])
    pts = []
    for i, (tp, c, model, isl) in enumerate(itertools.product(
            (8, 2), (1, 8), ("llama-3.1-8b", "llama-3.1-70b"), (900, 7000))):  # fmt: skip
        p = _point(2000 + i, model=model, tp=tp, concurrency=c, isl=isl, metric="ttft",
                   statistic="median", source=_src(i % 3), weight_format="fp8")  # fmt: skip
        pts.append(replace(p, value=pr.predict(p, truth)))
    assert pts[0].model == "llama-3.1-8b" and pts[0].isl == 900 and pts[0].tp == 8
    pts[0] = replace(pts[0], value=outlier * pts[0].value)
    return pts


def _worst_log_error(f: public.Fit) -> float:
    return max(abs(math.log(e.value / TRUTH[e.name])) for e in f.estimates)


def test_robust_fit_resists_a_50x_ttft_outlier() -> None:
    pts = _ttft(outlier=50.0)
    plain = public.fit_points(ROOT, H100, pts, public.PREFILL_PARAMS, fixed=DECODE, robust=False)
    robust = public.fit_points(ROOT, H100, pts, public.PREFILL_PARAMS, fixed=DECODE, robust=True)
    assert _worst_log_error(plain) > 0.2  # least squares is dragged visibly
    got = {e.name: e.value for e in robust.estimates}
    assert got["prefill"] == pytest.approx(TRUTH["prefill"], rel=0.1)
    assert got["t0"] == pytest.approx(TRUTH["t0"], rel=0.1)
    assert _worst_log_error(robust) < _worst_log_error(plain)
    # The outlier stays an outlier rather than being absorbed into the fit.
    assert abs(robust.errors()[0]) > abs(plain.errors()[0])


def test_robust_false_is_the_default_fit() -> None:
    pts = _ttft(outlier=3.0)
    a = public.fit_points(ROOT, H100, pts, public.PREFILL_PARAMS, fixed=DECODE)
    b = public.fit_points(ROOT, H100, pts, public.PREFILL_PARAMS, fixed=DECODE, robust=False)
    assert a == b  # dataclass equality: every estimate, interval and prediction, exactly


def test_leave_one_source_out_passes_robust_through(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []

    def spy(root: Any, name: str, pts: Any, names: Any, *, fixed: Any = None,
            robust: bool = False, **_: Any) -> public.Fit:  # fmt: skip
        seen.append(robust)
        sp = public.space(_base(), names, fixed)
        est = tuple(public.Estimate(n, float(v), float(v), float(v), float(v), False)
                    for n, v in zip(sp.names, sp.start, strict=True))  # fmt: skip
        return public.Fit(name, est, (), (), (), 0)

    monkeypatch.setattr(public, "fit_points", spy)
    pts = _ttft()
    public.leave_one_source_out(ROOT, H100, pts, public.PREFILL_PARAMS, fixed=DECODE,
                                robust=True)  # fmt: skip
    public.leave_one_source_out(ROOT, H100, pts, public.PREFILL_PARAMS, fixed=DECODE)
    assert seen == [True] * 3 + [False] * 3


# --- The stage-2 shipping gate ----------------------------------------------------------------


def _evaluate() -> ModuleType:
    path = ROOT / "experiments" / "public_calibration" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("public_calibration_evaluate", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _gate(monkeypatch: pytest.MonkeyPatch, prefill: float, identified: bool = True,
          tpot_loso: float = 0.02) -> dict[str, Any]:  # fmt: skip
    """Run ``_stage2`` with the TTFT fits stubbed: the fitted prefill beats the overhead-only
    baseline on both held-out tests, so only the identification and TPOT guards can refuse.
    ``tpot_loso`` stands in for stage 1's held-out-run TPOT error, the TPOT guard's bound."""
    ev = _evaluate()
    base = _base()
    # Stage 1 fits its mean-TPOT points exactly (at the starting values), so in-sample error is 0.
    sp1 = public.space(base, ev.PARAMS)
    pr1 = public.Predictor(ROOT, base, sp1)
    tpot = [_point(3000 + i, concurrency=64, source=_src(i)) for i in range(2)]
    tpot = [replace(p, value=pr1.predict(p, sp1.start)) for p in tpot]
    est1 = tuple(public.Estimate(n, float(v), float(v), float(v), float(v), True)
                 for n, v in zip(sp1.names, sp1.start, strict=True))  # fmt: skip
    f1 = public.Fit(H100, est1, tuple(tpot), tuple(p.value for p in tpot),
                    tuple(p.value for p in tpot), 2)  # fmt: skip
    ttft = [_point(4000 + i, metric="ttft", statistic="median", concurrency=1, source=_src(i))
            for i in range(2)]  # fmt: skip

    def fake_scores(
        name: str,
        base: Any,
        ttft: list[public.Point],
        tpot: Any,
        f1: Any,
        names: tuple[str, ...],
    ) -> tuple[public.Fit, list[float], list[float]]:
        est = (public.Estimate("prefill", prefill, prefill, prefill, 0.5, identified),
               public.Estimate("t0", 0.03, 0.03, 0.03, 0.01, True))  # fmt: skip
        f2 = public.Fit(H100, est, tuple(ttft), tuple(p.value for p in ttft),
                        tuple(p.value for p in ttft), 2)  # fmt: skip
        err = [0.1] if names == public.PREFILL_PARAMS else [0.5]
        return f2, err, err

    monkeypatch.setattr(ev, "_ttft_scores", fake_scores)
    f2, info = ev._stage2(H100, base, ttft + tpot, tpot, f1, [], tpot_loso)
    assert (f2 is not None) == info["shipped"]
    assert info["tpot_guard"]["beats_overhead_only"]
    out: dict[str, Any] = info
    return out


def test_stage2_ships_prefill_that_keeps_tpot(monkeypatch: pytest.MonkeyPatch) -> None:
    default = float(public.space(_base(), ("prefill",)).start[0])
    info = _gate(monkeypatch, default)
    g = info["tpot_guard"]
    assert g["tpot_as_shipped_with_prefill"] == pytest.approx(g["tpot_in_sample"], abs=1e-9)
    assert info["shipped"]


def test_stage2_refuses_prefill_that_degrades_tpot(monkeypatch: pytest.MonkeyPatch) -> None:
    # A very low prefill efficiency makes the prefill steps mixed into mean TPOT far slower.
    info = _gate(monkeypatch, 0.01)
    g = info["tpot_guard"]
    assert g["prefill_identified"]
    assert g["tpot_as_shipped_with_prefill"] > g["tpot_held_out_run"]
    assert not info["shipped"]


def test_stage2_refuses_unidentified_prefill(monkeypatch: pytest.MonkeyPatch) -> None:
    default = float(public.space(_base(), ("prefill",)).start[0])
    info = _gate(monkeypatch, default, identified=False)
    assert not info["shipped"]


@pytest.mark.parametrize("case", ["accept", "unidentified", "no_model", "worse", "read_bound"])
def test_conditional_bandwidth(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """An otherwise good prefill fails the TPOT guard. Only the bandwidth may change."""
    ev = _evaluate()
    base = _base()

    def predict(p: public.Point, fixed: dict[str, float]) -> float:
        sp = public.space(base, (), fixed)
        return public.Predictor(ROOT, base, sp).predict(p, sp.start)

    def fitted(
        pts: list[public.Point], params: dict[str, float], fixed: dict[str, float]
    ) -> public.Fit:
        est = tuple(public.Estimate(n, v, v, v, v, True) for n, v in params.items())
        ys = tuple(predict(p, fixed | params) for p in pts)
        return public.Fit(H100, est, tuple(pts), ys, ys, 2)

    tpot = [_point(i, source=_src(i % 2), concurrency=i + 1) for i in range(8)]
    target = DECODE | TRUTH | {"bw": 0.55}
    tpot = [replace(p, value=predict(p, target)) for p in tpot]
    first = fitted(tpot, DECODE, {})
    ttft = [
        _point(
            i + 80,
            source=_src(i),
            metric="ttft",
            statistic="median",
            concurrency=1,
            isl=1 if case == "read_bound" else 7000,
        )
        for i in range(2)
    ]
    second = fitted(ttft, TRUTH, DECODE)

    def scores(*args: Any) -> tuple[public.Fit, list[float], list[float]]:
        err = [0.1] if args[-1] == public.PREFILL_PARAMS else [0.3]
        return second, err, [] if case == "no_model" else err

    monkeypatch.setattr(ev, "_ttft_scores", scores)
    fit = public.fit_points
    calls = []

    def track(*args: Any, **kw: Any) -> public.Fit:
        calls.append(args[3])
        assert tuple(args[2]) == first.points and args[3] == ("bw",)
        assert kw["fixed"] == {
            "hop": DECODE["hop"],
            "c0": DECODE["c0"],
            "prefill": TRUTH["prefill"],
        }
        result = fit(*args, **kw)
        if case == "unidentified":
            return replace(result, estimates=(replace(result.estimates[0], identified=False),))
        if case == "worse":
            return replace(result, predicted=tuple(1.5 * p.value for p in tpot))
        return result

    monkeypatch.setattr(public, "fit_points", track)
    chosen, info = ev._stage2(H100, base, tpot + ttft, tpot, first, [], 0.02)
    shipped = ev._shipped_decode(base, first, info)
    guard = info["tpot_guard"]
    assert guard["tpot_before_refit"] > 0.02
    assert len(calls) == (0 if case == "no_model" else 1)
    if case != "accept":
        assert chosen is None and shipped is first
        if case == "read_bound":
            assert not info["bandwidth_refit"]["ttft_unchanged"]
        return
    assert chosen is second and info["shipped"]
    assert guard["tpot_as_shipped_with_prefill"] <= 0.02
    assert guard["tpot_as_shipped_with_prefill"] < guard["tpot_in_sample"]
    assert shipped.estimates[1:] == first.estimates[1:]
    sp = public.space(base, ())
    bw = public.to_calibration(shipped, base, chosen)["tier_read_bytes_per_s"][sp.tier]
    for key in ("value", "lo", "hi"):
        assert bw[key] == pytest.approx(info["bandwidth_refit"]["estimate"][key] * sp.nominal_bw)
    assert bw["n"] == len(tpot)
    assert ev._ttft_index(info)["serving_overhead_s"] == TRUTH["t0"]
