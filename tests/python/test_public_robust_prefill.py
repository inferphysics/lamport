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


def _mixed_rows() -> tuple[list[public.Point], list[public.Point]]:
    base = _base()
    truth = DECODE | TRUTH
    sp = public.space(base, (), truth)
    pr = public.Predictor(ROOT, base, sp)
    tpot, ttft = [], []
    for i in range(4):
        model = "llama-3.1-8b" if i < 2 else "llama-3.1-70b"
        for j, c in enumerate((4, 16, 32)):
            row = _point(3 * i + j, model=model, source=_src(i), concurrency=c, tp=4)
            tpot.append(replace(row, value=pr.predict(row, sp.start)))
            if c <= 16:
                q = replace(row, id=row.id + "-ttft", metric="ttft", statistic="median")
                ttft.append(replace(q, value=pr.predict(q, sp.start)))

    return tpot, ttft


def test_mixed_fit_separates_gpu_and_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every refit sees only its training runs, including the bandwidth contrasts."""
    ev, base = _evaluate(), _base()
    tpot, ttft = _mixed_rows()
    truth = DECODE | TRUTH
    calls: list[set[str]] = []
    unidentified: set[str] = set()

    def fit(
        root: Path,
        name: str,
        pts: list[public.Point],
        names: tuple[str, ...],
        *,
        fixed: dict[str, float] | None = None,
        robust: bool = False,
        within_source: bool = False,
    ) -> public.Fit:
        urls = {p.source.url for p in pts}
        if names == ("t0",):
            assert fixed == DECODE | {"prefill": TRUTH["prefill"]} and robust
            assert all(public.prefill_point(p) for p in pts)
            assert urls == calls[-1]
        elif within_source:
            assert names == ("bw", "hop", "prefill") and not fixed and not robust
            assert all(p.metric == "tpot" for p in pts)
            calls.append(urls)
        else:
            assert names == ("hop", "c0", "prefill") and not robust
            assert fixed == {"bw": truth["bw"]} and urls == calls[-1]
            assert all(p.metric == "tpot" for p in pts)
        est = tuple(
            public.Estimate(n, truth[n], truth[n], truth[n], truth[n], n not in unidentified)
            for n in names
        )
        y = tuple(p.value for p in pts)
        return public.Fit(name, est, tuple(pts), y, y, len(urls))

    monkeypatch.setattr(public, "fit_points", fit)
    args = (H100, base, tpot, ttft)
    control = [0.1] * len(ttft)
    candidate = ev._mixed_prefill(*args, 0.1, 0.1, 0.1, control)
    assert candidate is not None
    gpu, host, runs, models = candidate
    assert len(runs) == len(models) == len(ttft)
    assert max(map(abs, runs + models)) < 1e-12
    sources = {_src(i).url for i in range(4)}
    assert calls == [
        sources,
        *(sources - {u} for u in sorted(sources)),
        {_src(0).url, _src(1).url},
        {_src(2).url, _src(3).url},
    ]
    assert host.prefill_from_tpot and host.points == tuple(ttft)
    doc = public.to_calibration(gpu, base, host)
    assert doc["efficiency"]["prefill"]["n"] == len(tpot)
    assert doc["data_sha256"] == public.corpus_sha256(tpot + ttft)
    for j in range(3):
        thresholds = [0.1] * 3
        thresholds[j] = -1.0 if j == 0 else 0.0
        assert ev._mixed_prefill(*args, *thresholds, control) is None
    assert ev._mixed_prefill(*args, 0.1, 0.1, 0.1, [0.0] * len(ttft)) is None
    for n in truth:
        unidentified.clear()
        unidentified.add(n)
        assert ev._mixed_prefill(*args, 0.1, 0.1, 0.1, control) is None


def test_mixed_prefill_requires_transfer_to_each_model() -> None:
    ev = _evaluate()
    _, ttft = _mixed_rows()
    rows = [ttft[-1], *ttft[:4]]  # 70B before 8B in sorted model order
    baseline = [0.4] * len(rows)
    assert ev._improves_each_model(rows, [0.3, 0.2, 0.1, 0.2, 0.2], baseline)
    # The pooled median improves, but the less frequent model loses or ties.
    for error in (0.5, -0.5, 0.4):
        assert not ev._improves_each_model(rows, [error, 0.2, 0.1, 0.2, 0.2], baseline)
    assert not ev._improves_each_model(rows, [0.1] * 4, baseline)
    assert not ev._improves_each_model(rows, [0.1] * 5, baseline[:-1])


def test_mixed_fit_rejects_incompatible_sources() -> None:
    ev, base = _evaluate(), _base()
    tpot, ttft = _mixed_rows()
    for change in ({"single_batch": True}, {"engine": "sglang"}, {"statistic": "median"}):
        rows = [replace(p, **change) for p in tpot]
        assert ev._mixed_prefill(H100, base, rows, ttft, 0.1, 0.1, 0.1, [0.1] * len(ttft)) is None

    # Neither a second model on the same run nor a different attempt of
    # the same run may leak into a comparison against the overhead fit.
    for source in (_src(0), replace(_src(0), url=_src(0).url + "/attempts/2")):
        extra = replace(tpot[-1], source=source)
        assert (
            ev._mixed_prefill(H100, base, [*tpot, extra], ttft, 0.1, 0.1, 0.1, [0.1] * len(ttft))
            is None
        )


def test_within_source_contrasts_remove_only_a_common_delay() -> None:
    pts = [_point(i, source=_src(i % 2), value=y) for i, y in enumerate((0.02, 0.04, 0.01, 0.08))]
    control = [0.013, 0.045, 0.009, 0.07]
    shifted = [v + (0.004 if j % 2 else 0.01) for j, v in enumerate(control)]
    residual = public._fit_residuals(pts, control, True)
    assert np.linalg.norm(residual) > 0
    np.testing.assert_allclose(public._fit_residuals(pts, shifted, True), residual)
    reverse = public._fit_residuals(pts[::-1], shifted[::-1], True)
    np.testing.assert_allclose(reverse, residual[::-1])
    for i in (0, 1):
        assert sum(residual[j] / pts[j].value for j in (i, i + 2)) == pytest.approx(0)
    assert not np.allclose(public._fit_residuals(pts, shifted, False), residual)
    with pytest.raises(ValueError, match="cannot identify c0"):
        public.fit_points(ROOT, H100, pts, ("bw", "c0"), within_source=True)


def test_within_source_bandwidth_from_variable_batch() -> None:
    base = _base()
    sp = public.space(base, (), DECODE)
    predictor = public.Predictor(ROOT, base, sp)
    rows: list[public.Point] = []
    for i, delay in enumerate((0.002, 0.007, 0.001)):
        for c in (1, 4, 16, 32, 64):
            p = _point(len(rows), source=_src(i), concurrency=c, statistic="median", isl=3000)
            rows.append(replace(p, value=predictor.predict(p, sp.start) + delay))
    fit = public.fit_points(ROOT, H100, rows, ("bw",), within_source=True)
    (bw,) = fit.estimates
    assert bw.identified and bw.value == pytest.approx(DECODE["bw"], rel=0.02)
    assert bw.lo < bw.value < bw.hi


def _memory_bound_prompts(efficiency: float) -> list[public.Point]:
    """Synthetic measurements whose prompt costs are flat at the nominal efficiency."""
    base = _base()
    sp = public.space(base, public.PREFILL_PARAMS, DECODE)
    pr = public.Predictor(ROOT, base, sp)
    truth = sp.start.copy()
    truth[0] = efficiency
    probe = sp.start.copy()
    probe[0] *= math.exp(1e-4)
    points = []
    for i, (tp, isl) in enumerate(itertools.product((2, 8), (128, 160, 192, 224, 256))):
        p = _point(
            i,
            model="llama-3.1-70b",
            metric="ttft",
            statistic="median",
            weight_format="fp8",
            concurrency=4,
            source=_src(i % 3),
            tp=tp,
            isl=isl,
        )
        assert pr.predict(p, sp.start) == pr.predict(p, probe)
        points.append(replace(p, value=pr.predict(p, truth)))
    return points


@pytest.mark.parametrize("reverse", [False, True])
def test_flat_prefill_start_can_recover_compute_cost(reverse: bool) -> None:
    efficiency = 0.15
    pts = _memory_bound_prompts(efficiency)
    if reverse:
        pts.reverse()
    fit = public.fit_points(ROOT, H100, pts, public.PREFILL_PARAMS, fixed=DECODE, robust=True)
    plain = public.fit_points(ROOT, H100, pts, public.PREFILL_PARAMS, fixed=DECODE)
    assert fit.uncalibrated == plain.uncalibrated
    assert not plain.estimates[0].identified
    prefill, overhead = fit.estimates
    assert prefill.identified and overhead.identified
    assert prefill.start == plain.estimates[0].start
    assert prefill.value == pytest.approx(efficiency, rel=0.01)
    assert overhead.value == pytest.approx(overhead.start, rel=0.01)
    assert np.median(abs(fit.errors())) < 0.01


def test_flat_prefill_keeps_an_exact_nominal_solution() -> None:
    pts = _memory_bound_prompts(float(public.space(_base(), public.PREFILL_PARAMS).start[0]))
    fit = public.fit_points(ROOT, H100, pts, public.PREFILL_PARAMS, fixed=DECODE, robust=True)
    assert fit.predicted == fit.uncalibrated == tuple(p.value for p in pts)
    assert not fit.estimates[0].identified


def test_prefill_with_sensitivity_does_not_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected(*args: object) -> bool:
        pytest.fail("Restart compared despite a nonzero initial prefill derivative")

    monkeypatch.setattr(public, "_prefer_restart", unexpected)
    fit = public.fit_points(ROOT, H100, _ttft(), public.PREFILL_PARAMS, fixed=DECODE, robust=True)
    assert fit.estimates[0].identified
