"""Device profiles are learned at low load, then evaluated without measurement labels."""

from __future__ import annotations

import copy
import importlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from lamport import public

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def fit() -> ModuleType:
    with patch.object(sys, "path", [str(ROOT / "experiments/public_calibration"), *sys.path]):
        return importlib.import_module("fit_serving")


def point() -> public.Point:
    return public.Point(
        id="job",
        source=public.Source(
            "https://example.org/actions/runs/42/attempts/1",
            "open-benchmark",
            "2026-12-12",
            "raw-file",
        ),
        machine="h100x8-nvlink",
        model="llama-3.1-8b",
        tp=2,
        engine="vllm",
        metric="tpot",
        statistic="mean",
        value=0.005,
        concurrency=4,
        isl=60,
        osl=30,
    )


def example() -> dict[str, object]:
    return {
        "formats": {"bf16/-/bf16/0": dict(bw=0.4, prefill=0.2, db=0.4, dp=-0.2)},
        "shared": dict(hop=2e-6, c0=0.001, t0=0.02),
    }


def test_select_training_data(fit: ModuleType) -> None:
    p = point()
    high = replace(p, concurrency=256)
    tt = replace(p, metric="ttft", statistic="median", concurrency=16)
    clean = [p, high, tt]
    excluded = [
        replace(tt, concurrency=17),
        replace(tt, statistic="mean"),
        replace(tt, engine="sglang"),
        replace(p, statistic="median"),
        replace(p, metric="throughput"),
        replace(p, source=replace(p.source, date="2026-12-13")),
        replace(tt, source=replace(p.source, date="2026-12-14")),
    ]
    assert fit.training_points(clean + excluded) == clean


def test_no_profile_without_both_kernel_types(fit: ModuleType) -> None:
    p = point()
    for data in ([p], [replace(p, expert_format="mxfp4")]):
        with patch.object(fit, "baseline") as start:
            assert fit.train((p.machine, data)) == (p.machine, None)
        start.assert_not_called()


def test_assemble_is_idempotent_and_reversible(fit: ModuleType) -> None:
    p = point()
    key = p.machine + ".vllm"
    old = {key: {"ttft": {"serving_overhead_s": 0.1}}}
    profile = example()
    revised = fit.assemble(copy.deepcopy(old), [(p.machine, profile)])
    assert revised[key]["ttft"]["serving_overhead_s"] == 0.02
    assert revised[key]["serving_profile"]["point_overhead_s"] == 0.1
    assert fit.assemble(copy.deepcopy(revised), [(p.machine, profile)]) == revised
    assert fit.assemble(revised, [(p.machine, None)]) == old
    assert profile == example()


def test_efficiency_depends_only_on_kernel_and_tp(fit: ModuleType) -> None:
    p = point()
    resolve = fit.serving.device_parameters
    entry = dict(serving_profile=example(), ttft=dict(serving_overhead_s=0.02))
    saved = copy.deepcopy(entry)
    v = resolve(p, entry)
    alt = replace(
        p,
        id="another",
        value=8,
        isl=1000,
        osl=16,
        concurrency=128,
        engine_version="unknown",
        model="unseen",
        source=replace(p.source, date="2026-12-30", url=""),
    )
    assert resolve(alt, entry) == v
    assert "t0" not in v and v["hop"] == 2.0e-6 and v["c0"] == 0.001
    for tp in [1, 2, 4, 8]:
        values = resolve(replace(p, tp=tp), entry)
        x = np.log2(tp) / 3 - 0.5
        assert values["bw"] == pytest.approx(0.4 * np.exp(0.4 * x))
        assert values["prefill"] == pytest.approx(0.2 * np.exp(-0.2 * x))
    for unknown in (
        replace(p, expert_format="mxfp4"),
        replace(p, tp=16),
        replace(p, dp=2),
        replace(p, pp=2),
        replace(p, kv_format="fp8"),
        replace(p, expert_parallel=True),
    ):
        assert resolve(unknown, entry) is None
    assert resolve(p, {}) is None
    assert entry == saved
    with pytest.raises(ValueError, match="overhead"):
        resolve(p, entry | dict(ttft=dict(serving_overhead_s=0.1)))


@pytest.mark.parametrize("experimental", [True, False])
def test_only_default_calibrated_path_uses_device_fit(
    fit: ModuleType, tmp_path: Path, experimental: bool
) -> None:
    p = point()
    s = fit.serving
    key = p.machine + ".vllm"
    entry = dict(serving_profile=example(), ttft=dict(serving_overhead_s=0.02))
    targets = {
        p.id + "-ttft": replace(p, metric="ttft"),
        p.id + "-tput": replace(p, metric="throughput"),
    }
    pred = dict(ttft=0.04, tpot=0.01, tput_per_gpu=1200.0)
    with patch.object(s, "replay", return_value=pred) as run, patch.object(s, "RESULTS", tmp_path):
        assert s.report([p], targets, {key: entry}, 0, {} if experimental else None) == 0
    calibrated = (
        ROOT / "calibrations" / "public" / (key + ".calib.yaml")
        if experimental
        else s.device_parameters(p, entry)
    )
    assert [x.args[1] for x in run.call_args_list] == [calibrated, None]
    (row,) = json.loads((tmp_path / "serving.json").read_bytes())["rows"]
    assert row["calibrated"] == row["uncalibrated"] == pred
    assert row["calibrated_plus_overhead"] == pred | {"ttft": 0.06}


def test_closed_loop_equivalence(fit: ModuleType) -> None:
    """Synthetic short requests let us cross-check the surrogate and real simulator."""
    p = point()
    tt = replace(p, id=p.id + "-ttft", metric="ttft", statistic="median")
    base, _, _ = fit.evaluate._predictor(p.machine)
    v = fit.serving.device_parameters(
        p, dict(serving_profile=example(), ttft=dict(serving_overhead_s=0.02))
    )
    want = fit.serving.replay(p, v)
    host = 0.02
    v = v | dict(t0=host)
    # This synthetic point has no documented launcher. Verify the refusal
    # before enabling sampled projection in both predictors for the toy run.
    with pytest.raises(ValueError, match="requires sampled mean TPOT"):
        fit.collect(base, [p, tt])
    with patch.object(public, "_samples_last_position", return_value=True):
        data = fit.Data(base, fit.collect(base, [p, tt]), v, 1.0)
        packed = np.tile(data.base, (3, 1))
        calc, jac = data.response.evaluate(packed, jac=True)
        space = public.space(base, (), v)
        analytic = public.Predictor(ROOT, base, space).predict(p, space.start)
    np.testing.assert_allclose(
        calc, [want["ttft"] + host, want["tpot"], analytic], rtol=1.0e-9, atol=1.0e-14
    )
    assert data.usable is False
    eps = 1.0e-6
    for k, unit in enumerate(np.eye(5)):
        plus = data.response.evaluate(packed + eps * unit)
        minus = data.response.evaluate(packed - eps * unit)
        np.testing.assert_allclose((plus - minus) / (2 * eps), jac[:, k], rtol=2.0e-6, atol=1.0e-10)


@pytest.mark.parametrize(
    ("constrained", "second_passes", "agrees", "accepted"),
    [
        (False, True, True, False),
        (True, True, True, True),
        (True, False, True, False),
        (True, True, False, False),
    ],
)
def test_restart_keeps_independent_feasibility_and_stability(
    fit: ModuleType, constrained: bool, second_passes: bool, agrees: bool, accepted: bool
) -> None:
    solver = sys.modules[fit.Data.__module__]
    empty = np.array([], dtype=int)
    response = SimpleNamespace(alpha=empty, beta=empty, row=empty, link=empty, n=1)
    model = SimpleNamespace(
        data=SimpleNamespace(size=20, slices=(slice(3),), response=response),
        prior=np.zeros(2),
        base=np.zeros(2),
        start=np.ones(2),
        dim=2,
        clip=np.asarray,
        forward=lambda z, **_: np.full(3, np.exp(z[0])),
        values=lambda z: float(z[0]),
    )

    def sol(x: float, cost: float, passed: bool) -> object:
        return solver.Solution(np.array([x, 0.0]), cost, True, passed, 0.1)

    fail = sol(1.0, 1.0, False)
    first = sol(0.0, 5.0, True)
    second = sol(0.01 if agrees else 0.5, 4.0, second_passes)
    # Two warm solves, two initial fits, then two probes per independent start.
    results = [first, fail, first, fail, fail, sol(0.0, 6.0, True), fail, second]
    with patch.object(solver, "solve", side_effect=results) as solve:
        got = solver.attempt(model, "full-flat", 0.05, constrained=constrained)
    assert solve.call_count == len(results)
    assert (got is not None) == accepted
    if accepted:
        assert got["values"] == 0.01


def test_restart_does_not_override_an_accepted_fit(fit: ModuleType) -> None:
    solver = sys.modules[fit.Data.__module__]
    data = SimpleNamespace(
        usable=True,
        keys=["dense/-/bf16/0", "mixed/mxfp4/bf16/0"],
        rare=set(),
        labels=np.ones(3),
        sigma=np.ones(3),
        slices=[slice(3)],
    )
    with (
        patch.object(solver, "Design") as design,
        patch.object(solver, "solve", return_value=SimpleNamespace(cost=0.0, z=np.ones(1))),
        patch.object(solver, "attempt") as attempt,
    ):
        design.return_value.forward.return_value = np.ones(3)
        attempt.side_effect = [None, {"criterion": 3}, None, {"criterion": 2}, None]
        assert solver.fit(data) == {"criterion": 2}
        assert attempt.call_count == 5
        assert all(not call.kwargs["constrained"] for call in attempt.call_args_list)
        attempt.reset_mock()
        attempt.side_effect = [None] * 5 + [None, {"criterion": 4}, None, None, None]
        assert solver.fit(data) == {"criterion": 4}
        assert [call.kwargs["constrained"] for call in attempt.call_args_list] == (
            [False] * 5 + [True] * 5
        )
