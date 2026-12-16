"""Source isolation, pairing and fallback for the low-load transfer diagnostic."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from lamport import public

PATH = Path(__file__).resolve().parents[2] / "experiments/public_calibration"
spec = importlib.util.spec_from_file_location("prefill_transfer", PATH / "prefill_transfer.py")
assert spec and spec.loader
transfer = importlib.util.module_from_spec(spec)
with patch.object(sys, "path", [str(PATH), *sys.path]):
    spec.loader.exec_module(transfer)
serving = transfer.serving
MACHINE = "h100x8-nvlink"
INDEX = {MACHINE + ".vllm": {"ttft": {"serving_overhead_s": 0.01}}}


def point(run: int, attempt: int = 1) -> public.Point:
    url = f"https://github.com/example/measure/actions/runs/{run}/attempts/{attempt}"
    return public.Point(
        id=f"run-{run}-{attempt}-ttft",
        source=public.Source(url, "open-benchmark", "2025-10-29", "raw-file"),
        engine="vllm",
        model="llama-3.1-70b",
        machine=MACHINE,
        tp=4,
        metric="ttft",
        statistic="median",
        value=0.10,
        concurrency=8,
        isl=922,
        osl=7373,
        weight_format="fp8",
    )


def test_every_attempt_stays_in_the_held_sweep() -> None:
    a, b, c, d = point(1), point(1, 2), point(2), point(3)
    b = replace(b, isl=7373, osl=922, tp=2)
    samples = [
        a,
        b,
        c,
        d,
        replace(a, statistic="mean"),
        replace(b, concurrency=32),
        replace(c, metric="tpot"),
        replace(d, engine="sglang"),
    ]
    first, second, third = transfer.folds(samples)
    assert first == ("1", [c, d], [a, b])
    assert second == ("2", [a, b, d], [c])
    assert third == ("3", [a, b, c], [d])


def test_at_least_two_identifiable_sweeps() -> None:
    with pytest.raises(ValueError, match="two"):
        list(transfer.folds([point(1), point(1, 2)]))
    bad = replace(point(3), source=replace(point(3).source, url=""))
    with pytest.raises(ValueError, match="missing"):
        list(transfer.folds([point(1), point(2), bad]))


def test_fallback_is_paired_but_never_counted_as_a_profile() -> None:
    held = point(2)
    with patch.object(serving, "replay", return_value={"ttft": 0.11}) as replay:
        rows, n = transfer.evaluate([point(1)], [held], INDEX)
    assert n == 0 and len(rows) == 1 and replay.call_count == 1
    assert rows[0].sources == 0 and rows[0].base == rows[0].profile
    assert transfer.summary(rows) == "20.00% / 20.00%"
    assert transfer.summary([]) == "n/a"


def test_same_request_seed_overhead_and_source_count() -> None:
    p = point(7, 2)
    profiles = {serving.profile_key(p): Path("trial.yaml")}
    with (
        patch.object(serving, "fit_profiles", return_value=profiles),
        patch.object(serving, "replay", side_effect=[{"ttft": 0.07}, {"ttft": 0.10}]) as replay,
    ):
        rows, n = transfer.evaluate([point(1), point(1, 2), point(2)], [p], INDEX)
    assert n == 0 and rows[0].sources == 2
    assert rows[0].base == pytest.approx(-20.0) and rows[0].profile == pytest.approx(10.0)
    assert [a.args[0].id for a in replay.call_args_list] == ["run-7-2"] * 2
    assert replay.call_args_list[-1].args[1] == Path("trial.yaml")


def test_infeasible_profile_drops_the_pair_and_other_errors_surface() -> None:
    p = point(2)
    profiles = {serving.profile_key(p): Path("trial.yaml")}
    with (
        patch.object(serving, "fit_profiles", return_value=profiles),
        patch.object(
            serving,
            "replay",
            side_effect=[{"ttft": 0.07}, ValueError("infeasible at a simulated batch")],
        ),
    ):
        assert transfer.evaluate([point(1)], [p], INDEX) == ([], 1)
    with (
        patch.object(serving, "replay", side_effect=ValueError("bad model")),
        pytest.raises(ValueError, match="bad model"),
    ):
        transfer.evaluate([point(1)], [p], INDEX)


def test_summary_reports_median_absolute_error() -> None:
    signed = [transfer.Error(MACHINE, "demo", 2, x, -x / 2, "fp8") for x in (-80.0, 3.0, 11.0)]
    assert transfer.summary(signed) == "11.00% / 5.50%"
