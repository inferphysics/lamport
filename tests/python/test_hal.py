"""HAL conformance (docs/hal.md s6): the reference backend passes at L0 and L1, and each kind of
contract violation in a deliberately broken backend is caught by the check that owns it."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from lamport.cli import main
from lamport.hal import api, conformance, sim


def _status(fx: Mapping[str, Any]) -> dict[str, str]:
    try:
        return {r.name: r.status for r in conformance.run(fx)}
    finally:
        fx["backend"].close()


def test_reference_backend_conforms_at_l1() -> None:
    st = _status(sim.fixture())
    assert st.pop("level gates") == "skip"
    assert set(st.values()) == {"pass"}, st


def test_reference_backend_conforms_at_l0() -> None:
    st = _status(sim.fixture_l0())
    l0 = {"describe", "metrics", "estimate", "typed errors", "level gates"}
    assert {k for k, v in st.items() if v == "pass"} == l0
    assert {v for k, v in st.items() if k not in l0} == {"skip"}


def test_without_a_slow_step_pending_checks_skip_not_pass() -> None:
    fx = sim.fixture()
    del fx["slow_step"]
    st = _status(fx)
    assert st["pending output and timeouts"] == st["failure propagation"] == "skip"
    assert st["ordering"] == "pass"


class ReleasesBound(sim.SimBackend):
    def release(self, region: api.Region) -> None:
        self._bound.pop(region.id, None)  # forgets the binding: release while in use succeeds
        super().release(region)


class IgnoresWaitFor(sim.SimBackend):
    def run(self, loaded: api.Loaded, step: api.StepInput, blocks: Any = None,
            wait_for: Sequence[api.Event] = ()) -> sim.SimOutput:  # fmt: skip
        return super().run(loaded, step, blocks, ())


class OverBudget(sim.SimBackend):
    def compile(self, piece: api.Piece, plan: api.Plan,
                budget: api.Budget | None = None) -> api.CompileResult:  # fmt: skip
        return super().compile(piece, plan, None)  # ignores the budget and says ok


class LeaksOnRelease(sim.SimBackend):
    def release(self, region: api.Region) -> None:
        super().release(region)
        self._reserved[(region.device, region.tier)] += 1  # one byte never comes back


class UntypedErrors(sim.SimBackend):
    def estimate(self, piece: api.Piece, plan: api.Plan) -> api.Estimate:
        if "model" not in piece:
            raise ValueError("bad piece")
        return super().estimate(piece, plan)


class L0WithReserve(sim.SimBackend):
    def _l1(self, op: str) -> None:  # an L0 backend that serves L1 calls anyway
        self._open()


@pytest.mark.parametrize(
    ("cls", "level", "caught_by"),
    [
        (ReleasesBound, 1, "lifetimes"),
        (IgnoresWaitFor, 1, "ordering"),
        (OverBudget, 1, "budget reporting"),
        (LeaksOnRelease, 1, "reserve/release"),
        (UntypedErrors, 1, "typed errors"),
        (L0WithReserve, 0, "level gates"),
    ],
)  # fmt: skip
def test_violations_are_caught(cls: type[sim.SimBackend], level: int, caught_by: str) -> None:
    fx = sim.fixture(level)
    fx["backend"].close()
    fx["backend"] = cls(sim.ROOT / "machines" / "h100x8-nvlink.yaml", level)
    st = _status(fx)
    assert st[caught_by] == "fail", st


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "r.json"
    assert main(["hal-conformance", "lamport.hal.sim:fixture_l0", "-o", str(out)]) == 0
    assert "conforms to HAL L0" in capsys.readouterr().out
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["hal_level"] == 0 and len(doc["results"]) == len(conformance.CHECKS)
    assert main(["hal-conformance", "lamport.hal.sim:nope"]) == 2
    assert main(["hal-conformance", "no_colon"]) == 2
