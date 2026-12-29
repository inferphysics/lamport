"""`CostModel.plan` keeps its results in the process (#461): a repeat gives the same JSON, and
any change to the cost model's inputs or the search's arguments is a new search."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import _core, planner

ROOT = Path(__file__).resolve().parents[2]
MODEL = str(planner._config_path(ROOT / "models" / "llama-3.1-8b"))
MACHINE = str(ROOT / "machines" / "h100x8-nvlink.yaml")
STATE = json.dumps({"contexts": [512.0, 2048.0]})


def _plan(cm: _core.CostModel, devices: int = 8, mode: str = "engine") -> str | None:
    return cm.plan("{}", STATE, devices, [1], mode, None, False, [], None, None, None, [0],
                   True, None, 0.0, False, [])  # fmt: skip


def _machine_json() -> dict[str, object]:
    text, _ = _core.load_machine(MACHINE)
    m: dict[str, object] = json.loads(text)
    return m


def test_a_repeat_returns_the_same_result() -> None:
    _core.clear_plan_cache()
    first = _plan(_core.CostModel(MODEL, MACHINE))
    assert first is not None
    # A new cost model for the same files reuses the result.
    again = _plan(_core.CostModel(MODEL, MACHINE))
    assert again == first
    assert _core.clear_plan_cache() == 1


def test_any_changed_input_is_a_new_search() -> None:
    _core.clear_plan_cache()
    base = _core.CostModel(MODEL, MACHINE)
    first = _plan(base)
    m = _machine_json()
    faster = json.loads(json.dumps(m))
    faster["device"]["paths"][0]["read_bytes_per_s"] *= 2
    edited = _plan(_core.CostModel.from_machine_json(MODEL, json.dumps(faster)))
    assert edited != first
    calibrated = _plan(_core.CostModel(MODEL, MACHINE, json.dumps({"overhead_layer_s": 1e-4})))
    assert calibrated != first
    assert _plan(base, devices=4) != first
    assert _plan(base.part("attention")) != first
    # Each was searched and kept on its own.
    assert _core.clear_plan_cache() == 5


def test_off_by_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    _core.clear_plan_cache()
    monkeypatch.setenv("LAMPORT_PLAN_CACHE", "0")
    cm = _core.CostModel(MODEL, MACHINE)
    assert _plan(cm) == _plan(cm)
    assert _core.clear_plan_cache() == 0


def test_search_reprices_links_and_replaces_changed_tiers(monkeypatch: pytest.MonkeyPatch) -> None:
    # Sizing calls search directly. Change one quantity at a time across fresh cost models.
    _core.clear_plan_cache()

    def search(link: float, hbm: float) -> str:
        m = json.loads(json.dumps(_machine_json()))
        m["topology"][0]["bytes_per_s"] = link
        m["device"]["paths"][0]["read_bytes_per_s"] = hbm
        cm = _core.CostModel.from_machine_json(MODEL, json.dumps(m))
        return cm.search("{}", STATE, 8, [1, 2], "hal")

    cases = [(50e9, 3.35e12), (450e9, 3.35e12), (450e9, 1.5e12)]
    monkeypatch.setenv("LAMPORT_PLAN_CACHE", "0")
    expected = [search(*args) for args in cases]
    assert len(set(expected)) == len(cases)
    monkeypatch.delenv("LAMPORT_PLAN_CACHE")
    for i in [0, 1, 2, 1, 0]:
        assert search(*cases[i]) == expected[i]
    assert _core.clear_plan_cache() == 0  # no full plans
    assert search(*cases[-1]) == expected[-1]
    _core.clear_plan_cache()
