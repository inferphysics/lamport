"""Multi-model residency: placement, switch rate and switch time."""

from __future__ import annotations

import pytest
from lamport import residency

MACHINE = "machines/sn40l-8.yaml"
SMALL = "models/llama-3.1-8b"
BIG = "models/llama-3.1-70b"


def test_parse_mix_normalises() -> None:
    assert residency.parse_mix(["a=3", "b=1"]) == [("a", 0.75), ("b", 0.25)]


@pytest.mark.parametrize("bad", ["a", "=1", "a=0", "a=-1"])
def test_parse_mix_rejects(bad: str) -> None:
    with pytest.raises(ValueError):
        residency.parse_mix([bad])


def test_switch_probability() -> None:
    assert residency.switch_probability([1.0]) == 0.0
    assert residency.switch_probability([0.5, 0.5]) == pytest.approx(0.5)


def test_single_model_never_switches() -> None:
    r = residency.place([(SMALL, 1.0)], MACHINE)
    assert r.switch_rate == 0.0
    assert r.mean_switch_s == 0.0


def test_mix_places_and_charges_switch() -> None:
    r = residency.place([(SMALL, 0.7), (BIG, 0.3)], MACHINE)
    assert {e.name for e in r.entries} == {SMALL, BIG}
    assert 0.0 < r.switch_rate < 1.0
    assert r.max_switch_s >= r.mean_switch_s >= 0.0
    assert r.to_json()["models"]
