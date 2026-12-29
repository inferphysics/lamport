"""Recheck the Metal evidence on CPU, including on non-Apple runners."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from statistics import median

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments" / "m5_pro"
MACHINE = ROOT / "machines" / "m5-pro-20-fp16.yaml"
spec = importlib.util.spec_from_file_location("m5_pro_replay", DATA / "replay.py")
assert spec and spec.loader
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def test_m5_pro_replay() -> None:
    cap, times = replay.read(DATA)
    ns = {key: median(group) for key, group in times.items()}
    assert replay.render(cap, ns).encode() == MACHINE.read_bytes()
    device = yaml.safe_load(MACHINE.read_bytes())["device"]
    assert len(device["tiers"]) == 1
    tier = device["tiers"][0]
    assert (tier["kind"], tier["capacity_bytes"]) == ("lpddr", 40_200_896_512)
    assert set(tier["uses"]) == {"weights", "kv", "scratch"}
    assert device["paths"][0]["read_bytes_per_s"] == round(320 * 2**20 / 0.001487042)


def test_m5_pro_controls_are_out_of_fit() -> None:
    cap, times = replay.read(DATA)
    ns = {key: median(group) for key, group in times.items()}
    baseline = replay.render(cap, ns)
    for key in ns:
        if key.startswith("control-"):
            ns[key] = 1
    assert replay.render(cap, ns) == baseline
    ns["read-320"] *= 2
    assert replay.render(cap, ns) != baseline


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("physical", "working-set"),
        ("duration", "positive GPU"),
        ("incomplete", "grid"),
        ("checksum", "read check"),
        ("dot", "scalar check"),
    ],
)
def test_m5_pro_bad_capture(tmp_path: Path, fault: str, message: str) -> None:
    record = json.loads((DATA / "run-0.json").read_bytes())
    rows = record["samples"]
    if fault == "physical":
        record["recommended"] = record["physical"]
    elif fault == "duration":
        rows[0]["ns"][4] = 0
    elif fault == "incomplete":
        rows.pop()
    elif fault == "checksum":
        rows[0]["verified_words"] -= 1
    else:
        rows[1]["checks"][0][1] += 1
    (tmp_path / "run-0.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        replay.read(tmp_path)
