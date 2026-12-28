"""The measurements can be audited without an NVIDIA card or a driver."""

import copy
import json
import statistics as st
from datetime import datetime

import pytest
import smol_design as d
import yaml


def read(name):
    return json.loads((d.HERE / name).read_bytes())


def test_published_order_and_projection():
    """Independently reconstruct the scored medians in seconds per synchronized step."""
    prev = datetime.fromisoformat(read("freeze.json")["last_fit_utc"])
    rows = read("evaluation.json")
    assert len(rows) == 12
    observations = {}
    positions = {}
    for i, run in enumerate(rows):
        d.check_block(run, "evaluation", i)
        assert d.check_sensor(run["before"]) > prev
        prev = d.check_sensor(run["after"])
        for j, row in enumerate(run["rows"]):
            if row["pp"] == 32:
                assert j < 6
                continue
            key = row["pl"], row["pp"]
            positions.setdefault(key, []).append(j)
            observations.setdefault(key, []).append(row["t_tg"] / 128)
    assert all(sorted(p) == list(range(6, 18)) for p in positions.values())
    assert set(positions) == {(b, n) for b in (16, 20, 22, 26, 28, 32) for n in (640, 1152)}
    for name, exclude in (("heldout", (16, 32)), ("combined", ())):
        points = yaml.safe_load((d.HERE / f"{name}.yaml").read_bytes())["points"]
        expected = {k: st.median(v) for k, v in observations.items() if k[0] not in exclude}
        assert len(points) == len(expected)
        assert {(p["concurrency"], p["isl"]): p["value"] for p in points} == expected
        assert all(p["single_batch"] and p["metric"] == "tpot" and p["osl"] == 128 for p in points)


def test_training_material():
    freeze = read("freeze.json")
    for name, sha in freeze["files"].items():
        assert d.sha(d.HERE / name) == sha
    kit = yaml.safe_load((d.HERE / "measurements.yaml").read_bytes())
    assert d.bandwidth(read("bandwidth.json")) == kit["bandwidth"]
    rows = read("fit.json")
    assert len(rows) == 9
    observed = [d.check_block(r, "fit", i) for i, r in enumerate(rows)]
    values = [(b, st.median(r[b, n] for r in observed)) for b, n in sorted(observed[0])]
    assert values == [(s["batch"], s["seconds"]) for s in kit["steps"]]
    assert d.check_sensor(rows[-1]["after"]).isoformat() == freeze["last_fit_utc"]


def test_bad_inputs_and_log_fragments():
    block = read("pilot.json")[0]
    d.check_block(block, "pilot", 0)
    for fields in (
        {"weights": "unknown"},
        {"log": block["log"][1:]},
        {"engine": "unknown"},
        {"args": block["args"][:-2]},
        {"after": block["before"]},
    ):
        with pytest.raises(ValueError):
            d.check_block(block | fields, "pilot", 0)
    data = read("bandwidth.json")
    for field in ("timed_ms", "warm_ms"):
        wrong = copy.deepcopy(data)
        wrong["readings"]["384"][field][0] = 0
        with pytest.raises(ValueError):
            d.bandwidth(wrong)
