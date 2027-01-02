"""Negative controls for the replay. No accelerator, credentials or service needed."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
from closed_loop import HERE
from corpus import load_lines
from direct import verify
from evidence import check_launch, sha
from replay import canonical, manifest, timeline


def test_manifest_refuses_drift_and_duplicate_names(tmp_path: Path):
    data = tmp_path / "a"
    data.write_bytes(b"measure")
    f = tmp_path / "manifest"
    line = f"{sha(data.read_bytes())}  a\n"
    f.write_text(line, encoding="utf-8")
    manifest(f, tmp_path, {"a"})
    f.write_text(line * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="manifest entries"):
        manifest(f, tmp_path, {"a"})
    f.write_text(line, encoding="utf-8")
    data.write_bytes(b"measurement")
    with pytest.raises(ValueError, match="checksum"):
        manifest(f, tmp_path, {"a"})


def test_reversed_pair():
    raw = [load_lines(HERE / "observations" / f"run-02-{i}.jsonl") for i in (1, 2)]
    arms = [check_launch(rows, 2, slot) for slot, rows in enumerate(raw, 1)]
    with pytest.raises(ValueError, match="reversed results"):
        canonical("DP", arms)
    doc, _, _ = canonical("PD", arms)
    assert doc["baseline"] == raw[1][1]["bench"]
    assert doc["plan"] == raw[0][1]["bench"]


def test_timing_and_engine_audit():
    rows = load_lines(HERE / "observations" / "run-01-1.jsonl")
    with pytest.raises(ValueError, match="launch timeline"):
        timeline(rows, rows[0]["post"]["utc"])
    changed = deepcopy(rows)
    changed[-1]["audit"]["delta"]["request_success"] -= 1
    with pytest.raises(ValueError, match="engine totals"):
        check_launch(changed, 1, 1)
    changed = deepcopy(rows)
    changed[2]["trigger_us"] += 1
    with pytest.raises(ValueError, match="incorrect trigger"):
        check_launch(changed, 1, 1)
    changed = deepcopy(rows)
    changed[1]["bench"]["records"][0]["generated"] -= 1
    with pytest.raises(ValueError, match="records"):
        check_launch(changed, 1, 1)


def test_cli_receipt():
    data = json.loads((HERE / "direct.json").read_bytes())
    data["comparison"]["metrics"]["output_tok_s"]["ratio"] += 0.01
    with pytest.raises(ValueError, match="CLI comparison"):
        verify(data)
