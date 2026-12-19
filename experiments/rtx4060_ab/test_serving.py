"""Replay the two arms and show what the validation rejects. No network or GPU needed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml
from assemble import corpus
from capture import checked_mean, settings
from card import MACHINE, build
from lamport import bench, public, serve
from replay import SCORE, replay

HERE = Path(__file__).resolve().parent


def read(filename: str) -> dict:
    return json.loads((HERE / filename).read_text(encoding="utf-8"))


def test_measurements_and_workload_split() -> None:
    assert read(f"machines/{MACHINE}.yaml") == build()
    grid = settings()
    assert len(grid) == 12
    assert {x[0] for x in grid} == {1, 2, 4, 12}
    assert all(x[0] != SCORE[0] and x[1] != SCORE[1] and x[2] != SCORE[2] for x in grid)
    lines = (HERE / "training.jsonl").read_text(encoding="utf-8").splitlines()
    assert sum(cfg[3] for cfg in grid) == 528
    for config, line in zip(grid, lines, strict=True):
        assert checked_mean(json.loads(line), config) > 0


def test_freeze_links_every_timing_to_the_plan(tmp_path: Path) -> None:
    points = tmp_path / "corpus.yaml"
    points.write_text(json.dumps(corpus(HERE / "training.jsonl")), encoding="utf-8")
    document = public.load_corpus(points)
    calibration = HERE / f"calibrations/public/{MACHINE}.vllm.calib.yaml"
    data = yaml.safe_load(calibration.read_bytes())
    assert public.corpus_sha256(document) == data["data_sha256"] == read("fit.json")["data_sha256"]
    assert len(document) == read("fit.json")["points"] == 12
    assert read("fit.json")["dropped_infeasible"] == 0
    assert len({x.source.url for x in document}) == 12
    provenance = read("plan.json")["provenance"]
    assert provenance == read("plan.vllm.json")["provenance"]
    assert provenance["calibration"] == hashlib.sha256(calibration.read_bytes()).hexdigest()
    machine = HERE / f"machines/{MACHINE}.yaml"
    assert provenance["machine_sha256"] == hashlib.sha256(machine.read_bytes()).hexdigest()
    assert (
        provenance["config_sha256"]
        == "504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59"
    )


def test_replay_both_directions() -> None:
    plan = serve.load(HERE / "plan.vllm.json")
    assert read("baseline.vllm.json") == bench.baseline_launch(plan)
    for filename, reverse in (("ab.json", False), ("reverse.json", True)):
        doc = read(filename)
        comparison = replay(doc, plan, reverse=reverse)
        vendor = doc["plan" if reverse else "baseline"]["summary"]
        proposed = doc["baseline" if reverse else "plan"]["summary"]
        expect = proposed["output_tok_s"] / vendor["output_tok_s"]
        assert comparison["metrics"]["output_tok_s"]["ratio"] == pytest.approx(expect)


def test_a_short_request_invalidates_the_comparison() -> None:
    doc = read("ab.json")
    doc["baseline"]["records"][3]["generated"] -= 1
    with pytest.raises(ValueError, match="incomplete"):
        replay(doc, serve.load(HERE / "plan.vllm.json"), reverse=False)


def test_reject_wrong_order_and_stale_summary() -> None:
    plan = serve.load(HERE / "plan.vllm.json")
    doc = read("reverse.json")
    with pytest.raises(ValueError, match="launch"):
        replay(doc, plan, reverse=False)
    doc["plan"]["summary"]["duration_s"] += 1
    with pytest.raises(ValueError, match="summary"):
        replay(doc, plan, reverse=True)


def test_inconsistent_score_is_not_reported() -> None:
    doc = read("ab.json")
    doc["comparison"]["metrics"]["output_tok_s"]["ratio"] += 0.01
    with pytest.raises(ValueError, match="comparison"):
        replay(doc, serve.load(HERE / "plan.vllm.json"), reverse=False)
