"""Verification of ``silicon/n3-sourced.yaml`` and Challenge 8 cheapest-chip sizing result."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml
from lamport import _core, machine, sizing
from lamport.silicon import load_silicon

ROOT = Path(__file__).resolve().parents[2]
ILLUSTRATIVE = ROOT / "silicon" / "illustrative-n3.yaml"
SOURCED = ROOT / "silicon" / "n3-sourced.yaml"
SIZING = ROOT / "experiments" / "hackathon" / "ch8_n3_sourced_sizing.json"
FRACTILE = ROOT / "machines" / "fractile-like.yaml"
MODEL = ROOT / "models" / "llama-3.1-70b"


def _score_mod() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "score_ch8", ROOT / "experiments" / "hackathon" / "score.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score_ch8"] = mod
    spec.loader.exec_module(mod)
    return mod


def _leaf_paths(node: Any, prefix: str = "") -> set[str]:
    if isinstance(node, dict):
        if "source" in node and isinstance(node["source"], dict):
            return {prefix}
        out: set[str] = set()
        for k, v in node.items():
            out |= _leaf_paths(v, f"{prefix}.{k}" if prefix else str(k))
        return out
    return set()


def test_n3_sourced_loads_strictly_and_preserves_all_illustrative_parameters() -> None:
    book = load_silicon(SOURCED)
    assert book.compute_format == "bf16"
    assert book.currency == "USD"
    # Every parameter in silicon/illustrative-n3.yaml must still be present (nothing dropped).
    ill_raw = yaml.safe_load(ILLUSTRATIVE.read_text(encoding="utf-8"))
    src_raw = yaml.safe_load(SOURCED.read_text(encoding="utf-8"))
    assert _leaf_paths(src_raw) == _leaf_paths(ill_raw)
    # 6 of the 13 baseline assumptions replaced with direct sources; 7 cross-node/proxy derivations
    # stay honestly labelled `assumed` per docs/design/silicon-cost.md.
    confs: list[str] = []
    _score_mod()._confidences(src_raw, confs)
    assert len(confs) == 26
    assert confs.count("assumed") == 7


def test_n3_sourced_is_monotone_and_checks_machines() -> None:
    book = load_silicon(SOURCED)
    m = machine.load(FRACTILE).data
    book.check(m)
    book.check(machine.load(ROOT / "machines" / "b200x8-nvlink.yaml").data)
    c0 = book.per_device(m)
    for param, v in [
        ("tier.sram.capacity_bytes", 512e6),
        ("tier.stacked_dram.capacity_bytes", 64e9),
        ("tier.stacked_dram.read_bytes_per_s", 32e12),
        ("peak.bf16", 1000e12),
        ("level.card.bytes_per_s", 400e9),
    ]:
        assert book.per_device(sizing.vary(m, param, v)) > c0, param


def test_ch8_sizing_scores_and_uses_zero_host_memory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = _score_mod().chip(SIZING, SOURCED)
    assert rc == 0
    out = capsys.readouterr().out
    assert "7 of 26 silicon figures assumed" in out
    assert "| 8 cheapest chip |" in out

    doc = json.loads(SIZING.read_text(encoding="utf-8"))
    best = doc["results"][0]["best"]
    assert best["excluded"] is None
    assert best["tpot_s"] <= 0.010
    assert best["cost"] < 2500.0

    # Independently verify the winning design fits 100% on-package in engine mode (0 B in host).
    m = machine.load(FRACTILE).data
    for p, v in zip(doc["params"], best["values"], strict=True):
        m = sizing.vary(m, p, v)
    book = load_silicon(SOURCED)
    assert book.excluded(m) is None
    assert book.cost(m) == pytest.approx(best["cost"], rel=1e-9)

    cm = _core.CostModel.from_machine_json(str(MODEL / "config.json"), json.dumps(m))
    plan_req = json.dumps({"weight_format": "fp8", "kv_format": "fp8", "compute_format": None})
    state = json.dumps({"contexts": [4096.0] * 32})
    res = json.loads(cm.search(plan_req, state, int(m["device_count"]), [1], "engine"))
    step = res["best"]["step"]
    assert step["feasible"] is True
    assert step["realisable_engine"] is True
    assert step["capacity_used"]["host"] == 0.0
    assert step["tpot"] == pytest.approx(best["tpot_s"], rel=1e-9)


def test_ch8_scorer_refuses_an_end_of_a_range_or_a_stale_sizing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Issue #68: one end of a published range isn't scored, nor a sizing made from another file."""
    score = _score_mod()
    text = SOURCED.read_text(encoding="utf-8")
    picked = tmp_path / "picked.yaml"
    picked.write_text(text.replace("; midpoint of the reported range", "; low end", 1),
                      encoding="utf-8")  # fmt: skip
    doc = json.loads(SIZING.read_text(encoding="utf-8"))
    doc["prices_sha256"] = load_silicon(picked).sha256
    sized = tmp_path / "sizing.json"
    sized.write_text(json.dumps(doc), encoding="utf-8")
    assert score.chip(sized, picked) == 1
    assert "taken at its midpoint" in capsys.readouterr().err

    # The shipped sizing output was made with the shipped file, and with no other.
    assert score.chip(SIZING, picked) == 1
    assert "prices_sha256 differs" in capsys.readouterr().err
    assert score.chip(SIZING, SOURCED) == 0
    assert "3 published as a range, taken at the midpoint" in capsys.readouterr().out
