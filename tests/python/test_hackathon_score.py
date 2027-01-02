"""The hackathon scorer (``experiments/hackathon/score.py``) scores and refuses as documented."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _score() -> ModuleType:
    spec = importlib.util.spec_from_file_location("score", ROOT / "experiments" / "hackathon"
                                                  / "score.py")  # fmt: skip
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["score"] = mod
    spec.loader.exec_module(mod)
    return mod


def _ab(warnings: list[str]) -> dict[str, Any]:
    run = {"schema": "bench-result-v1", "model": "m", "concurrency": 8, "summary": {}}
    metric = {"baseline": 100.0, "plan": 130.0, "ratio": 1.3, "ci95": [1.2, 1.4],
              "verdict": "better"}  # fmt: skip
    return {
        "baseline": run,
        "plan": run,
        "comparison": {
            "schema": "bench-compare-v1",
            "metrics": {"output_tok_s": metric},
            "warnings": warnings,
        },
    }


def test_ttft_labels_only_the_history_score(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    scorer = _score()
    monkeypatch.setattr(scorer, "RESULTS", tmp_path)
    metrics = {"ttft": 1.0, "tput_per_gpu": 10.0}
    rows = [{"machine": "synthetic", "published": metrics, "calibrated": metrics}]
    result = tmp_path / "serving.json"
    result.write_text(json.dumps({"rows": rows}), encoding="utf-8")
    assert scorer.ttft() == 0
    default = capsys.readouterr().out
    assert "| 3 TTFT under load |" in default and "history" not in default
    result.write_text(
        json.dumps({"rows": rows, "with_same_deployment_history": True}), encoding="utf-8"
    )
    assert scorer.ttft() == 0
    history = capsys.readouterr().out
    assert "| 3 TTFT under load with same-deployment history |" in history
    assert default.splitlines()[0] in history


def test_bench_scores_the_throughput_ratio(tmp_path: Path,
                                           capsys: pytest.CaptureFixture[str]) -> None:  # fmt: skip
    f = tmp_path / "ab.json"
    f.write_text(json.dumps(_ab([])), encoding="utf-8")
    assert _score().bench(f) == 0
    out = capsys.readouterr().out
    assert "1.300 (95% CI 1.200-1.400), better" in out and "| 1 measured A/B |" in out


def test_bench_refuses_a_run_with_warnings(tmp_path: Path) -> None:
    f = tmp_path / "ab.json"
    f.write_text(json.dumps(_ab(["plan: 3 of 80 requests failed"])), encoding="utf-8")
    assert _score().bench(f) == 1


def test_calibration_score_matches_the_published_external_check(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = _score().calibration(ROOT / "calibrations" / "public" / "h100x8-nvlink.vllm.calib.yaml",
                              ROOT / "calibrations" / "public" / "corpus" / "nim.yaml")  # fmt: skip
    assert rc == 0
    out = capsys.readouterr().out
    assert "h100x8-nvlink: 236 held-out points" in out
    assert "11.5% calibrated" in out  # 10.8% before Marlin MoE row padding


def test_machine_file_score(capsys: pytest.CaptureFixture[str]) -> None:
    assert _score().machine_file(ROOT / "machines" / "mi355x8-xgmi.yaml") == 0
    assert "50% sourced" in capsys.readouterr().out  # 75% before #67 relabelled given figures
