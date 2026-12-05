"""`lamport plan`: end-to-end through the Rust planner; outputs match their JSON Schemas."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
from lamport import planner
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]


def _schema(name: str) -> dict[str, object]:
    result: dict[str, object] = json.loads((ROOT / "schemas" / name).read_text(encoding="utf-8"))
    return result


def test_plan_corsair_with_export(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, exp = tmp_path / "plan.json", tmp_path / "export.json"
    code = main([
        "plan", "--model", str(ROOT / "models" / "llama-3.1-8b"),
        "--machine", str(ROOT / "machines" / "corsair-2card-bridged.yaml"),
        "--concurrency", "8", "--context", "4096", "--weights", "mxint4", "--kv", "fp8",
        "--groups", "1,2", "-o", str(out), "--export", str(exp),
    ])  # fmt: skip
    assert code == 0
    ir, export = json.loads(out.read_text()), json.loads(exp.read_text())
    jsonschema.validate(ir, _schema("plan-v1.json"))
    jsonschema.validate(export, _schema("plan-export-v1.json"))
    assert ir["prediction"]["feasible"]
    assert ir["provenance"]["bound"]["gap"] >= 1.0
    assert len(ir["provenance"]["machine_sha256"]) == 64
    assert "predicted:" in capsys.readouterr().out


def test_plan_returns_none_when_nothing_fits() -> None:
    r = planner.plan(
        ROOT / "models" / "deepseek-v3",
        ROOT / "machines" / "h100-host.yaml",
        concurrency=1,
        context=1024,
    )
    assert r is None
