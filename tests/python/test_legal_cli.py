"""``lamport legal`` and the plan IR's ``targets`` map (engine profiles R3a)."""

from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

import pytest
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "docs/design/engine-profiles.md"


def test_design_examples_are_generated(capsys: pytest.CaptureFixture[str]) -> None:
    """Every example in the design's section 8 is exactly what its command prints."""
    text = DESIGN.read_text(encoding="utf-8")
    found = re.findall(r"<!-- legal-example: lamport (.+?) -->\n```text\n(.*?)```", text, re.S)
    assert len(found) == 2
    for cmd, want in found:
        argv = [a.replace("models/", str(ROOT / "models") + "/") for a in shlex.split(cmd)]
        assert main(argv) == 0
        assert capsys.readouterr().out == want, cmd


def test_explain_names_rule_source_nearest_and_counterfactual(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc = main(["legal", "--model", str(ROOT / "models/qwen3.5-27b"), "--devices", "3", "--explain"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "tp3 dp1 pp1  refused: kv_heads" in out
    assert "linear.py QKVParallelLinear.__init__" in out
    assert "nearest legal split: tp1 dp" in out
    assert "kv_heads would hold with heads.kv = 3 or 6 (model has 4)" in out


def test_json_and_two_engines(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["legal", "--model", str(ROOT / "models/gpt-oss-120b"), "--devices", "7",
               "--engine", "vllm", "--engine", "sglang", "--json"])  # fmt: skip
    assert rc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == "legality-v1"
    assert doc["engines"]["vllm"]["profile"] == "vllm@0.34.0"
    assert doc["engines"]["sglang"]["profile"] == "sglang@1.0.0"
    dp7 = {"tp": 1, "dp": 7, "pp": 1, "ep": True}
    vllm, sglang = (
        next(s for s in doc["engines"][e]["splits"] if s["split"] == dp7)
        for e in ("vllm", "sglang")
    )
    # vLLM places uneven experts but checks gpt-oss's world size; SGLang needs experts % EP.
    assert [r["rule"] for r in vllm["refusals"]] == ["gpt_oss_world"]
    assert [r["rule"] for r in sglang["refusals"]] == ["moe_experts", "gpt_oss_experts"]


def test_plan_ir_records_the_target_verdict(tmp_path: Path) -> None:
    out = tmp_path / "plan.json"
    rc = main([
        "plan", "--model", str(ROOT / "models/llama-3.1-8b"),
        "--machine", str(ROOT / "machines/h100x8-nvlink.yaml"), "--devices", "2",
        "--concurrency", "16", "--context", "2048", "--engine", "vllm", "-o", str(out),
    ])  # fmt: skip
    assert rc == 0
    t = json.loads(out.read_text(encoding="utf-8"))["targets"]["vllm"]
    assert t["legal"] is True
    assert t["profile_id"] == "vllm@0.34.0"
    assert len(t["profile_sha256"]) == 64


def test_explain_offers_knob_fixes(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(
        ["legal", "--model", str(ROOT / "models/gemma-3-27b"), "--devices", "32", "--explain"]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "legal with --limit-mm-per-prompt" in out
    assert "--mm-encoder-tp-mode" not in out  # Gemma 3 has no data-parallel encoder mode


def test_plan_knob_adds_the_launch_flag(tmp_path: Path) -> None:
    out = tmp_path / "plan.json"
    rc = main([
        "plan", "--model", str(ROOT / "models/gemma-3-27b"),
        "--machine", str(ROOT / "machines/h100x8-nvlink.yaml"), "--devices", "2",
        "--concurrency", "8", "--context", "2048", "--engine", "vllm", "--knob", "text_only",
        "-o", str(out),
    ])  # fmt: skip
    assert rc == 0
    launch = json.loads(out.with_suffix(".vllm.json").read_text(encoding="utf-8"))
    assert "--limit-mm-per-prompt" in launch["args"]
    assert any(a.startswith("text_only:") for a in launch["approximations"])


def test_plan_refuses_an_unsupported_knob(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main([
        "plan", "--model", str(ROOT / "models/gemma-3-27b"),
        "--machine", str(ROOT / "machines/h100x8-nvlink.yaml"), "--devices", "2",
        "--concurrency", "8", "--context", "2048", "--engine", "vllm",
        "--knob", "vision_data_parallel", "-o", str(tmp_path / "p.json"),
    ])  # fmt: skip
    assert rc != 0
    assert "isn't supported for Gemma3ForConditionalGeneration" in capsys.readouterr().err
