"""`lamport plan`: end-to-end through the Rust planner; outputs match their JSON Schemas."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import pytest
import yaml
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
    printed = capsys.readouterr().out
    assert "predicted:" in printed
    assert ir["provenance"]["calibration"] == "uncalibrated"
    assert "(uncalibrated model)" in printed
    assert "calibrated model," not in printed


def test_plan_returns_none_when_nothing_fits() -> None:
    r = planner.plan(
        ROOT / "models" / "deepseek-v3",
        ROOT / "machines" / "h100-host.yaml",
        concurrency=1,
        context=1024,
    )
    assert r is None


def test_plan_with_engine_launch(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "plan.json"
    code = main([
        "plan", "--model", str(ROOT / "models" / "qwen3-30b-a3b"),
        "--machine", str(ROOT / "machines" / "h100x8-nvlink.yaml"),
        "--concurrency", "64", "--context", "4096", "--engine", "vllm", "--engine", "sglang",
        "--max-model-len", "32768", "-o", str(out),
    ])  # fmt: skip
    assert code == 0
    ir = json.loads(out.read_text())
    devices = ir["split"]["tp"] * ir["split"]["dp"] * ir["split"]["pp"]
    for engine in ["vllm", "sglang"]:
        launch = json.loads((tmp_path / f"plan.{engine}.json").read_text())
        jsonschema.validate(launch, _schema("engine-launch-v1.json"))
        assert launch["engine"] == engine
        assert launch["realisable"]
        assert launch["replicas"] * launch["devices_per_replica"] == devices
        assert launch["provenance"] == ir["provenance"]
    printed = capsys.readouterr().out
    assert "vllm serve" in printed and "sglang.launch_server" in printed


def test_plan_with_engine_comparison_skips_uncalibrated_engine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "plan.json"
    code = main([
        "plan", "--model", str(ROOT / "models" / "qwen3-30b-a3b"),
        "--machine", str(ROOT / "machines" / "h100x8-nvlink.yaml"),
        "--concurrency", "64", "--context", "4096", "--engine", "vllm", "--engine", "sglang",
        "--max-model-len", "32768", "--calibration", "public", "-o", str(out),
    ])  # fmt: skip
    assert code == 0
    comparison = json.loads(out.read_text())
    jsonschema.validate(comparison, _schema("plan-comparison-v1.json"))
    assert comparison["comparison"]["status"] == "insufficient_calibrated_engines"
    vllm, sglang = comparison["engines"]
    assert vllm["engine"] == "vllm" and vllm["status"] == "planned"
    assert sglang["engine"] == "sglang" and sglang["status"] == "no_calibration"
    launch = json.loads((tmp_path / "plan.vllm.json").read_text())
    jsonschema.validate(launch, _schema("engine-launch-v1.json"))
    assert launch["engine"] == "vllm"
    assert launch["realisable"]
    split = vllm["plan"]["split"]
    devices = split["tp"] * split["dp"] * split["pp"]
    assert launch["replicas"] * launch["devices_per_replica"] == devices
    assert launch["provenance"] == vllm["plan"]["provenance"]
    printed = capsys.readouterr().out
    assert "vllm" in printed
    assert "No public calibration for h100x8-nvlink on sglang" in printed
    assert "no cross-engine pick" in printed


def test_plan_compares_two_calibrated_engines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "plan.json"
    code = main([
        "plan", "--model", str(ROOT / "models" / "llama-3.1-8b"),
        "--machine", str(ROOT / "machines" / "h200x8-nvlink.yaml"),
        "--concurrency", "16", "--context", "4096", "--engine", "vllm", "--engine", "sglang",
        "--calibration", "public", "-o", str(out),
    ])  # fmt: skip
    assert code == 0
    comparison = json.loads(out.read_text())
    jsonschema.validate(comparison, _schema("plan-comparison-v1.json"))
    assert [entry["status"] for entry in comparison["engines"]] == ["planned", "planned"]
    assert all(entry["engine_groups"] for entry in comparison["engines"])
    for entry in comparison["engines"]:
        jsonschema.validate(entry["plan"], _schema("plan-v1.json"))
        jsonschema.validate(entry["launch"], _schema("engine-launch-v1.json"))
    assert comparison["comparison"]["status"] in {"winner", "tie"}
    assert comparison["comparison"]["tie_band"] == pytest.approx(0.10)
    if comparison["comparison"]["status"] == "winner":
        assert len(comparison["comparison"]["analysis"]) == 3
        assert {item["term"] for item in comparison["comparison"]["analysis"]} == {
            "sharding_group",
            "per_step_overhead",
            "bandwidth_fit",
        }
    for engine in ("vllm", "sglang"):
        launch = json.loads((tmp_path / f"plan.{engine}.json").read_text())
        jsonschema.validate(launch, _schema("engine-launch-v1.json"))
        assert launch["engine"] == engine
        assert launch["provenance"] == next(
            e["plan"]["provenance"] for e in comparison["engines"] if e["engine"] == engine
        )
    assert "overall" in capsys.readouterr().out


def test_engine_mode_is_the_default_with_an_engine() -> None:
    r = planner.plan(
        ROOT / "models" / "llama-3.1-8b",
        ROOT / "machines" / "h100-host.yaml",
        concurrency=4,
        context=2048,
        mode="engine",
        engines=["vllm"],
    )
    assert r is not None
    assert r["launch"]["vllm"]["args"][:2] == ["--tensor-parallel-size", "1"]


def test_plan_from_workload_file(tmp_path: Path) -> None:
    wl = ROOT / "workloads" / "azure-conv-2023.yaml"
    out = tmp_path / "plan.json"
    code = main([
        "plan", "--model", str(ROOT / "models" / "llama-3.1-8b"),
        "--machine", str(ROOT / "machines" / "h100-host.yaml"),
        "--workload", str(wl), "--tpot-target-ms", "40", "-o", str(out),
    ])  # fmt: skip
    assert code == 0
    ir = json.loads(out.read_text())
    jsonschema.validate(ir, _schema("plan-v1.json"))
    w = ir["provenance"]["workload"]
    assert w["concurrency"] == 64
    assert len(w["file_sha256"]) == 64
    assert w["tpot_target_s"] == 0.04
    # Length-biased: above the median prompt plus half the median output.
    assert w["mean_context"] > 1020 + 129 / 2


def test_workload_and_explicit_lengths_are_exclusive(capsys: pytest.CaptureFixture[str]) -> None:
    code = main([
        "plan", "--model", str(ROOT / "models" / "llama-3.1-8b"),
        "--machine", str(ROOT / "machines" / "h100-host.yaml"),
        "--workload", str(ROOT / "workloads" / "azure-conv-2023.yaml"), "--concurrency", "8",
    ])  # fmt: skip
    assert code == 2
    assert "not both" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["azure-conv-2023", "azure-code-2023", "mooncake-conversation",
                                  "mooncake-toolagent", "burstgpt-1", "burstgpt-2"])  # fmt: skip
def test_shipped_workloads_validate(name: str) -> None:
    doc = yaml.safe_load((ROOT / "workloads" / f"{name}.yaml").read_text(encoding="utf-8"))
    jsonschema.validate(doc, _schema("workload-v1.json"))
