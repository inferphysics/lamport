"""GH200 machine files (issue #1): Grace LPDDR5X as a tier reached over NVLink-C2C."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from lamport import detect, planner
from lamport.cli import main
from lamport.gpu_specs import SPECS

ROOT = Path(__file__).resolve().parents[2]
FILES = ["gh200", "gh200x8-nvlink"]


def _load(name: str) -> dict[str, Any]:
    doc = yaml.safe_load((ROOT / "machines" / f"{name}.yaml").read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    return doc


def _weight_shares(ir: dict[str, Any], tier: str) -> list[float]:
    """Share of each non-KV weight class placed on ``tier``, per stage and class."""
    return [
        tiers.get(tier, 0.0)
        for stage in ir["placement"]
        for cls, tiers in stage["classes"].items()
        if cls != "kv"
    ]


@pytest.mark.parametrize("name", FILES)
def test_lamport_check_passes(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", str(ROOT / "machines" / f"{name}.yaml")]) == 0
    assert "ok" in capsys.readouterr().out


@pytest.mark.parametrize("name", FILES)
def test_every_figure_has_a_source(name: str) -> None:
    doc = _load(name)
    device = doc["device"]
    for section in ("paths", "tiers"):
        for item in device[section]:
            assert item["source"]["ref"], item
    assert device["compute"]["source"]["ref"]
    for level in doc["topology"]:
        assert level["source"]["ref"]


@pytest.mark.parametrize("name", FILES)
def test_lpddr5x_sits_behind_the_c2c_path(name: str) -> None:
    """The GPU reaches Grace LPDDR5X over C2C; on the 480 GB part the memory's 384 GB/s binds, below
    C2C's 450 GB/s per direction (GH200 datasheet)."""
    doc = _load(name)
    paths = {p["id"]: p for p in doc["device"]["paths"]}
    tiers = {t["name"]: t for t in doc["device"]["tiers"]}
    assert tiers["lpddr5x"]["path"] == "c2c" and tiers["lpddr5x"]["kind"] == "lpddr"
    assert paths["c2c"]["read_bytes_per_s"] == "384GB/s"
    assert paths["hbm"]["read_bytes_per_s"] == "4TB/s"
    assert doc["capabilities"]["decode_from_host"] is True


def test_plan_offloads_weights_to_lpddr5x() -> None:
    """Llama-3.1-70B in bf16 (~141 GB) exceeds the 96 GB of HBM, so weights spill to LPDDR5X."""
    r = planner.plan(
        ROOT / "models" / "llama-3.1-70b",
        ROOT / "machines" / "gh200.yaml",
        concurrency=4,
        context=4096,
    )
    assert r is not None
    ir = r["ir"]
    assert ir["prediction"]["feasible"]
    assert max(_weight_shares(ir, "lpddr5x")) > 0
    # Some layers are limited by the C2C read, the signature of streaming from Grace memory.
    assert "read:c2c" in str(ir["analysis"])


def test_small_model_still_uses_the_c2c_path() -> None:
    """Lamport's prediction, not GH200 or vLLM behaviour: the planner reads the HBM and C2C
    paths in parallel, so it puts a share of weights in LPDDR5X even for a model that fits in
    HBM (near C2C / (HBM + C2C) = 384 / 4384 = 9%; the placer reports 10% on offloaded layers).
    A real engine such as vLLM would not place weights this way."""
    r = planner.plan(
        ROOT / "models" / "llama-3.1-8b",
        ROOT / "machines" / "gh200.yaml",
        concurrency=4,
        context=4096,
    )
    assert r is not None
    offloaded = [s for s in _weight_shares(r["ir"], "lpddr5x") if s > 0]
    assert offloaded and all(0.05 < s < 0.25 for s in offloaded)


def test_detect_knows_gh200() -> None:
    name = "NVIDIA GH200 480GB"
    spec = SPECS[name]
    assert spec.memory_bytes_per_s == 4.0e12
    assert spec.link_bytes_per_s == 450e9
    assert "GH200" in spec.source
    gpus = [detect.Gpu(0, name, 97871, 5, 16)]
    doc = detect.machine(gpus, [[False]], name="gh200-detected")
    assert doc["device_count"] == 1
