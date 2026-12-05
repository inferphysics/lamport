"""Pre-silicon sizing: parameter paths, monotonic physics, CLI."""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest
from lamport import machine, sizing
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
CORSAIR = ROOT / "machines" / "corsair-2card-bridged.yaml"
MODEL = ROOT / "models" / "llama-3.1-8b"


def test_vary_paths_and_units() -> None:
    m = machine.load(CORSAIR).data
    v = sizing.vary(m, "tier.sram.capacity_bytes", sizing.parse_value("x.capacity_bytes", "500MB"))
    assert next(t for t in v["device"]["tiers"] if t["name"] == "sram")["capacity_bytes"] == 5e8
    assert "vendor_totals" not in v and "vendor_totals" in m
    v = sizing.vary(m, "level.bridge.hop_ns", 100.0)
    assert next(lv for lv in v["topology"] if lv["level"] == "bridge")["hop_ns"] == 100.0
    with pytest.raises(ValueError, match="unknown tier"):
        sizing.vary(m, "tier.hbm.capacity_bytes", 1.0)
    with pytest.raises(ValueError):
        sizing.parse_value("tier.sram.capacity_bytes", "5Mb")


def test_more_sram_is_never_slower() -> None:
    rows = sizing.size(
        MODEL, CORSAIR, "tier.sram.capacity_bytes", [125e6, 250e6, 500e6, 1e9],
        concurrency=1, context=4096, weight_format="mxint4", kv_format="fp8",
    )  # fmt: skip
    tpots = [r.tpot_s for r in rows]
    assert all(r.feasible for r in rows)
    assert all(a is not None and b is not None and b <= a * (1 + 1e-9) for a, b in pairwise(tpots))


def test_cli(capsys: pytest.CaptureFixture[str]) -> None:
    code = main([
        "size", "--model", str(MODEL), "--machine", str(CORSAIR),
        "--vary", "level.bridge.bytes_per_s=32GB/s,64GB/s,128GB/s",
        "--concurrency", "1", "--context", "4096", "--weights", "mxint4", "--kv", "fp8",
    ])  # fmt: skip
    assert code == 0
    out = capsys.readouterr().out
    assert "128GB/s" in out and "ms/token" in out
