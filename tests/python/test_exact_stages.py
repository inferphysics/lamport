"""``lamport plan --exact-stages``: every division of layers among pipeline stages, exactly."""

from __future__ import annotations

from pathlib import Path

import pytest
from lamport import planner
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
CORSAIR = ROOT / "machines" / "corsair-2card-bridged.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
KW = {"weight_format": "mxint4", "kv_format": "fp8", "concurrency": 8, "context": 4096.0,
      "groups": (1, 2)}  # fmt: skip


def _stages(r: dict) -> list[int]:  # type: ignore[type-arg]
    return [s["layers"]["end"] - s["layers"]["start"] for s in r["ir"]["split"]["stages"]]


def test_exact_stages_beat_the_rebalancing_heuristic() -> None:
    """On two Corsair cards with two groups in flight, the heuristic keeps the even 16/16 split;
    the exact search finds 17/15, faster. It is never slower than the default."""
    default = planner.plan(LLAMA8, CORSAIR, **KW)  # type: ignore[arg-type]
    exact = planner.plan(LLAMA8, CORSAIR, exact_stages=True, **KW)  # type: ignore[arg-type]
    assert default is not None and exact is not None
    t = (default["ir"]["prediction"]["tpot_s"], exact["ir"]["prediction"]["tpot_s"])
    assert t[1] <= t[0] * (1 + 1e-9)
    assert _stages(default) == [16, 16] and _stages(exact) == [17, 15]
    assert t[1] < 0.97 * t[0]


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "p.json"
    assert main(["plan", "--model", str(LLAMA8), "--machine", str(CORSAIR), "--weights",
                 "mxint4", "--kv", "fp8", "--concurrency", "8", "--context", "4096",
                 "--groups", "1,2", "--exact-stages", "-o", str(out)]) == 0  # fmt: skip
    assert out.exists()
    capsys.readouterr()
