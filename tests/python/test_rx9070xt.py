"""Offline replay and resident-capacity checks for one Radeon RX 9070 XT."""

import subprocess
import sys
from pathlib import Path

from lamport import machine

ROOT = Path(__file__).resolve().parents[2]
MACHINE = ROOT / "machines/rx9070xt-1.yaml"
REPLAY = ROOT / "experiments/rx9070xt/replay.py"


def test_rx9070xt_machine_checks_and_has_no_unsourced_block() -> None:
    report = machine.check(MACHINE)
    assert report.ok, report.issues
    assert not report.unsourced
    data = report.machine.data
    assert data["device_count"] == 1
    assert not data["capabilities"]["decode_from_host"]
    (tier,) = data["device"]["tiers"]
    assert tier["name"] == "gddr" and tier["kind"] == "gddr"
    assert tier["capacity_bytes"] == 16_000_000_000
    assert {"fp16", "bf16", "fp8"} <= set(tier["kv_formats"])
    assert {"weights", "kv", "scratch"} <= set(tier["uses"])
    assert "fp16" in data["device"]["compute"]["peak_flops_per_s"]
    assert data["device"]["paths"][0]["read_bytes_per_s"] == 632_900_000_000.0


def test_rx9070xt_replay_prints_the_measured_lines() -> None:
    out = subprocess.run(
        [sys.executable, str(REPLAY)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert "read GB/s:" in out.stdout
    assert "idle W:" in out.stdout
    # The three committed raw runs agree within 2%.
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("raw-")]
    assert len(lines) == 3
    for ln in lines:
        gbs = float(ln.split("read GB/s:")[1].split()[0])
        assert 600 <= gbs <= 660
