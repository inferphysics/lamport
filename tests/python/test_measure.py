"""Which measurement to take next: projected runs, monotone effects, ranking, CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from lamport import _core, machine, measure, sizing, tdist
from lamport.cli import main
from test_sizing import _h100_calibration
from test_sizing_guarantees import _hbm_prices

ROOT = Path(__file__).resolve().parents[2]
HOST = ROOT / "machines" / "h100-host.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"
FINE = {"tier.hbm.read_bytes_per_s": [x * 1e12 for x in (3.0, 3.2, 3.35, 3.5, 3.7, 4.0, 4.5,
                                                         5.0, 6.0, 8.0)]}  # fmt: skip
KW = {"concurrency": 4, "context": 1024.0, "workers": 1}


def test_projection_is_the_power_calculation(tmp_path: Path) -> None:
    """Same spread, more runs: the standard error shrinks by sqrt(n / (n + k)) and the interval
    uses t at the new degrees of freedom; the projected file loads like a real one."""
    calib = _h100_calibration(tmp_path, noise=0.08)
    c = json.loads(_core.load_calibration(str(calib))[0])
    f = c["tier_read_bytes_per_s"]["hbm"]
    g = measure._narrow("tier_read_bytes_per_s", f, 8)
    assert g is not None and g["n"] == f["n"] + 8 and g["value"] == f["value"]
    se = (f["hi"] - f["value"]) / tdist.t975(f["n"] - 1)
    want = tdist.t975(g["n"] - 1) * se * math.sqrt(f["n"] / g["n"])
    assert g["hi"] - g["value"] == pytest.approx(want)
    assert g["value"] - g["lo"] == pytest.approx(want)
    e = c["efficiency"]["decode"]  # a reciprocal of a slope: narrowed on the slope
    h = measure._narrow("efficiency", e, 8)
    assert h is not None and h["lo"] <= e["value"] <= h["hi"]
    assert measure._narrow("overhead_layer_s", c["overhead_layer_s"], 8) is None  # no interval
    out = tmp_path / "proj.calib.yaml"
    measure._write(measure._with(c, "tier_read_bytes_per_s.hbm", g), out)
    m = machine.load(HOST).data
    narrow = sizing.load_calibration(out, m, "pessimistic").tier_ratio["hbm"]
    wide = sizing.load_calibration(calib, m, "pessimistic").tier_ratio["hbm"]
    assert wide < narrow < sizing.load_calibration(calib, m).tier_ratio["hbm"]


def test_measuring_only_helps_and_the_ranking_finds_it(tmp_path: Path) -> None:
    """A narrower interval can't make the confidence answer dearer, the cost's lower bound
    cheaper, or a certificate disappear. On a fine grid the noisy HBM bandwidth is the value
    worth measuring, and it saves money."""
    calib = _h100_calibration(tmp_path, noise=0.08)
    prices = _hbm_prices(tmp_path)
    targets = [0.0065, 0.0055, 0.0045]
    r = measure.which_to_measure(LLAMA8, HOST, FINE, prices, targets, calibration=calib,
                                 confidence=0.95, extra_runs=8, **KW)  # fmt: skip
    assert r.assumed_exact == ["overhead_layer_s"]
    assert {o.label for o in r.options} == {"tier_read_bytes_per_s.hbm", "efficiency.decode",
                                            "c0_s", "c1_s"}  # fmt: skip
    for o in r.options:
        for a, b in zip(r.baseline.outcomes, o.outcomes, strict=True):
            if a.cost is not None:
                assert b.cost is not None and b.cost <= a.cost + 1e-9
            if a.lower_cost is not None and b.lower_cost is not None:
                assert b.lower_cost >= a.lower_cost - 1e-9
            assert b.certified or not a.certified
        assert o.saving >= 0 and o.certified_gained >= 0
    top = r.options[0]
    assert top.label == "tier_read_bytes_per_s.hbm" and top.saving > 0
    assert [o.saving for o in r.options] == sorted((o.saving for o in r.options), reverse=True)
    with pytest.raises(ValueError, match="extra_runs"):
        measure.which_to_measure(LLAMA8, HOST, FINE, prices, [0.0065], calibration=calib,
                                 confidence=0.95, extra_runs=0, **KW)  # fmt: skip


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    calib = _h100_calibration(tmp_path, noise=0.08)
    _hbm_prices(tmp_path)
    grid = "tier.hbm.read_bytes_per_s=3TB/s,3.2TB/s,3.35TB/s,3.5TB/s,4TB/s,5TB/s"
    base = ["size", "--model", str(LLAMA8), "--machine", str(HOST),
            "--prices", str(tmp_path / "p.yaml"), "--concurrency", "4", "--context", "1024",
            "--tpot-target-ms", "6.5", "--calibration", str(calib), "--vary", grid]  # fmt: skip
    out = tmp_path / "m.json"
    assert main([*base, "--confidence", "0.95", "--which-to-measure", "--extra-runs", "4",
                 "-o", str(out)]) == 0  # fmt: skip
    text = capsys.readouterr().out
    assert "which measurement to take next (4 more runs" in text
    assert "tier_read_bytes_per_s.hbm (n 4 -> 8)" in text
    assert "assumed exact now (no interval): overhead_layer_s" in text
    assert json.loads(out.read_text(encoding="utf-8"))["which_to_measure"]["extra_runs"] == 4
    assert main([*base, "--which-to-measure"]) == 2
    assert "needs --confidence" in capsys.readouterr().err
