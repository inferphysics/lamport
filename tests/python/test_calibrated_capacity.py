"""Calibrated capacity planning: ``--calibration`` on ``lamport pd`` and ``lamport afd``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import afd, disagg
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "llama-3.1-8b"
H100 = ROOT / "machines" / "h100x8-nvlink.yaml"
CAL = ROOT / "calibrations" / "public" / "h100x8-nvlink.vllm.calib.yaml"
WORKLOAD = ROOT / "workloads" / "azure-conv-2023.yaml"


def test_pd_calibrated_decode_is_slower_and_sustains_less() -> None:
    kw = {"ttft_target_s": 2.0, "tpot_target_s": 0.05}
    plain = disagg.Sizer(MODEL, H100, WORKLOAD, **kw).run()  # type: ignore[arg-type]
    cal = disagg.Sizer(MODEL, H100, WORKLOAD, calibration=CAL, **kw).run()  # type: ignore[arg-type]
    for kind in ("colocated", "disaggregated"):
        if plain[kind] is None or cal[kind] is None:
            continue
        # The public calibration reaches 81% of datasheet bandwidth with slower collectives
        # and host steps: no layout gets faster.
        assert cal[kind]["requests_per_s"] <= plain[kind]["requests_per_s"] * (1 + 1e-9)
    dec_plain = plain["disaggregated"]["pools"]["decode"]["tpot_s"]
    dec_cal = cal["disaggregated"]["pools"]["decode"]["tpot_s"]
    assert dec_cal > dec_plain


def test_cli_pd_public_calibration(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    out = tmp_path / "pd.json"
    rc = main(["pd", "--model", str(MODEL), "--machine", str(H100), "--workload", str(WORKLOAD),
               "--ttft-target-ms", "2000", "--tpot-target-ms", "50", "--calibration", "public",
               "-o", str(out)])  # fmt: skip
    assert rc == 0
    text = capsys.readouterr().out
    assert text.startswith("public calibration for h100x8-nvlink (vllm)")
    assert "calibrated model (calibration sha256" in text
    assert json.loads(out.read_text(encoding="utf-8"))["calibration_sha256"]


def test_cli_pd_says_uncalibrated(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["pd", "--model", str(MODEL), "--machine", str(H100), "--workload", str(WORKLOAD),
               "--ttft-target-ms", "2000"])  # fmt: skip
    assert rc == 0
    assert capsys.readouterr().out.startswith("uncalibrated model")


def test_afd_calibrated() -> None:
    kw = {"concurrency": 32, "context": 2048.0}
    plain = afd.AfdPlanner(MODEL, H100, **kw).run()  # type: ignore[arg-type]
    cal = afd.AfdPlanner(MODEL, H100, calibration=CAL, **kw).run()  # type: ignore[arg-type]
    assert cal["colocated"]["tpot_s"] > plain["colocated"]["tpot_s"]
    with pytest.raises(ValueError, match="--ffn-machine"):
        afd.AfdPlanner(MODEL, H100, ffn_calibration=CAL, **kw)  # type: ignore[arg-type]
