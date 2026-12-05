"""``lamport pd``: prefill/decode pool sizing. Both layouts are queued the same way (M/G/1 on
prefill); the verdict flips to disaggregation only when the TPOT target makes mixed prefill
steps the binding constraint (DistServe's regime)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from lamport import _core, disagg
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
H100X8 = ROOT / "machines" / "h100x8-nvlink.yaml"
LLAMA8 = ROOT / "models" / "llama-3.1-8b"


def _sizer(workload: str, ttft: float, tpot: float) -> disagg.Sizer:
    return disagg.Sizer(LLAMA8, H100X8, ROOT / "workloads" / f"{workload}.yaml",
                        ttft_target_s=ttft, tpot_target_s=tpot)  # fmt: skip


def test_loose_targets_colocate_tight_tpot_disaggregates() -> None:
    loose = _sizer("azure-conv-2023", 0.5, 0.05).run()
    assert loose["verdict"] == "colocate" and loose["ratio"] < 1
    tight = _sizer("azure-code-2023", 0.3, 0.008).run()
    assert tight["verdict"] == "disaggregate" and tight["ratio"] > 1 + disagg.TIE_BAND
    lay = tight["disaggregated"]
    used = sum(lay["instances"][k] * lay["pools"][k]["devices"] for k in ("prefill", "decode"))
    assert used == lay["devices_used"] <= 8


def test_every_reported_layout_meets_its_targets() -> None:
    s = _sizer("azure-code-2023", 0.3, 0.008)
    r = s.run()
    out_mean = r["lengths"]["output_mean"]
    co = r["colocated"]["pools"]["colocated"]
    assert co["ttft_s"] <= 0.3 + 1e-9 and co["tpot_s"] <= 0.008 + 1e-9
    batch = int(co["detail"].split()[1].rstrip(","))
    assert co["rate"] * out_mean * co["tpot_s"] <= batch + 1e-6  # Little's law: the batch holds it
    pre = r["disaggregated"]["pools"]["prefill"]
    assert pre["ttft_s"] == pytest.approx(0.3)  # prefill pool runs at the TTFT-limited load
    dec = r["disaggregated"]["pools"]["decode"]
    assert dec["tpot_s"] <= 0.008
    assert r["disaggregated"]["requests_per_s"] == pytest.approx(
        min(r["disaggregated"]["instances"]["prefill"] * pre["rate"],
            r["disaggregated"]["instances"]["decode"] * dec["rate"]))  # fmt: skip


def test_queueing_and_chunking_primitives() -> None:
    assert disagg.mg1_wait(0.0, 1.0, 1.0) == 0.0
    assert disagg.mg1_wait(0.5, 1.0, 1.0) == pytest.approx(0.5)  # M/D/1: rho / (2 (1 - rho))
    assert math.isinf(disagg.mg1_wait(1.0, 1.0, 1.0))
    cm = _core.CostModel(str(LLAMA8 / "config.json"), str(H100X8), "{}", None)
    one, n1 = disagg.prefill_time(cm, {"tp": 1}, 2048, 2048)
    two, n2 = disagg.prefill_time(cm, {"tp": 1}, 4096, 2048)
    assert (n1, n2) == (1, 2) and two > 2 * one  # the second chunk attends to the first


def test_needs_a_ttft_target_and_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(ValueError, match="TTFT target"):
        disagg.Sizer(LLAMA8, H100X8, ROOT / "workloads" / "azure-conv-2023.yaml")
    out = tmp_path / "pd.json"
    code = main(["pd", "--model", str(LLAMA8), "--machine", str(H100X8),
                 "--workload", str(ROOT / "workloads" / "azure-conv-2023.yaml"),
                 "--ttft-target-ms", "500", "--tpot-target-ms", "50", "-o", str(out)])  # fmt: skip
    assert code == 0
    assert "verdict: colocate" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["schema"] == "pd-sizing-v1"
    assert main(["pd", "--model", str(LLAMA8), "--machine", str(H100X8),
                 "--workload", str(ROOT / "workloads" / "azure-conv-2023.yaml")]) == 2  # fmt: skip
