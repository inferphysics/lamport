"""lamport report: one Markdown file from a plan, sizing, calibration and machine file, with
every input's hash and warnings when the inputs don't belong together."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from lamport import report
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "llama-3.1-8b"
CORSAIR = ROOT / "machines" / "corsair-2card-bridged.yaml"
HOST = ROOT / "machines" / "h100-host.yaml"
PRICES = ROOT / "prices" / "illustrative-relative.yaml"
FORMATS = ["--weights", "mxint4", "--kv", "fp8"]


@pytest.fixture(scope="module")
def corsair(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("report")
    plan, sizing = d / "plan.json", d / "sizing.json"
    assert main(["plan", "--model", str(MODEL), "--machine", str(CORSAIR), "--concurrency", "4",
                 "--context", "2048", *FORMATS, "-o", str(plan)]) == 0  # fmt: skip
    assert main(["size", "--model", str(MODEL), "--machine", str(CORSAIR), "--prices", str(PRICES),
                 "--tpot-target-ms", "20,1e-3", "--ttft-target-ms", "5000", "--concurrency", "4",
                 "--context", "2048", *FORMATS, "--vary", "level.bridge.devices=1,2",
                 "--vary", "tier.lpddr.read_bytes_per_s=50GB/s,200GB/s",
                 "-o", str(sizing)]) == 0  # fmt: skip
    return {"plan": plan, "sizing": sizing}


def test_report_has_every_section(corsair: dict[str, Path]) -> None:
    text = report.build(corsair["plan"], sizing_path=corsair["sizing"], machine_path=CORSAIR)
    for heading in ("# llama-3.1-8b on corsair-2card-bridged", "## Recommended deployment",
                    "### Placement", "## Cheapest hardware meeting the targets", "## Calibration",
                    "## Assumptions", "## Inputs"):  # fmt: skip
        assert heading in text, heading
    assert "**Uncalibrated.**" in text
    sizing = text.split("## Cheapest hardware")[1].split("## Calibration")[0]
    assert "GB/s" in sizing and "e+" not in sizing  # values in machine-file units
    assert "no machine on the grid meets it" in sizing
    assert "TTFT" in text and "unloaded TTFT" in text
    # Assumptions come weakest first, and every input hash is printed.
    assumptions = text.split("## Assumptions")[1]
    assert assumptions.index("| assumed |") < assumptions.index("| vendor_doc |")
    assert "Warning" not in text
    assert text.count("`") > 10 and "sha256" in text.lower()


def test_report_warns_about_mismatched_inputs(corsair: dict[str, Path]) -> None:
    text = report.build(corsair["plan"], machine_path=HOST)
    assert "is not the one the plan used" in text


def test_report_shows_calibration(tmp_path: Path) -> None:
    kit = tmp_path / "kit.yaml"
    assert main(["calibrate", "kit", str(HOST), "-o", str(kit)]) == 0
    m = yaml.safe_load(kit.read_text(encoding="utf-8"))
    m["bandwidth"] = [{"tier": "hbm", "bytes": b, "seconds": b / 2.5e12} for b in (1e9, 4e9, 8e9)]
    m["layers"] = [{"kind": "decode", "flops": f, "peak_flops_per_s": 989.5e12,
                    "seconds": 6e-6 + f / (989.5e12 * 0.6)}
                   for f in (1e11, 1e12, 4e12)]  # fmt: skip
    m["steps"] = [{"batch": b, "seconds": 0.005 + 4e-6 * b, "predicted_device_seconds": 0.005}
                  for b in (1, 4, 16)]  # fmt: skip
    m["collectives"] = []
    measured, calib = tmp_path / "measured.yaml", tmp_path / "h100.calib.yaml"
    measured.write_text(yaml.safe_dump(m), encoding="utf-8")
    assert main(["calibrate", "fit", str(measured), "-o", str(calib)]) == 0
    plain, cal = tmp_path / "plain.json", tmp_path / "cal.json"
    base = ["plan", "--model", str(MODEL), "--machine", str(HOST), "--concurrency", "1",
            "--context", "1024"]  # fmt: skip
    assert main([*base, "-o", str(plain)]) == 0
    assert main([*base, "--calibration", str(calib), "-o", str(cal)]) == 0
    text = report.build(cal, calibration_path=calib)
    assert "95% intervals" in text and "hbm read bandwidth" in text and "Warning" not in text
    assert "2.5e+12" in text  # the fitted HBM bandwidth
    assert "made without this calibration" in report.build(plain, calibration_path=calib)


def test_cli(corsair: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "r.md"
    assert main(["report", str(corsair["plan"]), "--sizing", str(corsair["sizing"]),
                 "--machine", str(CORSAIR), "--title", "Pilot report",
                 "-o", str(out)]) == 0  # fmt: skip
    assert out.read_text(encoding="utf-8").startswith("# Pilot report")
    assert main(["report", str(corsair["sizing"]), "-o", str(out)]) == 2
    assert "not a plan-v1 file" in capsys.readouterr().err
