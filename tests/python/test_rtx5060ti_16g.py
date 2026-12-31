"""The RTX 5060 Ti compute peaks replay from the raw samples, and damaged samples are refused."""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "experiments/rtx5060ti_16g"
MACHINE = ROOT / "machines/rtx5060ti-16g-1.yaml"


def replay(runs: Path, machine: Path = MACHINE) -> subprocess.CompletedProcess[str]:
    script = [sys.executable, "-B", str(DATA / "replay.py")]
    command = [*script, "--runs", str(runs), "--machine", str(machine)]
    return subprocess.run(command, capture_output=True, text=True, check=False, timeout=60)


def test_machine_file_replays() -> None:
    result = replay(DATA)
    assert result.returncode == 0, result.stderr
    assert "compute peaks match" in result.stdout


def test_source_keeps_the_measured_rates() -> None:
    measured = re.findall(r"measured (\S+) TFLOP/s", replay(DATA).stdout)
    assert len(measured) == 4
    compute = yaml.safe_load(MACHINE.read_text("utf-8"))["device"]["compute"]
    assert f"{', '.join(measured)} TFLOP/s" in compute["source"]["ref"]


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("dropped", "samples"),
        ("kernel", "kernel changed"),
        ("order", "order"),
        ("cycles", "more work per clock"),
        ("clock", "clock above"),
        ("slower", "machine file has"),
    ],
)
def test_damaged_samples_are_refused(tmp_path: Path, fault: str, reason: str) -> None:
    for i in range(5):
        path = tmp_path / f"run-{i}.json"
        shutil.copyfile(DATA / path.name, path)
        run = json.loads(path.read_text("utf-8"))
        fp16 = run["cases"]["fp16"]
        if fault == "dropped":
            fp16["ms"].pop()
        elif fault == "kernel":
            fp16["ptx_sha256"] = "0" * 64
        elif fault == "order":
            run["cases"] = dict(sorted(run["cases"].items()))
        elif fault == "cycles":
            fp16["sm_cycles"] = [c // 4 for c in fp16["sm_cycles"]]
        else:
            scale = 0.25 if fault == "clock" else 1.1
            fp16["ms"] = [t * scale for t in fp16["ms"]]
            if fault == "slower":  # at the same clock, so less work per clock
                fp16["sm_cycles"] = [c * scale for c in fp16["sm_cycles"]]
        path.write_text(json.dumps(run), "utf-8")
    result = replay(tmp_path)
    assert result.returncode != 0 and reason in result.stderr, result.stderr
