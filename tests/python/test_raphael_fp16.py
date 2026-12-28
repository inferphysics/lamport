"""Exercise the committed Radeon measurements and held-out checks without OpenCL."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from lamport import machine

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "experiments/raphael_fp16"
PROFILE = ROOT / "machines/raphael-fp16-1.yaml"


def replay(folder: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", str(folder / "replay.py"), *args],
        cwd=ROOT,
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )


def test_profile_predicts_decode_and_finds_the_kv_limit() -> None:
    report = machine.check(PROFILE)
    assert report.ok and not report.unsourced
    assert not report.machine.data["capabilities"]["decode_from_host"]
    check = replay(RUNS, "--planner")
    assert check.returncode == 0, check.stderr
    assert "+458,752 bytes per context step" in check.stdout
    rows = [s.split(", ") for s in check.stdout.splitlines() if s.split(",")[0].isdigit()]
    assert [int(row[0]) for row in rows] == [256, 512, 1024, 2048]
    assert abs(float(rows[0][3].rstrip("%"))) < 0.01
    assert float(rows[-1][2]) == pytest.approx(7116.56)
    assert float(rows[-1][3].rstrip("%")) == pytest.approx(-6.71, abs=0.01)


def copy_records(tmp_path: Path) -> Path:
    for pattern in ("*.py", "*.cl", "run-*.json", "PROTOCOL.md"):
        for source in RUNS.glob(pattern):
            shutil.copyfile(source, tmp_path / source.name)
    return tmp_path


def test_excluded_shapes_and_warmups_cannot_move_the_fit(tmp_path: Path) -> None:
    copy_records(tmp_path)
    before = replay(tmp_path, "--values")
    assert before.returncode == 0, before.stderr
    for path in tmp_path.glob("run-*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        for row in data["cases"]:
            name = row["name"]
            if name in {"half_stream", "attn_512", "attn_1024", "attn_2048"} or name.startswith(
                "m48_"
            ):
                # A much faster check must not become the training peak.
                row["ns"] = [[10 * i, 10 * i + 1] for i in range(len(row["ns"]))]
            else:
                for interval in row["ns"][: data["warmup"]]:
                    interval[1] = interval[0] + 1
        path.write_text(json.dumps(data), encoding="utf-8")
    after = replay(tmp_path, "--values")
    assert after.returncode == 0, after.stderr
    assert before.stdout == after.stdout


@pytest.mark.parametrize(
    "bad", ["alias", "clock", "interval", "shape", "result", "order", "source"]
)
def test_replay_detects_broken_record(tmp_path: Path, bad: str) -> None:
    path = copy_records(tmp_path) / "run-1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    row = data["cases"][0]
    if bad == "alias":
        buffers = data["pool"]["verified"]
        buffers[1]["sha256"] = buffers[0]["sha256"]
        reason = "alias"
    elif bad == "clock":
        data["device"]["max_clock_frequency"] = 1100
        reason = "published clock"
    elif bad == "interval":
        row["ns"][4][1] = row["ns"][4][0]
        reason = "timestamps"
    elif bad == "shape":
        row["shape"][0] += 1
        reason = "shape"
    elif bad == "result":
        row["max_abs"] = 1.0
        reason = "output error"
    elif bad == "order":
        data["cases"].reverse()
        reason = "order"
    else:
        (tmp_path / "kernels.cl").write_text("changed", encoding="utf-8")
        reason = "sources"
    path.write_text(json.dumps(data), encoding="utf-8")
    result = replay(tmp_path, "--values")
    assert result.returncode != 0
    assert "ValueError" in result.stderr and reason in result.stderr
