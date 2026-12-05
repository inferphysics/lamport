"""``lamport detect``: machine files from nvidia-smi outputs for full-NVLink, NVLink-pair and
PCIe-only hosts; they validate and plan like the hand-written files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import detect, machine, planner
from lamport.cli import main

ROOT = Path(__file__).resolve().parents[2]


def _topo(n: int, link: str, pair_link: str | None = None) -> str:
    head = "\t" + "\t".join(f"GPU{i}" for i in range(n)) + "\tCPU Affinity\tNUMA Affinity\n"
    rows = []
    for i in range(n):
        cells = []
        for j in range(n):
            if i == j:
                cells.append(" X ")
            elif pair_link and i // 2 == j // 2:
                cells.append(pair_link)
            else:
                cells.append(link)
        rows.append(f"GPU{i}\t" + "\t".join(cells) + "\t0-55\t0\n")
    legend = "\nLegend:\n\n  X    = Self\n  NV#  = Connection traversing NVLinks\n"
    return head + "".join(rows) + legend


def _csv(n: int, name: str, mib: int, gen: int = 5) -> str:
    return "".join(f"{i}, {name}, {mib}, {gen}, 16\n" for i in range(n))


def test_eight_h100_nvlink_matches_the_handwritten_file(tmp_path: Path) -> None:
    gpus = detect.parse_gpus(_csv(8, "NVIDIA H100 80GB HBM3", 81559))
    doc = detect.machine(gpus, _topo(8, "NV18"), name="dgx", host_memory_bytes=2 * 1024**4)
    assert doc["device_count"] == 8
    assert doc["topology"] == [
        {**doc["topology"][0], "level": "nvlink", "devices": 8, "bytes_per_s": 450e9}
    ]
    out = tmp_path / "dgx.yaml"
    out.write_text(detect.to_yaml(doc), encoding="utf-8")
    assert machine.check(out).ok, machine.check(out)
    model, hand = ROOT / "models" / "llama-3.1-70b", ROOT / "machines" / "h100x8-nvlink.yaml"
    gen = planner.plan(model, out, concurrency=32, context=4096, mode="engine", groups=(1, 2))
    ref = planner.plan(model, hand, concurrency=32, context=4096, mode="engine", groups=(1, 2))
    assert gen is not None and ref is not None
    assert gen["ir"]["split"]["tp"] == ref["ir"]["split"]["tp"]
    g, r = gen["ir"]["prediction"]["tpot_s"], ref["ir"]["prediction"]["tpot_s"]
    assert abs(g / r - 1) < 0.02, (g, r)


def test_nvlink_pairs_give_two_levels() -> None:
    gpus = detect.parse_gpus(_csv(4, "NVIDIA H100 NVL", 95830))
    doc = detect.machine(gpus, _topo(4, "NODE", pair_link="NV12"), name="nvl")
    levels = [(lv["level"], lv["devices"]) for lv in doc["topology"]]
    assert levels == [("nvlink", 2), ("pcie", 2)]
    assert doc["topology"][1]["source"]["confidence"] == "assumed"


def test_pcie_only_host() -> None:
    gpus = detect.parse_gpus(_csv(4, "NVIDIA L40S", 46068, gen=4))
    doc = detect.machine(gpus, _topo(4, "PIX"), name="l40s")
    assert [lv["level"] for lv in doc["topology"]] == ["pcie"]
    assert doc["topology"][0]["bytes_per_s"] == pytest.approx(16 * 1.969e9 * 0.8)
    assert doc["device"]["tiers"][0]["kind"] == "gddr"
    assert doc["device"]["tiers"][1]["source"]["confidence"] == "assumed"  # host memory unknown


def test_refuses_unknown_mixed_or_odd_hosts() -> None:
    topo1 = _topo(2, "NV12")
    with pytest.raises(detect.DetectError, match="--gpu"):
        detect.machine(detect.parse_gpus(_csv(2, "NVIDIA A10G", 22731)), topo1, name="x")
    mixed = "0, NVIDIA L4, 23034, 4, 16\n1, NVIDIA L40S, 46068, 4, 16\n"
    with pytest.raises(detect.DetectError, match="mixed"):
        detect.machine(detect.parse_gpus(mixed), _topo(2, "PIX"), name="x")
    lopsided = _topo(3, "PIX").replace("GPU0\t X \tPIX", "GPU0\t X \tNV4")
    with pytest.raises(detect.DetectError, match="NVLink"):
        detect.machine(detect.parse_gpus(_csv(3, "NVIDIA L4", 23034)), lopsided, name="x")
    with pytest.raises(detect.DetectError, match="unexpected"):
        detect.parse_gpus("0, NVIDIA L4, lots, 4, 16\n")


def test_gpu_override_names_the_datasheet_entry() -> None:
    gpus = detect.parse_gpus(_csv(1, "NVIDIA H100", 81559))
    doc = detect.machine(gpus, "", name="h", gpu="NVIDIA H100 80GB HBM3")
    assert doc["device"]["paths"][0]["read_bytes_per_s"] == 3.35e12


def test_cli_from_saved_outputs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "gpus.csv").write_text(_csv(8, "NVIDIA H100 80GB HBM3", 81559), encoding="utf-8")
    (tmp_path / "topo.txt").write_text(_topo(8, "NV18"), encoding="utf-8")
    out = tmp_path / "m.yaml"
    code = main(["detect", "--from", str(tmp_path / "gpus.csv"), str(tmp_path / "topo.txt"),
                 "--name", "remote", "-o", str(out)])  # fmt: skip
    assert code == 0
    assert "wrote" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8").split("\n", 2)[2])["name"] == "remote"
