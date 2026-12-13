"""``lamport detect``: machine files from nvidia-smi outputs for full-NVLink, NVLink-pair and
PCIe-only hosts; they validate and plan like the hand-written files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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


# ------------------------------------------------------------------------------------- AMD

BDFS = [
    "0000:1b:00.0",
    "0000:3d:00.0",
    "0000:4e:00.0",
    "0000:5f:00.0",
    "0000:9d:00.0",
    "0000:bd:00.0",
    "0000:cd:00.0",
    "0000:dd:00.0",
]


def _amd_static(n: int, name: str = "AMD Instinct MI300X", *, legacy: bool = False) -> str:
    """``amd-smi static --asic --bus --vram --json``: ROCm 7 shape (from a real MI300X capture,
    huggingface/dell-ai test fixture) or the ROCm 6.0 shape."""
    gpus = []
    for i in range(n):
        asic = {
            "market_name": name,
            "device_id": "0x74a1",
            "asic_serial": f"0x28246CE5673B4A{i:02X}",
            "oam_id": [1, 0, 3, 2, 6, 7, 5, 4][i % 8],
            "target_graphics_version": "gfx942",
        }
        if legacy:
            bus = {
                "bdf": BDFS[i % 8],
                "max_pcie_speed": 32,
                "max_pcie_lanes": 16,
                "pcie_interface_version": 5,
                "slot_type": "OAM",
            }
            vram = {"vram_type": "HBM", "vram_vendor": "SAMSUNG", "vram_size_mb": 196592}
        else:
            bus = {
                "bdf": BDFS[i % 8],
                "max_pcie_width": 16,
                "max_pcie_speed": {"value": 32, "unit": "GT/s"},
                "pcie_levels": "N/A",
                "pcie_interface_version": "Gen 5",
                "slot_type": "OAM",
            }
            vram = {
                "type": "HBM",
                "vendor": "SAMSUNG",
                "size": {"value": 196592, "unit": "MB"},
                "bit_width": 8192,
                "max_bandwidth": {"value": 5325, "unit": "GB/s"},
            }
        gpus.append({"gpu": i, "asic": asic, "bus": bus, "vram": vram})
    return json.dumps(gpus if legacy else {"gpu_data": gpus})


def _amd_topo(n: int, kind: str = "XGMI", *, legacy: bool = False) -> str:
    """``amd-smi topology --json``: ROCm 6.1.1+ ``links`` lists, or the 6.0 per-GPU maps."""
    rows: list[dict[str, Any]] = []
    for i in range(n):
        t = {j: "SELF" if i == j else kind for j in range(n)}
        if legacy:
            rows.append(
                {
                    "gpu": i,
                    "link_type": {f"gpu_{j}": v for j, v in t.items()},
                    "hops": {f"gpu_{j}": int(i != j) for j in range(n)},
                    "weight": {f"gpu_{j}": 0 if i == j else 15 for j in range(n)},
                }
            )
        else:
            rows.append(
                {
                    "gpu": i,
                    "bdf": BDFS[i % 8],
                    "links": [
                        {
                            "gpu": j,
                            "bdf": BDFS[j % 8],
                            "weight": 0 if i == j else 15,
                            "link_status": "ENABLED",
                            "link_type": v,
                            "num_hops": int(i != j),
                            "bandwidth": "N/A" if i == j else "50000-100000",
                        }
                        for j, v in t.items()
                    ],
                }
            )
    return json.dumps(rows)


@pytest.mark.parametrize("legacy", [False, True])
def test_eight_mi300x_xgmi_mesh(tmp_path: Path, *, legacy: bool) -> None:
    doc = detect.machine_amd(_amd_static(8, legacy=legacy), _amd_topo(8, legacy=legacy),
                             name="mi300x", host_memory_bytes=2 * 1024**4)  # fmt: skip
    (lv,) = doc["topology"]
    assert (lv["level"], lv["devices"]) == ("xgmi", 8)
    assert (lv["bytes_per_s"], lv["link_bytes_per_s"]) == (448e9, 64e9)
    assert doc["device"]["tiers"][0]["capacity_bytes"] == 196592 * 1024**2
    assert doc["device"]["paths"][1]["read_bytes_per_s"] == pytest.approx(16 * 3.938e9 * 0.8)
    assert doc["device"]["compute"]["peak_flops_per_s"]["fp8"] == 2614.9e12
    out = tmp_path / "mi300x.yaml"
    out.write_text(detect.to_yaml(doc), encoding="utf-8")
    assert machine.check(out).ok, machine.check(out)


def test_mesh_groups_use_one_link_per_peer() -> None:
    """On xGMI a TP-2 pair shares one 64 GB/s link; TP-8 uses all seven (448 GB/s)."""
    from lamport.reference.costmodel import MachineView  # noqa: PLC0415

    doc = detect.machine_amd(_amd_static(8), _amd_topo(8), name="m")
    mv = MachineView(doc)
    assert [mv.level_for(k)[1] for k in (2, 4, 8)] == [64e9, 192e9, 448e9]
    nv = detect.machine(detect.parse_gpus(_csv(8, "NVIDIA H100 80GB HBM3", 81559)),
                        _topo(8, "NV18"), name="h")  # fmt: skip
    assert MachineView(nv).level_for(2)[1] == 450e9  # switched: every group gets the full rate


def test_amd_pcie_only_and_names() -> None:
    doc = detect.machine_amd(_amd_static(4, "AMD Instinct MI210"), _amd_topo(4, "PCIE"),
                             name="mi210")  # fmt: skip
    assert [lv["level"] for lv in doc["topology"]] == ["pcie"]
    assert doc["device"]["tiers"][0]["kv_formats"] == ["bf16"]
    assert detect.amd_name("MI300X-O") == "AMD Instinct MI300X"
    assert detect.amd_name("AMD Instinct Mi325X VF") == "AMD Instinct MI325X"
    assert detect.amd_name("AMD Instinct MI300X HF") == "AMD Instinct MI300X HF"  # refused
    single = detect.machine_amd(_amd_static(1, "AMD Instinct MI355X"), "", name="one")
    assert single["device_count"] == 1 and single["topology"][0]["level"] == "node"


def test_amd_refusals() -> None:
    with pytest.raises(detect.DetectError, match="no datasheet entry"):
        detect.machine_amd(_amd_static(2, "AMD Instinct MI250X / MI250"), _amd_topo(2), name="x")
    with pytest.raises(detect.DetectError, match="no datasheet entry"):
        detect.machine_amd(_amd_static(2, "MI308X"), _amd_topo(2), name="x")
    shared = json.loads(_amd_static(2))
    shared["gpu_data"][1]["asic"]["asic_serial"] = shared["gpu_data"][0]["asic"]["asic_serial"]
    with pytest.raises(detect.DetectError, match="partitioned"):
        detect.parse_amd_static(json.dumps(shared))
    vf = json.loads(_amd_static(1, "AMD Instinct MI300X VF"))
    vf["gpu_data"][0]["bus"]["max_pcie_width"] = "N/A"
    with pytest.raises(detect.DetectError, match="SR-IOV"):
        detect.parse_amd_static(json.dumps(vf))
    with pytest.raises(detect.DetectError, match="no GPUs"):
        detect.parse_amd_static('{"cpu_data": []}')
    with pytest.raises(detect.DetectError, match="2 of 4"):
        detect.parse_amd_topology(_amd_topo(2), detect.parse_amd_static(_amd_static(4)))


def test_cli_from_saved_amd_outputs(tmp_path: Path) -> None:
    (tmp_path / "static.json").write_text(_amd_static(8), encoding="utf-8")
    (tmp_path / "topo.json").write_text(_amd_topo(8), encoding="utf-8")
    out = tmp_path / "m.yaml"
    code = main(["detect", "--from", str(tmp_path / "static.json"), str(tmp_path / "topo.json"),
                 "--name", "mi300x", "-o", str(out)])  # fmt: skip
    assert code == 0
    doc = json.loads(out.read_text(encoding="utf-8").split("\n", 2)[2])
    assert doc["topology"][0]["level"] == "xgmi"


def test_datasheet_build_has_no_measured_figure() -> None:
    """A machine built from a hand-written GPU list was measured nowhere (issue #67)."""
    gpus = [detect.Gpu(i, "NVIDIA H200", 143771, 5, 16) for i in range(8)]
    links = [[i != j for j in range(8)] for i in range(8)]
    doc = detect.machine(
        gpus, links, name="h200", host_memory_bytes=2 * 1024**4, measured_on_host=False
    )
    assert '"measured"' not in detect.to_yaml(doc)
    hbm, host = doc["device"]["tiers"]
    assert hbm["source"]["confidence"] == host["source"]["confidence"] == "assumed"
    assert "not measured on a host" in hbm["source"]["ref"]
    # The same inputs from a real host keep their measured labels, and every number is equal.
    real = detect.machine(gpus, links, name="h200", host_memory_bytes=2 * 1024**4)
    assert real["device"]["tiers"][0]["source"]["confidence"] == "measured"
    assert real["device"]["tiers"][0]["capacity_bytes"] == hbm["capacity_bytes"]


def test_shipped_datasheet_machines_are_current() -> None:
    """The machine files built from datasheets match tools/datasheet_machines.py."""
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415

    root = Path(__file__).resolve().parents[2]
    script = root / "tools" / "datasheet_machines.py"
    out = subprocess.run(
        [sys.executable, str(script), "--check"], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stdout + out.stderr
