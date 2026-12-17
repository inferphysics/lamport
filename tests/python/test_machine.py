"""Machine files through the Python API, and parity between the Rust core and the reference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pytest
import yaml
from lamport import _core, detect, gpu_specs, machine, planner, public, sizing
from lamport.cli import main
from lamport.reference import machine as ref_machine
from lamport.reference import units as ref_units

ROOT = Path(__file__).resolve().parents[2]
MACHINES = sorted((ROOT / "machines").glob("*.yaml"))


@pytest.mark.parametrize("path", MACHINES, ids=lambda p: p.stem)
def test_public_machine_checks(path: Path) -> None:
    result = machine.check(path)
    assert result.ok, [str(i) for i in result.issues]
    assert result.machine.name == path.stem
    assert len(result.machine.sha256) == 64


@pytest.mark.parametrize("path", MACHINES, ids=lambda p: p.stem)
def test_rust_and_reference_agree(path: Path) -> None:
    rust = ref_machine.canonical(machine.load(path).data)
    ref = ref_machine.canonical(ref_machine.load(path))
    assert rust == ref


def test_rngd_card_hbm_moves_with_the_hbm_path() -> None:
    """furiosa-rngd8's card_hbm node sits behind only the PE's HBM path (issue #109): sweeping
    or calibrating HBM bandwidth scales the shared node by the same ratio, so a shared limit
    can move; a node another path also uses would not be touched."""

    def node_bw(d: dict[str, Any]) -> float:
        return float(next(n for n in d["shared_nodes"] if n["id"] == "card_hbm")["bytes_per_s"])

    m = machine.load(ROOT / "machines" / "furiosa-rngd8.yaml").data
    assert machine.exclusive_nodes(m, "hbm") == ["card_hbm"]
    assert machine.exclusive_nodes(m, "sram") == []
    assert machine.exclusive_nodes(m, "nowhere") == []

    v = sizing.vary(m, "tier.hbm.read_bytes_per_s", 3.0e12)
    assert node_bw(v) == pytest.approx(3.0e12)
    assert node_bw(m) == pytest.approx(1.5e12)  # the input is not modified

    sp = public.space(m, ("bw",))
    out, _ = public.apply(m, sp, np.array([0.5]))
    assert node_bw(out) == pytest.approx(0.75e12)

    shared = json.loads(json.dumps(m))
    sram = next(p for p in shared["device"]["paths"] if p["id"] == "sram")
    sram["via"] = ["card_hbm"]
    assert machine.exclusive_nodes(shared, "hbm") == []

    # A host DRAM behind PCIe is a separate resource, not the tier's own memory: calibrating or
    # sweeping the host tier must not move it (only per-unit nodes are scaled).
    gpu = machine.load(ROOT / "machines" / "h100x8-nvlink.yaml").data
    assert machine.exclusive_nodes(gpu, "pcie") == []


@pytest.mark.parametrize("path", MACHINES, ids=lambda p: p.stem)
def test_files_match_json_schema(path: Path) -> None:
    schema = json.loads((ROOT / "schemas" / "machine-v1.json").read_text(encoding="utf-8"))
    assert schema == machine.schema()
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f)

    # PyYAML reads YAML 1.1, where "638e12" is a string; the schema accepts strings only with a
    # unit suffix, so coerce bare-number strings the way a YAML 1.2 parser would.
    def fix(node: object) -> object:
        if isinstance(node, dict):
            return {k: fix(v) for k, v in node.items()}
        if isinstance(node, list):
            return [fix(v) for v in node]
        if isinstance(node, str):
            try:
                return float(node)
            except ValueError:
                return node
        return node

    jsonschema.validate(fix(doc), schema)


CASES = [
    ("bytes", "4KiB"),
    ("bytes", "250MB"),
    ("bytes", "2 GB"),
    ("bytes", "1.5TiB"),
    ("bytes", "1.2e3kB"),
    ("bytes_per_s", "18.75TB/s"),
    ("ns", "650"),
    ("ns", "2us"),
    ("flops_per_s", "638e12"),
    ("bytes", "4K"),
    ("bytes", "4kb"),
    ("bytes", "4Gb"),
    ("bytes", "2GBps"),
    ("bytes", "4 GiB/s"),
    ("bytes_per_s", "50GB"),
    ("bytes", "-1"),
    ("flops_per_s", "3TFLOPS"),
    ("bytes", "abc"),
    ("bytes", "1e400"),
]


@pytest.mark.parametrize(("dim", "text"), CASES)
def test_unit_parity(dim: str, text: str) -> None:
    try:
        rust: float | None = _core.parse_quantity(dim, text)
    except ValueError:
        rust = None
    try:
        ref: float | None = ref_units.parse(dim, text)
    except ValueError:
        ref = None
    assert rust == ref


def test_malformed_file_raises(tmp_path: Path) -> None:
    src = (ROOT / "machines" / "corsair-1card.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "bad.yaml"
    bad.write_text(src.replace("capacity_bytes: 250MB", "capacity_bytes: 250Mb"), encoding="utf-8")
    with pytest.raises(ValueError, match="Mb"):
        machine.load(bad)
    with pytest.raises(OSError):
        machine.load(tmp_path / "missing.yaml")


def test_cli_check(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", str(MACHINES[0])]) == 0
    assert ": ok" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("stem", "sku", "pcie_gen"),
    [
        ("l40sx8-pcie", "NVIDIA L40S", 4),
        ("h100x8-pcie", "NVIDIA H100 PCIe", 5),
    ],
)
def test_pcie_eight_gpu_hosts(stem: str, sku: str, pcie_gen: int) -> None:
    path = ROOT / "machines" / f"{stem}.yaml"
    check = machine.check(path)
    assert check.ok, [str(i) for i in check.issues]
    doc = check.machine.data
    spec = gpu_specs.SPECS[sku]
    assert doc["device_count"] == 8
    assert doc["device"]["tiers"][0]["kind"] == spec.memory_kind
    assert doc["device"]["paths"][0]["read_bytes_per_s"] == pytest.approx(spec.memory_bytes_per_s)
    assert doc["device"]["compute"]["peak_flops_per_s"] == dict(spec.peak_flops_per_s)
    (topo,) = doc["topology"]
    assert topo["level"] == "pcie" and topo["devices"] == 8
    assert topo["bytes_per_s"] == pytest.approx(
        detect.PCIE_LANE[pcie_gen] * 16 * detect.PCIE_ACHIEVED
    )
    res = planner.plan(
        ROOT / "models" / "qwen3-30b-a3b",
        path,
        concurrency=16,
        context=2048,
        weight_format="fp8",
        kv_format="fp8",
        mode="engine",
    )
    assert res is not None and res["ir"]["prediction"]["tpot_s"] > 0
