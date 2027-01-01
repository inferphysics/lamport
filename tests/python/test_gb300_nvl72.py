"""Validation, vendor-totals, Grace LPDDR5X offload, and wide-EP checks for ``gb300-nvl72.yaml``.

Primary sources:
- https://www.nvidia.com/en-eu/data-center/gb300-nvl72
- https://www.nvidia.com/en-sg/data-center/dgx-gb300
- https://docs.nvidia.com/dgx/dgxgb200-user-guide/hardware.html
- https://docs.nvidia.com/dgx/dgxgb200-user-guide/networking.html

See ``experiments/gb300/check.py`` for uncalibrated decode TPOT checks fetched at run time from
published SemiAnalysis InferenceMAX GB300 disaggregated decode runs.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from lamport import _core, machine, planner

ROOT = Path(__file__).resolve().parents[2]
GB300 = ROOT / "machines" / "gb300-nvl72.yaml"


def test_gb300_nvl72_validates_and_matches_published_totals() -> None:
    report = machine.check(GB300)
    assert report.ok, [str(i) for i in report.issues]
    assert report.issues == ()
    assert report.unsourced == 0
    # The compute block (uncalibrated efficiencies) and the carried-over NVLink hop
    # latency are assumed; every other figure is vendor_doc.
    assert report.weakest_confidence == "assumed"

    data = report.machine.data
    assert data["device_count"] == 72
    assert len(data["topology"]) == 1
    topo = data["topology"][0]
    assert topo["level"] == "nvlink"
    assert topo["devices"] == 72
    assert topo["bytes_per_s"] == pytest.approx(900e9)
    assert topo["hop_ns"] == pytest.approx(792.0)
    assert not topo["shared"]

    paths = {p["id"]: p for p in data["device"]["paths"]}
    tiers = {t["name"]: t for t in data["device"]["tiers"]}
    assert [t["name"] for t in data["device"]["tiers"]] == [
        "hbm",
        "lpddr5x",
        "nvme",
        "nvme_boot",
    ]
    assert paths["hbm"]["read_bytes_per_s"] == pytest.approx(8e12)
    assert paths["nvlink_c2c"]["read_bytes_per_s"] == pytest.approx(450e9)
    assert paths["nvlink_c2c"]["write_bytes_per_s"] == pytest.approx(450e9)
    assert paths["nvlink_c2c"]["via"] == ["grace_lpddr5x"]
    pcie5_x16 = 32e9 * 16 * 128 / 130 / 8
    assert paths["pcie_storage"]["read_bytes_per_s"] == pytest.approx(pcie5_x16, rel=1e-12)
    assert paths["pcie_storage"]["via"] == ["bluefield3_pcie"]

    # Blackwell Ultra: 288 GB HBM3e per GPU, up from the GB200's 186 GB.
    assert tiers["hbm"]["capacity_bytes"] == pytest.approx(288e9)
    assert tiers["lpddr5x"]["kind"] == "lpddr"
    assert tiers["lpddr5x"]["path"] == "nvlink_c2c"
    assert tiers["lpddr5x"]["capacity_bytes"] == pytest.approx(240e9)
    assert tiers["lpddr5x"]["uses"] == ["weights", "kv"]
    assert tiers["lpddr5x"]["kv_formats"] == ["bf16", "fp16", "fp8"]
    assert tiers["nvme"]["capacity_bytes"] == pytest.approx(3.84e12)
    assert tiers["nvme"]["uses"] == ["scratch"]
    assert data["capabilities"]["decode_from_host"] is True

    # Grace LPDDR5X is shared by a Superchip pair; the tray's single BlueField-3 by 4 GPUs.
    nodes = {n["id"]: n for n in data["shared_nodes"]}
    assert nodes["grace_lpddr5x"]["devices"] == [0, 1]
    assert nodes["grace_lpddr5x"]["bytes_per_s"] == pytest.approx(14e12 / 36, rel=1e-10)
    assert nodes["bluefield3_pcie"]["devices"] == [0, 1, 2, 3]
    assert nodes["bluefield3_pcie"]["bytes_per_s"] == pytest.approx(pcie5_x16, rel=1e-12)

    # Dense compute peaks (sparse figures halved per NVIDIA's footnotes). Blackwell Ultra
    # raises dense FP4 to 15 PFLOPS and cuts INT8 to 165 TOPS per GPU.
    peaks = data["device"]["compute"]["peak_flops_per_s"]
    assert peaks["fp4"] == pytest.approx(15e15)
    assert peaks["fp8"] == pytest.approx(5e15)
    assert peaks["int8"] == pytest.approx(165e12)
    assert peaks["bf16"] == pytest.approx(2.5e15)
    assert peaks["fp32"] == pytest.approx(80e12)


def test_gb300_nvl72_networking_and_boot_storage_specs() -> None:
    """ConnectX-8 IB, the single BlueField-3's two ports, and M.2 boot NVMe match NVIDIA docs."""
    data = machine.load(GB300).data
    paths = {p["id"]: p for p in data["device"]["paths"]}
    tiers = {t["name"]: t for t in data["device"]["tiers"]}
    nodes = {n["id"]: n for n in data["shared_nodes"]}

    assert set(paths) == {
        "hbm",
        "nvlink_c2c",
        "pcie_storage",
        "cx8_ib",
        "storage_roce",
        "inband_roce",
    }
    assert set(nodes) == {
        "grace_lpddr5x",
        "bluefield3_pcie",
        "bluefield3_storage_nic",
        "bluefield3_inband_nic",
    }
    assert tiers["nvme_boot"]["capacity_bytes"] == pytest.approx(480e9)
    assert tiers["nvme_boot"]["read_bytes_per_s"] == pytest.approx(
        32e9 * 4 * 128 / 130 / 8, rel=1e-12
    )
    assert tiers["nvme_boot"]["uses"] == ["scratch"]
    # ConnectX-8 doubles the GB200's ConnectX-7 scale-out rate to 800 Gb/s per GPU.
    assert paths["cx8_ib"]["read_bytes_per_s"] == pytest.approx(100e9)
    assert paths["cx8_ib"]["write_bytes_per_s"] == pytest.approx(100e9)
    assert paths["storage_roce"]["read_bytes_per_s"] == pytest.approx(25e9)
    assert paths["storage_roce"]["via"] == ["bluefield3_pcie", "bluefield3_storage_nic"]
    assert paths["inband_roce"]["read_bytes_per_s"] == pytest.approx(25e9)
    assert paths["inband_roce"]["via"] == ["bluefield3_pcie", "bluefield3_inband_nic"]
    assert nodes["bluefield3_storage_nic"]["devices"] == [0, 1, 2, 3]
    assert nodes["bluefield3_storage_nic"]["bytes_per_s"] == pytest.approx(25e9)
    assert nodes["bluefield3_inband_nic"]["devices"] == [0, 1, 2, 3]
    assert nodes["bluefield3_inband_nic"]["bytes_per_s"] == pytest.approx(25e9)


@pytest.mark.parametrize("mode", ["engine", "hal"])
def test_grace_lpddr5x_offload_and_nvme_scratch_boundary(mode: str) -> None:
    """Grace LPDDR5X accepts weight/KV offload over coherent NVLink-C2C; NVMe stays scratch-only."""
    cm = _core.CostModel(str(ROOT / "models/llama-3.1-70b/config.json"), str(GB300))
    plan = json.dumps(
        {
            "tp": 1,
            "dp": 1,
            "pp": 1,
            "weight_format": "bf16",
            "kv_format": "bf16",
            "act_format": "bf16",
            "default_placement": {"hbm": 1.0},
            "placement": {"kv": {"hbm": 1.0}},
        }
    )
    # 70B BF16 (~141 GB) + 256k tokens KV (~86 GB) fits the GB300's 288 GB HBM3e, where the
    # GB200's 186 GB forced a spill; placement still reads a share over NVLink-C2C in
    # parallel. A 1M-token context must spill onto Grace LPDDR5X for capacity.
    resident = cm.place(plan, json.dumps({"contexts": [256 * 1024]}), mode)
    assert resident is not None
    used = json.loads(resident)["step"]["capacity_used"]
    assert used.get("hbm", 0) < 288e9
    assert used.get("nvme", 0) == 0
    resident_lpddr = used.get("lpddr5x", 0)

    offloaded = cm.place(plan, json.dumps({"contexts": [1024 * 1024]}), mode)
    assert offloaded is not None
    used = json.loads(offloaded)["step"]["capacity_used"]
    assert used.get("lpddr5x", 0) > resident_lpddr
    assert used.get("nvme", 0) == 0

    # Exceeding HBM3e + Grace LPDDR5X (288 GB + 240 GB) remains infeasible; NVMe cannot rescue it.
    assert cm.place(plan, json.dumps({"contexts": [1_600_000]}), mode) is None


def test_planner_offloads_to_grace_lpddr5x_over_nvlink_c2c() -> None:
    """End-to-end planner uses Grace LPDDR5X over NVLink-C2C when weights exceed single-GPU HBM."""
    result = planner.plan(
        ROOT / "models" / "llama-3.1-70b",
        GB300,
        concurrency=1,
        context=4096,
        devices=1,
    )
    assert result is not None
    ir = result["ir"]
    assert ir["prediction"]["feasible"]
    # Parallel HBM + NVLink-C2C reads place a share of weights on lpddr5x.
    shares = [
        tiers.get("lpddr5x", 0.0)
        for stage in ir["placement"]
        for cls, tiers in stage["classes"].items()
        if cls != "kv"
    ]
    assert max(shares) > 0


def test_wide_ep_deepseek_and_streaming_bounds() -> None:
    """Wide expert parallelism (DP48+EP48) runs inside the 72-GPU NVLink 5 domain."""
    cm = _core.CostModel(str(ROOT / "models/deepseek-v3/config.json"), str(GB300))
    plan = json.dumps(
        {
            "tp": 1,
            "dp": 48,
            "pp": 1,
            "expert_parallel": True,
            "weight_format": "fp8",
            "kv_format": "bf16",
            "act_format": "bf16",
            "default_placement": {"hbm": 1.0},
            "placement": {"kv": {"hbm": 1.0}},
        }
    )
    state = json.dumps({"contexts": [1382.0] * 1024})
    step = json.loads(cm.step(plan, state))
    assert step["feasible"]
    assert step["tpot"] > 0.0

    # Streaming analysis reports both NVLink-C2C and BlueField-3 PCIe storage paths.
    analysis = json.loads(cm.analyse(plan, state, tpot_target_s=step["tpot"] + 0.005))
    paths = {entry["path"] for entry in analysis["streaming"]}
    assert {"nvlink_c2c", "pcie_storage"} <= paths


def test_check_script_evaluates_fetched_record_without_embedded_data() -> None:
    """``experiments/gb300/check.py`` fetches by record ID and parses API-shaped records."""
    path = ROOT / "experiments" / "gb300" / "check.py"
    spec = importlib.util.spec_from_file_location("gb300_check", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    synthetic: dict[str, Any] = {
        "id": "0",
        "hardware": "gb300",
        "precision": "fp8",
        "decode_tp": 8,
        "decode_ep": 1,
        "num_decode_gpu": 8,
        "decode_dp_attention": False,
        "isl": 1024,
        "osl": 1024,
        "conc": 4,
        "run_url": "https://example.invalid/run/0",
        "metrics": {"mean_tpot": 0.010},
    }
    label, pred_ms, obs_ms, url = mod.evaluate_record("deepseek-v3", synthetic)
    assert "TP8" in label and pred_ms > 0.0 and obs_ms == pytest.approx(10.0)
    assert url == "https://example.invalid/run/0"
