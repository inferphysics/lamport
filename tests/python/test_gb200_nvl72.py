"""Validation, vendor-totals, staging-tier, and wide-EP checks for ``machines/gb200-nvl72.yaml``.

Primary sources:
- https://www.nvidia.com/en-us/data-center/gb200-nvl72/
- https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/dgx-superpod-components.html
- https://docs.nvidia.com/networking/display/bf3dpu/specifications
- https://arxiv.org/abs/2607.16100 (Shen et al., July 2026)

See ``experiments/gb200/check.py`` for uncalibrated decode TPOT checks against published
SemiAnalysis InferenceMAX GB200 NVL72 disaggregated decode runs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
GB200 = ROOT / "machines" / "gb200-nvl72.yaml"


def test_gb200_nvl72_validates_and_matches_published_totals() -> None:
    report = machine.check(GB200)
    assert report.ok, [str(i) for i in report.issues]
    assert report.issues == ()
    assert report.unsourced == 0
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

    # Per-device paths and tiers (fastest first).
    paths = {p["id"]: p for p in data["device"]["paths"]}
    tiers = {t["name"]: t for t in data["device"]["tiers"]}
    assert [t["name"] for t in data["device"]["tiers"]] == ["hbm", "host", "nvme"]
    assert paths["hbm"]["read_bytes_per_s"] == pytest.approx(8e12)
    assert paths["nvlink_c2c"]["read_bytes_per_s"] == pytest.approx(450e9)
    assert paths["nvlink_c2c"]["write_bytes_per_s"] == pytest.approx(450e9)
    assert paths["nvlink_c2c"]["via"] == ["grace_lpddr5x"]
    pcie5_x16 = 32e9 * 16 * 128 / 130 / 8
    assert paths["pcie_storage"]["read_bytes_per_s"] == pytest.approx(pcie5_x16, rel=1e-12)
    assert paths["pcie_storage"]["via"] == ["bluefield3_pcie"]

    assert tiers["hbm"]["capacity_bytes"] == pytest.approx(186e9)
    assert tiers["host"]["capacity_bytes"] == pytest.approx(240e9)
    assert tiers["host"]["uses"] == ["scratch"]
    assert tiers["nvme"]["capacity_bytes"] == pytest.approx(3.84e12)
    assert tiers["nvme"]["uses"] == ["scratch"]
    assert not data["capabilities"]["decode_from_host"]

    # Shared nodes reflect the 2-GPU-per-Superchip sharing ratio.
    nodes = {n["id"]: n for n in data["shared_nodes"]}
    assert nodes["grace_lpddr5x"]["devices"] == [0, 1]
    assert nodes["grace_lpddr5x"]["bytes_per_s"] == pytest.approx(14e12 / 36, rel=1e-10)
    assert nodes["bluefield3_pcie"]["devices"] == [0, 1]
    assert nodes["bluefield3_pcie"]["bytes_per_s"] == pytest.approx(pcie5_x16, rel=1e-12)

    # Dense compute peaks (sparse figures halved per NVIDIA footnotes 1-2).
    peaks = data["device"]["compute"]["peak_flops_per_s"]
    assert peaks["fp4"] == pytest.approx(10e15)
    assert peaks["fp8"] == pytest.approx(5e15)
    assert peaks["bf16"] == pytest.approx(2.5e15)
    assert peaks["fp32"] == pytest.approx(80e12)


@pytest.mark.parametrize("mode", ["engine", "hal"])
def test_scratch_tiers_do_not_rescue_oversized_hbm_decode(mode: str) -> None:
    """Host LPDDR5X and local NVMe are scratch-only and cannot hold active weights or KV."""
    cm = _core.CostModel(str(ROOT / "models/llama-3.1-70b/config.json"), str(GB200))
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
    # 70B BF16 (~141 GB) + 256k tokens KV (~86 GB) exceeds 186 GB HBM3e.
    assert cm.place(plan, json.dumps({"contexts": [256 * 1024]}), mode) is None
    fits = cm.place(plan, json.dumps({"contexts": [4096]}), mode)
    assert fits is not None
    used = json.loads(fits)["step"]["capacity_used"]
    assert used.get("host", 0) == 0
    assert used.get("nvme", 0) == 0


def test_wide_ep_deepseek_and_streaming_bounds() -> None:
    """Wide expert parallelism (DP48+EP48) runs inside the 72-GPU NVLink 5 domain."""
    cm = _core.CostModel(str(ROOT / "models/deepseek-v3/config.json"), str(GB200))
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
