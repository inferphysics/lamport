"""The datasheet table: entries added for issue #3, and ``lamport detect`` on them."""

from __future__ import annotations

import pytest
from lamport import detect, gpu_specs

RTX_PRO_6000 = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"


def test_rtx_pro_6000_blackwell_workstation_entry() -> None:
    """NVIDIA RTX PRO Blackwell GPU architecture whitepaper v1.1, Appendix A Table 4.

    Table 4 prints dense/sparse pairs; the dense column is used, which is the FP32-accumulate
    rate, as for the existing GeForce RTX 5090 row. The 96 GB card has no NVLink.
    """
    spec = gpu_specs.SPECS[RTX_PRO_6000]
    assert spec.memory_bytes_per_s == pytest.approx(1792e9)  # 96 GB GDDR7
    assert spec.memory_kind == "gddr"
    flops = spec.peak_flops_per_s
    assert set(flops) == {"bf16", "fp16", "fp8", "fp4"}
    assert flops["bf16"] == pytest.approx(503.8e12)
    assert flops["fp16"] == pytest.approx(503.8e12)
    assert flops["fp8"] == pytest.approx(1007.6e12)
    assert flops["fp4"] == pytest.approx(2015.2e12)
    assert spec.kv_formats == ["bf16", "fp8"]
    assert spec.link_bytes_per_s is None
    assert "RTX PRO Blackwell" in spec.source and "Table 4" in spec.source


def test_detect_finds_the_rtx_pro_6000_by_its_nvidia_smi_name() -> None:
    """The key is the exact string ``nvidia-smi --query-gpu=name`` prints (driver 580.x)."""
    gpus = detect.parse_gpus(f"0, {RTX_PRO_6000}, 97258, 5, 16\n")
    doc = detect.machine(gpus, "", name="rtx-pro-6000")
    assert doc["device"]["tiers"][0]["kind"] == "gddr"
    assert doc["device"]["paths"][0]["read_bytes_per_s"] == pytest.approx(1792e9)
    assert doc["device"]["compute"]["peak_flops_per_s"]["fp4"] == pytest.approx(2015.2e12)


TESLA_T4 = "Tesla T4"


def test_tesla_t4_entry() -> None:
    """NVIDIA T4 Tensor Core GPU datasheet (t4-tensor-core-datasheet-951643.pdf) p.1.

    Turing (sm_75) has no native BF16 or FP8 matrix units and no NVLink.
    """
    spec = gpu_specs.SPECS[TESLA_T4]
    assert spec.memory_bytes_per_s == pytest.approx(300e9)  # 16 GB GDDR6
    assert spec.memory_kind == "gddr"
    assert dict(spec.peak_flops_per_s) == {"fp16": pytest.approx(65e12)}
    assert spec.kv_formats == ["fp16"]
    assert spec.link_bytes_per_s is None
    assert "t4-tensor-core-datasheet-951643.pdf" in spec.source


def test_detect_finds_tesla_t4_by_its_nvidia_smi_name() -> None:
    """The key is the exact string ``nvidia-smi --query-gpu=name`` prints on Tesla T4."""
    gpus = detect.parse_gpus(f"0, {TESLA_T4}, 15360, 5, 16\n")
    doc = detect.machine(gpus, "", name="tesla-t4")
    assert doc["device"]["tiers"][0]["kind"] == "gddr"
    assert doc["device"]["tiers"][0]["kv_formats"] == ["fp16"]
    assert doc["device"]["paths"][0]["read_bytes_per_s"] == pytest.approx(300e9)
    assert doc["device"]["compute"]["peak_flops_per_s"]["fp16"] == pytest.approx(65e12)
