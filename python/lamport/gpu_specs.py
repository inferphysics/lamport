"""Datasheet figures for GPUs ``lamport detect`` recognises. NVIDIA entries are keyed by the
exact name ``nvidia-smi --query-gpu=name`` reports (NVIDIA driver 580.95.05 supported-chips
list); AMD entries by the ``amd-smi`` market name normalised by ``detect.amd_name`` (the names
in libdrm's ``amdgpu.ids``, which ``amd-smi`` reports).

All FLOPS are **dense**: where NVIDIA prints a sparse figure, it is halved per NVIDIA's own
footnote ("Dense is 1/2 sparse spec shown"). Memory bandwidth is the datasheet value (decimal
units). NVLink is per direction (NVIDIA prints bidirectional totals). GeForce/Ada figures are the
FP32-accumulate tensor rate, which LLM matmuls use. B200 and GB200 per-GPU figures are NVIDIA's
8-GPU (HGX) and 2-GPU (Superchip) figures divided by the GPU count, as NVIDIA publishes no
per-GPU numbers.

AMD figures are the dense rows of AMD's data sheets. AMD prints fabric bandwidth as
bidirectional; it is halved here. Infinity Fabric is a point-to-point mesh, so AMD entries also
give the per-peer link (``link_peer_bytes_per_s``): a group of k GPUs uses k - 1 links.

Only SKUs with primary sources are listed; anything else is an error in ``lamport detect``,
not a guess. Not listed for that reason: A10G (no NVIDIA/AWS tensor figures), RTX 6000 Ada
(dense rates not published), MI300A (APU sharing HBM with the CPU; AMD's peer bandwidth figures
disagree), MI250X/MI250 (two GCDs per package with an in-package link plus external links, not
one uniform level; MI250 link count unclear), MI100 (AMD documents give two BF16 rates),
MI308X and the HF/VF variants (no public data sheet).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

T = 1e12
G = 1e9


@dataclass(frozen=True)
class GpuSpec:
    """Datasheet figures for one GPU SKU."""

    memory_bytes_per_s: float
    memory_kind: str  # machine-file tier kind: hbm or gddr
    peak_flops_per_s: Mapping[str, float]  # dense, by number format
    kv_formats: list[str]
    link_bytes_per_s: float | None  # GPU-to-GPU fabric (NVLink, xGMI), per direction, per GPU
    source: str
    link_source: str = ""
    link_peer_bytes_per_s: float | None = None  # mesh fabrics: the direct link to each peer


_HOPPER_KV = ["bf16", "fp8"]
_AMPERE_KV = ["bf16"]
_TURING_KV = ["fp16"]

H100_PAGE = "NVIDIA H100 product page spec table (sparse figures halved per its footnote)"
H100_DS = "NVIDIA H100 datasheet (2023-02-23) p.1, H100 PCIe column (sparse halved)"
H100_NVL = "NVIDIA H100 NVL product brief PB-11773-001_v01, Table 2 (sparse halved)"
H200_PAGE = "NVIDIA H200 product page (sparse halved; marked preliminary)"
HGX_PAGE = "NVIDIA HGX B200 page and DGX B200 page, 8-GPU figures / 8 (sparse halved)"
GB200_PAGE = "NVIDIA GB200 NVL72 page, Superchip figures / 2 (sparse halved)"
GH200_DS = (
    "NVIDIA GH200 Grace Hopper Superchip datasheet, spec table: 96GB HBM3 at up to 4TB/s; dense "
    "BFLOAT16/FP16 990 and FP8 1,979 teraFLOPS"
)
A100_DS = "NVIDIA A100 datasheet (nvidia-a100-datasheet-us-nvidia-1758950-r4-web) p.1"
L40S_PAGE = "NVIDIA L40S product page (dense column)"
ADA_WP = "NVIDIA Ada GPU architecture whitepaper v2.1, appendices (FP32-accumulate rates)"
BW_WP = "NVIDIA RTX Blackwell GPU architecture whitepaper, Table 3 (FP32-accumulate rates)"
PRO_BW_WP = (
    "NVIDIA RTX PRO Blackwell GPU architecture whitepaper v1.1, Appendix A Table 4 "
    "(dense column of the dense/sparse pairs; FP32-accumulate rates)"
)
A10_PAGE = "NVIDIA A10 product page (dense|sparse pairs)"
T4_DS = (
    "NVIDIA T4 Tensor Core GPU datasheet (t4-tensor-core-datasheet-951643.pdf) p.1 "
    "(16 GB GDDR6, 300 GB/sec, 65 TFLOPS mixed-precision FP16/FP32)"
)
MI300X_DS = "AMD Instinct MI300X data sheet, AI peak theoretical performance (dense row)"
MI325X_DS = "AMD Instinct MI325X data sheet (dense row)"
MI350X_DS = "AMD Instinct MI350X GPU data sheet LE-92701-00 (matrix, dense)"
MI355X_DS = "AMD Instinct MI355X GPU data sheet LE-92703-00 (matrix, dense)"
MI210_BR = "AMD Instinct MI210 brochure (2022)"
_CDNA3_KV = ["bf16", "fp8"]
_IF128 = (
    "7 Infinity Fabric links, 128 GB/s bidirectional to each peer, fully connected "
    "8-GPU platform (MI300X/MI325X data sheets and platform data sheets)"
)
_IF144 = (
    "7 Infinity Fabric links, 144 GB/s bidirectional between each GPU pair "
    "(MI350X/MI355X data sheets); aggregate = 7 x 144 GB/s"
)

SPECS: dict[str, GpuSpec] = {
    "NVIDIA H100 80GB HBM3": GpuSpec(
        3.35 * T, "hbm", {"bf16": 989.5 * T, "fp16": 989.5 * T, "fp8": 1979 * T}, _HOPPER_KV,
        450 * G, H100_PAGE, "NVLink 4, 900 GB/s bidirectional (H100 page)"),
    "NVIDIA H100 PCIe": GpuSpec(
        2.0 * T, "hbm", {"bf16": 756.5 * T, "fp16": 756.5 * T, "fp8": 1513 * T}, _HOPPER_KV,
        300 * G, H100_DS, "NVLink bridge (pairs), 600 GB/s bidirectional (H100 datasheet)"),
    "NVIDIA H100 NVL": GpuSpec(
        3.938 * T, "hbm", {"bf16": 835.5 * T, "fp16": 835.5 * T, "fp8": 1670.5 * T}, _HOPPER_KV,
        300 * G, H100_NVL, "NVLink bridges (pairs), 600 GB/s bidirectional (product brief)"),
    "NVIDIA H200": GpuSpec(
        4.8 * T, "hbm", {"bf16": 989.5 * T, "fp16": 989.5 * T, "fp8": 1979 * T}, _HOPPER_KV,
        450 * G, H200_PAGE, "NVLink 4, 900 GB/s bidirectional (H200 page)"),
    "NVIDIA H200 NVL": GpuSpec(
        4.8 * T, "hbm", {"bf16": 835.5 * T, "fp16": 835.5 * T, "fp8": 1670.5 * T}, _HOPPER_KV,
        450 * G, H200_PAGE, "NVLink bridge, 900 GB/s bidirectional per GPU (H200 page)"),
    "NVIDIA B200": GpuSpec(
        8.0 * T, "hbm",
        {"bf16": 2250 * T, "fp16": 2250 * T, "fp8": 4500 * T, "fp4": 9000 * T}, _HOPPER_KV,
        900 * G, HGX_PAGE, "NVLink 5, 1.8 TB/s bidirectional (HGX page)"),
    "NVIDIA GH200 480GB": GpuSpec(
        4.0 * T, "hbm", {"bf16": 990 * T, "fp16": 990 * T, "fp8": 1979 * T}, _HOPPER_KV,
        450 * G, GH200_DS,
        "NVLink Switch System between superchips, a pair exchanges up to 900 GB/s "
        "bidirectional (NVIDIA Grace Hopper architecture blog); NVLink-C2C to Grace is "
        "900 GB/s total, 450 GB/s per direction"),
    "NVIDIA GB200": GpuSpec(
        8.0 * T, "hbm",
        {"bf16": 2500 * T, "fp16": 2500 * T, "fp8": 5000 * T, "fp4": 10000 * T}, _HOPPER_KV,
        900 * G, GB200_PAGE, "NVLink 5, 1.8 TB/s bidirectional (GB200 page)"),
    "NVIDIA A100-SXM4-40GB": GpuSpec(
        1.555 * T, "hbm", {"bf16": 312 * T, "fp16": 312 * T}, _AMPERE_KV,
        300 * G, A100_DS, "NVLink 3, 600 GB/s bidirectional (A100 datasheet)"),
    "NVIDIA A100-SXM4-80GB": GpuSpec(
        2.039 * T, "hbm", {"bf16": 312 * T, "fp16": 312 * T}, _AMPERE_KV,
        300 * G, A100_DS, "NVLink 3, 600 GB/s bidirectional (A100 datasheet)"),
    "NVIDIA A100-PCIE-40GB": GpuSpec(
        1.555 * T, "hbm", {"bf16": 312 * T, "fp16": 312 * T}, _AMPERE_KV,
        300 * G, A100_DS, "NVLink bridge (pairs), 600 GB/s bidirectional (A100 datasheet)"),
    "NVIDIA A100 80GB PCIe": GpuSpec(
        1.935 * T, "hbm", {"bf16": 312 * T, "fp16": 312 * T}, _AMPERE_KV,
        300 * G, A100_DS, "NVLink bridge (pairs), 600 GB/s bidirectional (A100 datasheet)"),
    "NVIDIA L40S": GpuSpec(
        864 * G, "gddr", {"bf16": 362.05 * T, "fp16": 362.05 * T, "fp8": 733 * T}, _HOPPER_KV,
        None, L40S_PAGE),
    "NVIDIA L40": GpuSpec(
        864 * G, "gddr", {"bf16": 181.05 * T, "fp16": 181.05 * T, "fp8": 362 * T}, _HOPPER_KV,
        None, ADA_WP),
    "NVIDIA L4": GpuSpec(
        300 * G, "gddr", {"bf16": 121 * T, "fp16": 121 * T, "fp8": 242 * T}, _HOPPER_KV,
        None, ADA_WP),
    "NVIDIA A10": GpuSpec(
        600 * G, "gddr", {"bf16": 125 * T, "fp16": 125 * T}, _AMPERE_KV, None, A10_PAGE),
    "Tesla T4": GpuSpec(
        300 * G, "gddr", {"fp16": 65 * T}, _TURING_KV, None, T4_DS),
    "NVIDIA GeForce RTX 4090": GpuSpec(
        1008 * G, "gddr", {"bf16": 165.2 * T, "fp16": 165.2 * T, "fp8": 330.3 * T}, _HOPPER_KV,
        None, ADA_WP),
    "NVIDIA GeForce RTX 5090": GpuSpec(
        1792 * G, "gddr",
        {"bf16": 209.5 * T, "fp16": 209.5 * T, "fp8": 419 * T, "fp4": 1676 * T}, _HOPPER_KV,
        None, BW_WP),
    "NVIDIA RTX PRO 6000 Blackwell Workstation Edition": GpuSpec(
        1792 * G, "gddr",
        {"bf16": 503.8 * T, "fp16": 503.8 * T, "fp8": 1007.6 * T, "fp4": 2015.2 * T},
        _HOPPER_KV, None, PRO_BW_WP),
    "AMD Instinct MI300X": GpuSpec(
        5.3 * T, "hbm", {"bf16": 1307.4 * T, "fp16": 1307.4 * T, "fp8": 2614.9 * T}, _CDNA3_KV,
        448 * G, MI300X_DS, _IF128, 64 * G),
    "AMD Instinct MI325X": GpuSpec(
        6.0 * T, "hbm", {"bf16": 1307.4 * T, "fp16": 1307.4 * T, "fp8": 2614.9 * T}, _CDNA3_KV,
        448 * G, MI325X_DS, _IF128, 64 * G),
    "AMD Instinct MI350X": GpuSpec(
        8.0 * T, "hbm",
        {"bf16": 2309.6 * T, "fp16": 2309.6 * T, "fp8": 4614 * T, "fp4": 9227.5 * T}, _CDNA3_KV,
        504 * G, MI350X_DS, _IF144, 72 * G),
    "AMD Instinct MI355X": GpuSpec(
        8.0 * T, "hbm",
        {"bf16": 2516.6 * T, "fp16": 2516.6 * T, "fp8": 5033.2 * T, "fp4": 10066.3 * T},
        _CDNA3_KV, 504 * G, MI355X_DS, _IF144, 72 * G),
    "AMD Instinct MI210": GpuSpec(
        1.6 * T, "hbm", {"bf16": 181 * T, "fp16": 181 * T}, _AMPERE_KV,
        150 * G, MI210_BR,
        "3 Infinity Fabric links, up to 300 GB/s P2P per GPU in a 4-GPU hive (MI210 brochure)",
        50 * G),
}  # fmt: skip
