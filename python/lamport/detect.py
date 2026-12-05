"""``lamport detect``: generate a machine file for this GPU host (requirement P2).

``nvidia-smi`` reports the GPU model, count, memory and links, but not bandwidth or peak FLOPS,
so those come from the sourced datasheet table in :mod:`lamport.gpu_specs`, matched by the exact
name ``nvidia-smi`` reports. Parsing is separate from running the tools, so a machine file can
be generated from saved outputs (``--from``) for a remote host.

Every figure carries a source and confidence: ``measured`` for what this host reported,
``vendor_doc`` for datasheet figures, ``assumed`` for the rest (latencies, achieved PCIe and host
DRAM bandwidth), to be replaced by ``lamport calibrate``.
"""

from __future__ import annotations

import platform
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

from lamport.gpu_specs import SPECS, GpuSpec

QUERY = "index,name,memory.total,pcie.link.gen.max,pcie.link.width.max"
# Theoretical PCIe bandwidth per lane per direction, bytes/s, after line coding.
PCIE_LANE = {3: 0.985e9, 4: 1.969e9, 5: 3.938e9, 6: 7.563e9}
PCIE_ACHIEVED = 0.8  # achieved / theoretical, assumed until measured


class DetectError(ValueError):
    """The host can't be described (no GPUs, unknown or mixed models, unreadable output)."""


@dataclass(frozen=True)
class Gpu:
    """One GPU as ``nvidia-smi`` reports it."""

    index: int
    name: str
    memory_mib: int
    pcie_gen: int
    pcie_width: int


def parse_gpus(csv_text: str) -> list[Gpu]:
    """Parse ``nvidia-smi --query-gpu=<QUERY> --format=csv,noheader,nounits``."""
    gpus = []
    for line in csv_text.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            raise DetectError(f"unexpected nvidia-smi line: {line!r}")
        try:
            gpus.append(Gpu(int(parts[0]), parts[1], int(parts[2]), int(parts[3]), int(parts[4])))
        except ValueError as e:
            raise DetectError(f"unexpected nvidia-smi line: {line!r}") from e
    if not gpus:
        raise DetectError("no GPUs reported")
    return gpus


def parse_topology(text: str, n: int) -> list[list[str]]:
    """The n-by-n link matrix of ``nvidia-smi topo -m`` (``X`` on the diagonal; ``NV#``
    for NVLink, ``PIX``/``PXB``/``PHB``/``NODE``/``SYS`` for PCIe paths)."""
    rows: dict[int, list[str]] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*GPU(\d+)\s+(.*)$", line)
        if not m:
            continue
        cells = m.group(2).split()
        if len(cells) < n or cells[0].startswith("GPU"):  # the header row
            continue
        rows[int(m.group(1))] = cells[:n]
    if sorted(rows) != list(range(n)):
        raise DetectError(f"topology matrix doesn't list GPUs 0..{n - 1}")
    return [rows[i] for i in range(n)]


def _nvlink_groups(matrix: list[list[str]]) -> int:
    """Size of the NVLink-connected groups: n if all pairs are NVLink, else the size of the
    (equal) cliques, 1 if none. Raises if the NVLink graph isn't a set of equal cliques."""
    n = len(matrix)
    nv = [[i != j and matrix[i][j].startswith("NV") for j in range(n)] for i in range(n)]
    seen: set[int] = set()
    sizes = []
    for i in range(n):
        if i in seen:
            continue
        group = {i} | {j for j in range(n) if nv[i][j]}
        if any(nv[a][b] != (a != b) for a in group for b in group):
            raise DetectError("NVLink connections don't form complete groups")
        seen |= group
        sizes.append(len(group))
    if len(set(sizes)) != 1:
        raise DetectError(f"NVLink groups of different sizes: {sorted(sizes)}")
    return sizes[0]


def _host_memory_bytes() -> int | None:
    if platform.system() == "Linux":
        try:
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            return None
    if platform.system() == "Windows":
        import ctypes  # noqa: PLC0415 - Windows only

        class _Status(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        s = _Status()
        s.dwLength = ctypes.sizeof(_Status)
        kernel32 = getattr(ctypes, "windll").kernel32  # noqa: B009 - Windows-only attribute
        if kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
            return int(s.ullTotalPhys)
    return None


def run_tools() -> tuple[str, str]:
    """``(gpu csv, topology)`` from this host's ``nvidia-smi``."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        raise DetectError("nvidia-smi not found: no NVIDIA driver on this host (use --from)")
    q = [exe, f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"]
    gpus = subprocess.run(q, capture_output=True, text=True, check=True).stdout
    topo = subprocess.run([exe, "topo", "-m"], capture_output=True, text=True, check=True).stdout
    return gpus, topo


def machine(
    gpus: list[Gpu],
    topology: str,
    *,
    name: str,
    host_memory_bytes: int | None = None,
    host_share: float = 0.5,
    gpu: str | None = None,
) -> dict[str, Any]:
    """A ``machine-v1`` document for these GPUs. ``host_share`` of host memory is offered to
    the GPUs as a weight/KV tier (split evenly), the rest is left to the OS and engine."""
    names = {g.name for g in gpus}
    if len(names) != 1:
        raise DetectError(f"mixed GPU models are not supported: {sorted(names)}")
    gname = gpu or names.pop()
    spec: GpuSpec | None = SPECS.get(gname)
    if spec is None:
        raise DetectError(
            f"no datasheet entry for {gname!r} (pass --gpu with one of: {', '.join(sorted(SPECS))})"
        )
    n = len(gpus)
    group = _nvlink_groups(parse_topology(topology, n)) if n > 1 else 1
    g0 = gpus[0]
    pcie_theory = PCIE_LANE.get(g0.pcie_gen, 0.0) * g0.pcie_width
    if pcie_theory <= 0:
        raise DetectError(f"unknown PCIe link: gen {g0.pcie_gen} x{g0.pcie_width}")
    pcie = pcie_theory * PCIE_ACHIEVED
    measured = {"ref": "reported by nvidia-smi on this host", "confidence": "measured"}
    doc = {"ref": spec.source, "confidence": "vendor_doc"}
    host_ref = "this host's memory"
    host_bytes = host_memory_bytes
    if host_bytes is None:
        host_bytes, host_ref = 64 * 1024**3, "host memory unknown; 64 GiB assumed"
    topo_levels: list[dict[str, Any]] = []
    if n == 1:
        single = {"ref": "single device", "confidence": "measured"}
        topo_levels.append(
            {"level": "node", "devices": 1, "bytes_per_s": 0, "hop_ns": 0, "source": single}
        )
    else:
        if group > 1:
            if spec.nvlink_bytes_per_s is None:
                raise DetectError(f"{gname} reports NVLink but has no NVLink figure")
            topo_levels.append({
                "level": "nvlink", "devices": group, "bytes_per_s": spec.nvlink_bytes_per_s,
                "hop_ns": 2000,
                "source": {"ref": f"{spec.nvlink_source}; hop latency assumed",
                           "confidence": "vendor_doc"},
            })  # fmt: skip
        if n // group > 1:
            topo_levels.append({
                "level": "pcie", "devices": n // group, "bytes_per_s": pcie, "hop_ns": 5000,
                "source": {"ref": f"PCIe Gen{g0.pcie_gen} x{g0.pcie_width} through the host, "
                                  f"{PCIE_ACHIEVED:.0%} of theoretical assumed; latency assumed",
                           "confidence": "assumed"},
            })  # fmt: skip
    return {
        "schema": "machine-v1",
        "name": name,
        "description": f"{n}x {gname} (generated by lamport detect)",
        "cost_kind": "layerwise",
        "device_count": n,
        "device": {
            "paths": [
                {"id": "hbm", "read_bytes_per_s": spec.memory_bytes_per_s, "latency_ns": 600,
                 "source": {"ref": f"{spec.source}; latency assumed", "confidence": "vendor_doc"}},
                {"id": "pcie", "read_bytes_per_s": pcie, "write_bytes_per_s": pcie,
                 "duplex": "full", "latency_ns": 1000, "via": ["host_dram"],
                 "source": {"ref": f"PCIe Gen{g0.pcie_gen} x{g0.pcie_width} (nvidia-smi), "
                                   f"{PCIE_ACHIEVED:.0%} of theoretical assumed",
                            "confidence": "assumed"}},
            ],
            "tiers": [
                {"name": "hbm", "kind": spec.memory_kind, "path": "hbm",
                 "capacity_bytes": g0.memory_mib * 1024 * 1024, "kv_page_tokens": 16,
                 "kv_formats": spec.kv_formats, "uses": ["weights", "kv", "scratch"],
                 "source": measured},
                {"name": "host", "kind": "host", "path": "pcie",
                 "capacity_bytes": int(host_bytes * host_share / n),
                 "kv_formats": spec.kv_formats, "uses": ["weights", "kv"],
                 "source": {"ref": f"{host_share:.0%} of {host_ref}, split over {n} GPUs",
                            "confidence": "measured" if host_memory_bytes else "assumed"}},
            ],
            "compute": {
                "peak_flops_per_s": dict(spec.peak_flops_per_s),
                "efficiency": {"decode": 0.7, "prefill": 0.75, "attention": 0.6},
                "source": {"ref": f"{spec.source} (dense). Efficiencies are defaults until "
                                  "calibrated", "confidence": "vendor_doc"},
            },
        },
        "topology": topo_levels,
        "shared_nodes": [
            {"id": "host_dram", "bytes_per_s": pcie * n, "devices": "all",
             "source": {"ref": "host DRAM bandwidth unknown; set to the sum of the GPUs' PCIe "
                               "links so it doesn't constrain them (calibrate to measure)",
                        "confidence": "assumed"}},
        ],
        "capabilities": {"hal_level": 0, "decode_from_host": False},
        "vendor_rules": [
            {"rule": f"vLLM tensor parallel = {group if n > 1 else 1}, KV in GPU memory "
                     "(common practice)",
             "source": "vLLM documentation and common deployments"},
        ],
        "source": doc,
    }  # fmt: skip


def detect(name: str = "this-host", gpu: str | None = None) -> dict[str, Any]:
    """A machine document for the host this runs on."""
    gpus_csv, topo = run_tools()
    return machine(
        parse_gpus(gpus_csv), topo, name=name, host_memory_bytes=_host_memory_bytes(), gpu=gpu
    )


def to_yaml(doc: dict[str, Any]) -> str:
    """Render a machine document as YAML (JSON flow style is valid YAML 1.2)."""
    import json  # noqa: PLC0415

    header = (
        "# Generated by `lamport detect`. Figures marked `assumed` are placeholders until\n"
        "# `lamport calibrate`; datasheet figures are cited per field.\n"
    )
    return header + json.dumps(doc, indent=2) + "\n"
