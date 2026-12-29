"""``lamport detect``: generate a machine file for this GPU host (requirement P2).

``nvidia-smi`` (NVIDIA) and ``amd-smi`` (AMD Instinct) report the GPU model, count, memory and
links, but not bandwidth or peak FLOPS, so those come from the sourced datasheet table in
:mod:`lamport.gpu_specs`, matched by the reported name. Parsing is separate from running the
tools, so a machine file can be generated from saved outputs (``--from``) for a remote host.

``amd-smi`` JSON differs by ROCm release: a bare list up to 6.4, ``{"gpu_data": [...]}`` from
7.0; ``max_pcie_lanes``/plain numbers/``vram_size_mb`` in 6.0, ``max_pcie_width``/
``{"value", "unit"}``/``vram.size`` from 6.1; topology as per-GPU maps up to 6.1.0 and as
``links`` lists from 6.1.1. All of these are accepted.

Every figure carries a source and confidence: ``measured`` for what this host reported,
``vendor_doc`` for datasheet figures, ``assumed`` for the rest (latencies, achieved PCIe and host
DRAM bandwidth), to be replaced by ``lamport calibrate``. A file built from a hand-written GPU list
(``measured_on_host=False``, ``tools/datasheet_machines.py``) has no ``measured`` figure.
"""

from __future__ import annotations

import json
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
DEFAULT_PREFILL_EFFICIENCY = 0.75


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


def _nvlink_matrix(matrix: list[list[str]]) -> list[list[bool]]:
    n = len(matrix)
    return [[i != j and matrix[i][j].startswith("NV") for j in range(n)] for i in range(n)]


def link_groups(nv: list[list[bool]], fabric: str = "NVLink") -> int:
    """Size of the groups joined by the GPU fabric (``nv[i][j]``: a direct fabric link): n if
    all pairs are linked, else the size of the (equal) cliques, 1 if none. Raises if the graph
    isn't a set of equal cliques."""
    n = len(nv)
    seen: set[int] = set()
    sizes = []
    for i in range(n):
        if i in seen:
            continue
        group = {i} | {j for j in range(n) if nv[i][j]}
        if any(nv[a][b] != (a != b) for a in group for b in group):
            raise DetectError(f"{fabric} connections don't form complete groups")
        seen |= group
        sizes.append(len(group))
    if len(set(sizes)) != 1:
        raise DetectError(f"{fabric} groups of different sizes: {sorted(sizes)}")
    return sizes[0]


# ---------------------------------------------------------------------------------------- AMD

AMD_STATIC = ["static", "--asic", "--bus", "--vram", "--json"]
AMD_TOPOLOGY = ["topology", "--json"]
PCIE_GEN_BY_GTS = {8: 3, 16: 4, 32: 5, 64: 6}


def amd_name(market_name: str) -> str:
    """``AMD Instinct MI<nnn><X>`` from an ``amd-smi`` market name (``AMD Instinct MI300X``,
    ``MI300X-O``, ``AMD Instinct Mi325X VF``). SR-IOV ``VF`` names map to the GPU; other
    variants (``HF``, ``MI250X / MI250``) are kept so the datasheet lookup refuses them."""
    m = re.fullmatch(r"(?:AMD\s+)?(?:Instinct\s+)?MI(\d{2,3})([A-Z]?)(?:-O)?(\s+VF)?",
                     market_name.strip(), flags=re.IGNORECASE)  # fmt: skip
    if m is None:
        return market_name.strip()
    return f"AMD Instinct MI{m.group(1)}{m.group(2).upper()}"


def _amd_list(text: str, what: str) -> list[dict[str, Any]]:
    try:
        doc = json.loads(text)
    except ValueError as e:
        raise DetectError(f"amd-smi {what} output is not JSON: {e}") from e
    if isinstance(doc, dict):
        doc = doc.get("gpu_data")
    if not isinstance(doc, list) or not doc or not all(isinstance(g, dict) for g in doc):
        raise DetectError(f"amd-smi {what} output lists no GPUs")
    return doc


def _value(v: Any) -> Any:
    """``{"value": x, "unit": u}`` (ROCm 6.1+) or a bare value (6.0); ``None`` for ``N/A``."""
    if isinstance(v, dict):
        v = v.get("value")
    return None if v in (None, "N/A") else v


def _amd_gpu(g: dict[str, Any]) -> Gpu:
    asic, bus, vram = g.get("asic") or {}, g.get("bus") or {}, g.get("vram") or {}
    name = asic.get("market_name")
    mib = _value(vram.get("size", vram.get("vram_size_mb")))
    width = _value(bus.get("max_pcie_width", bus.get("max_pcie_lanes")))
    gen_raw = _value(bus.get("pcie_interface_version"))
    speed = _value(bus.get("max_pcie_speed"))
    gen = None
    if isinstance(gen_raw, int) or (isinstance(gen_raw, str) and gen_raw.isdigit()):
        gen = int(gen_raw)
    elif isinstance(gen_raw, str) and (m := re.fullmatch(r"Gen\s*(\d)", gen_raw.strip())):
        gen = int(m.group(1))
    elif isinstance(speed, int | float):
        gen = PCIE_GEN_BY_GTS.get(round(speed))
    if not isinstance(name, str) or not isinstance(mib, int | float) or gen is None:
        raise DetectError(f"amd-smi GPU {g.get('gpu')}: missing name, memory or PCIe link")
    if not isinstance(width, int | float):
        raise DetectError(
            f"amd-smi GPU {g.get('gpu')}: no PCIe width (an SR-IOV guest? use a bare-metal host)"
        )
    return Gpu(int(g["gpu"]), amd_name(name), int(mib), gen, int(width))


def parse_amd_static(text: str) -> list[Gpu]:
    """Parse ``amd-smi static --asic --bus --vram --json`` (any ROCm 6.x/7.x format).

    Refuses partitioned GPUs (e.g. MI300X in CPX mode, several logical GPUs per package, which
    share the package's serial number): the datasheet figures are per package."""
    rows = _amd_list(text, "static")
    serials = [(r.get("asic") or {}).get("asic_serial") for r in rows]
    known = [x for x in serials if x not in (None, "N/A", "")]
    if len(set(known)) < len(known):
        raise DetectError(
            "several GPUs share one package serial: the GPUs are partitioned (e.g. CPX mode); "
            "set SPX/NPS1 or write the machine file by hand"
        )
    try:
        return [_amd_gpu(g) for g in rows]
    except (KeyError, TypeError, ValueError) as e:
        if isinstance(e, DetectError):
            raise
        raise DetectError(f"unexpected amd-smi static output: {e}") from e


def parse_amd_topology(text: str, gpus: list[Gpu]) -> list[list[bool]]:
    """The direct-xGMI matrix (rows and columns in ``gpus`` order) from
    ``amd-smi topology --json``."""
    pos = {g.index: i for i, g in enumerate(gpus)}
    n = len(gpus)
    xgmi = [[False] * n for _ in range(n)]
    seen = set()
    for row in _amd_list(text, "topology"):
        g = row.get("gpu")
        src = pos.get(g) if isinstance(g, int) else None
        if src is None:
            raise DetectError(f"topology lists GPU {g}, which static doesn't")
        seen.add(src)
        if isinstance(row.get("links"), list):  # ROCm 6.1.1+
            pairs = [(lk.get("gpu"), lk.get("link_type"), lk.get("num_hops", 1))
                     for lk in row["links"]]  # fmt: skip
        else:  # ROCm 6.0 - 6.1.0: {"link_type": {"gpu_1": "XGMI"}, "hops": {...}}
            types, hops = row.get("link_type") or {}, row.get("hops") or {}
            pairs = [(int(k.removeprefix("gpu_")), t, hops.get(k, 1)) for k, t in types.items()]
        for dst_gpu, kind, hop in pairs:
            dst = pos.get(dst_gpu)
            if dst is not None and dst != src and kind == "XGMI" and hop == 1:
                xgmi[src][dst] = True
    if len(seen) != n:
        raise DetectError(f"amd-smi topology lists {len(seen)} of {n} GPUs")
    if any(xgmi[i][j] != xgmi[j][i] for i in range(n) for j in range(n)):
        raise DetectError("amd-smi topology reports one-way xGMI links")
    return xgmi


def run_amd_tools() -> tuple[str, str]:
    """``(static json, topology json)`` from this host's ``amd-smi``."""
    exe = shutil.which("amd-smi")
    if exe is None:
        raise DetectError("amd-smi not found: no ROCm on this host (use --from)")
    static = subprocess.run([exe, *AMD_STATIC], capture_output=True, text=True, check=True)
    topo = subprocess.run([exe, *AMD_TOPOLOGY], capture_output=True, text=True, check=True)
    return static.stdout, topo.stdout


def machine_amd(
    static_json: str, topology_json: str, *, name: str, **kwargs: Any
) -> dict[str, Any]:
    """A ``machine-v1`` document from saved ``amd-smi`` outputs."""
    gpus = parse_amd_static(static_json)
    links = parse_amd_topology(topology_json, gpus) if len(gpus) > 1 else [[False]]
    return machine(gpus, links, name=name, fabric="xgmi", **kwargs)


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


FABRIC = {"nvlink": ("NVLink", "nvidia-smi"), "xgmi": ("xGMI", "amd-smi")}


def _host_figures(
    tool: str, memory_mib: int, host_memory_bytes: int | None, *, measured_on_host: bool
) -> tuple[dict[str, str], int, str, str]:
    """Source of the per-GPU memory, and host memory with its ref and confidence."""
    if measured_on_host:
        memory_src = {"ref": f"reported by {tool} on this host", "confidence": "measured"}
    else:
        memory_src = {
            "ref": f"{memory_mib} MiB per GPU, the usable memory {tool} reports for this "
            "model; given, not measured on a host",
            "confidence": "assumed",
        }
    if host_memory_bytes is None:
        return memory_src, 64 * 1024**3, "host memory unknown; 64 GiB assumed", "assumed"
    if not measured_on_host:
        ref = f"{host_memory_bytes / 1024**3:,.0f} GiB of host memory, assumed"
        return memory_src, host_memory_bytes, ref, "assumed"
    return memory_src, host_memory_bytes, "this host's memory", "measured"


def machine(
    gpus: list[Gpu],
    topology: str | list[list[bool]],
    *,
    name: str,
    host_memory_bytes: int | None = None,
    host_share: float = 0.5,
    gpu: str | None = None,
    fabric: str = "nvlink",
    measured_on_host: bool = True,
) -> dict[str, Any]:
    """A ``machine-v1`` document for these GPUs. ``topology`` is ``nvidia-smi topo -m`` text, or
    the matrix of direct fabric links (``fabric``: ``nvlink`` or ``xgmi``). ``host_share`` of
    host memory is offered to the GPUs as a weight/KV tier (split evenly), the rest is left to
    the OS and engine.

    ``measured_on_host`` says where ``gpus`` and ``host_memory_bytes`` came from. True: reported
    by ``nvidia-smi``/``amd-smi`` and the OS on a real host, labelled ``measured``. False: given
    by hand to build a machine file from datasheet figures, so they are labelled ``assumed`` and
    the file contains no ``measured`` figure."""
    fabric_name, tool = FABRIC[fabric]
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
    group = 1
    if n > 1:
        links = (
            _nvlink_matrix(parse_topology(topology, n)) if isinstance(topology, str) else topology
        )
        if len(links) != n or any(len(row) != n for row in links):
            raise DetectError(f"topology is not {n} x {n}")
        group = link_groups(links, fabric_name)
    g0 = gpus[0]
    pcie_theory = PCIE_LANE.get(g0.pcie_gen, 0.0) * g0.pcie_width
    if pcie_theory <= 0:
        raise DetectError(f"unknown PCIe link: gen {g0.pcie_gen} x{g0.pcie_width}")
    pcie = pcie_theory * PCIE_ACHIEVED
    memory_src, host_bytes, host_ref, host_conf = _host_figures(
        tool, g0.memory_mib, host_memory_bytes, measured_on_host=measured_on_host
    )
    doc = {"ref": spec.source, "confidence": "vendor_doc"}
    topo_levels: list[dict[str, Any]] = []
    if n == 1:
        single = {
            "ref": "single device",
            "confidence": "measured" if measured_on_host else "assumed",
        }
        topo_levels.append(
            {"level": "node", "devices": 1, "bytes_per_s": 0, "hop_ns": 0, "source": single}
        )
    else:
        if group > 1:
            if spec.link_bytes_per_s is None:
                raise DetectError(f"{gname} reports {fabric_name} but has no {fabric_name} figure")
            level: dict[str, Any] = {
                "level": fabric, "devices": group, "bytes_per_s": spec.link_bytes_per_s,
                "hop_ns": 2000,
                "source": {"ref": f"{spec.link_source}; per direction (halved); "
                                  "hop latency assumed", "confidence": "vendor_doc"},
            }  # fmt: skip
            if spec.link_peer_bytes_per_s is not None:
                level["link_bytes_per_s"] = spec.link_peer_bytes_per_s
            topo_levels.append(level)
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
                 "source": {"ref": f"PCIe Gen{g0.pcie_gen} x{g0.pcie_width} "
                                   f"({tool if measured_on_host else 'given'}), "
                                   f"{PCIE_ACHIEVED:.0%} of theoretical assumed",
                            "confidence": "assumed"}},
            ],
            "tiers": [
                {"name": "hbm", "kind": spec.memory_kind, "path": "hbm",
                 "capacity_bytes": g0.memory_mib * 1024 * 1024, "kv_page_tokens": 16,
                 "kv_formats": spec.kv_formats, "uses": ["weights", "kv", "scratch"],
                 "source": memory_src},
                {"name": "host", "kind": "host", "path": "pcie",
                 "capacity_bytes": int(host_bytes * host_share / n),
                 "kv_formats": spec.kv_formats, "uses": ["weights", "kv"],
                 "source": {"ref": f"{host_share:.0%} of {host_ref}, split over {n} GPUs",
                            "confidence": host_conf}},
            ],
            "compute": {
                "peak_flops_per_s": dict(spec.peak_flops_per_s),
                "efficiency": {"decode": 0.7, "prefill": DEFAULT_PREFILL_EFFICIENCY,
                               "attention": 0.6},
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
    """A machine document for the host this runs on (NVIDIA if ``nvidia-smi`` is present,
    else AMD through ``amd-smi``)."""
    host = _host_memory_bytes()
    if shutil.which("nvidia-smi") is None and shutil.which("amd-smi") is not None:
        static, topo = run_amd_tools()
        return machine_amd(static, topo, name=name, host_memory_bytes=host, gpu=gpu)
    gpus_csv, topo = run_tools()
    return machine(parse_gpus(gpus_csv), topo, name=name, host_memory_bytes=host, gpu=gpu)


def to_yaml(doc: dict[str, Any]) -> str:
    """Render a machine document as YAML (JSON flow style is valid YAML 1.2)."""
    import json  # noqa: PLC0415

    header = (
        "# Generated by `lamport detect`. Figures marked `assumed` are placeholders until\n"
        "# `lamport calibrate`; datasheet figures are cited per field.\n"
    )
    return header + json.dumps(doc, indent=2) + "\n"
