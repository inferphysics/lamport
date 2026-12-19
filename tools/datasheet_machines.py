"""Regenerate the machine files built from datasheet figures, not on a GPU host.

Usage: ``python tools/datasheet_machines.py`` (rewrites them) or ``--check`` (fails if any differs).

These files come from ``lamport.detect.machine`` with a GPU list given here instead of one
reported by ``nvidia-smi`` or ``amd-smi``. Nothing in them was measured on a host, so the builder
runs with ``measured_on_host=False``: the per-GPU memory and the host-memory share are labelled
``assumed``, never ``measured`` (issue #67). ``machines/mi300x8-xgmi.yaml`` is not listed: it was
generated from captured ``amd-smi`` output (``tests/python/test_detect.py``).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lamport import detect

ROOT = Path(__file__).resolve().parents[1]
HOST_MEMORY = 2 * 1024**4  # a typical 8-GPU server, offered at detect's default 50% share


@dataclass(frozen=True)
class Build:
    name: str
    gpu: str
    memory_mib: int  # usable memory per GPU, as nvidia-smi or amd-smi reports this model
    pcie_gen: int
    linked: bool  # every GPU on one NVLink/xGMI fabric, else PCIe only
    fabric: str
    description: str
    host_memory: int | None = HOST_MEMORY
    power: dict[str, Any] | None = None  # the machine file's power block (#232)


IDLE = "device idle not published; assumed 15% of device_max_w"


def _system_power(device_max_w: float, system_w: float, ref: str) -> dict[str, Any]:
    """A DGX-style power block: the host draws the system maximum less the GPUs' maximums."""
    return {"device_idle_w": round(0.15 * device_max_w, 2), "device_max_w": device_max_w,
            "host_w": system_w - 8 * device_max_w,
            "source": {"ref": f"{ref}; {IDLE}", "confidence": "assumed"}}  # fmt: skip


BUILDS = (
    Build("a100x8-nvlink", "NVIDIA A100-SXM4-80GB", 81920, 4, True, "nvlink",
          "8x A100 80GB SXM4, NVLink 3 through NVSwitch",
          power=_system_power(400, 6500, "NVIDIA DGX A100 datasheet: 6.5 kW system max; A100 "
                              "SXM4 400 W (A100 datasheet); host_w = 6.5 kW - 8 x 400 W")),
    Build("h200x8-nvlink", "NVIDIA H200", 143771, 5, True, "nvlink",
          "8x H200 141GB SXM, NVLink 4 through NVSwitch",
          power=_system_power(700, 10200, "NVIDIA DGX H100/H200 user guide: 10.2 kW system "
                              "max; H200 SXM up to 700 W (H200 datasheet); host_w = 10.2 kW - "
                              "8 x 700 W")),
    Build("b200x8-nvlink", "NVIDIA B200", 183359, 5, True, "nvlink",
          "8x B200 180GB, NVLink 5 through NVSwitch",
          power=_system_power(1000, 14300, "NVIDIA DGX B200: ~14.3 kW system max (product "
                              "page, user guide); B200 configurable up to 1000 W per GPU "
                              "(NVIDIA HGX B200 PCF summary); host_w = 14.3 kW - 8 x 1000 W")),
    Build("h100x8-pcie", "NVIDIA H100 PCIe", 81559, 5, False, "nvlink",
          "8x H100 80GB PCIe, PCIe Gen5 x16"),
    Build("l40sx8-pcie", "NVIDIA L40S", 46068, 4, False, "nvlink",
          "8x L40S 48GB, PCIe Gen4 x16"),
    Build("mi325x8-xgmi", "AMD Instinct MI325X", 262144, 5, True, "xgmi",
          "8x AMD Instinct MI325X, fully connected Infinity Fabric"),
    Build("mi355x8-xgmi", "AMD Instinct MI355X", 294912, 5, True, "xgmi",
          "8x AMD Instinct MI355X, fully connected Infinity Fabric"),
)  # fmt: skip


def render(b: Build) -> str:
    n = 8
    gpus = [detect.Gpu(i, b.gpu, b.memory_mib, b.pcie_gen, 16) for i in range(n)]
    links = [[b.linked and i != j for j in range(n)] for i in range(n)]
    doc = detect.machine(
        gpus,
        links,
        name=b.name,
        host_memory_bytes=b.host_memory,
        fabric=b.fabric,
        measured_on_host=False,
    )
    doc["description"] = (
        f"{b.description} (generated from datasheet figures by lamport detect's machine builder)"
    )
    if b.power is not None:
        doc["power"] = b.power
    return detect.to_yaml(doc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if a file differs, write nothing")
    args = ap.parse_args(argv)
    stale = []
    for b in BUILDS:
        path = ROOT / "machines" / f"{b.name}.yaml"
        text = render(b)
        if path.read_text(encoding="utf-8") == text:
            continue
        stale.append(path.name)
        if not args.check:
            path.write_bytes(text.encode("utf-8"))
    if args.check and stale:
        print(f"out of date: {', '.join(stale)} (run python tools/datasheet_machines.py)")
        return 1
    print(f"{'rewrote' if stale else 'unchanged'}: {', '.join(stale) or len(BUILDS)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
