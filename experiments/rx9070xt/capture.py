#!/usr/bin/env python3
"""Capture one run of the RX 9070 XT read-bandwidth and power measurement.

Writes raw-<i>.json: idle power samples, power samples during a 20 s sustained read,
the probe's per-pass read timings, a sustained-read pass count, and the software
environment. Run from the repository root:

    python experiments/rx9070xt/capture.py [--out experiments/rx9070xt/raw-0.json]

The card is found by PCI ID 1002:7550 (RX 9070 XT / gfx1201); its amdgpu hwmon
power1_average is sampled in microwatts. Nothing else on the card is modified.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PCI_ID = "1002:7550"


def find_hwmon() -> Path:
    for d in sorted(Path("/sys/class/drm").glob("card*/device")):
        try:
            if PCI_ID not in (d / "uevent").read_text():
                continue
        except OSError:
            continue
        for h in sorted((d / "hwmon").glob("hwmon*")):
            p = h / "power1_average"
            if p.exists():
                return p
    raise SystemExit(f"no amdgpu hwmon power1_average for PCI ID {PCI_ID}")


def read_uw(path: Path) -> int:
    return int(path.read_text().strip())


def env_info() -> dict:
    out = {"kernel": platform.release(), "python": platform.python_version()}
    for name, cmd in (
        ("rocm", "cat /opt/rocm/.info/version"),
        ("mesa", "vulkaninfo --summary 2>/dev/null | grep -m1 driverInfo"),
        ("gpu", "rocminfo 2>/dev/null | grep -m2 'Marketing Name'"),
    ):
        try:
            r = subprocess.run(
                cmd, check=False, shell=True, capture_output=True, text=True, timeout=20
            )
            out[name] = (r.stdout or r.stderr).strip()[:300]
        except Exception as e:
            out[name] = f"error: {e}"
    return out


def run_probe(probe: Path, bytes_: int, reps: int, seconds: float, hw: Path | None):
    load: list[int] = []
    p = subprocess.Popen(
        [str(probe), str(bytes_), str(reps), str(seconds)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    while p.poll() is None:
        if hw is not None:
            load.append(read_uw(hw))
            time.sleep(0.25)
        else:
            time.sleep(0.1)
    out, err = p.communicate()
    if p.returncode != 0:
        raise SystemExit(err or f"probe failed rc={p.returncode}")
    return json.loads(out), load


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "raw-0.json"))
    ap.add_argument("--idle-seconds", type=int, default=30)
    ap.add_argument("--load-seconds", type=int, default=20)
    ap.add_argument("--probe", default=str(HERE / "probe"))
    ap.add_argument("--bytes", type=int, default=1 << 30)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()

    hw = find_hwmon()
    probe = Path(a.probe)
    if not probe.exists():
        subprocess.run(
            ["hipcc", "-O3", "--offload-arch=gfx1201", str(HERE / "probe.cpp"), "-o", str(probe)],
            check=True,
        )

    idle = [read_uw(hw) for _ in range(a.idle_seconds) for _ in (time.sleep(1),)]

    timed, _ = run_probe(probe, a.bytes, a.reps, 0.0, None)
    timed["load_power_uw"] = None
    sustained, load = run_probe(probe, a.bytes, 1, float(a.load_seconds), hw)

    doc = {
        "hwmon": str(hw),
        "pci_id": PCI_ID,
        "idle_power_uw": idle,
        "load_power_uw": load,
        "probe": timed,
        "sustained": sustained,
        "environment": env_info(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
    med = sorted(timed["read_ms"])[len(timed["read_ms"]) // 2]
    print(
        f"wrote {a.out}: idle median {sorted(idle)[len(idle) // 2] / 1e6:.1f} W, "
        f"load median {sorted(load)[len(load) // 2] / 1e6:.0f} W "
        f"(max {max(load) / 1e6:.0f} W, n={len(load)}), "
        f"read median {med:.3f} ms = {a.bytes / (med / 1e3) / 1e9:.0f} GB/s, "
        f"sustained passes {sustained['passes']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
