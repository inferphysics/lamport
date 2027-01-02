"""Watch an isolated client and its descendants from the Linux host PID namespace."""

from __future__ import annotations

import argparse
import ctypes as c
import os
import signal
import subprocess
import sys
import time
from collections import deque
from contextlib import suppress
from pathlib import Path
from typing import TextIO


class Process(c.Structure):
    _fields_ = [
        ("pid", c.c_uint),
        ("memory", c.c_uint64),
        ("gpu_id", c.c_uint),
        ("compute_id", c.c_uint),
    ]


class Rates(c.Structure):
    _fields_ = [("gpu", c.c_uint), ("memory", c.c_uint)]


class Memory(c.Structure):
    _fields_ = [
        ("version", c.c_uint),
        *[(k, c.c_uint64) for k in ("total", "reserved", "free", "used")],
    ]


def check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


class Device:
    """Use the driver's NVML ABI. Keep physical identifiers out of the log."""

    def __init__(self, index: int) -> None:
        self.lib = c.CDLL("libnvidia-ml.so.1")
        self.handle = c.c_void_p()
        self.call("Init_v2")
        self.call("DeviceGetHandleByIndex_v2", index, c.byref(self.handle))

    def call(self, name: str, *args: object) -> None:
        status = getattr(self.lib, "nvml" + name)(*args)
        check(status == 0, f"NVML {name} failed with status {status}")

    def text(self, name: str) -> str:
        value = c.create_string_buffer(128)
        self.call("DeviceGet" + name, self.handle, value, len(value))
        return value.value.decode()

    def number(self, name: str, *args: int) -> int:
        value = c.c_uint()
        self.call("DeviceGet" + name, self.handle, *args, c.byref(value))
        return value.value

    def sample(self) -> tuple[set[int], tuple[int, int, int, int, float]]:
        check(self.number("PowerManagementLimit") == 250000, "power limit changed")
        clients = set()
        for kind in ("Compute", "Graphics"):
            entries = (Process * 128)()
            count = c.c_uint(len(entries))
            self.call(f"DeviceGet{kind}RunningProcesses_v3", self.handle, c.byref(count), entries)
            clients.update(entries[i].pid for i in range(count.value))
        mem = Memory()
        mem.version = (2 << 24) | c.sizeof(Memory)
        self.call("DeviceGetMemoryInfo_v2", self.handle, c.byref(mem))
        check(
            mem.total > 0 and mem.total == mem.free + mem.reserved + mem.used, "memory accounting"
        )
        rates = Rates()
        self.call("DeviceGetUtilizationRates", self.handle, c.byref(rates))
        return clients, (
            mem.used >> 20,
            rates.gpu,
            self.number("Temperature", 0),
            self.number("ClockInfo", 0),
            self.number("PowerUsage") / 1000,
        )

    def idle(self) -> None:
        clients, (mib, pct, *_) = self.sample()
        check(not clients and mib <= 40 and pct == 0, "device in use")


def ours(pid: int, root: int) -> bool:
    """A client that vanishes during the check has uncertain ownership."""
    try:
        visited = set()
        while pid > 1 and pid not in visited:
            if pid == root:
                return True
            visited.add(pid)
            proc = Path(f"/proc/{pid}")
            if proc.stat().st_uid != os.getuid():
                return False
            pid = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[1])
    except (OSError, IndexError, ValueError):
        return False
    return False


def counters() -> dict[str, tuple[int, int, int]]:
    result = {}
    for line in Path("/proc/stat").read_text().splitlines():
        if line.startswith("cpu"):
            key, *fields = line.split()
            v = list(map(int, fields[:8]))
            # Linux reports normal user, nice, system, idle, iowait,
            # irq, softirq and steal ticks, in that order.
            result[key] = (sum(v), v[3] + v[4], v[0] + sum(v[5:]))
    return result


def fraction(before, after, key, *, competing=False):
    a, b = before[key], after[key]
    total = max(1, b[0] - a[0])
    if competing:
        return (b[2] - a[2]) / total
    return 1 - (b[1] - a[1]) / total


def pressure(history: deque, pair: tuple[float, ...]) -> None:
    history.append(pair)
    check(max(pair) <= 0.75, "occupied core")
    if len(history) == 5:
        check(max(map(sum, zip(*history, strict=True))) <= 1.25, "sustained CPU pressure")


def watch(
    device: Device, child: subprocess.Popen, log: TextIO, keys: list[str], before, start: int
) -> int:
    left = start
    n = len(before) - 1
    history = deque(maxlen=5)
    active = False
    index = 0
    while child.poll() is None:
        try:
            child.wait(timeout=0.4)
            break
        except subprocess.TimeoutExpired:
            pass
        now = counters()
        clients, gauges = device.sample()
        check(all(ours(pid, child.pid) for pid in clients), "unverified GPU client")
        active |= bool(clients)
        check(before.keys() == now.keys(), "CPU topology changed")
        heat = n * fraction(before, now, "cpu")
        check(0 <= heat < min(19.85, n - 4.15), "host pressure")
        load = tuple(fraction(before, now, k, competing=True) for k in keys)
        pressure(history, load)
        print("SAMPLE []", *gauges, file=log, flush=True)
        right = time.monotonic_ns()
        print("CLOCK", index, left, right, heat, *load, file=log, flush=True)
        check(right - start < 1500 * 10**9, "pair timeout")
        before, left = now, right
        index += 1
    status = child.wait()
    check(not device.sample()[0], "device still in use")
    check(active or status != 0, "no active clients")
    print("END", status, "samples", index, file=log, flush=True)
    return status


def run(device: Device, index: int, command: list[str], log: TextIO) -> int:
    name = device.text("Name")
    uuid = device.text("UUID")
    check(name == "NVIDIA GeForce RTX 3090" and uuid.startswith("GPU-"), "wrong device")
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES", uuid) == uuid, "pre-existing visibility restriction"
    )
    cores = sorted(os.sched_getaffinity(0))
    check(
        len(cores) == 2 and os.getpriority(os.PRIO_PROCESS, 0) == 19, "run on two cores at nice 19"
    )
    for core in cores:
        path = Path(f"/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list")
        check(path.read_text().strip() == str(core), "use physical cores with SMT off")
    keys = [f"cpu{i}" for i in cores]
    before = counters()
    for _ in range(3):
        device.idle()
        time.sleep(0.55)
    now = counters()
    n = len(now) - 1
    check(n * fraction(before, now, "cpu") + 2.75 <= min(n - 4, 20), "insufficient idle CPUs")
    check(all(fraction(before, now, k) <= 0.09 for k in keys), "busy cores")
    device.idle()
    print(
        "DEVICE",
        index,
        name,
        "W",
        device.number("PowerManagementLimit") / 1000,
        file=log,
        flush=True,
    )
    before = counters()
    start = time.monotonic_ns()
    child = subprocess.Popen(
        command, env={**os.environ, "CUDA_VISIBLE_DEVICES": uuid}, start_new_session=True
    )
    try:
        return watch(device, child, log, keys, before, start)
    finally:
        if child.poll() is None:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(5)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()


def interrupt(*_):
    raise InterruptedError("interrupted")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, help="physical NVML index")
    parser.add_argument("log", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.index < 0 or not args.command:
        parser.error("supply a device index, new log and client command")
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupt)
    with args.log.open("x", encoding="utf-8") as stream:
        dev = Device(args.index)
        try:
            return run(dev, args.index, args.command, stream)
        except (RuntimeError, InterruptedError) as exc:
            print("YIELD", exc, file=stream)
            return 75
        finally:
            dev.call("Shutdown")


if __name__ == "__main__":
    sys.exit(main())
