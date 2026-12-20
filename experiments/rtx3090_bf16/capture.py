"""Ch5 capture for a 4x RTX 4090 host. Raw measurements only; no fitting, no fallback values.

Writes raw.json after every section. Usage: python capture.py [outdir]
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from functools import partial

import torch

OUT = sys.argv[1] if len(sys.argv) > 1 else "raw"
os.makedirs(OUT, exist_ok=True)
MiB = 1 << 20
R = {
    "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "sections": {},
    "errors": {},
}
NG = torch.cuda.device_count()
R["gpu_count"] = NG


def save() -> None:
    with open(f"{OUT}/raw.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1)


def sh(name: str, cmd: str) -> None:
    try:
        o = subprocess.run(
            cmd, check=False, shell=True, capture_output=True, text=True, timeout=120
        )
        body = o.stdout + ("\n[stderr]\n" + o.stderr if o.stderr.strip() else "")
    except Exception as e:
        body = "FAILED " + repr(e)
    with open(f"{OUT}/{name}.txt", "w", encoding="utf-8") as f:
        f.write(body)


def sync(*devs: int) -> None:
    for d in devs:
        torch.cuda.synchronize(d)


def timed(op, devs, warm=5, reps=21):
    for _ in range(warm):
        op()
    sync(*devs)
    samples = []
    for _ in range(reps):
        sync(*devs)
        t0 = time.perf_counter_ns()
        op()
        sync(*devs)
        samples.append(time.perf_counter_ns() - t0)
    return samples  # ns per op


def section(name: str) -> Callable[[Callable[[], object]], None]:
    def deco(fn: Callable[[], object]) -> None:
        t0 = time.time()
        try:
            R["sections"][name] = fn()
        except Exception as e:
            R["errors"][name] = repr(e)[:500]
        R.setdefault("section_seconds", {})[name] = round(time.time() - t0, 1)
        save()
        status = "ERROR" if name in R["errors"] else ""
        print(name, "done", R["section_seconds"][name], "s", status, flush=True)

    return deco


SHELL_COMMANDS = [
    ("nvidia-smi-q", "nvidia-smi -q"),
    ("nvidia-smi-topo", "nvidia-smi topo -m"),
    ("lscpu", "lscpu"),
    ("meminfo", "cat /proc/meminfo"),
    ("free", "free -b"),
    ("cgroup-memory-max", "cat /sys/fs/cgroup/memory.max"),
    ("numa", "numactl -H || lscpu | grep -i numa"),
    ("dmidecode-memory", "dmidecode -t memory"),
    (
        "nvidia-smi-pcie",
        "nvidia-smi --query-gpu=index,name,pci.bus_id,memory.total,pcie.link.gen.current,"
        "pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,"
        "driver_version --format=csv",
    ),
    ("uname", "uname -a"),
    ("lspci-nvidia", "lspci -vv -d 10de: 2>/dev/null | grep -E '^[0-9a-f]|LnkSta:|LnkCap:'"),
]

for name, cmd in SHELL_COMMANDS:
    sh(name, cmd)


def _run_all(ops: list) -> None:
    for op in ops:
        op()


def _relay(relay, x, y) -> None:
    relay.copy_(x)
    y.copy_(relay)


def _copy_after_barrier(barrier, dst, src) -> None:
    barrier.wait()
    dst.copy_(src)


@section("capacity")
def _capacity() -> dict:
    free_total = [torch.cuda.mem_get_info(i)[1] for i in range(NG)]
    props_total = [torch.cuda.get_device_properties(i).total_memory for i in range(NG)]
    d = {
        "gpu_mem_get_info_total": free_total,
        "gpu_total_memory_props": props_total,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(NG)],
    }
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemTotal"):
                d["host_MemTotal_bytes"] = int(line.split()[1]) * 1024
    return d


@section("peer_access")
def _peer_access() -> list:
    return [
        [bool(torch.cuda.can_device_access_peer(i, j)) if i != j else None for j in range(NG)]
        for i in range(NG)
    ]


@section("gddr_read_sum")  # same method as the 2026-12-19 transfer.py: FP32 sum input-read rate
def _gddr_read_sum() -> dict:
    out = {}
    for g in range(NG):
        for size in (128 * MiB, 256 * MiB, 512 * MiB):
            x = torch.rand(size // 4, device=f"cuda:{g}", dtype=torch.float32)
            y = torch.empty((), device=f"cuda:{g}", dtype=x.dtype)
            s = timed(partial(torch.sum, x, dim=0, out=y), [g])
            out[f"gpu{g}_{size}"] = {"bytes": size, "ns": s}
            del x, y
    return out


@section("gddr_copy")  # on-device copy: each byte is read once and written once
def _gddr_copy() -> dict:
    out = {}
    for g in range(NG):
        size = 512 * MiB
        x = torch.randint(0, 256, (size,), dtype=torch.uint8, device=f"cuda:{g}")
        y = torch.empty_like(x)
        s = timed(partial(y.copy_, x), [g], reps=51)
        out[f"gpu{g}_{size}"] = {"bytes": size, "ns": s}
        del x, y
    return out


@section("pcie_h2d_d2h")  # pinned host <-> device, one card at a time
def _pcie_h2d_d2h() -> dict:
    out = {}
    for g in range(NG):
        for size in (4096, 65536, 128 * MiB, 256 * MiB, 512 * MiB):
            h = torch.randint(0, 256, (size,), dtype=torch.uint8).pin_memory()
            d = torch.empty(size, dtype=torch.uint8, device=f"cuda:{g}")
            reps = 201 if size <= 65536 else 21
            up = partial(d.copy_, h, non_blocking=True)
            down = partial(h.copy_, d, non_blocking=True)
            out[f"h2d_gpu{g}_{size}"] = {"bytes": size, "ns": timed(up, [g], reps=reps)}
            out[f"d2h_gpu{g}_{size}"] = {"bytes": size, "ns": timed(down, [g], reps=reps)}
            del h, d
    return out


@section("d2d_pairs")  # cuda:i -> cuda:j copy; the path is whatever the driver picks (peer_access)
def _d2d_pairs() -> dict:
    out = {}
    for i in range(NG):
        for j in range(NG):
            if i == j:
                continue
            for size in (4096, 65536, 256 * MiB):
                x = torch.randint(0, 256, (size,), dtype=torch.uint8, device=f"cuda:{i}")
                y = torch.empty(size, dtype=torch.uint8, device=f"cuda:{j}")
                reps = 201 if size <= 65536 else 21
                s = timed(partial(y.copy_, x), [i, j], reps=reps)
                ok = bool(torch.equal(y.cpu(), x.cpu()))
                out[f"{i}to{j}_{size}"] = {"bytes": size, "ns": s, "verified_equal": ok}
                del x, y
    return out


@section("d2d_staged_pairs")  # explicit GPU i -> pinned host -> GPU j, both legs timed together
def _d2d_staged_pairs() -> dict:
    out = {}
    for i in range(NG):
        for j in range(NG):
            if i == j:
                continue
            for size in (4096, 256 * MiB):
                x = torch.randint(0, 256, (size,), dtype=torch.uint8, device=f"cuda:{i}")
                relay = torch.empty(size, dtype=torch.uint8).pin_memory()
                y = torch.empty(size, dtype=torch.uint8, device=f"cuda:{j}")
                reps = 101 if size == 4096 else 21
                op = partial(_relay, relay, x, y)
                out[f"{i}to{j}_{size}"] = {"bytes": size, "ns": timed(op, [i, j], reps=reps)}
                del x, y, relay
    return out


@section("h2d_concurrent")  # all cards receive pinned host data at once: aggregate host traffic
def _h2d_concurrent() -> dict:
    size = 512 * MiB
    hs = [torch.randint(0, 256, (size,), dtype=torch.uint8).pin_memory() for _ in range(NG)]
    ds = [torch.empty(size, dtype=torch.uint8, device=f"cuda:{g}") for g in range(NG)]
    ops = [partial(ds[g].copy_, hs[g], non_blocking=True) for g in range(NG)]
    return {"bytes_total": size * NG, "ns": timed(partial(_run_all, ops), list(range(NG)))}


# host DRAM copy, T threads each copying its own 1 GiB buffer; bytes copied (read + written)
@section("host_dram_copy")
def _host_dram_copy() -> dict:
    out = {"cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads()}
    size = 1024 * MiB
    torch.set_num_threads(1)
    for threads in (1, 2, 4, 8, 12, 16, 24, 48):
        if threads > (os.cpu_count() or 1):
            break
        src = [torch.empty(size, dtype=torch.uint8).fill_(t + 1) for t in range(threads)]
        dst = [torch.empty(size, dtype=torch.uint8) for _ in range(threads)]
        for t in range(threads):
            dst[t].copy_(src[t])
        samples = []
        for _ in range(7):
            bar = threading.Barrier(threads + 1)
            th = [
                threading.Thread(target=_copy_after_barrier, args=(bar, dst[t], src[t]))
                for t in range(threads)
            ]
            for x in th:
                x.start()
            bar.wait()
            t0 = time.perf_counter_ns()
            for x in th:
                x.join()
            samples.append(time.perf_counter_ns() - t0)
        out[f"threads{threads}"] = {"bytes_copied_total": size * threads, "ns": samples}
        del src, dst
    # read-only pass: sum over a 4 GiB uint8 buffer with all threads
    torch.set_num_threads(os.cpu_count() or 1)
    x = torch.empty(4096 * MiB, dtype=torch.uint8).fill_(3)
    s = []
    for _ in range(7):
        t0 = time.perf_counter_ns()
        x.sum()
        s.append(time.perf_counter_ns() - t0)
    out["sum_read_all_threads"] = {
        "bytes": 4096 * MiB,
        "ns": s,
        "threads": torch.get_num_threads(),
    }
    return out


@section("bf16_matmul")  # trust check only (vs whitepaper 165.2 TFLOP/s); not used as a figure
def _bf16_matmul() -> dict:
    out = {}
    n = 8192
    for g in range(NG):
        a = torch.randn(n, n, device=f"cuda:{g}", dtype=torch.bfloat16)
        b = torch.randn(n, n, device=f"cuda:{g}", dtype=torch.bfloat16)
        s = timed(partial(torch.matmul, a, b), [g], warm=3, reps=11)
        out[f"gpu{g}"] = {"n": n, "flops_per_op": 2 * n**3, "ns": s}
        del a, b
    return out


R["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
save()
print("CAPTURE_DONE errors:", R["errors"], flush=True)
