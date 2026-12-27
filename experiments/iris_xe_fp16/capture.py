"""Capture one run on the Windows Iris Xe. Replay and tests do not import PyOpenCL."""

import argparse
import ctypes
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyopencl as cl
from protocol import ATTN_ATOL, LANES, MIB, SAMPLES, SEEDS, WARMUP, Case, order

KERNELS = Path(__file__).with_name("kernels.cl")
FLAGS = cl.mem_flags


def free_mib() -> int:
    """Available physical memory on Windows, rounded down to 64 MiB."""

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32),
            ("load", ctypes.c_uint32),
            ("total", ctypes.c_uint64),
            ("available", ctypes.c_uint64),
            ("other", ctypes.c_uint64 * 5),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    get_status = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    get_status.argtypes = [ctypes.POINTER(MemoryStatus)]
    get_status.restype = ctypes.c_int
    if not get_status(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return status.available // (64 * MIB) * 64


def memory_modules() -> list[list[int]]:
    """Only processor match and memory geometry. Never serialize system inventory."""
    command = r"""
    $ErrorActionPreference = 'Stop'
    $cpu = Get-CimInstance -ClassName Win32_Processor -Property Name
    if (@($cpu).Count -ne 1 -or $cpu.Name -notmatch '\bi7-1185G7\b') { throw 'Different CPU' }
    $fields = 'SMBIOSMemoryType', 'ConfiguredClockSpeed', 'DataWidth'
    $dims = @(Get-CimInstance -ClassName Win32_PhysicalMemory -Property $fields |
              Select-Object -Property $fields)
    ConvertTo-Json -InputObject $dims -Compress
    """
    raw = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        timeout=30,
    )
    result = sorted(
        [int(d[k]) for k in ("SMBIOSMemoryType", "ConfiguredClockSpeed", "DataWidth")]
        for d in json.loads(raw)
    )
    if not result or any(t != 26 or speed <= 0 or width != 64 for t, speed, width in result):
        raise ValueError("This experiment covers the DDR4 configuration")
    return result


def setup():
    gpus = [d for p in cl.get_platforms() for d in p.get_devices(cl.device_type.GPU)]
    if len(gpus) != 1:
        raise ValueError("This profile describes one visible GPU")
    device = gpus[0]
    if (
        "Iris(R) Xe Graphics" not in device.name
        or device.max_compute_units != 96
        or not device.host_unified_memory
        or "cl_khr_fp16" not in device.extensions.split()
    ):
        raise ValueError("Expected 96-EU Iris Xe, shared memory and cl_khr_fp16")
    context = cl.Context([device])
    queue = cl.CommandQueue(context, properties=cl.command_queue_properties.PROFILING_ENABLE)
    source = KERNELS.read_text(encoding="utf-8").encode("utf-8")
    program = cl.Program(context, source.decode("utf-8")).build(options=["-cl-std=CL1.2"])
    kernels = {k.function_name: k for k in program.all_kernels()}
    modules = memory_modules()
    hardware = {
        "cpu": "i7-1185G7",
        "ddr4": modules,
        "device": device.name.strip(),
        "gpu_count": len(gpus),
        "compute_units": device.max_compute_units,
        "max_clock_mhz": device.max_clock_frequency,
        "unified": bool(device.host_unified_memory),
        "global_bytes": device.global_mem_size,
        "max_alloc_bytes": device.max_mem_alloc_size,
        "timer_ns": device.profiling_timer_resolution,
        "fp16": "cl_khr_fp16" in device.extensions.split(),
        "driver": device.driver_version.strip(),
        "opencl": device.version.strip(),
        "pyopencl": cl.VERSION_TEXT,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "system": f"{platform.system()} {platform.release()}",
        "kernels_sha256": hashlib.sha256(source).hexdigest(),
        "protocol_sha256": hashlib.sha256(
            KERNELS.with_name("protocol.py").read_text(encoding="utf-8").encode("utf-8")
        ).hexdigest(),
    }
    return queue, kernels, hardware


def prepare(case: Case, queue, kernels, seed: int):
    """Allocate once, before warm-up. Timed calls only enqueue resident kernels."""
    rng = np.random.default_rng(seed)
    ctx = queue.context

    def upload(data):
        return cl.Buffer(ctx, FLAGS.READ_ONLY | FLAGS.COPY_HOST_PTR, hostbuf=data)

    def output(shape, dtype):
        expected_shape = np.empty(shape, dtype=dtype)
        return cl.Buffer(ctx, FLAGS.WRITE_ONLY, expected_shape.nbytes), expected_shape

    if case.kind == "read":
        vectors = case.work // 16
        raw = rng.integers(0, 2**32, size=(vectors, 4), dtype=np.uint32)
        expected = raw.reshape(-1, LANES, 4).sum(axis=0, dtype=np.uint32)
        src = upload(raw)
        out, actual = output((LANES, 4), np.uint32)

        def stream():
            return (kernels["stream"](queue, (LANES,), (128,), src, out, np.int32(vectors)),)

        return stream, out, actual, expected

    def signs(*shape):
        # Every partial dot product has magnitude <= 2048 in units of 1/4.
        # This makes the projection checks exact even with FP16 accumulation.
        return rng.integers(0, 2, shape, dtype=np.int8).astype(np.float16) - np.float16(0.5)

    m, k, n, heads = case.rows, case.depth, case.cols, case.heads
    left = signs(heads, m, k)
    right = signs(heads, k, n)
    a = upload(left)
    b = upload(np.ascontiguousarray(right.transpose(0, 2, 1)) if m == 1 else right)
    ab = left.astype(np.float32) @ right.astype(np.float32)
    if m == 1:
        out, actual = output(ab.shape, np.float16)

        def vector():
            return (kernels["matvec"](queue, (n * 64,), (64,), a, b, out, np.int32(k)),)

        return vector, out, actual, ab

    def gemm(x, w, dest, rows, depth, cols):
        return kernels["project"](
            queue,
            (cols // 8, rows // 4, heads),
            (8, 4, 1),
            x,
            w,
            dest,
            np.int32(rows),
            np.int32(depth),
            np.int32(cols),
        )

    if case.kind != "attention":
        out, actual = output(ab.shape, np.float16)

        def projection():
            return (gemm(a, b, out, m, k, n),)

        return projection, out, actual, ab

    scale = np.float32(k**-0.5)
    value = signs(heads, n, k)
    v = upload(value)
    scores = cl.Buffer(ctx, FLAGS.READ_WRITE, heads * m * n * 2)
    out, actual = output((heads, m, k), np.float16)
    logits = ab * scale
    p = np.exp(logits - logits.max(axis=-1, keepdims=True))
    expected = (p / p.sum(axis=-1, keepdims=True)) @ value.astype(np.float32)

    def attention():
        qk = gemm(a, b, scores, m, k, n)
        norm = kernels["normalize_rows"](
            queue, (heads * m * 64,), (64,), scores, np.int32(n), scale
        )
        pv = gemm(scores, v, out, m, n, k)
        return qk, norm, pv

    return attention, out, actual, expected


def measure(case: Case, queue, kernels, seed: int, verify: bool):
    launch, out, actual, expected = prepare(case, queue, kernels, seed)
    queue.finish()
    device_ns, wall_ns = [], []
    for _ in range(1 if verify else WARMUP + SAMPLES):
        start = time.perf_counter_ns()
        events = launch()
        events[-1].wait()
        wall_ns.append(time.perf_counter_ns() - start)
        device_ns.append(events[-1].profile.end - events[0].profile.start)
    cl.enqueue_copy(queue, actual, out, is_blocking=True)
    if case.kind == "read":
        error = float(np.count_nonzero(actual != expected))
    else:
        error = float(np.max(np.abs(actual.astype(np.float32) - expected)))
    limit = ATTN_ATOL if case.kind == "attention" else 0.0
    if not np.isfinite(error) or error > limit:
        raise ValueError(f"{case.name} CPU check failed, max difference {error}")
    return {
        "case": case._asdict(),
        "max_error": error,
        "device_ns": device_ns,
        "wall_ns": wall_ns,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path)
    group.add_argument(
        "--verify", action="store_true", help="One correctness pass, no timings saved"
    )
    args = parser.parse_args()
    if args.out and args.out.exists():
        parser.error("Use a fresh output path")
    if platform.system() != "Windows":
        parser.error("The memory probe requires Windows")
    queue, kernels, device = setup()
    initial = free_mib()
    date = datetime.now(timezone.utc).date().isoformat()
    results = []
    for i, case in enumerate(order(args.seed)):
        if free_mib() < 1536:
            raise RuntimeError("Too little available physical memory for a clean capture")
        item = measure(case, queue, kernels, args.seed * 100 + i, args.verify)
        results.append(item)
        print(case.name, "max difference", item["max_error"], flush=True)
    if args.verify:
        return
    data = {
        "day_utc": date,
        "seed": args.seed,
        "device": device,
        "available_mib": [initial, free_mib()],
        "warmups": WARMUP,
        "samples": SAMPLES,
        "results": results,
    }
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
