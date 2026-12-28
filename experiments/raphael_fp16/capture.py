"""Capture on Windows. Uses a single gfx1036 and records no host names or device ids."""

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyopencl as cl
from plan import (
    BLOCK,
    BUDGET,
    COUNT,
    FILES,
    HERE,
    SAMPLES,
    SEEDS,
    SHAPES,
    WARM,
    case_order,
    pattern,
    salt,
)


def require(cond, message):
    if not cond:
        raise RuntimeError(message)


def hardware():
    script = """
    $cpu = (Get-CimInstance Win32_Processor).Name
    $mem = @(Get-CimInstance Win32_PhysicalMemory |
        Select-Object Capacity,DataWidth,ConfiguredClockSpeed,SMBIOSMemoryType)
    $os = Get-CimInstance Win32_OperatingSystem
    [pscustomobject]@{cpu=$cpu; dimms=$mem; free_kib=$os.FreePhysicalMemory;
        visible_kib=$os.TotalVisibleMemorySize} | ConvertTo-Json -Depth 4 -Compress
    """
    return json.loads(
        subprocess.check_output(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    )


def target():
    found = [
        d
        for p in cl.get_platforms()
        if p.name.startswith("AMD ")
        for d in p.get_devices(device_type=cl.device_type.GPU)
        if d.name.strip() == "gfx1036" and d.vendor_id == 0x1002
    ]
    require(len(found) == 1, "Expected exactly one AMD gfx1036")
    (d,) = found
    require(d.host_unified_memory and "cl_khr_fp16" in d.extensions.split(), "Need shared FP16")
    require(d.max_mem_alloc_size >= BLOCK and d.global_mem_size >= BUDGET, "Pool too large")
    return d


def properties(d):
    return {
        k: getattr(d, k)
        for k in (
            "name",
            "vendor_id",
            "board_name_amd",
            "version",
            "driver_version",
            "opencl_c_version",
            "global_mem_size",
            "max_mem_alloc_size",
            "host_unified_memory",
            "max_compute_units",
            "max_clock_frequency",
            "profiling_timer_resolution",
            "local_mem_size",
            "max_work_group_size",
            "half_fp_config",
            "simd_per_compute_unit_amd",
        )
    }


def allocate(queue, program, seed):
    buffers = [cl.Buffer(queue.context, cl.mem_flags.READ_WRITE, BLOCK) for _ in range(COUNT)]
    fill = cl.Kernel(program, "populate")
    for i, buffer in enumerate(buffers):
        fill(queue, (BLOCK // 16,), (128,), buffer, np.uint32(salt(seed, i)))
    queue.finish()
    after = hardware()["free_kib"]
    require(after > 1536 * 1024, "Low available memory after writing the pool")
    # Touch every word before reusing any allocation. Keep these reads off the clock.
    chunk = 1 << 20
    row = np.empty(chunk, dtype=np.uint32)
    records = []
    for i, buffer in enumerate(buffers):
        key = salt(seed, i)
        digest = hashlib.sha256()
        for start in range(0, BLOCK // 4, chunk):
            cl.enqueue_copy(queue, row, buffer, src_offset=start * 4, is_blocking=True)
            require(np.array_equal(row, pattern(start, chunk, key)), f"Readback {i} at {start}")
            digest.update(row)
        records.append({"key": key, "words": BLOCK // 4, "sha256": digest.hexdigest()})
    return buffers, {"free_kib": after, "verified": records}


def timed(queue, kernel, grid, group, args, dst, expected):
    # One synchronised kernel at a time. No queues or work on the discrete GPU.
    result = np.empty_like(expected, order="C")
    stamps = []
    origin = None
    error = 0.0
    first = None
    for _ in range(WARM + SAMPLES):
        event = kernel(queue, grid, group, *args)
        event.wait()
        start, end = event.profile.start, event.profile.end
        require(end > start, "Nonpositive device interval")
        if origin is None:
            origin = start
        stamps.append([start - origin, end - origin])
        cl.enqueue_copy(queue, result, dst, is_blocking=True)
        if first is None:
            first = result.copy()
        require(np.array_equal(first, result), "Result changed between launches")
        if expected.dtype == np.uint32:
            require(np.array_equal(expected, result), "Read checksum")
        else:
            error = float(np.max(np.abs(result - expected)))
            require(error <= (2e-5 if kernel.function_name == "gqa" else 0), f"Max error {error}")
    return {
        "kernel": kernel.function_name,
        "grid": list(grid),
        "group": list(group),
        "ns": stamps,
        "elements": result.size,
        "checked": result.size * len(stamps),
        "max_abs": error,
        "result_sha256": hashlib.sha256(result).hexdigest(),
    }


def read_case(queue, kernel, pool, size, seed):
    buf = COUNT - 1
    n = size // (4 * 64)
    # 16 stripes of uint4 per thread, accumulated modulo 2**32.
    sums = np.zeros(n, dtype=np.uint32)
    for row in range(16):
        words = pattern(4 * row * n, 4 * n, salt(seed, buf))
        sums += words.reshape(n, 4).sum(axis=1, dtype=np.uint32)
    return timed(queue, kernel, (n,), (128,), (pool[buf], pool[3]), pool[3], sums)


def inputs(queue, pool, source, *shapes):
    values = []
    for buf, shape in zip(pool[: len(shapes)], shapes, strict=True):
        a = source.integers(-8, 9, size=shape, dtype=np.int16).astype(np.float16)
        a *= np.float16(0.125)
        require(a.nbytes <= BLOCK, "Input too large")
        cl.enqueue_copy(queue, buf, a, is_blocking=True)
        values.append(a.astype(np.float32))
    return values


def multiply(queue, kernels, pool, dims, rng):
    m, k, n = dims
    x, w = inputs(queue, pool, rng, (m, k), (k, n))
    expected = x @ w
    args = (*pool[:2], pool[3], np.int32(k), np.int32(n))
    if m == 4:
        return timed(queue, kernels["decode"], (n // 4, 8), (32, 8), args, pool[3], expected)
    return timed(queue, kernels["project"], (n // 4, m), (16, 16), args, pool[3], expected)


def attention(queue, kernel, pool, dims, rng):
    batch, h, g, seq, width = dims
    shape = (batch, g, seq, width)
    q, k, v = inputs(queue, pool, rng, (batch, h, width), shape, shape)
    # Keep the two queries per KV head together, in the same order as the device.
    q = q.reshape(batch, g, h // g, width)
    scores = (q @ k.swapaxes(-2, -1)).astype(np.float64) / np.sqrt(width)
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    expected = (probs @ v).astype(np.float32).reshape(batch, h, width)
    args = (*pool[:4], np.int32(seq), cl.LocalMemory(4 * seq))
    return timed(queue, kernel, (batch * h * width,), (width,), args, pool[3], expected)


def capture(session):
    seed = SEEDS[session]
    h = hardware()
    require("7800X3D" in h["cpu"], "Unexpected CPU")
    require(h["free_kib"] >= 4 * 1024**2, "Need four GiB free")
    h["cpu"] = h["cpu"].strip()
    d = target()
    context = cl.Context([d])
    props = cl.command_queue_properties.PROFILING_ENABLE
    queue = cl.CommandQueue(context, d, properties=props)
    build = ["-cl-std=CL1.2"]
    program = cl.Program(context, (HERE / "kernels.cl").read_text(encoding="utf-8")).build(
        options=build.copy()
    )
    ops = {fn.function_name: fn for fn in program.all_kernels()}
    pool, check = allocate(queue, program, seed)
    print(f"Session {session} verified {len(pool)} buffers", flush=True)
    cases = []
    for label in case_order(session):
        dims = SHAPES[label]
        rng = np.random.default_rng([seed, list(SHAPES).index(label)])
        if len(dims) == 1:
            record = read_case(queue, ops["stream"], pool, dims[0], seed)
        elif len(dims) == 3:
            record = multiply(queue, ops, pool, dims, rng)
        else:
            record = attention(queue, ops["gqa"], pool, dims, rng)
        cases.append({"name": label, "shape": list(dims), **record})
        print(label, record["elements"], record["max_abs"], flush=True)
    return {
        "schema": 1,
        "session": session,
        "seed": seed,
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in FILES},
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pyopencl": cl.VERSION_TEXT,
            "system": platform.system(),
        },
        "host": h,
        "device": properties(d),
        "pool": check,
        "devices": len(context.devices),
        "options": build,
        "warmup": WARM,
        "cases": cases,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("session", type=int, choices=range(len(SEEDS)))
    ap.add_argument("destination", type=Path)
    options = ap.parse_args()
    require(not options.destination.exists(), "Select a fresh output path")
    data = capture(options.session)
    with options.destination.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
