"""Time dense warp MMA and a memory read on one desktop GeForce RTX 5060 Ti 16GB (Linux or WSL2).

Adapted from experiments/rtx4060/probe.py: the same all-ones MMA loop and coalesced read, timed
by CUDA events around one launch. Changed for this card: FP8 and FP4 kernels, 36 SMs, an SM
cycle count beside each MMA time, chains that start from different values, and a check of the
output after every timed launch.

python capture.py RUN FOLDER   one fresh process per run, writes FOLDER/run-RUN.json
python capture.py --check      compile and verify every kernel once, without printing times
"""

from __future__ import annotations

import argparse
import ctypes as ct
import datetime as dt
import hashlib
import json
import os
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

NAME, SMS = "NVIDIA GeForce RTX 5060 Ti", 36
RUNS, WARM, TRIALS = 5, 512, 11
THREADS, LOOPS, CHAINS = 128, 4096, 8
MMA_BLOCKS, READ_BLOCKS = 8 * SMS, 16 * SMS
READ_BYTES = 288 << 20

# Inner dimension K, 1.0 packed into 32 bits, and the instruction. All have M=16, N=8 and FP32
# accumulators. FP4 is NVFP4 (E2M1 with UE4M3 scales, here all 1.0), which has no unscaled form.
MMA = {
    "fp16": (16, 0x3C003C00, "m16n8k16.row.col.f32.f16.f16.f32"),
    "bf16": (16, 0x3F803F80, "m16n8k16.row.col.f32.bf16.bf16.f32"),
    "fp8": (32, 0x38383838, "m16n8k32.row.col.f32.e4m3.e4m3.f32"),
    "fp4": (
        64,
        0x22222222,
        "m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3",
    ),
}
CASES = (*MMA, "read")

ENTRY = """.version 8.7
.target sm_120a
.address_size 64
.visible .entry probe(.param .u64 dst, .param .u64 src, .param .u32 count)
{
    .reg .pred more;
    .reg .b32 i, tid, block, stride, n;
    .reg .b64 out, inptr, offset;
    ld.param.u64 out, [dst];
    ld.param.u64 inptr, [src];
    ld.param.u32 n, [count];
    mov.u32 tid, %tid.x;
    mov.u32 block, %ctaid.x;
    mov.u32 stride, %ntid.x;
    mad.lo.u32 i, block, stride, tid;
"""
REPEAT = """
    sub.u32 n, n, 1;
    setp.ne.u32 more, n, 0;
    @more bra loop;
"""
READ = f"""{ENTRY}
    .reg .b32 v<4>, s<4>;
    mul.wide.u32 offset, i, 16;
    add.u64 out, out, offset;
    add.u64 inptr, inptr, offset;
    mov.u32 s0, 0; mov.u32 s1, 0; mov.u32 s2, 0; mov.u32 s3, 0;
loop:
    ld.global.cg.v4.u32 {{v0,v1,v2,v3}}, [inptr];
    add.u64 inptr, inptr, {READ_BLOCKS * THREADS * 16};
    xor.b32 s0, s0, v0; xor.b32 s1, s1, v1; xor.b32 s2, s2, v2; xor.b32 s3, s3, v3;
{REPEAT}
    st.global.v4.u32 [out], {{s0,s1,s2,s3}};
    ret;
}}
"""
# One record per thread of an MMA kernel: the SM's cycle counter around the loop, the sum of the
# thread's accumulators, and which SM it ran on.
RECORD = np.dtype([("start", "<i8"), ("end", "<i8"), ("sum", "<f4"), ("sm", "<u4"), ("_", "<i8")])


def ptx(case):
    if case == "read":
        return READ
    _, ones, instruction = MMA[case]
    width = 4 * CHAINS
    scales = ", scale, {0,0}, scale, {0,0}" if case == "fp4" else ""
    asm = [
        ENTRY,
        f".reg .b32 x, scale, sm; .reg .b64 t0, t1; .reg .f32 d<{width}>;",
        f"mov.b32 x, {ones:#010x}; mov.b32 scale, 0x38383838;",
        # Each chain starts from its own number, or a compiler could merge equal chains.
        *(f"mov.f32 d{i}, 0f{np.float32(i // 4).view(np.uint32):08X};" for i in range(width)),
        "mov.u64 t0, %clock64;",
        "loop:",
    ]
    for i in range(0, width, 4):
        acc = f"{{d{i},d{i + 1},d{i + 2},d{i + 3}}}"
        asm.append(f"mma.sync.aligned.{instruction} {acc}, {{x,x,x,x}}, {{x,x}}, {acc}{scales};")
    asm += [REPEAT, "mov.u64 t1, %clock64; mov.u32 sm, %smid;"]
    asm.extend(f"add.f32 d0, d0, d{i};" for i in range(1, width))
    asm.append(f"mul.wide.u32 offset, i, {RECORD.itemsize}; add.u64 out, out, offset;")
    asm.append("st.global.v2.u64 [out], {t0,t1}; st.global.f32 [out+16], d0;")
    asm.append("st.global.u32 [out+20], sm; ret; }")
    return "\n".join(asm) + "\n"


def work(case):
    """FLOPs (one multiply and one add per product) or input bytes of one launch."""
    if case == "read":
        return READ_BYTES
    return MMA_BLOCKS * (THREADS // 32) * LOOPS * CHAINS * 2 * 16 * 8 * MMA[case][0]


def sm_cycles(case, out):
    """Every product is 1, so the sums count them. Returns the longest busy span of any SM."""
    each = LOOPS * 4 * CHAINS * MMA[case][0]  # products per thread
    starts = 4 * sum(range(CHAINS))
    if (out["sum"] != each + starts).any() or 2 * each * out.size != work(case):
        raise RuntimeError(f"{case}: wrong output")
    by_sm = [out[out["sm"] == sm] for sm in np.unique(out["sm"])]
    return max(int(rows["end"].max() - rows["start"].min()) for rows in by_sm)


def smi(*fields):
    query = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    text = subprocess.run(query, check=True, capture_output=True, text=True).stdout
    return [value.strip() for value in text.strip().split(",")]


def wait_idle():
    """Ten readings of GPU utilization, one per second. Stops before any timing if it is busy."""
    busy = []
    for _ in range(10):
        busy.append(int(smi("utilization.gpu")[0]))
        time.sleep(1)
    if statistics.median(busy) > 15 or max(busy) > 30:
        raise SystemExit(f"GPU in use, nothing timed: utilization {busy} %")
    return busy


def open_device():
    """Return a checked CUDA driver call with a current context on the expected card."""
    os.environ["CUDA_CACHE_DISABLE"] = "1"  # compile in every process, leave no files behind
    lib = ct.CDLL("libcuda.so.1")

    def cuda(name, *args):
        status = getattr(lib, name)(*args)
        if status:
            raise RuntimeError(f"{name}: CUDA error {status}")

    count, sms, context, name = ct.c_int(), ct.c_int(), ct.c_void_p(), ct.create_string_buffer(128)
    cuda("cuInit", 0)
    cuda("cuDeviceGetCount", ct.byref(count))
    cuda("cuDeviceGetName", name, len(name), 0)
    cuda("cuDeviceGetAttribute", ct.byref(sms), 16, 0)  # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
    memory = ct.c_size_t()
    cuda("cuDeviceTotalMem_v2", ct.byref(memory), 0)
    found = (count.value, name.value.decode(), sms.value, round(memory.value / 2**30))
    if found != (1, NAME, SMS, 16):
        raise RuntimeError(f"expected one {NAME} 16GB with {SMS} SMs, found {found}")
    cuda("cuDevicePrimaryCtxRetain", ct.byref(context), 0)
    cuda("cuCtxPushCurrent_v2", context)
    return cuda


def measure(cuda, case, warm, trials):
    """One launch per sample. Compilation, copies and checks are outside both events."""
    handle, size = ct.c_void_p, ct.c_size_t
    module, func, begin, end, src, dst = (handle() for _ in range(6))
    log = ct.create_string_buffer(4096)
    options = (ct.c_int * 2)(5, 6)  # CU_JIT_ERROR_LOG_BUFFER and its byte count
    values = (handle * 2)(ct.addressof(log), len(log))
    try:
        cuda("cuModuleLoadDataEx", ct.byref(module), ptx(case).encode(), 2, options, values)
    except RuntimeError as exc:
        raise RuntimeError(f"{case}: {log.value.decode(errors='replace')}") from exc
    cuda("cuModuleGetFunction", ct.byref(func), module, b"probe")
    if case == "read":
        blocks, trips = READ_BLOCKS, READ_BYTES // (READ_BLOCKS * THREADS * 16)
        shape = (trips, READ_BLOCKS * THREADS * 4)
        source = np.random.default_rng(5060).integers(2**32, size=shape, dtype=np.uint32)
        expected = np.bitwise_xor.reduce(source, axis=0)
        out = np.empty_like(expected)
        cuda("cuMemAlloc_v2", ct.byref(src), size(source.nbytes))
        cuda("cuMemcpyHtoD_v2", src, handle(source.ctypes.data), size(source.nbytes))
    else:
        blocks, trips, out = MMA_BLOCKS, LOOPS, np.empty(MMA_BLOCKS * THREADS, RECORD)
    cuda("cuMemAlloc_v2", ct.byref(dst), size(out.nbytes))
    for event in (begin, end):
        cuda("cuEventCreate", ct.byref(event), 0)
    count, ms = ct.c_uint32(trips), ct.c_float()
    args = (handle * 3)(ct.addressof(dst), ct.addressof(src), ct.addressof(count))
    result = {"ptx_sha256": hashlib.sha256(ptx(case).encode()).hexdigest(), "ms": []}
    if case != "read":
        result["sm_cycles"] = []
    for step in range(warm + trials):
        if step >= warm:
            cuda("cuMemsetD8_v2", dst, ct.c_ubyte(0), size(out.nbytes))
        cuda("cuEventRecord", begin, None)
        cuda("cuLaunchKernel", func, blocks, 1, 1, THREADS, 1, 1, 0, None, args, None)
        cuda("cuEventRecord", end, None)
        cuda("cuEventSynchronize", end)
        if step >= warm:
            cuda("cuEventElapsedTime", ct.byref(ms), begin, end)
            cuda("cuMemcpyDtoH_v2", handle(out.ctypes.data), dst, size(out.nbytes))
            result["ms"].append(ms.value)
            if case != "read":
                result["sm_cycles"].append(sm_cycles(case, out))
            elif (out != expected).any():
                raise RuntimeError("read: wrong output")
    # Context only, the clocks may have dropped by now. sm_cycles / ms is a sample's clock.
    state = smi("clocks.sm", "clocks.mem", "temperature.gpu", "power.draw")
    keys = ("sm_mhz", "memory_mhz", "temperature_c", "power_w")
    result["after"] = dict(zip(keys, map(float, state), strict=True))
    cuda("cuMemFree_v2", dst)
    if src:
        cuda("cuMemFree_v2", src)
    for event in (begin, end):
        cuda("cuEventDestroy_v2", event)
    cuda("cuModuleUnload", module)
    return result


def order(run):
    return CASES[run:] + CASES[:run]


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("run", nargs="?", type=int, choices=range(RUNS))
    cli.add_argument("folder", nargs="?", type=Path)
    cli.add_argument("--check", action="store_true", help="verify the kernels, print no times")
    args = cli.parse_args()
    if args.check:
        cuda = open_device()
        for case in CASES:
            measure(cuda, case, 0, 1)
            print(f"{case}: compiled, output matches")
        return
    if args.folder is None:
        cli.error("RUN and FOLDER are required")
    path = args.folder / f"run-{args.run}.json"
    if path.exists():
        cli.error(f"{path.name} exists, completed runs are never replaced")
    args.folder.mkdir(parents=True, exist_ok=True)
    driver, max_sm, max_memory, limit = smi(
        "driver_version", "clocks.max.sm", "clocks.max.mem", "power.limit"
    )
    record = {
        "run": args.run,
        "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": NAME,
        "driver": driver,
        "kernel": f"{platform.system()} {platform.release()}",
        "max_sm_mhz": float(max_sm),
        "max_memory_mhz": float(max_memory),
        "power_limit_w": float(limit),
        "idle_utilization_percent": wait_idle(),
    }
    cuda = open_device()
    record["cases"] = {case: measure(cuda, case, WARM, TRIALS) for case in order(args.run)}
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(record, indent=1, allow_nan=False) + "\n")
    print(f"{path.name}: complete")


if __name__ == "__main__":
    main()
