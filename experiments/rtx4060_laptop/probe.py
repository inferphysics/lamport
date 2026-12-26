"""Independent CUDA event probes (pure-DRAM 144/288/384 MiB) for RTX 4060 Laptop GPU."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import subprocess
import sys

import numpy as np

EXPECTED_GPU = b"NVIDIA GeForce RTX 4060 Laptop GPU"
THREADS = 128
SM = 24
MMA_BLOCKS, READ_BLOCKS = 8 * SM, 16 * SM
LOOPS, CHAINS = 2048, 8
WARM, TRIALS = 4, 11
READ_SIZES_MIB = (144, 288, 384)

ENTRY = """
.version 7.0
.target sm_80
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
READ = (
    ENTRY
    + """
    .reg .b32 v<4>, s<4>;
    mul.wide.u32 offset, i, 16;
    add.u64 out, out, offset;
    add.u64 inptr, inptr, offset;
    mov.u32 s0,0; mov.u32 s1,0; mov.u32 s2,0; mov.u32 s3,0;
loop:
    ld.global.cg.v4.u32 {v0,v1,v2,v3}, [inptr];
    add.u64 inptr, inptr, STRIDE;
    xor.b32 s0,s0,v0; xor.b32 s1,s1,v1; xor.b32 s2,s2,v2; xor.b32 s3,s3,v3;
""".replace("STRIDE", str(READ_BLOCKS * THREADS * 16))
    + REPEAT
    + """
    st.global.v4.u32 [out], {s0,s1,s2,s3};
    ret;
}
"""
)


def check_ac_power() -> None:
    if sys.platform != "win32":
        return
    ps_cmd = (
        "(Get-CimInstance Win32_Battery | Select-Object -ExpandProperty BatteryStatus) -join ','"
    )
    out = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        text=True,
    ).strip()
    if "1" in {s.strip() for s in out.split(",") if s.strip()}:
        raise RuntimeError("Laptop is on battery; plug in AC power.")


def matrix(dtype: str) -> str:
    unit = {"f16": "0x3c003c00", "bf16": "0x3f803f80"}[dtype]
    width = 4 * CHAINS
    asm = [ENTRY, f".reg .b32 x; .reg .f32 d<{width}>; mov.b32 x, {unit};"]
    asm.extend(f"mov.f32 d{i}, 0f00000000;" for i in range(width))
    asm.append("loop:")
    for i in range(0, width, 4):
        acc = "{" + ",".join(f"d{j}" for j in range(i, i + 4)) + "}"
        asm.append(
            f"mma.sync.aligned.m16n8k16.row.col.f32.{dtype}.{dtype}.f32 "
            f"{acc}, {{x,x,x,x}}, {{x,x}}, {acc};"
        )
    asm.append(REPEAT)
    asm.extend(f"add.f32 d0, d0, d{i};" for i in range(1, width))
    asm.append("mul.wide.u32 offset, i, 4; add.u64 out, out, offset;")
    asm.append("st.global.f32 [out], d0; ret; }")
    return "\n".join(asm) + "\n"


def measure(driver, asm, blocks, trips, source, expected):
    handle = ct.c_void_p
    module, func, begin, end, src, dst = (handle() for _ in range(6))
    log = ct.create_string_buffer(4096)
    options = (ct.c_int * 2)(5, 6)
    values = (handle * 2)(ct.addressof(log), len(log))
    try:
        driver("cuModuleLoadDataEx", ct.byref(module), asm.encode("ascii"), 2, options, values)
    except RuntimeError as exc:
        raise RuntimeError(log.value.decode(errors="replace")) from exc
    driver("cuModuleGetFunction", ct.byref(func), module, b"probe")
    for event in (begin, end):
        driver("cuEventCreate", ct.byref(event), 0)
    size = ct.c_size_t
    driver("cuMemAlloc_v2", ct.byref(dst), size(expected.nbytes))
    if source is not None:
        driver("cuMemAlloc_v2", ct.byref(src), size(source.nbytes))
        driver("cuMemcpyHtoD_v2", src, handle(source.ctypes.data), size(source.nbytes))
    count = ct.c_uint32(trips)
    args = (handle * 3)(ct.addressof(dst), ct.addressof(src), ct.addressof(count))
    actual = np.empty_like(expected)
    samples = []
    ms = ct.c_float()
    for step in range(WARM + TRIALS):
        driver("cuEventRecord", begin, None)
        driver("cuLaunchKernel", func, blocks, 1, 1, THREADS, 1, 1, 0, None, args, None)
        driver("cuEventRecord", end, None)
        driver("cuEventSynchronize", end)
        driver("cuEventElapsedTime", ct.byref(ms), begin, end)
        if step >= WARM:
            samples.append(ms.value)
    driver("cuMemcpyDtoH_v2", handle(actual.ctypes.data), dst, size(actual.nbytes))
    np.testing.assert_array_equal(actual, expected)
    driver("cuMemFree_v2", dst)
    if source is not None:
        driver("cuMemFree_v2", src)
    for event in (begin, end):
        driver("cuEventDestroy_v2", event)
    driver("cuModuleUnload", module)
    return samples


def run(driver):
    times = {}
    for fmt in ("f16", "bf16"):
        sums = np.full(MMA_BLOCKS * THREADS, 16 * LOOPS * 4 * CHAINS, dtype=np.float32)
        times[fmt] = measure(driver, matrix(fmt), MMA_BLOCKS, LOOPS, None, sums)
    rng = np.random.default_rng(40602)
    reads = {}
    for mib in READ_SIZES_MIB:
        words = mib * 1024**2 // 4
        trips, remainder = divmod(words, 4 * THREADS * READ_BLOCKS)
        if remainder or not trips:
            raise ValueError("incomplete stride")
        source = rng.integers(2**32, size=(trips, words // trips), dtype=np.uint32)
        expected = np.bitwise_xor.reduce(source, axis=0)
        reads[mib] = measure(driver, READ, READ_BLOCKS, trips, source, expected)
    flops = (THREADS * MMA_BLOCKS // 32) * LOOPS * CHAINS * 2 * 16 * 8 * 16
    return {"dense_flops": flops, "dense_ms": times, "read_mib_ms": reads}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-battery", action="store_true")
    args = parser.parse_args()
    if not args.allow_battery:
        check_ac_power()
    lib = ct.WinDLL("nvcuda.dll", winmode=0x800)

    def checked(name, *args):
        status = getattr(lib, name)(*args)
        if status:
            raise RuntimeError(f"{name}: CUDA error {status}")

    checked("cuInit", 0)
    device, context = ct.c_int(), ct.c_void_p()
    checked("cuDeviceGet", ct.byref(device), 0)
    gpu = ct.create_string_buffer(128)
    checked("cuDeviceGetName", gpu, len(gpu), device)
    if gpu.value != EXPECTED_GPU:
        raise RuntimeError(f"expected {EXPECTED_GPU!r}, got {gpu.value!r}")
    checked("cuDevicePrimaryCtxRetain", ct.byref(context), device)
    checked("cuCtxPushCurrent_v2", context)
    try:
        result = run(checked)
        for fmt, samples in result["dense_ms"].items():
            peak_tf = result["dense_flops"] / (min(samples) * 1e-3) / 1e12
            print(f"[summary] {fmt} peak={peak_tf:.3f} TFLOP/s", file=sys.stderr)
        rates = [
            (int(mib) * 1024**2) / (ms * 1e-3) / 1e9
            for mib, samples in result["read_mib_ms"].items()
            for ms in samples
        ]
        print(
            f"[summary] GDDR6 pure-DRAM mean={sum(rates) / len(rates):.2f} GB/s (n={len(rates)})",
            file=sys.stderr,
        )
        print(json.dumps(result, indent=2, allow_nan=False))
    finally:
        checked("cuCtxPopCurrent_v2", ct.byref(context))
        checked("cuDevicePrimaryCtxRelease_v2", device)


if __name__ == "__main__":
    main()
