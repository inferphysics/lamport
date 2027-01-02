"""Windows-only acquisition. The published data and replay need no CUDA runtime."""

from __future__ import annotations

import argparse
import ctypes as ct
import importlib.util
import json
import os
import subprocess
import time
from contextlib import ExitStack
from pathlib import Path

import smol_design as d

FIELDS = (
    "name,driver_version,memory.free,memory.total,utilization.gpu,temperature.gpu,"
    "power.draw,clocks.current.sm,clocks.current.memory"
)


def sensor():
    exe = Path(os.environ["SYSTEMROOT"]) / "System32" / "nvidia-smi.exe"
    line = subprocess.check_output(
        [str(exe), f"--query-gpu={FIELDS}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ).strip()
    name, driver, free, total, load, temp, watts, sm, mem = line.split(", ")
    return dict(
        utc=d.utc(),
        gpu=name,
        driver=driver,
        free_mib=int(free),
        total_mib=int(total),
        load_pct=int(load),
        temp_c=int(temp),
        power_w=float(watts),
        sm_mhz=int(sm),
        mem_mhz=int(mem),
    )


def quiet():
    for i in range(3):
        if i:
            time.sleep(2)
        sample = sensor()
        if not d.ready(sample):
            raise SystemExit(f"GPU unavailable, stopped before launch. {sample}")
    return sample


def store(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def load(path):
    return json.loads(path.read_bytes())


def kernel_source():
    spec = importlib.util.spec_from_file_location("smol_stream", d.PROBE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d.require(
        (mod.WARM, mod.TRIALS, mod.READ_BLOCKS, mod.THREADS) == (4, 11, 512, 128),
        "probe configuration",
    )
    return mod


def begin(m, call, stack):
    # As in the shared probe, with checks for desktop Ada instead of mobile Blackwell.
    dev, api, name, capacity = m.INT(), m.INT(), ct.create_string_buffer(128), m.SIZE()
    call("cuInit", 0)
    call("cuDriverGetVersion", ct.byref(api))
    call("cuDeviceGet", ct.byref(dev), 0)
    call("cuDeviceGetName", name, len(name), dev)
    call("cuDeviceTotalMem_v2", ct.byref(capacity), dev)
    info = dict(
        name=name.value.decode("ascii"), visible_bytes=capacity.value, cuda_driver_api=api.value
    )
    for key, attr in m.ATTRIBUTES.items():
        value = m.INT()
        call("cuDeviceGetAttribute", ct.byref(value), attr, dev)
        info[key] = value.value
    d.check_device(info)
    ctx = m.PTR()
    call("cuDevicePrimaryCtxRetain", ct.byref(ctx), dev)
    stack.callback(call, "cuDevicePrimaryCtxRelease_v2", dev)
    call("cuCtxPushCurrent_v2", ctx)
    stack.callback(call, "cuCtxPopCurrent_v2", ct.byref(ctx))
    return info


def probe():
    m = kernel_source()
    m.require_ac()
    before = quiet()
    call = m.driver()
    reads = {}
    with ExitStack() as session:
        info = begin(m, call, session)
        mod = m.PTR()
        ptx = ".version 7.0\n.target sm_80\n.address_size 64\n" + m.read_kernel() + "\n"
        call("cuModuleLoadDataEx", ct.byref(mod), ptx.encode("ascii"), 0, None, None)
        session.callback(call, "cuModuleUnload", mod)
        d.require(m.memory(call)["free_bytes"] >= 2048 * m.MIB, "CUDA memory")
        base = m.allocate(call, session, max(d.SIZES) * m.MIB)

        def upload(offset, data):
            call("cuMemcpyHtoD_v2", base + offset, ct.c_char_p(data), len(data))

        refs, digest = m.stream_expected(upload, d.SIZES)
        for size in d.SIZES:
            d.require(size % 4 == 0 and m.THREADS * m.READ_BLOCKS * 16 == m.MIB, "stride")
            params = (m.ADDR(base), m.UINT(size // 4), m.UINT(0))
            with ExitStack() as trial:
                warm, timed = m.timed(call, mod, "stream", m.READ_BLOCKS, params, refs[size], trial)
            reads[str(size)] = dict(warm_ms=warm, timed_ms=timed)
    return dict(
        before=before,
        after=sensor(),
        device=info,
        readings=reads,
        slab_sha256=digest,
        checked=sum(len(v) for pair in reads.values() for v in pair.values()),
    )


def files(root):
    engine = root / "engine"
    bins = [p for p in engine.iterdir() if p.suffix.lower() in {".dll", ".exe"}]
    return [root / "SmolLM3-f16.gguf", *sorted(bins)]


def status(root):
    return [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files(root)]


def verify(root):
    before = status(root)
    gguf, *bins = files(root)
    d.require(d.fingerprint({p.name: d.sha(p) for p in bins}) == d.ENGINE, "engine digest")
    d.require(d.sha(gguf) == d.WEIGHTS, "model digest")
    d.require(status(root) == before, "changed during verification")
    return before


def execute(root, ident, phase, block, receipt):
    engine = root / "engine"
    exe = engine / "llama-batched-bench.exe"
    model = root / "SmolLM3-f16.gguf"
    env = {k: os.environ[k] for k in ("SYSTEMROOT", "TEMP", "TMP")}
    env["PATH"] = os.pathsep.join((str(engine), str(Path(env["SYSTEMROOT"]) / "System32")))
    args = d.flags(phase, block)
    pre = quiet()
    d.require(status(root) == ident, "changed input")
    cmd = [str(exe), "-m", str(model), *args]
    try:
        run = subprocess.run(
            cmd,
            capture_output=True,
            check=False,
            timeout=300,
            cwd=engine,
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except subprocess.TimeoutExpired as exc:
        run = subprocess.CompletedProcess(cmd, -1, exc.stdout or b"", exc.stderr or b"")
    # Keep the original streams outside the publication directory for auditing.
    store(
        receipt,
        dict(
            phase=phase,
            block=block,
            args=args,
            engine=d.ENGINE,
            weights=d.WEIGHTS,
            before=pre,
            after=sensor(),
            rc=run.returncode,
            stdout=run.stdout.decode("utf-8", errors="replace"),
            stderr=run.stderr.decode("utf-8", errors="replace"),
        ),
    )
    d.require(status(root) == ident, "changed input")


def extract(path, phase, block):
    record = load(path)
    d.require(record.pop("rc") == 0, "benchmark failed; see local receipt")
    stdout, stderr = record.pop("stdout"), record.pop("stderr")
    record["log"] = d.evidence(stderr, phase)
    record["rows"] = [json.loads(s) for s in stdout.splitlines() if s.strip()]
    d.check_block(record, phase, block)
    return record


def collect(root, phase):
    receipts = root / "receipts"
    receipts.mkdir(exist_ok=True)
    target = receipts / f"{phase}.json"
    d.require(not target.exists(), "already collected")
    if phase == "bandwidth":
        result = probe()
        store(target, result)
        d.bandwidth(result)
        print("Validated 45 checked reads")
        return
    records = []
    ident = None
    for block in range(d.BLOCKS[phase]):
        receipt = receipts / f"{phase}-{block}.local"
        if not receipt.exists():
            if ident is None:
                ident = verify(root)
            execute(root, ident, phase, block, receipt)
        records.append(extract(receipt, phase, block))
        print(f"Validated {phase} block {block + 1}/{d.BLOCKS[phase]}", flush=True)
    store(target, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "bandwidth", "fit", "evaluation"))
    parser.add_argument("root", type=Path, help="GGUF and engine directory outside the repository")
    args = parser.parse_args()
    collect(args.root.resolve(strict=True), args.phase)
