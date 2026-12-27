"""Measure one independent CUDA sweep. The replay has no torch dependency."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
from protocol import DEVICE, KV, LINEARS, SAMPLES, SEEDS, WARM, D, Probe, Q, schedule
from torch.nn import functional

BF = torch.bfloat16


def clock() -> str:
    return datetime.now(timezone.utc).isoformat()


def telemetry() -> dict[str, str]:
    # Deliberate allow-list: no hostname, process list, serial number, UUID or file paths.
    fields = ["driver_version", "temperature.gpu", "clocks.sm", "clocks.mem", "power.draw"]
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    (row,) = text.strip().splitlines()
    data = dict(zip(fields, (x.strip() for x in row.split(",")), strict=True))
    if not 0 < float(data["temperature.gpu"]) < 80:
        raise RuntimeError("cool the GPU before running")
    return data


def vectors(shape: tuple[int, ...]) -> torch.Tensor:
    return torch.randn(shape, dtype=BF, device="cuda")


def cpu(x: torch.Tensor) -> torch.Tensor:
    return x.cpu().double()


def error(got: torch.Tensor, expected: torch.Tensor) -> float:
    """Relative infinity-norm error on the checked slice, outside the timer."""
    delta = (cpu(got) - expected).abs().max().item()
    value = delta / max(1e-12, expected.abs().max().item())
    if not math.isfinite(value) or value > 0.02:
        raise ValueError(f"invalid output: relative error {value}")
    return value


def linear(shapes: tuple[tuple[int, int], ...], rows: int):
    mats = [(vectors((rows, k)), vectors((n, k))) for k, n in shapes]
    outputs = [torch.empty((rows, w.size(0)), dtype=BF, device="cuda") for _, w in mats]

    def run():
        for (x, w), out in zip(mats, outputs, strict=True):
            torch.mm(x, w.T, out=out)
        return outputs

    def verify(ys):
        return max(
            error(y[-1, :16], cpu(x[-1]) @ cpu(w[:16]).T)
            for (x, w), y in zip(mats, ys, strict=True)
        )

    return run, verify


def attention(n: int):
    q = vectors((1, Q, n, D))
    k, v = (vectors((1, KV, n, D)) for _ in range(2))

    def run():
        return functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

    def verify(y):
        # One partial and one full prefix, with different Q -> KV head assignments.
        errors = []
        for h, stop in ((1, n // 2), (Q - 1, n)):
            g = h // (Q // KV)
            logits = cpu(k[0, g, :stop]) @ cpu(q[0, h, stop - 1]) / math.sqrt(D)
            expected = logits.softmax(0) @ cpu(v[0, g, :stop])
            errors.append(error(y[0, h, stop - 1], expected))
        return max(errors)

    return run, verify


def prepare(probe: Probe):
    n = probe.size
    if probe.kind == "read":
        x = torch.rand(probe.work() // 4, device="cuda", dtype=torch.float32)

        def check(value):
            return error(value, cpu(x.sum(dtype=torch.float64)))

        return x.sum, check
    if probe.kind == "dense":
        return linear(((n, n),), n)
    if probe.kind == "causal":
        return attention(n)
    return linear(LINEARS, n)


def measure(probe: Probe) -> dict:
    run, verify = prepare(probe)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize()
    timings = []
    for _ in range(WARM + SAMPLES):
        start.record()
        output = run()
        end.record()
        end.synchronize()
        timings.append(round(1e6 * start.elapsed_time(end)))
    return {
        "probe": probe.name,
        "warm_ns": timings[:WARM],
        "ns": timings[WARM:],
        "relative_error": verify(output),
    }


@torch.inference_mode()
def capture(run: int) -> dict:
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    if torch.cuda.device_count() != 1 or props.name != DEVICE:
        raise RuntimeError(f"expected one {DEVICE}")
    if free < 2 * 2**30 or props.total_memory != total:
        raise RuntimeError("need 2 GiB free and consistent CUDA capacity readings")
    torch.manual_seed(SEEDS[run])
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native BF16 required")
    host = {
        "gpu": props.name,
        "count": torch.cuda.device_count(),
        "sm": list(torch.cuda.get_device_capability()),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "os": platform.system(),
        "property_bytes": props.total_memory,
        "cuda_total_bytes": total,
    }
    digests = {}
    for name in ("protocol.py", "capture.py"):
        source = Path(__file__).with_name(name).read_text(encoding="utf-8")
        digests[name] = hashlib.sha256(source.encode()).hexdigest()
    return {
        "start": clock(),
        "scripts": digests,
        "host": host,
        "seed": SEEDS[run],
        "before": telemetry(),
        "results": [measure(p) for p in schedule(run)],
        "after": telemetry(),
        "finish": clock(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("run", type=int, choices=range(len(SEEDS)))
    args = parser.parse_args()
    dest = args.folder / f"run-{args.run}.json"
    if dest.exists():
        raise SystemExit("use a new directory for new captures")
    record = capture(args.run)
    args.folder.mkdir(exist_ok=True, parents=True)
    with dest.open("x", encoding="utf-8") as f:
        json.dump(record, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    print(dest.name, record["start"], record["finish"], record["after"])
