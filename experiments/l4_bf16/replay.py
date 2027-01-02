"""CPU-only derivation and cross-checks for one L4. No fitted parameters."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from statistics import median

from lamport import _core, machine

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "machines/l4-bf16-1.yaml"
INPUT = Path(__file__).with_name("observations.json")
CFG = ROOT / "models/qwen3-4b/config.json"
PEAK = 242e12 / 2  # NVIDIA L4 specifications, dense BFLOAT16
NOMINAL = 300e9
K, N = 4096, 14336
Q_HEADS, KV_HEADS, WIDTH = 32, 8, 128
STEPS = 40
PLAN = json.dumps({"tp": 1, "weight_format": "bf16", "kv_format": "bf16"})


def derive(data: dict) -> tuple[float, float, dict[str, float]]:
    """Only the largest sum and three BF16 medians enter the rates."""
    gb_s = (1024 * 2**20) / (data["sum_ms"]["1024"] * 1e6)
    rates = {
        "decode": 2 * 64 * K * N / data["gemm_us"]["64"],
        "prefill": 2 * 1024 * K * N / data["gemm_us"]["1024"],
        # Lamport integrates S^2/2 causal pairs, with one QK and one PV product.
        "attention": 2 * Q_HEADS * WIDTH * 2048**2 / data["causal_us"]["2048"],
    }
    eff = {key: round(per_us * 1e6 / PEAK, 6) for key, per_us in rates.items()}
    return data["total_gib"] * 2**30, round(gb_s, 1) * 1e9, eff


def verify(doc: dict, data: dict) -> None:
    size, bw, eff = derive(data)
    device = doc["device"]
    (tier,) = device["tiers"]
    (path,) = device["paths"]
    if not math.isclose(size, tier["capacity_bytes"]) or size > data["smi_mib"] * 2**20:
        raise ValueError("unexpected capacity")
    if not math.isclose(bw, path["read_bytes_per_s"]) or not 0 < bw <= NOMINAL:
        raise ValueError("unexpected read bandwidth")
    if device["compute"]["peak_flops_per_s"] != {"bf16": PEAK}:
        raise ValueError("expected dense BF16 peak")
    if device["compute"]["efficiency"] != eff:
        raise ValueError("efficiencies do not reproduce")


def kernels(doc: dict, data: dict) -> None:
    """Isolated kernels only. Charge one weight read or one read of cached K and V."""
    dev = doc["device"]
    bw = dev["paths"][0]["read_bytes_per_s"]
    eff = dev["compute"]["efficiency"]

    def compare(name: str, us: float, size: int, flops: int = 0, kind: str = "decode") -> None:
        est = 1e6 * max(size / bw, flops / (PEAK * eff[kind]))
        print(f"{name:25} {us:8.2f} {est:9.2f} {est / us - 1:+8.1%}")

    print("Unused shapes                obs us   est us    error")
    compare("sum 256 MiB", data["sum_ms"]["256"] * 1000, 256 * 2**20)
    # The publisher calls M=256 'Transition'. Show both regimes.
    for kind, sizes in (("decode", (1, 4, 16, 256)), ("prefill", (256, 4096))):
        for m in sizes:
            compare(f"{kind} M={m}", data["gemm_us"][str(m)], 2 * K * N, 2 * m * K * N, kind)
    compare(
        "causal S=8192", data["causal_us"]["8192"], 0, 2 * Q_HEADS * WIDTH * 8192**2, "attention"
    )
    for batch, length, us in data["decode_us"]:
        scale = 4 * batch * length * WIDTH
        compare(f"GQA B={batch} KV={length}", us, scale * KV_HEADS, scale * Q_HEADS, "attention")


def server(doc: dict, data: dict) -> None:
    """Evaluate each 40-step interval at midpoint context, as in lamport.public."""
    rated = deepcopy(doc)
    rated["device"]["paths"][0]["read_bytes_per_s"] = NOMINAL
    models = [
        _core.CostModel.from_machine_json(str(CFG), json.dumps(d), "{}") for d in (doc, rated)
    ]

    def predict(model: _core.CostModel, entry: int) -> float:
        state = json.dumps({"contexts": [entry + STEPS / 2], "source_engine": "sglang"})
        step = json.loads(model.step(PLAN, state))
        if not step["feasible"]:
            raise ValueError("Qwen3-4B is not resident")
        return 1000 * step["cycle"]

    print("\nSGLang batch 1           n    obs ms    L4 ms   300 GB/s")
    rows = []
    for start, rates in data["stretches"]:
        part = []
        for i, rate in enumerate(rates):
            part.append([1000 / rate, *(predict(cm, start + i * STEPS) for cm in models)])
        rows.extend(part)
        values = " ".join(f"{median(col):9.3f}" for col in zip(*part, strict=True))
        print(f"entry KV {start:4}            {len(part)} {values}")
    for name, pos in (("profile", 1), ("300 GB/s", 2)):
        err = [r[pos] / r[0] - 1 for r in rows]
        print(f"{name:10} median signed {median(err):+.2%}, range {min(err):+.2%}..{max(err):+.2%}")

    print("\nPublished client medians, separate from the server check")
    print("concurrency  requests  ITL ms  TPOT ms")
    for c, n, itl, tpot in data["clients"]:
        print(f"{c:11d} {n:9d} {itl:7.1f} {tpot:8.1f}")


def main() -> None:
    doc = machine.load(PROFILE).data
    data = json.loads(INPUT.read_bytes())
    verify(doc, data)
    size, bw, eff = derive(data)
    print(f"{size / 2**30:.2f} GiB, {bw / 1e9:.1f} GB/s ({bw / NOMINAL:.1%} of spec), {eff}")
    kernels(doc, data)
    server(doc, data)


if __name__ == "__main__":
    main()
