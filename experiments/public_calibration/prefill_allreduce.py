"""Reproduce incremental vLLM BF16 TP all-reduce costs, without a serving replay.

Use uv run --no-project --with duckdb==2.0.1 experiments/public_calibration/prefill_allreduce.py
or append an offline directory of the pinned Parquet files under the names in TABLES.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import median

import duckdb
from fp4_prefill import AIC, read

ROOT = Path(__file__).resolve().parents[2]
DATA = f"{AIC}/aic-core/src/aiconfigurator_core/systems/data"
MIB = 1 << 20
CUT = 8 * MIB
LINK = {"h100": 450e9, "h200": 450e9, "b200": 900e9}
DEVICES = {"h100": "NVIDIA H100 80GB HBM3", "h200": "NVIDIA H200", "b200": "NVIDIA B200"}
TABLES = {
    "b200-ar0.19.0": "1bcbb906213ea2c9ad3bdf95c53a5b42dc97a3d18d84d8c0412f6e7cc9b6a59b",
    "b200-ar0.24.0": "50afa7ae8f4af01b173748438484d30a255042d0a1d51d7c4417cfcae759000e",
    "b200-nccl2.29.2": "1a6c2a12bd9dc6503f766c09b7c45efb49e12f5624b721ab180a21a5dc24701b",
    "h100-ar0.14.0": "6225984e6ff51154db421d47b7d188ad586bfcc7e3054a10bc5c8e111848b246",
    "h100-ar0.19.0": "c076293a196e80296dfa6218938f7cfe024b5e09ebb84fb8290e63315046d309",
    "h100-ar0.24.0": "e589a863dec100f7feb1612bf16c002d9d229caf4b0395dfcf53ed066fa70f73",
    "h100-nccl2.29.2": "3741fff88c638ab513c08e3c8a34290cf47fb3051e13c1323f1a501e01dedf09",
    "h200-ar0.14.0": "7ffd822998e9ab20fb5099ebece720e4d2d2d727bccb929a1e8b9e95c0842ecc",
    "h200-ar0.19.0": "9d8ccbd269c5cbdb4e1ee48f311565561476c9a230206ede3a06fae9f761158f",
    "h200-ar0.24.0": "160feaa0058c6df46ddc86571129b136bda11d0177d024c4d0115779e1a62f0b",
    "h200-nccl2.29.2": "9b46ab90aca04f23b80c3d38bc3241d449ff27aba9aa39de793daafa8a841e0f",
}
Curve = dict[int, float]  # payload in bytes -> seconds
Profile = tuple[float, int]  # time increase at 8 MiB (us), large-message payload GB/s


def load(directory: Path) -> dict[tuple[str, str, int], Curve]:
    curves: dict[tuple[str, str, int], Curve] = defaultdict(dict)
    with duckdb.connect(config={"threads": 1}) as db:
        for name, digest in TABLES.items():
            sku, tag = name.split("-")
            nccl = tag.startswith("nccl")
            if nccl:
                suffix = f"nccl/{tag[4:]}/nccl_perf.parquet"
                kinds = "nccl_dtype = 'half' AND kernel_source = 'NCCL'"
            else:
                suffix = f"vllm/{tag[2:]}/custom_allreduce_perf.parquet"
                kinds = "allreduce_dtype = 'bfloat16' AND kernel_source = 'vLLM_custom_graph'"
            path = directory / f"{name}.parquet"
            source = f"{DATA}/{sku}_sxm/comm/{suffix}", digest
            local = str(Path(sys.argv[1]) / path.name) if len(sys.argv) > 1 else None
            path.write_bytes(read(source, local))
            rows = db.execute(
                "SELECT num_gpus, 2 * message_size, latency, version FROM read_parquet(?) "
                "WHERE op_name = 'all_reduce' AND device = ? AND " + kinds,
                [str(path), DEVICES[sku]],
            ).fetchall()
            for tp, size, ms, version in rows:
                # The H200 0.14.0 directory contains a later development build.
                key = "nccl" if nccl else version
                curve = curves[sku, key, tp]
                if size in curve or not 0 < ms < math.inf:
                    raise ValueError(f"invalid or duplicate timing in {name}")
                curve[size] = ms * 1e-3
            if len(rows) != 3 * (21 if nccl else 23):
                raise ValueError(f"unexpected coverage in {name}")
    return curves


def estimate(t: Curve) -> Profile:
    # No access to a machine file, calibration or serving target.
    rise = t[CUT] - t[256]
    slope = median((latency - t[CUT]) / (m - CUT) for m, latency in t.items() if m > CUT)
    return round(rise * 1e6, 1), round(1e-9 / slope)


def validate(curves: dict[tuple[str, str, int], Curve]) -> None:
    profiles = {
        (g, p): estimate(curves[g, "0.19.0", p]) for g in ("h100", "b200") for p in (2, 4, 8)
    }
    print("8 MiB increment (us), sustained GB/s", profiles)
    # The shipped effective hop latency is used only to compare to the old model.
    alpha = {}
    for g in LINK:
        doc = ROOT / "calibrations/public" / f"{g}x8-nvlink.vllm.calib.yaml"
        raw = doc.read_text(encoding="utf-8")
        (hop,) = json.loads(raw[raw.index("{") :])["alpha_s"].values()
        alpha[g] = hop["value"]

    def legacy(g: str, p: int, m: int) -> float:
        a, b = alpha[g], m / LINK[g]
        return min(2 * (p - 1) * (a + b / p), a + (p - 1) * b)

    def growth(f: Profile, m: int) -> float:
        return min(m, CUT) / CUT * f[0] * 1e-6 + max(m - CUT, 0) / (f[1] * 1e9)

    errors = defaultdict(list)
    for (g, v, p), t in sorted(curves.items()):
        if v == "0.19.0" and g != "h200":
            continue
        group = "NCCL" if v == "nccl" else "vLLM"
        f = profiles["h100" if g == "h200" else g, p]
        # Same ranks and operator, small and large messages. These paired
        # contrasts share measurements and are not independent experiments.
        for start in (min(t), MIB // 2, MIB, 2 * MIB, 4 * MIB):
            for end in (8 * MIB, 16 * MIB, 32 * MIB, 64 * MIB, 128 * MIB):
                measured = t[end] - t[start]
                old = legacy(g, p, end) - legacy(g, p, start)
                new = growth(f, end) - growth(f, start)
                pair = abs(old / measured - 1), abs(new / measured - 1)
                errors[group, g].append(pair)
                errors[group, "all"].append(pair)
    for key, pairs in sorted(errors.items()):
        a, b = zip(*pairs, strict=True)
        print(*key, len(pairs), f"median incremental error {median(a):.2%} -> {median(b):.2%}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        validate(load(Path(tmp)))
