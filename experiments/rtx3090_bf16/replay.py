"""CPU-only: re-derive the summary figures from raw/raw.json.

Usage: python replay.py [raw.json]
"""

from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

default = Path(__file__).resolve().parent / "raw" / "raw.json"
path = sys.argv[1] if len(sys.argv) > 1 else str(default)
with open(path, encoding="utf-8") as f:
    R = json.load(f)
S = R["sections"]
med = st.median


def rate(e, b=None):
    total = b or e.get("bytes") or e.get("bytes_total") or e.get("bytes_copied_total")
    return total / (med(e["ns"]) * 1e-9) / 1e9


def spread(e):
    return f"min {min(e['ns'])} med {med(e['ns'])} max {max(e['ns'])} ns"


def tflops(v):
    return v["flops_per_op"] / (med(v["ns"]) * 1e-9) / 1e12


print("errors", R["errors"])
print("capacity", S["capacity"])
print("peer_access", S["peer_access"])
g = S["gddr_read_sum"]
per = {k: round(rate(v), 1) for k, v in g.items()}
print("gddr sum-read GB/s", per)
print(
    "  median over 512MiB cards",
    med([rate(v) for k, v in g.items() if k.endswith(str(512 << 20))]),
    "median all",
    med(per.values()),
)
g = S["gddr_copy"]
print("gddr on-device copy GB/s (bytes copied)", {k: round(rate(v), 1) for k, v in g.items()})
p = S["pcie_h2d_d2h"]
for d in ("h2d", "d2h"):
    for size in (4096, 65536, 128 << 20, 256 << 20, 512 << 20):
        es = [v for k, v in p.items() if k.startswith(d) and k.endswith(f"_{size}")]
        if size <= 65536:
            print(
                d,
                size,
                "latency ns per card median",
                [med(e["ns"]) for e in es],
                "median of cards",
                med([med(e["ns"]) for e in es]),
            )
        else:
            print(
                d,
                size,
                "GB/s per card",
                [round(rate(e), 2) for e in es],
                "median of cards",
                round(med([rate(e) for e in es]), 3),
            )
for name in ("d2d_pairs", "d2d_staged_pairs"):
    p = S[name]
    for size in (4096, 65536, 256 << 20):
        es = {k: v for k, v in p.items() if k.endswith(f"_{size}")}
        if not es:
            continue
        if size <= 65536:
            print(
                name,
                size,
                "latency ns",
                {k.split("_")[0]: med(v["ns"]) for k, v in es.items()},
                "median of pairs",
                med([med(v["ns"]) for v in es.values()]),
            )
        else:
            print(
                name,
                size,
                "GB/s",
                {k.split("_")[0]: round(rate(v), 2) for k, v in es.items()},
                "median of pairs",
                round(med([rate(v) for v in es.values()]), 3),
            )
    if name == "d2d_pairs":
        print("  all verified equal:", all(v["verified_equal"] for v in p.values()))
print(
    "h2d 4 cards concurrent, aggregate GB/s",
    round(rate(S["h2d_concurrent"]), 2),
    spread(S["h2d_concurrent"]),
)
h = S["host_dram_copy"]
print("host cpu_count", h["cpu_count"])
for k, v in h.items():
    if k.startswith("threads"):
        print(
            "host copy",
            k,
            "GB/s copied",
            round(rate(v), 1),
            "(x2 = read+write traffic)",
            spread(v),
        )
print(
    "host sum-read all threads GB/s",
    round(rate(h["sum_read_all_threads"]), 1),
    "threads",
    h["sum_read_all_threads"]["threads"],
)
print("bf16 matmul TFLOP/s", {k: round(tflops(v), 1) for k, v in S["bf16_matmul"].items()})
