"""Re-extract the published L4 inputs from local copies of the five sources in README.md."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from itertools import groupby
from pathlib import Path

from experiments.l40s_sessions.extract import STEPS, check, collect

# The HTML wrapper changes. Pin the study's embedded dataset, excluding the wrapper.
STUDY = "c1e662757c5eed6317529df60d8127297e85913942cd23e080108529b194dbe5"
INPUT = Path(__file__).with_name("observations.json")


def roofline(html: str) -> dict:
    match = re.search(r'<script id="roofline-dataset-json"[^>]*>(.*?)</script>', html, re.S)
    if not match:
        raise ValueError("no roofline dataset")
    raw = match[1].strip()
    check(hashlib.sha256(raw.encode()).hexdigest() == STUDY, "roofline dataset changed")
    data = json.loads(raw)
    (card,) = (c for c in data["accelerators"] if c["hw_id"] == "L4")
    hw = card["hardware"]
    check(hw["name"] == "NVIDIA L4" and hw["compute_capability"] == "sm_89", "wrong GPU")
    method = data["methodology"]
    shape = method["gemm_sweep_shape"]
    check((shape["K"], shape["N"]) == (4096, 14336), "projection shape")
    check(method["attention_config"] == {"H_q": 32, "H_kv": 8, "D": 128}, "GQA shape")
    ops = {o["id"]: o for o in card["operators"] if o["dtype"] == "bf16"}

    def timing(name: str, flops: int) -> float:
        op = ops[name]
        check(op["flops"] == flops and op["iters"] > 0, name)
        return op["median_us"]

    return {
        "total_gib": hw["total_memory_gib"],
        "smi_mib": int(hw["nvidia_smi"]["memory.total"]),
        "gemm_us": {str(m): timing(f"gemm_m{m}", 2 * m * 4096 * 14336) for m in shape["M_values"]},
        "causal_us": {
            str(n): timing(f"attn_prefill_{n // 1024}k", 2 * 32 * 128 * n * n) for n in (2048, 8192)
        },
        "decode_us": [
            [b, n, timing(f"attn_decode_{n // 1024}k_b{b}", 4 * b * 32 * 128 * n)]
            for b, n in ((8, 4096), (16, 16384))
        ],
    }


def serving(log: str, meta: dict) -> list:
    check(meta["gpu"] == "L4" and not meta["git_dirty"], "probe host")
    check(meta["git_commit"] == "d44dd01241491b27011b71a69c58c1e5976f453a", "harness revision")
    check(log.count("server_args=") == 1, "missing server or restart")
    header = next(line for line in log.splitlines() if "server_args=" in line)
    check("/qwen3-4b-instruct-2507'" in header, "checkpoint")
    check(log.count("KV Cache is allocated. dtype: torch.bfloat16,") == 1, "KV format")
    args = {
        "tp_size": 1,
        "dp_size": 1,
        "pp_size": 1,
        "page_size": 1,
        "decode_log_interval": STEPS,
        "disable_radix_cache": False,
        "cpu_offload_gb": 0,
        "dtype": "auto",
        "kv_cache_dtype": "auto",
        "quantization": None,
        "speculative_algorithm": None,
        "attention_backend": "flashinfer",
    }
    for key, value in args.items():
        check(f"'{key}': {value!r}," in header, key)
    start = datetime.strptime(meta["started_at"], "%Y-%m-%dT%H:%M:%S%z")
    check(start.tzinfo is not None, "missing offset")
    # The probe has no per-level epoch windows. Include the whole BF16 process,
    # including drain, and never infer a client concurrency from an active batch.
    counts: Counter[str] = Counter()
    bounds = {"process": (start.timestamp(), float("inf"))}
    pts = collect(log, start.tzinfo, bounds, radix_off=False, counts=counts)
    print(dict(counts), "retained", len(pts))
    check(bool(pts) and all(p.batch == 1 for p in pts), "shared or missing KV")
    # Preserve the two-decimal tokens/s in the reports and the first context per run.
    out = []
    for _, stretch in groupby(pts, key=lambda p: p.episode):
        rows = list(stretch)
        for i, p in enumerate(rows):
            check(p.context == rows[0].context + i * STEPS, "broken decode stretch")
        out.append([int(rows[0].context), [round(1000 / p.ms, 2) for p in rows]])
    return out


def extract(folder: Path) -> dict:
    def text(name: str) -> str:
        return (folder / name).read_text(encoding="utf-8")

    inputs = roofline(text("roofline.html"))
    bw = csv.DictReader(text("bandwidth.csv").splitlines())
    inputs["sum_ms"] = {
        r["size_mb"]: float(r["median_ms"])
        for r in bw
        if r["op"] == "sum" and int(r["size_mb"]) >= 256
    }
    inputs["stretches"] = serving(text("bf16.server.log"), json.loads(text("metadata.json")))
    rows = [p for p in json.loads(text("probe.json")) if p["variant"] == "bf16"]
    check(all(p["status"] == "ok" and not p["n_failed"] for p in rows), "failed clients")
    inputs["clients"] = [
        [p["concurrency"], p["n"], p["itl_p50_ms"], p["tpot_p50_ms"]] for p in rows
    ]
    return inputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    got = extract(parser.parse_args().folder)
    check(got == json.loads(INPUT.read_bytes()), "different published inputs")
    print("All observations match.")
