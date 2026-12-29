"""Rebuild the RTX 4090 external test from ServeRoofline-Bench. See rtx4090_transfer.md."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import yaml
from extract_single_gpu import MODELS, Sample, check_launch, check_run, digest, inclusion
from verify_serveroofline import REPO, REV, TABLES

CORPUS = (
    Path(__file__).resolve().parents[2] / "calibrations/public/corpus/serveroofline-4090-test.yaml"
)
HEADER = """# Validation only. ServeRoofline-Bench batch 3, Yasmin Moslem and John D. Kelleher.
# https://arxiv.org/abs/2612.25078v1, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
# Rounded mean lengths, checked request timings and filtered by capacity and overlap.
# See experiments/public_calibration/rtx4090_transfer.md. Repeats and exclusions are not fit points.
"""
SOURCE = {
    "url": f"{REPO}/blob/{REV}/requests/test.parquet",
    "kind": "academic",
    "date": "2026-12-18",
    "evidence": "raw-file",
}
SERVERS = {74: "llama-3.1-8b", 77: "qwen3-4b", 80: "qwen3-8b", 83: "qwen3-8b"}
MODELS_BY_NAME = {spec[0]: spec for spec in MODELS}
Row = dict[str, Any]


def load(root: Path) -> tuple[list[Row], dict[tuple[int, str], list[Sample]], Row]:
    import duckdb

    files = (
        root / "metadata" / f"server_{server:03}" / f"{name}.txt"
        for server in SERVERS
        for name in ("settings", "resolved_settings", "gpu")
    )
    checksum = hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()
    if checksum != "391c9d8292f42c3916cfe450963385b3f2f27423a7e632e9ae3d455ebaf051f3":
        raise ValueError(f"launch metadata differs from {REV}")
    with duckdb.connect(config={"threads": 2, "memory_limit": "1GB"}) as db:
        for name, expected in TABLES.items():
            path = root / name / "test.parquet"
            if digest(path) != expected:
                raise ValueError(f"check {path} against {REV}")
            db.read_parquet(str(path)).create_view(name)
        result = db.sql("""
            SELECT * FROM runs
            WHERE split='test' AND batch='3' AND gpu='RTX 4090' AND run_type!='warmup'
            ORDER BY server_id, run_order
        """)
        runs = [dict(zip(result.columns, row, strict=True)) for row in result.fetchall()]
        counts = db.sql("""
            SELECT count(*) AS requests, sum(stall) AS stalls,
                   sum(len(itl_s)) AS intervals,
                   sum(len(itl_s) != output_tokens-1) AS interval_count_mismatches
            FROM requests
            WHERE split='test' AND batch='3' AND gpu='RTX 4090' AND run_type='measured'
        """)
        audit = dict(zip(counts.columns, counts.fetchall()[0], strict=True))
        samples = db.sql("""
            SELECT server_id,run,request,start_time_s,ttft_s,e2el_s,input_tokens,output_tokens,
                   tpot_ms,first_wave,stall,list_sum(itl_s)
            FROM requests
            WHERE split='test' AND batch='3' AND gpu='RTX 4090' AND run_type!='warmup'
            ORDER BY server_id, run, request
        """)
        rows: dict[tuple[int, str], list[Sample]] = defaultdict(list)
        for server, key, *values in samples.fetchall():
            rows[server, key].append(Sample(*values))
    keys = {(r["server_id"], r["run"]) for r in runs}
    assert len(keys) == len(runs) == 24 and set(rows) == keys
    assert {n for n, _ in keys} == set(SERVERS)
    return runs, rows, audit


def extract(root: Path) -> Row:
    runs, samples, counts = load(root)
    points, repeats, excluded = [], [], []
    for r in runs:
        n, key, c = r["server_id"], r["run"], r["concurrency"]
        assert r["driver"] == "595.91.07" and r["node"] == "rtx4090-1"
        name = check_launch(root, n, r, "NVIDIA GeForce RTX 4090", 450, MODELS_BY_NAME[SERVERS[n]])
        rows = samples[n, key]
        check_run(r, rows)
        need, share, why = inclusion(rows, c, r["kv_cache_tokens"])
        timing = median(x.tpot for x in rows)
        audit = dict(
            server=n,
            run=key,
            requests=len(rows),
            required=need,
            available=r["kv_cache_tokens"],
            full_percent=round(100 * share, 3),
        )
        if r["run_type"] == "repeat_new_server":
            assert n == 83 and key == f"repeat{r['repeat']}_1k1k_conc8" and c == 8
            repeats.append(dict(**audit, screen=why, median_tpot_ms=timing))
            continue
        assert r["run_type"] == "measured" and n != 83 and key == f"{r['shape']}_conc{c}"
        if why != "keep":
            excluded.append(dict(**audit, reason=why))
            continue
        points.append(dict(
            id=f"srb3-{n}-{key}", source=SOURCE, engine="vllm", engine_version=r["engine_version"],
            model=name, machine="rtx4090x4", tp=1, dp=1, pp=1,
            weight_format="bf16", kv_format="bf16",
            metric="tpot", statistic="median", unit="ms", value=timing, concurrency=c,
            isl=round(mean(x.inputs for x in rows)), osl=round(mean(x.outputs for x in rows)),
            notes=f"{r['model_repo']}@{r['model_revision']}, server {n:03}, {key}, "
            f"requests 0..{len(rows)-1}. KV bound {need}/{r['kv_cache_tokens']}. "
            f"Full client decode overlap {share:.3%}. Scheduler batch unknown.",
        ))  # fmt: skip
    counts["retained_requests"] = counts["requests"] - sum(r["requests"] for r in excluded)
    return {"request_audit": counts, "points": points, "excluded": excluded, "repeats": repeats}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to keep the dataset checks enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = extract(args.dataset)
    if args.output:
        args.output.write_text(
            HEADER + yaml.safe_dump(result, sort_keys=False, width=100),
            encoding="utf8",
            newline="\n",
        )
    elif yaml.safe_load(CORPUS.read_text(encoding="utf8")) != result:
        raise SystemExit("corpus differs from the source")
    print(result["request_audit"])
    for group in ("points", "excluded", "repeats"):
        print(group, len(result[group]))
