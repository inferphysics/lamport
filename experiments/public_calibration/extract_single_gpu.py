"""Rebuild single-GPU vLLM points from ServeRoofline-Bench's training split.

Optional offline audit: python extract_single_gpu.py DATASET_ROOT [--write]
Requires DuckDB, the two pinned train tables and each selected server's metadata.
Default mode checks the published corpus without touching the input files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, NamedTuple

from verify_serveroofline import overlap

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations/public/corpus/serveroofline-vllm.yaml"
REV = "871a1817bfd58ad8d9c1c14522ca8163c10472af"
REPO = "https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench"
RUNS = f"{REPO}/blob/{REV}/runs/train.parquet"
REQUESTS = f"{REPO}/blob/{REV}/requests/train.parquet"
HEADER = f"""# ServeRoofline-Bench, Yasmin Moslem and John D. Kelleher, CC BY 4.0.
# {REPO}/tree/{REV}
# https://creativecommons.org/licenses/by/4.0/
# Batch 2 only, selected from {RUNS}
# Steady-state TTFT is derived from {REQUESTS}
# Keep one common source URL so both tables leave the fit together.
# See extract_single_gpu.py for selection, aggregation and the request audit.
"""
HASHES = {
    "runs": "37fcd2e579b0b1286fba535ca524d54c5b317be991d9016bb5681c4adbf6483d",
    "requests": "0e5268cf837e92adf416d721c2b965856de5fc4e5d1fcd3a7634e958139976b5",
}
# Same four checkpoints in this order on each machine, one vLLM launch per model.
MODELS = (
    (
        "llama-3.1-8b",
        "meta-llama/Llama-3.1-8B-Instruct",
        "0e9e39f249a16976918f6564b8830bc894c89659",
    ),
    ("qwen3-4b", "Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    ("qwen3-8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
    ("qwen3-14b", "Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
)
MACHINES = {
    "L40S": ("l40sx8-pcie", "NVIDIA L40S", 350, (57, 66, 68, 62)),
    "H100 SXM": ("h100x8-nvlink", "NVIDIA H100 80GB HBM3", 700, (56, 65, 67, 61)),
}


class Sample(NamedTuple):
    index: int
    start: float
    first: float
    end: float
    inputs: int
    outputs: int
    tpot: float
    wave: bool
    stall: bool
    intervals: float | None


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def launch(root: Path, server: int, r: dict[str, Any]) -> str:
    _machine, gpu, power, ids = MACHINES[r["gpu"]]
    return check_launch(root, server, r, gpu, power, MODELS[ids.index(server)])


def check_launch(
    root: Path,
    server: int,
    r: dict[str, Any],
    gpu: str,
    power: int,
    model: tuple[str, str, str],
) -> str:
    """Check a single-GPU vLLM launch against its metadata on either data split."""
    name, repo, revision = model
    d = root / "metadata" / f"server_{server:03}"
    settings = (d / "settings.txt").read_text(encoding="utf8").splitlines()
    resolved = (d / "resolved_settings.txt").read_text(encoding="utf8")
    hardware = (d / "gpu.txt").read_text(encoding="utf8").splitlines()
    assert len(hardware) == 2 and hardware[1].startswith(f"{gpu}, {r['driver']}, ")
    assert f", {power}.00 W," in hardware[1] and r["power_limit_w"] == power
    assert r["model_repo"] == repo and r["model_revision"] == revision
    assert settings[0] == f"model: {repo} revision: {revision}"
    assert settings[1] == (
        "serve_args: --no-enable-prefix-caching --max-model-len 12288 "
        "--gpu-memory-utilization 0.9 --max-num-seqs 1024 --max-num-batched-tokens 8192 "
        "--async-scheduling --tensor-parallel-size 1 --moe-backend triton"
    )
    assert f"server: {server} node: {r['node']} gpus: 0" in settings
    assert any(
        s.endswith(f" {r['concurrency']} {r['requests']} {r['run']}")
        for s in settings
        if s.startswith("bench ")
    )
    assert "vllm 0.32.0" in settings and "torch 2.13.0+cu129 12.9" in settings
    assert r["engine_version"] == "0.32.0+cu129" and r["engine"] == "vllm"
    assert r["gpus"] == 1 and not r["prefix_caching"] and r["kernels"] == "default"
    for item in (
        f"model='{repo}',",
        "speculative_config=None,",
        "dtype=torch.bfloat16,",
        "kv_cache_dtype=auto,",
        "quantization=None,",
        "max_seq_len=12288,",
        "tensor_parallel_size=1,",
        "pipeline_parallel_size=1,",
        "data_parallel_size=1,",
        "enable_prefix_caching=False",
        f"GPU KV cache size: {r['kv_cache_tokens']:,} tokens",
    ):
        assert item in resolved, (server, item)
    return name


def inclusion(rows: list[Sample], c: int, tokens: int) -> tuple[int, float, str]:
    # Bound every stream by the longest request, rounded up to a 16-token boundary.
    need = c * 16 * math.ceil(max(x.inputs + x.outputs for x in rows) / 16)
    if any(x.end <= x.first for x in rows):
        return need, 0.0, "empty"
    _, share = overlap(((x.start + x.first, x.start + x.end) for x in rows), c)
    return need, share, "capacity" if need > tokens else ("overlap" if share <= 0.5 else "keep")


def check_run(r: dict[str, Any], rows: list[Sample]) -> list[Sample]:
    assert not r["failed"] and [x.index for x in rows] == list(range(r["requests"]))
    assert sum(x.stall for x in rows) == r["stalled_requests"]
    for x in rows:
        assert x.wave == (x.index < r["concurrency"])
        assert x.inputs > 0 and x.outputs > 1 and x.inputs + x.outputs <= 12288
        assert math.isfinite(x.start) and math.isfinite(x.end) and x.end >= x.first > 0
        assert math.isclose(x.intervals or 0.0, x.end - x.first, abs_tol=1e-6)
        assert math.isclose(x.tpot, 1000 * (x.end - x.first) / (x.outputs - 1), rel_tol=1e-8)
    assert math.isclose(median(x.tpot for x in rows), r["median_tpot_ms"])
    assert math.isclose(median(x.first for x in rows) * 1000, r["median_ttft_ms"])
    span = max(x.start + x.end for x in rows) - min(x.start for x in rows)
    # The published run includes a little client time outside these intervals.
    assert math.isclose(sum(x.outputs for x in rows) / span, r["output_throughput"], rel_tol=0.001)
    steady = [x for x in rows if not x.wave and not x.stall]
    assert steady
    return steady


def extract(root: Path) -> list[dict[str, Any]]:
    import duckdb

    db = duckdb.connect(config={"threads": 2, "memory_limit": "1GB"})
    for name, expected in HASHES.items():
        path = root / name / "train.parquet"
        if digest(path) != expected:
            raise ValueError(f"check {path} against {REV}")
        db.read_parquet(str(path)).create_view(name)
    # Cross-check the server roster against the complete measured single-GPU sample.
    wanted = {n for _, _, _, ids in MACHINES.values() for n in ids}
    chosen = {(repo, rev) for _, repo, rev in MODELS}
    eligible = db.sql("""
        SELECT * FROM runs WHERE split='train' AND batch='2' AND run_type='measured'
          AND engine='vllm' AND gpus=1 ORDER BY server_id,run_order
    """)
    runs = [dict(zip(eligible.columns, row, strict=True)) for row in eligible.fetchall()]
    runs = [
        r for r in runs if r["gpu"] in MACHINES and (r["model_repo"], r["model_revision"]) in chosen
    ]
    assert {r["server_id"] for r in runs} == wanted and len(runs) == 140
    assert len({(r["server_id"], r["run"]) for r in runs}) == len(runs)
    by_run = defaultdict(list)
    q = db.execute(
        """
        SELECT server_id,run,request,start_time_s,ttft_s,e2el_s,input_tokens,output_tokens,
               tpot_ms,first_wave,stall,list_sum(itl_s)
        FROM requests WHERE split='train' AND batch='2' AND run_type='measured'
          AND server_id IN (SELECT unnest(?))
        ORDER BY server_id,run,request
    """,
        [sorted(wanted)],
    )
    for server, key, *values in q.fetchall():
        by_run[server, key].append(Sample(*values))
    db.close()
    assert set(by_run) == {(r["server_id"], r["run"]) for r in runs}
    points = []
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for r in runs:
        n, key = r["server_id"], r["run"]
        name = launch(root, n, r)
        c, kv = r["concurrency"], r["kv_cache_tokens"]
        assert key == f"{r['shape']}_conc{c}" and 1 <= c <= 64
        assert re.fullmatch(r"(1k1k|8k1k|1k8k)_conc[0-9]+", key)
        rows = by_run[n, key]
        steady = check_run(r, rows)
        need, share, why = inclusion(rows, c, kv)
        counts[r["gpu"]][why] += 1
        print(
            n, key, why, f"KV bound {need}/{kv}", f"C overlap {share:.2%}", len(rows), len(steady)
        )
        if why != "keep":
            continue
        for metric, statistic, unit, value, sample in (
            ("tpot", "median", "ms", r["median_tpot_ms"], rows),
            ("ttft", "median", "ms", median(x.first for x in steady) * 1000, steady),
            ("throughput", "mean", "tok/s", r["output_throughput"], rows),
        ):
            points.append(
                dict(
                    id=f"srb-vllm-{n}-{key}-{metric}",
                    source=dict(url=RUNS, kind="academic", date="2026-12-18", evidence="raw-file"),
                    engine="vllm",
                    engine_version=r["engine_version"],
                    model=name,
                    machine=MACHINES[r["gpu"]][0],
                    tp=1,
                    weight_format="bf16",
                    kv_format="bf16",
                    metric=metric,
                    statistic=statistic,
                    unit=unit,
                    value=round(value, 8),
                    concurrency=c,
                    isl=round(mean(x.inputs for x in sample)),
                    osl=round(mean(x.outputs for x in sample)),
                    notes=f"Server {n:03}, {key}, {len(sample)}/{len(rows)} requests. "
                    f"KV bound {need}/{kv}. Full client overlap {share:.2%}."
                    + (
                        " From requests/train.parquet, first wave and stalls excluded."
                        if metric == "ttft"
                        else ""
                    ),
                )
            )
    for gpu, stats in counts.items():
        print(gpu, dict(stats))
    return points


def render(points: list[dict[str, Any]]) -> str:
    # One line per metric keeps the diff small and the fields easy to compare.
    body = ",\n".join("  " + json.dumps(p) for p in points)
    return HEADER + '{\n "points": [\n' + body + "\n ]\n}\n"


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O to check the dataset")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    points = extract(args.dataset)
    result = render(points)
    if args.write:
        CORPUS.write_text(result, encoding="utf8", newline="\n")
    elif CORPUS.read_text(encoding="utf8") != result:
        raise SystemExit("corpus differs from published runs")
    print(len(points), "points verified")
