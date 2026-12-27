"""Build a validation-only DeepSeek-V4-Pro corpus from the public InferenceX API.

Run after fetch_inferencemax.py. See dsv4_holdout.md for launch evidence and scoring.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.request
from pathlib import Path
from typing import Any, NamedTuple

from lamport import public

CORPUS = Path(__file__).resolve().parents[2] / "calibrations" / "public" / "corpus"
API = "https://inferencex.semianalysis.com/api/v1/"
SNAPSHOT = API + "benchmarks?model=DeepSeek-V4-Pro&date=2026-12-12"
RUNS = "https://github.com/SemiAnalysisAI/InferenceX/actions/runs/"
MODEL = "deepseek-v4-pro"


class Launch(NamedTuple):
    run: str
    date: str
    hardware: str
    machine: str
    engine: str
    tp: int
    label: str
    image: str
    concurrency: tuple[int, ...]
    digest: str


# Each entry pins one non-speculative, TP-only launch grid within a workflow attempt.
LAUNCHES = (
    Launch(
        RUNS + "29316772188/attempts/1",
        "2026-07-14",
        "h200",
        "h200x8-nvlink",
        "sglang",
        8,
        "fp8",
        "lmsysorg/sglang:deepseek-v4-hopper@sha256:"
        "1bf5d508ab110cc0fe1659a5f21d1be02a7f0d7ca8f58cea7e7f4e11f6ae208f",
        (1, 4, 8, 16, 32, 64),
        "2922466f43ab3fcb3e9db8edee1de7dabdf487432b584d7153b8c02d1b6f1fb2",
    ),
    Launch(
        RUNS + "28838628949/attempts/4",
        "2026-07-14",
        "mi355x",
        "mi355x8-xgmi",
        "sglang",
        4,
        "fp4",
        "lmsysorg/sglang-rocm:v0.5.14-rocm720-mi35x-20260706",
        (1, 2, 4, 8, 16, 32),
        "b684caa763c48ab8dee0f4b3fad1f494a5816c06ddea10d202ac18e5f9b4462e",
    ),
    Launch(
        RUNS + "27434759052/attempts/3",
        "2026-06-12",
        "b200",
        "b200x8-nvlink",
        "trtllm",
        8,
        "fp4",
        "ghcr.io/semianalysisai/trtllm-deepseek-v4:feat-deepseek_v4-c185066",
        (1, 2, 4, 8, 16, 32),
        "ff0c9e461fe635dbc2eaf3c5bba01df89f96ead62d3dc5a16c52b4b57becb824",
    ),
)


def select(records: list[dict[str, Any]], launch: Launch) -> list[dict[str, Any]]:
    expected = {
        "run_url": launch.run,
        "date": launch.date,
        "image": launch.image,
        "hardware": launch.hardware,
        "model": "dsv4",
        "precision": launch.label,
        "framework": "trt" if launch.engine == "trtllm" else "sglang",
        "spec_method": "none",
        "offload_mode": "off",
        "benchmark_type": "single_turn",
        "decode_tp": launch.tp,
        "num_decode_gpu": launch.tp,
        "physical_chips": launch.tp,
        "decode_ep": 1,
        "osl": 1024,
    }
    rows = [
        r
        for r in records
        if all(r.get(k) == v for k, v in expected.items())
        and all(r.get(k) is False for k in ("is_multinode", "disagg", "decode_dp_attention"))
        and all(
            r.get(k) in (None, 1)
            for k in ("pp", "decode_pp", "dp", "decode_dcp_size", "decode_pcp_size")
        )
    ]
    rows.sort(key=lambda r: r["id"])
    grid = {(isl, c) for isl in (1024, 8192) for c in launch.concurrency}
    if (
        len(rows) != len(grid)
        or {(r["isl"], r["conc"]) for r in rows} != grid
        or len({r["id"] for r in rows}) != len(grid)
    ):
        raise ValueError(f"{launch.run}: expected one distinct measurement per grid cell")

    # Pin the selected data, independently of response ordering and unrelated API fields.
    values = [[r["id"], r["isl"], r["conc"], r["metrics"]["mean_tpot"]] for r in rows]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for *_, v in values):
        raise ValueError(f"{launch.run}: invalid mean TPOT")
    payload = json.dumps(values, separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != launch.digest:
        raise ValueError(f"{launch.run}: measurement IDs or values changed")
    return [_point(r, launch) for r in rows]


def _point(r: dict[str, Any], launch: Launch) -> dict[str, Any]:
    c = r["conc"]
    if launch.engine == "trtllm":
        limit = f"max_batch_size={max(16, c)}"
    else:
        cap = max(8, c * 3 // 2) if launch.hardware == "h200" else c
        limit = f"max_running_requests={cap}"
    return {
        "id": f"imax-{r['id']}",
        "source": {
            "url": launch.run,
            "date": launch.date,
            "kind": "open-benchmark",
            "evidence": "raw-file",
        },
        "model": MODEL,
        "machine": launch.machine,
        "engine": launch.engine,
        "engine_version": launch.image,
        "tp": launch.tp,
        "expert_parallel": False,
        "weight_format": "fp8",
        "expert_format": "mxfp4",
        "kv_format": "fp8",
        "metric": "tpot",
        "statistic": "mean",
        "unit": "s",
        "value": r["metrics"]["mean_tpot"],
        "concurrency": c,
        "isl": round(0.9 * r["isl"]),
        "osl": round(0.9 * r["osl"]),
        "notes": (
            f"DeepSeek-V4-Pro, client concurrency {c}, {limit}, "
            f"nominal {r['isl']}/{r['osl']} drawn in [0.8x, 1x]. "
            f"{API}reproduce?id={r['id']}"
        ),
    }


def check_split(fitted: list[public.Point], ids: set[str]) -> None:
    runs = {job.run.split("/attempts/")[0] for job in LAUNCHES}
    for p in fitted:
        if p.model == MODEL or p.source.url.split("/attempts/")[0] in runs or p.id in ids:
            raise ValueError(f"training overlap at {p.id}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--download", action="store_true", help="read the public snapshot")
    source.add_argument("--snapshot", type=Path, help="previously saved API response")
    args = parser.parse_args()
    fitted = public.load_corpus(CORPUS / "inferencemax.yaml")
    fitted += public.load_corpus(CORPUS / "sglang.yaml")
    if args.snapshot:
        records = json.loads(args.snapshot.read_bytes())
    else:
        with urllib.request.urlopen(SNAPSHOT, timeout=60) as response:
            records = json.load(response)
    groups = [(job, select(records, job)) for job in LAUNCHES]
    ids = {p["id"] for _, points in groups for p in points}
    if len(ids) != sum(len(points) for _, points in groups):
        raise ValueError("repeated measurement across launches")
    check_split(fitted, ids)
    out = CORPUS / "dsv4-holdout"
    out.mkdir(exist_ok=True)
    for job, points in groups:
        path = out / f"{job.machine}.{job.engine}.yaml"
        path.write_text(json.dumps({"points": points}, indent=1) + "\n", encoding="utf-8")
        print(f"{path.name}: {len(public.load_corpus(path))} validation points")


if __name__ == "__main__":
    main()
