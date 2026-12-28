"""Optional provenance check for the H100 SGLang test set. No network access is needed.

Pass the root of ServeRoofline-Bench at REV, with runs/test.parquet, requests/test.parquet
and metadata/server_{110,111,112,113}/{settings,resolved_settings}.txt.
Install DuckDB for this check only.
See docs/design/public-calibration.md for attribution, retrieval and selection.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "calibrations/public/corpus/serveroofline-test.yaml"
REV = "871a1817bfd58ad8d9c1c14522ca8163c10472af"
REPO = "https://huggingface.co/datasets/ymoslem/ServeRoofline-Bench"
MODELS = {
    110: (
        "gemma-4-26b-a4b",
        "google/gemma-4-26B-A4B-it",
        "20da991ab4afab98e8f910c4a2e8f4fbefc404ad",
    ),
    111: (
        "llama-3.1-8b",
        "meta-llama/Llama-3.1-8B-Instruct",
        "0e9e39f249a16976918f6564b8830bc894c89659",
    ),
    112: ("qwen3-32b", "Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
    113: ("qwen3-8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
}
TABLES = {
    "runs": "a7f64a572dc2a6afc6e90a36656a6deb029a0ad23a096c3aea861cdea48473fc",
    "requests": "6a5504e3a88c751c3d2810df211be76eae21251547fc62fb856f6f4ca8d0bf99",
}


def overlap(intervals: Iterable[tuple[float, float]], limit: int) -> tuple[int, float]:
    """Peak overlap and fraction of active time with C streams past first token.

    These are half-open client intervals. They cannot identify an engine's iteration batch.
    """
    events: list[tuple[float, int]] = []
    for first, end in intervals:
        if end <= first:
            raise ValueError("empty decode interval")
        events.extend(((first, 1), (end, -1)))
    elapsed = [0.0] * (limit + 1)
    active = 0
    previous = 0.0
    for t, change in sorted(events):
        if active:
            elapsed[active] += t - previous
        active += change
        if not 0 <= active <= limit:
            raise ValueError("inconsistent request concurrency")
        previous = t
    if not sum(elapsed):
        raise ValueError("missing intervals")
    return max(i for i, t in enumerate(elapsed) if t), elapsed[limit] / sum(elapsed)


def server(root: Path, number: int, tokens: int) -> None:
    _, name, revision = MODELS[number]
    settings = root / "metadata" / f"server_{number}" / "resolved_settings.txt"
    text = settings.read_text(encoding="utf-8")
    # The benchmark records the checkpoint in settings.txt. SGLang's own
    # revision argument is None, so the launch flags alone cannot establish it.
    launch = settings.with_name("settings.txt").read_text(encoding="utf-8")
    if launch.splitlines()[0] != f"model: {name} revision: {revision}":
        raise ValueError(f"server {number}: check benchmark revision")
    flags = {
        "model_path": name,
        "revision": None,
        "max_running_requests": 64,
        "disable_radix_cache": True,
        "enable_dp_attention": False,
        "tp_size": 1,
        "dp_size": 1,
        "pp_size": 1,
        "speculative_algorithm": None,
        "chunked_prefill_size": 8192,
        "context_length": 12288,
        "page_size": 1,
        "quantization": None,
        "dtype": "auto",
        "kv_cache_dtype": "auto",
    }
    for key, value in flags.items():
        if f"{key!r}: {value!r}," not in text:
            raise ValueError(f"server {number}: check {key}")
    if f"KV Cache is allocated. dtype: torch.bfloat16, #tokens: {tokens}," not in text:
        raise ValueError(f"server {number}: check KV pool")
    if (
        number == 110
        and "SWA KV Cache is allocated. dtype: torch.bfloat16, #tokens: 90177," not in text
    ):
        raise ValueError("check Gemma local attention pool")


def extract(root: Path) -> list[dict[str, object]]:
    from importlib import import_module

    try:
        duckdb = import_module("duckdb")
    except ModuleNotFoundError as exc:
        raise SystemExit("The optional raw-data check needs DuckDB. See the corpus docs.") from exc

    db = duckdb.connect(config={"threads": 1})
    for name, digest in TABLES.items():
        path = root / name / "test.parquet"
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                sha.update(block)
        if sha.hexdigest() != digest:
            raise ValueError(f"check {name} at revision {REV}")
        db.read_parquet(str(path)).create_view(name)
    runs = db.execute(
        """SELECT server_id, model_repo, model_revision, run, concurrency, requests,
                  kv_cache_tokens, failed, stalled_requests, median_tpot_ms
           FROM runs
           WHERE batch=5 AND split='test' AND run_type='measured' AND NOT prefix_caching
             AND engine='sglang' AND engine_version='0.5.22' AND gpus=1 AND gpu='H100 SXM'
             AND server_id IN (110,111,112,113)
           ORDER BY server_id, run"""
    ).fetchall()
    assert len(runs) == 28
    points = []
    for num, repo, rev, run, c, count, kv, failed, stalls, median in runs:
        model, expected, revision = MODELS[num]
        assert (repo, rev) == (expected, revision) and not failed and c <= 64
        server(root, num, kv)
        rows = db.execute(
            """SELECT request, start_time_s, ttft_s, e2el_s, input_tokens, output_tokens,
                      tpot_ms, stall, list_sum(itl_s)
               FROM requests WHERE server_id=? AND run=? ORDER BY request""",
            [num, run],
        ).fetchall()
        assert [r[0] for r in rows] == list(range(count))
        assert sum(r[7] for r in rows) == stalls
        # Keep every request. Streaming chunks can carry multiple output tokens.
        values = []
        for _, _, first, end, _, tokens, tpot, _, total in rows:
            assert math.isclose(total, end - first, abs_tol=1e-6)
            values.append(1000 * (end - first) / (tokens - 1))
            assert math.isclose(values[-1], tpot, rel_tol=1e-6)
        value = statistics.median(values)
        assert math.isclose(value, median, rel_tol=1e-6)
        peak, share = overlap(((r[1] + r[2], r[1] + r[3]) for r in rows), c)
        longest = max(r[4] + r[5] for r in rows)
        assert longest <= 12288
        keep = c * longest <= kv and share > 0.5
        print(num, run, f"KV {c * longest}/{kv}, peak {peak}/{c}, full {share:.1%}", keep)
        if not keep:
            continue
        points.append(
            {
                "id": f"srb-{num}-{run}",
                "source": {
                    "url": f"{REPO}/blob/{REV}/runs/test.parquet",
                    "kind": "academic",
                    "date": "2026-11-17",
                    "evidence": "raw-file",
                },
                "engine": "sglang",
                "engine_version": "0.5.22",
                "model": model,
                "machine": "h100x8-nvlink",
                "tp": 1,
                "weight_format": "bf16",
                "kv_format": "bf16",
                "metric": "tpot",
                "statistic": "median",
                "unit": "ms",
                "value": round(value, 8),
                "concurrency": c,
                "isl": round(statistics.mean(r[4] for r in rows)),
                "osl": round(statistics.mean(r[5] for r in rows)),
                "notes": f"Test only. Benchmark records {repo}@{revision}, "
                f"one H100 SXM, server {num}, {run}, "
                f"{count} requests, C={c} client streams overlap for {share:.2%} of decode time. "
                f"KV bound {c * longest}/{kv} tokens. Server limit 64. Scheduler batch unobserved.",
            }
        )
    db.close()
    return points


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("usage: python verify_serveroofline.py PATH_TO_DATASET (without -O)")
    corpus = FIXTURE.read_text(encoding="utf-8")
    if extract(Path(sys.argv[1])) != json.loads(corpus[corpus.index("{") :])["points"]:
        raise SystemExit("the derived points differ from the checked-in corpus")
    print("Every derived point matches the corpus.")
