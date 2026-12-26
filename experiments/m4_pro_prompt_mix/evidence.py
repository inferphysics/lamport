"""Validate the restart-level counters, reconstruct client summaries and build the fit input."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

from design import MACHINE, MODEL, Trial, training
from lamport import bench

HERE = Path(__file__).resolve().parent


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def summary(row: dict[str, Any], trial: Trial) -> dict[str, Any]:
    assert row["trial"] == trial._asdict()
    assert len(row["times"]) == trial.count
    records = []
    for start, first, end, n in row["times"]:
        assert 0 <= start <= first < end and n == trial.output
        records.append(bench.Record(trial.prompt, trial.output, start, first, end, n))
    measured = bench.summarise(records)
    assert measured["errors"] == measured["ended_short"] == 0
    m = row["server"]
    total = trial.count + trial.clients
    assert m["prompt_tokens_total"] == trial.prompt * total
    assert m["generation_tokens_total"] == trial.output * total
    for metric in (
        "request_queue_time",
        "request_prefill_time",
        "request_decode_time",
        "time_to_first_token",
        "e2e_request_latency",
    ):
        assert m[f"{metric}_seconds_count"] == total
        assert m[f"{metric}_seconds_sum"] >= 0
    for k in ("prefix_cache_hits_total", "num_preemptions_total"):
        assert m[k] >= 0 and m[k] == int(m[k])
    return measured


def corpus(directory: Path, revision: str) -> dict[str, Any]:
    if not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("use the commit that contains the raw calibration records")
    prefix = f"https://github.com/Neutize/lamport/blob/{revision}/experiments/m4_pro_prompt_mix"
    points = []
    for i in range(3):
        src = f"train-{i}.json"
        launch = read(directory / src)
        # Group every shape from the same process as a single calibration source.
        source = {
            "url": f"{prefix}/{src}",
            "date": launch["start_utc"][:10],
            "kind": "open-benchmark",
            "evidence": "raw-file",
        }
        for row, t in zip(launch["data"], training(i), strict=True):
            s = summary(row, t)
            points.append(
                {
                    "id": t.label,
                    "source": source,
                    "engine": "vllm",
                    "engine_version": "0.35.0+cpu with vllm-metal 0.35.0 (MLX GPU)",
                    "machine": MACHINE,
                    "model": MODEL.split("/")[1],
                    "tp": 1,
                    "concurrency": t.clients,
                    "isl": t.prompt,
                    "osl": t.output,
                    "weight_format": "bf16",
                    "kv_format": "bf16",
                    "statistic": "mean",
                    "metric": "tpot",
                    "unit": "s",
                    "value": s["tpot_s"]["mean"],
                }
            )
    return {"points": points}


if __name__ == "__main__":
    print(json.dumps(corpus(Path.cwd(), sys.argv[1]), indent=2, allow_nan=False))
