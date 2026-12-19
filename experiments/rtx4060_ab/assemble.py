"""Reconstruct the public calibration points from the per-request training runs."""

from __future__ import annotations

import json
from pathlib import Path

from capture import checked_mean, settings
from card import MACHINE, MODEL

# Each URL fragment identifies a distinct HTTP run on the same server.
# These are folds for transfer between workload shapes, not hardware replicas.
SOURCE = (
    "https://github.com/a88132100/lamport/blob/"
    "39ad751520cd25e7664bbb7f9111831f4ee030b0/experiments/rtx4060_ab/training.jsonl"
)


def corpus(path: Path) -> dict:
    rows = path.read_text(encoding="utf-8").splitlines()
    points = []
    for i, (line, config) in enumerate(zip(rows, settings(), strict=True), 1):
        c, isl, osl, _, seed = config
        tpot = checked_mean(json.loads(line), config)
        points.append(
            {
                "id": f"rtx4060-{seed}",
                "source": {
                    "kind": "open-benchmark",
                    "date": "2026-12-17",
                    "url": f"{SOURCE}#L{i}",
                    "evidence": "raw-file",
                },
                "engine": "vllm",
                "engine_version": "0.34.0+cu132",
                "model": MODEL,
                "machine": MACHINE,
                "tp": 1,
                "dp": 1,
                "pp": 1,
                "weight_format": "bf16",
                "kv_format": "bf16",
                "metric": "tpot",
                "statistic": "mean",
                "unit": "s",
                "value": tpot,
                "concurrency": c,
                "isl": isl,
                "osl": osl,
                "single_batch": False,
            }
        )
    return {"points": points}


if __name__ == "__main__":
    out = Path("calibrations/public")
    out.mkdir(parents=True, exist_ok=True)
    data = corpus(Path("training.jsonl"))
    Path("corpus.yaml").write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode())
