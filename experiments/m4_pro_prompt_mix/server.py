"""Reduce local logs to a fixed set of launch facts. Never emit log text, ports or PIDs."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

from design import ARMS, MODEL, PRIMARY, pair, training

MARKERS = (
    "MLX device set to: Device(gpu, 0)",
    "MLX-LM model loaded",
    "Paged-attention Metal kernel warm-up complete",
    "max_num_batched_tokens=2048",
    "kv-cache-memory-bytes=2147483648",
    "dtype=torch.bfloat16",
    "KV cache size: 18,720 tokens",
    "Shared attention cache: 1170 blocks, 2.00 GiB across 28 Metal regions",
)


# Pair 8 failed in the default arm on three attempts. Keep the planned
# schedule for checking the design separately from the available observations.
COMPLETE = 7


def starts(n_pairs: int = 8) -> dict[str, tuple[str, int]]:
    out = {}
    for i in range(3):
        out[f"train-{i}"] = ("baseline", sum(t.count + t.clients for t in training(i)))
    for name, order in (("ab", ARMS), ("reverse", ARMS[::-1])):
        for label, arm in zip(ARMS, order, strict=True):
            out[f"{name}.{label}.0"] = (arm, PRIMARY.count + PRIMARY.clients)
    for i in range(n_pairs):
        arms, trials = pair(i)
        for arm in arms:
            out[f"block-{i}-{arm}"] = (arm, sum(t.count + t.clients for t in trials))
    return out


def flags(arm: str) -> dict[str, Any]:
    options = {
        "model_tag": MODEL,
        "host": "127.0.0.1",
        "model": MODEL,
        "dtype": "bfloat16",
        "max_model_len": 2048,
        "kv_cache_memory_bytes": 2**31,
        "kv_cache_dtype": "bfloat16",
    }
    if arm == "plan":
        options["max_num_seqs"] = PRIMARY.clients
    return options


def extract(path: Path, arm: str, total: int) -> dict[str, Any]:
    logs = path.read_text(encoding="utf-8", errors="replace")
    found = re.findall(r"non-default args: (\{.*\})", logs)
    assert len(found) == 1, path
    args = ast.literal_eval(found[0])
    del args["port"]
    assert args == flags(arm), path
    for marker in MARKERS:
        assert marker in logs, (path, marker)
    ok = logs.count('POST /v1/completions HTTP/1.1" 200 OK')
    assert ok == logs.count("POST /v1/completions ") == total, path
    return {"arm": arm, "http_200": ok}


def main() -> None:
    checked = {
        key: extract(Path(f"{key}.log"), arm, n) for key, (arm, n) in starts(COMPLETE).items()
    }
    print(
        json.dumps(
            {
                "all_logs_contain": MARKERS,
                "options_excluding_port": {arm: flags(arm) for arm in ARMS},
                "logs": checked,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
