"""Copy captured pairs into ``data/`` for the repository. Timings are copied unchanged.

usage: python publish.py RAW_DIR...

Two changes only: the workload path in ``requests_from`` becomes repository-relative (it named a
home directory), and the /metrics and nvidia-smi samples are stored by column, without repeats of
a full header per sample. Server logs stay out because they hold local paths; the one line used from
them, the size of the KV cache, is copied as ``kv_tokens``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLUMNS = {
    "running": "num_requests_running",
    "waiting": "num_requests_waiting",
    "kv_used": "kv_cache_usage_perc",
    "preemptions": "num_preemptions_total",
    "prompt_tokens": "prompt_tokens_total",
    "generated_tokens": "generation_tokens_total",
    "prefix_queries": "prefix_cache_queries_total",
    "prefix_hits": "prefix_cache_hits_total",
}
GPU = ("t", "use_pct", "core_mhz", "memory_mhz", "temp_c", "power_w", "memory_mib")


def arms(samples: list[dict]) -> list[list[dict]]:
    """One list of samples per server: the token counter starts again at a new server."""
    out: list[list[dict]] = [[]]
    for s in samples:
        if out[-1] and s["generation_tokens_total"] < out[-1][-1]["generation_tokens_total"]:
            out.append([])
        out[-1].append(s)
    return out


def columns(samples: list[dict], start: float) -> dict[str, list]:
    cols: dict[str, list] = {"t": [round(s["t"] - start, 2) for s in samples]}
    for name, key in COLUMNS.items():
        cols[name] = [round(s[key], 4) if name == "kv_used" else int(s[key]) for s in samples]
    return cols


def kv_tokens(log: Path) -> int:
    found = re.findall(r"GPU KV cache size: ([0-9,]+) tokens", log.read_text(encoding="utf-8"))
    if len(found) != 1:
        raise SystemExit(f"{log}: {len(found)} KV cache sizes, expected 1")
    return int(found[0].replace(",", ""))


def main() -> None:
    data = HERE / "data"
    data.mkdir(exist_ok=True)
    for raw in map(Path, sys.argv[1:]):
        for watch in sorted(raw.glob("*.watch.json")):
            w = json.loads(watch.read_text(encoding="utf-8"))
            pair = json.loads((raw / f"{w['pair']}.json").read_text(encoding="utf-8"))
            pair["requests_from"]["workload"] = "experiments/rtx5060ti_16g_ab/workload.yaml"
            (data / f"{w['pair']}.json").write_text(json.dumps(pair) + "\n", encoding="utf-8")
            servers = arms(w["metrics"])
            if len(servers) != 2:
                raise SystemExit(f"{w['pair']}: samples of {len(servers)} servers, expected 2")
            kv = [kv_tokens(raw / f"{w['pair']}.{side}.0.log") for side in ("baseline", "plan")]
            gpu = [[float(g[0]) - w["start"], *map(float, g[1:])] for g in w["gpu"]]
            doc = {
                **{k: w[k] for k in ("pair", "first", "second", "extra", "exit", "idle_before")},
                "start_unix": round(w["start"], 1),
                "seconds": round(w["end"] - w["start"], 1),
                "kv_tokens": kv,
                "servers": [columns(s, w["start"]) for s in servers],
                "gpu": {n: [round(g[i], 1) for g in gpu] for i, n in enumerate(GPU)},
            }
            (data / f"{w['pair']}.watch.json").write_text(json.dumps(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
