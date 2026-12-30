#!/usr/bin/env python3
"""Replay the RX 9070 XT summary lines from the committed raw JSON (CPU only).

    python experiments/rx9070xt/replay.py [raw.json ...]

With no arguments it reads raw-0.json, raw-1.json and raw-2.json next to this file.
Prints the summary lines that appear in README.md.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def summarise(doc: dict) -> dict:
    ms = sorted(doc["probe"]["read_ms"])
    # Warm-up: the first 5 of 20 passes are discarded (they include the first-touch effects).
    warm = ms[5:] if len(ms) > 5 else ms
    med_ms = statistics.median(warm)
    gbs = doc["probe"]["bytes"] / (med_ms / 1e3) / 1e9
    idle = statistics.median(doc["idle_power_uw"]) / 1e6
    load = doc["load_power_uw"]
    return {
        "read_gbs": gbs,
        "read_ms": med_ms,
        "idle_w": idle,
        "load_median_w": statistics.median(load) / 1e6,
        "load_max_w": max(load) / 1e6,
    }


def main() -> int:
    files = [Path(a) for a in sys.argv[1:]] or [HERE / f"raw-{i}.json" for i in range(3)]
    rows = []
    for f in files:
        if not f.exists():
            print(f"missing {f}", file=sys.stderr)
            return 2
        s = summarise(json.loads(f.read_text()))
        rows.append(s)
        print(
            f"{f.name}: read GB/s: {s['read_gbs']:.1f} (median of 20 passes, last 15); "
            f"idle W: {s['idle_w']:.1f}; load W median: {s['load_median_w']:.0f}, "
            f"max: {s['load_max_w']:.0f}"
        )
    if len(rows) > 1:
        print(
            f"median over {len(rows)} runs: read GB/s "
            f"{statistics.median(r['read_gbs'] for r in rows):.1f}; idle W "
            f"{statistics.median(r['idle_w'] for r in rows):.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
