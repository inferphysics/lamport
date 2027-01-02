"""Reconstruct the historical mixed attention price for the transfer comparison.

Use earlier InferenceX vLLM p99 ITL sweeps. The current cost uses tile geometry.
See mixed_attention.md for scope and assumptions.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from itertools import combinations
from statistics import median
from typing import Any

import fetch_inferencemax as ix
from lamport import machine

NAMES = ("Llama-3.3-70B-Instruct-FP8", "gpt-oss-120b")
DATES = (("2025-10-15", "2026-02-01"), ("2025-10-22", "2026-04-01"))
LENGTHS = (1024, 8192)


def slope(points: dict[int, float]) -> float:
    return median((points[j] - points[i]) / (j - i) for i, j in combinations(sorted(points), 2))


def pairs(name: str, rows: list[dict[str, Any]]) -> list[tuple[str, float]]:
    record, model = ix.MODELS[name]
    cfg = json.loads((ix.ROOT / "models" / model / "config.json").read_text())
    # For these two models, local windows cap out below both prompts.
    full = (
        cfg["num_hidden_layers"]
        if not cfg.get("sliding_window")
        else cfg["layer_types"].count("full_attention")
    )
    heads = full * cfg["num_attention_heads"]
    delta = round(LENGTHS[1] * 0.9) - round(LENGTHS[0] * 0.9)
    groups: dict[tuple[str, str, int, str], dict[int, dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    sources = set()
    for r in rows:
        device = ix.MACHINES.get(r["hardware"])
        if (
            not device
            or r["model"] != record
            or r["framework"] != "vllm"
            or r["spec_method"] != "none"
            or r["disagg"]
            or r["is_multinode"]
            or r.get("offload_mode") != "off"
            or r.get("benchmark_type") != "single_turn"
            or r["isl"] not in LENGTHS
            or r["osl"] != 1024
        ):
            continue
        tp, c = int(r["decode_tp"]), int(r["conc"])
        if (
            not 1 <= tp <= 8
            or int(r["num_decode_gpu"]) != tp
            or r.get("decode_dp_attention")
            or int(r["decode_ep"]) != 1
            or r.get("pp") not in (None, 1)
            or r.get("dp") not in (None, 1)
            or c < 16
        ):
            continue
        metrics = r["metrics"]
        tail = float(metrics["p99_itl"])
        if not 0 < float(metrics["median_itl"]) < tail or not math.isfinite(tail):
            continue
        clients = groups[device, r["precision"], tp, r["image"] or ""][r["isl"]]
        if c in clients:
            raise ValueError("duplicate concurrency")
        clients[c] = tail
        sources.add(r["run_url"])
    print("source runs", sorted(sources))
    print(
        "input",
        hashlib.sha256(
            json.dumps(
                sorted(
                    (k, w, c, t)
                    for k, s in groups.items()
                    for w, a in s.items()
                    for c, t in a.items()
                )
            ).encode()
        ).hexdigest(),
    )
    values = []
    for (device, _, tp, _), sweeps in groups.items():
        a, b = (sweeps[w] for w in LENGTHS)
        # Compare only like-for-like changes in the number of active decodes.
        common = a.keys() & b.keys()
        if len(common) < 2:
            continue
        per_request = slope({c: b[c] - a[c] for c in common})
        compute = machine.load(ix.ROOT / "machines" / (device + ".yaml")).data["device"]["compute"]
        rate = compute["peak_flops_per_s"]["bf16"] * compute["efficiency"]["attention"]
        values.append((device, per_request * rate * tp / (heads * delta)))
    return values


def run() -> None:
    for dates in DATES:
        all_rows = []
        for name, date in zip(NAMES, dates, strict=True):
            rows = ix.fetch(name, date=date)
            if any(r["date"] > date for r in rows):
                raise ValueError("date")
            values = pairs(name, rows)
            print(name, date, len(values), median(x for _, x in values))
            all_rows += values
        v = [x for _, x in all_rows]
        print("pooled", len(v), sum(x > 0 for x in v), median(v))
        print(
            "leave one device out",
            [
                round(median(x for machine_, x in all_rows if machine_ != d))
                for d in sorted({s[0] for s in all_rows})
            ],
        )


if __name__ == "__main__":
    run()
