"""Turn the study's runs into ratios with intervals, and check them against the protocol.

    python experiments/two_gpu_split/analysis.py RESULTS_DIR [OUT.json]

RESULTS_DIR holds block0 ... block3. The unit is the block (one machine, one pass over every
setup). A ratio is taken inside each block; the estimate is the geometric mean over blocks with a
95% t-interval on the logs. Nothing is dropped.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any

T95 = {1: 12.706, 2: 4.303, 3: 3.182}
EFFECT = 0.05  # smaller differences are called "about equal"
LOAD = [(1024, 256, u) for u in (32, 64, 96, 128)]
LENGTH = [(64, 256, 128), (256, 256, 128), (1024, 256, 128), (2048, 256, 128)]
MIX = (0, 0, 128)
Runs = dict[tuple[int, str, tuple[int, int, int]], dict[str, Any]]


def load(root: Path) -> Runs:
    runs: Runs = {}
    for path in sorted(root.glob("block[0-3]/*-p*.json")):
        m = re.fullmatch(r"(.+)-p(\d+)-o(\d+)-c(\d+)", path.stem)
        if m:
            point = (int(m[2]), int(m[3]), int(m[4]))
            doc = json.loads(path.read_text("utf-8"))
            bad = [r for r in doc["records"] if r["error"]]
            unseen = sum(r["generated"] == r["output_tokens"] for r in bad)
            runs[int(path.parent.name[5:]), m[1], point] = {
                **doc["summary"],
                "no_visible_text": unseen,
                "failed": len(bad) - unseen,
            }
    return runs


def metric(run: dict[str, Any], name: str) -> float:
    value = run[name]
    return float(value["p50"] if isinstance(value, dict) else value)


def ratio(runs: Runs, a: str, b: str, point: tuple[int, int, int], name: str = "output_tok_s",
          ) -> dict[str, Any] | None:  # fmt: skip
    blocks = [k for k in range(4) if (k, a, point) in runs and (k, b, point) in runs]
    each = [metric(runs[k, a, point], name) / metric(runs[k, b, point], name) for k in blocks]
    if not each:
        return None
    logs = [math.log(x) for x in each]
    mid = statistics.mean(logs)
    half = T95[len(logs) - 1] * statistics.stdev(logs) / math.sqrt(len(logs)) if each[1:] else 9.0
    lo, hi = math.exp(mid - half), math.exp(mid + half)
    est = math.exp(mid)
    verdict = "about equal"
    if (lo > 1 or hi < 1) and abs(est - 1) >= EFFECT:
        verdict = "faster" if est > 1 else "slower"
    elif lo < 1 - EFFECT or hi > 1 + EFFECT:
        verdict = "not resolved"
    return {"ratio": round(est, 4), "ci95": [round(lo, 4), round(hi, 4)], "verdict": verdict,
            "blocks": {str(k): round(x, 4) for k, x in zip(blocks, each, strict=True)}}  # fmt: skip


def crossing(runs: Runs, block: int) -> float | None:
    """Users at which DP2 catches TP2: log-linear between the two loads around ratio 1."""
    xs = [(p[2], math.log(metric(runs[block, "dp2", p], "output_tok_s")
                          / metric(runs[block, "tp2", p], "output_tok_s")))
          for p in LOAD if (block, "dp2", p) in runs and (block, "tp2", p) in runs]  # fmt: skip
    for (u0, y0), (u1, y1) in itertools.pairwise(xs):
        if y0 < 0 <= y1:
            return round(2 ** (math.log2(u0) - y0 * math.log2(u1 / u0) / (y1 - y0)), 1)
    return None


def predicted(rows: list[dict[str, Any]], point: tuple[int, int, int], calibration: str,
              ) -> dict[str, float]:  # fmt: skip
    at = [r for r in rows if (r["prompt"], r["output"], r["users"]) == point
          and r.get("calibration") == calibration]  # fmt: skip
    sim = {r["setup"]: r["output_tok_s"] for r in at if r["predictor"] == "simulator"}
    step = {r["setup"]: r for r in at if r["predictor"] == "one_step"}
    return {
        "simulator": sim["dp2"] / sim["tp2"],
        "decode": step["dp2"]["decode"] / step["tp2"]["decode"],
        "decode_and_read": step["dp2"]["decode_and_read"] / step["tp2"]["decode_and_read"],
    }


def main(root: Path, out: Path | None) -> None:
    runs = load(root)
    setups = sorted({s for _, s, _ in runs} - {"tp2"})
    points = list(dict.fromkeys([*LOAD, *LENGTH, MIX]))
    errors = sum(r["failed"] + r["ended_short"] for r in runs.values())
    unseen = sum(r["no_visible_text"] for r in runs.values())
    print(f"{len(runs)} runs, {sum(r['requests'] for r in runs.values())} counted requests, "
          f"{errors} failed or short, {unseen} complete but without visible text\n")  # fmt: skip
    result: dict[str, Any] = {
        "runs": len(runs),
        "failed_or_short": errors,
        "no_visible_text": unseen,
        "ratios": [],
    }
    print("| prompt | users | setup | output tokens/s vs TP2 (95%) | per block | verdict |")
    print("|---|---|---|---|---|---|")
    for p in points:
        for s in setups:
            r = ratio(runs, s, "tp2", p)
            if r is None:
                continue
            extra = {k: ratio(runs, s, "tp2", p, k) for k in ("ttft_s", "tpot_s")}
            also = {k: v and v["ratio"] for k, v in extra.items()}
            each = " ".join(f"{x:.3f}" for x in r["blocks"].values())
            result["ratios"].append({"point": p, "setup": s, **r, **also})
            print(f"| {p[0] or 'mix'} | {p[2]} | {s} | {r['ratio']:.3f} "
                  f"({r['ci95'][0]:.3f}-{r['ci95'][1]:.3f}) | "
                  f"{each} | {r['verdict']} |")  # fmt: skip

    result["crossing_users"] = {str(k): crossing(runs, k) for k in range(4)}
    print("\nDP2 catches TP2 at this many users, per block:", result["crossing_users"])

    rows = json.loads((Path(__file__).parent / "predictions.json").read_text("utf-8"))
    print("\n| prompt | users | measured DP2/TP2 | predictor | uncalibrated | sglang |")
    print("|---|---|---|---|---|---|")
    hits: dict[str, list[tuple[bool, float]]] = {}
    for p in points:
        real = ratio(runs, "dp2", "tp2", p)
        if real is None:
            continue
        pair = {c: predicted(rows, p, c) for c in ("uncalibrated", "sglang")}
        for name in ("decode", "decode_and_read", "simulator"):
            print(f"| {p[0] or 'mix'} | {p[2]} | {real['ratio']:.3f} | {name} | "
                  f"{pair['uncalibrated'][name]:.2f} | {pair['sglang'][name]:.2f} |")  # fmt: skip
            for c in pair:
                wrong = (pair[c][name] > 1) != (real["ratio"] > 1) and real[
                    "verdict"
                ] != "about equal"
                hits.setdefault(f"{name}, {c}", []).append(
                    (not wrong, abs(math.log(pair[c][name] / real["ratio"]))))  # fmt: skip
    result["predictors"] = {
        k: {"right_or_tied": sum(h for h, _ in v), "points": len(v),
            "median_ratio_error": round(math.exp(statistics.median(e for _, e in v)) - 1, 4)}
        for k, v in hits.items()
    }  # fmt: skip
    print()
    for k, v in result["predictors"].items():
        print(f"{k}: right or tied at {v['right_or_tied']} of {v['points']} points, "
              f"median error of the ratio {v['median_ratio_error']:.1%}")  # fmt: skip
    if out:
        out.write_text(json.dumps(result, indent=1) + "\n", "utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]) if sys.argv[2:] else None)
