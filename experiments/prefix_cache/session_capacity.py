"""How much capacity a pool's own wait costs it in prefix hits (#364, decision 0025).

Sizes one model on one machine twice from the same FreeInference curve: once with only its
zero-wait shares, as every cached plan was sized before, and once with each pool's hit rate
read at the wait its own queue gives (``hit_delayed``). Lengths are the trace's own, over the
same days as the curve. The cost model is uncalibrated.

    uv run --no-sync python experiments/prefix_cache/sessions.py \\
        data/traces/prefixcache/freeinference.lcp.zst --days 0 4 \\
        --delays 0.5 1 2 4 8 12 16 --out experiments/prefix_cache/freeinference_days0-4.json
    uv run --no-sync python experiments/prefix_cache/session_capacity.py \\
        data/traces/prefixcache/freeinference.lcp.zst \\
        --curve experiments/prefix_cache/freeinference_days0-4.json --days 0 4 \\
        --out experiments/prefix_cache/session_capacity.json

Needs Python 3.14 (it reads the trace through ``sessions.py``).
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from lamport import disagg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sessions

STRATA = 1024  # as experiments/fit_workloads.py writes the shipped workloads


def _dist(x: np.ndarray) -> dict[str, list[int]]:
    """Lengths as equal-count strata of the sorted lengths, each its mean."""
    x = np.sort(x[x > 0]).astype(np.float64)
    edges = np.linspace(0, len(x), min(STRATA, len(x)) + 1).round().astype(int)
    return {"samples": [max(1, round(float(x[a:b].mean())))
                        for a, b in itertools.pairwise(edges) if b > a]}  # fmt: skip


def _pool(lay: dict[str, Any] | None, name: str) -> dict[str, Any] | None:
    if lay is None:
        return None
    p = lay["pools"][name]
    return {"rate": p["rate"], "wait_s": p.get("wait_s"), "all_miss_rate": p.get("all_miss_rate"),
            "detail": p["detail"]}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", type=Path)
    ap.add_argument("--curve", type=Path, required=True, help="sessions.py output with delays")
    ap.add_argument("--days", type=float, nargs=2, metavar=("FROM", "TO"), required=True)
    ap.add_argument("--model", default="models/qwen3-next-80b-a3b")
    ap.add_argument("--machine", default="machines/h200x8-nvlink.yaml")
    ap.add_argument("--ttft-ms", type=float, nargs="+", default=[10000, 4000])
    ap.add_argument("--tpot-ms", type=float, default=50)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    curve = json.loads(args.curve.read_text(encoding="utf-8"))
    if not curve.get("delay_s"):
        raise SystemExit(f"{args.curve} has no delayed curves (sessions.py --delays)")
    reqs, _ = sessions.read(args.trace, curve["block_tokens"], tuple(args.days))
    lengths = {"prompt_tokens": _dist(np.array([r["input_length"] for r in reqs])),
               "output_tokens": _dist(np.array([r["output_length"] for r in reqs]))}  # fmt: skip
    plain = {k: v for k, v in curve.items() if k not in ("delay_s", "hit_delayed")}
    out: dict[str, Any] = {
        "model": args.model, "machine": args.machine, "calibration": None,
        "curve": curve["source"], "tpot_s": args.tpot_ms / 1e3, "runs": [],
    }  # fmt: skip
    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for name, pc in (("zero-wait", plain), ("own wait", curve)):
            w = {"schema": "workload-v1", "description": f"FreeInference, {name}",
                 "concurrency": 64, **lengths, "prefix_cache": pc}  # fmt: skip
            paths[name] = Path(tmp) / f"{name.replace(' ', '-')}.yaml"
            paths[name].write_text(
                "\n".join(f"{k}: {json.dumps(v)}" for k, v in w.items()) + "\n", encoding="utf-8"
            )
        for ttft in args.ttft_ms:
            row: dict[str, Any] = {"ttft_s": ttft / 1e3}
            for name, path in paths.items():
                r = disagg.Sizer(args.model, args.machine, path, ttft_target_s=ttft / 1e3,
                                 tpot_target_s=args.tpot_ms / 1e3).run()  # fmt: skip
                row[name] = {k: (None if r[k] is None else r[k]["requests_per_s"])
                             for k in ("colocated", "disaggregated")}  # fmt: skip
                row[name]["colocated_pool"] = _pool(r["colocated"], "colocated")
                row[name]["prefill_pool"] = _pool(r["disaggregated"], "prefill")
            out["runs"].append(row)
            for k in ("colocated", "disaggregated"):
                a, b = row["zero-wait"][k], row["own wait"][k]
                if a and b:
                    change = f"{a:.2f} -> {b:.2f} req/s ({b / a - 1:+.1%})"
                    print(f"TTFT {ttft / 1e3:g} s, {k}: {change}", flush=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
