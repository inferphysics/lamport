"""Replay the 2026-12-13 H100 runs through the serving simulator and compare with measurement.

Usage: ``python experiments/hardware/replay.py``

``lamport bench`` measures closed-loop serving with chunked prefill, so the fair prediction is the
serving simulator (``lamport.simulate``) on the same requests, not the steady-decode TPOT of
``lamport plan``. Each measured configuration is replayed with:

- the same requests: ``bench.requests_from(64 + 320, seed=0, workload=azure-conv-2023)``, the
  first 64 as warm-up, as ``lamport bench`` draws them;
- 64 closed-loop clients, and vLLM's default 8,192-token step budget per engine;
- one colocated instance per engine replica (DP4: four instances of 16 requests each);
- the H100 public calibration, plus the per-request serving overhead ``t0`` fitted with it.

Prints measured vs simulated mean TPOT, median TTFT and output tokens/s per configuration.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

from lamport import _core, bench
from lamport import simulate as sim

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "experiments" / "hardware" / "2026-12-13-h100.json"
CALIB = ROOT / "calibrations" / "public" / "h100x8-nvlink.vllm.calib.yaml"
WORKLOAD = ROOT / "workloads" / "azure-conv-2023.yaml"
BUDGET = 8192  # vLLM's default max-num-batched-tokens for online serving
CLIENTS, WARMUP, MEASURED = 64, 64, 320

# (model, config) -> (tp, pp, dp, stage layers)
CONFIGS: dict[tuple[str, str], tuple[int, int, int, list[int] | None]] = {
    ("llama-3.1-8b", "tp1"): (1, 1, 1, None),
    ("llama-3.1-8b", "tp2"): (2, 1, 1, None),
    ("llama-3.1-8b", "tp4"): (4, 1, 1, None),
    ("llama-3.1-8b", "dp4"): (1, 1, 4, None),
    ("gemma-3-1b", "tp1"): (1, 1, 1, None),
    ("gemma-3-1b", "tp2"): (2, 1, 1, None),
    ("gemma-3-1b", "tp4"): (4, 1, 1, None),
    ("gemma-3-1b", "pp2"): (1, 2, 1, [13, 13]),
    ("gemma-3-1b", "pp4"): (1, 4, 1, [7, 7, 6, 6]),
    ("gemma-3-1b", "pp4l"): (1, 4, 1, [8, 8, 8, 2]),
    ("gemma-3-1b", "dp4"): (1, 1, 4, None),
    ("qwen3-30b-a3b", "tp1"): (1, 1, 1, None),
}


def config_of(run: dict[str, Any]) -> str:
    """The configuration key of one measured run, from its vLLM flags."""
    if "config" in run:
        return str(run["config"])
    args = run["vllm_args"]

    def flag(name: str) -> int:
        return int(args[args.index(name) + 1]) if name in args else 1

    tp, pp = flag("--tensor-parallel-size"), flag("--pipeline-parallel-size")
    if run.get("replicas", 1) > 1:
        return f"dp{run['replicas']}"
    if pp > 1:
        return "pp4l" if run.get("env", {}).get("VLLM_PP_LAYER_PARTITION") else f"pp{pp}"
    return f"tp{tp}"


def measured() -> dict[tuple[str, str], list[dict[str, Any]]]:
    doc = json.loads(RUNS.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in doc["runs"]:
        out.setdefault((run["model"], config_of(run)), []).append(run)
    return out


def serving_overhead_s() -> float:
    """The per-request serving overhead fitted with the H100 public calibration (``t0``)."""
    index = json.loads((CALIB.parent / "index.json").read_text(encoding="utf-8"))
    return float(index["h100x8-nvlink.vllm"]["ttft"]["serving_overhead_s"])


def replay(model: str, tp: int, pp: int, dp: int, stages: list[int] | None) -> dict[str, float]:
    machine_file = str(ROOT / "machines" / "h100x8-nvlink.yaml")
    cm = _core.CostModel(
        str(ROOT / "models" / model / "config.json"), machine_file, "{}", str(CALIB)
    )
    plan: dict[str, Any] = {"tp": tp, "pp": pp, "dp": 1, "weight_format": "bf16",
                            "kv_format": "bf16", "act_format": "bf16",
                            "default_placement": {"hbm": 1.0}}  # fmt: skip
    if stages:
        plan["stage_layers"] = stages
    plan_json = json.dumps(plan)
    per = CLIENTS // dp
    instances = [sim.Instance("colocated", plan_json, per, BUDGET) for _ in range(dp)]
    drawn, _ = bench.requests_from(WARMUP + MEASURED, 0, workload=WORKLOAD)
    reqs = [sim.Req(0.0, r.prompt_tokens, r.output_tokens) for r in drawn]
    r = sim.simulate(sim.cached(cm.step_time), instances, reqs, concurrency=CLIENTS,
                     measure=slice(WARMUP, None))  # fmt: skip
    done = reqs[WARMUP:]
    t0, t1 = min(q.arrival for q in done), max(q.finish or 0.0 for q in done)
    return {"tpot_ms": r.tpot["mean"] * 1e3, "ttft_p50_ms": r.ttft["p50"] * 1e3,
            "out_tok_s": sum(q.output for q in done) / (t1 - t0)}  # fmt: skip


def main() -> int:
    meas = measured()
    t0_ms = serving_overhead_s() * 1e3
    print(f"serving overhead t0 = {t0_ms:.1f} ms (added to simulated TTFT)\n")
    print(f"{'model':14s} {'cfg':5s} | {'TPOT meas':>9s} {'sim':>7s} {'err':>6s} | ", end="")
    print(f"{'TTFT50 meas':>11s} {'sim+t0':>7s} | {'tok/s meas':>10s} {'sim':>7s} {'err':>6s}")
    rows = []
    for (model, cfg), (tp, pp, dp, st) in CONFIGS.items():
        runs = meas.get((model, cfg))
        if not runs:
            continue
        m_tpot = statistics.mean(r["tpot_mean_ms"] for r in runs)
        m_ttft = statistics.mean(r["ttft_p50_ms"] for r in runs)
        m_tok = statistics.mean(r["output_tok_s"] for r in runs)
        s = replay(model, tp, pp, dp, st)
        e_tpot = s["tpot_ms"] / m_tpot - 1
        e_tok = s["out_tok_s"] / m_tok - 1
        rows.append((model, cfg, m_tpot, s["tpot_ms"], e_tpot))
        print(f"{model:14s} {cfg:5s} | {m_tpot:9.2f} {s['tpot_ms']:7.2f} {e_tpot:+6.0%} | "
              f"{m_ttft:11.1f} {s['ttft_p50_ms'] + t0_ms:7.1f} | {m_tok:10.0f} "
              f"{s['out_tok_s']:7.0f} {e_tok:+6.0%}")  # fmt: skip
    errs = sorted(abs(r[4]) for r in rows)
    print(f"\nmedian |TPOT error| {statistics.median(errs):.0%} over {len(rows)} configurations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
