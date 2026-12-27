"""Replay published high-concurrency runs through Lamport's serving simulator.

Usage: ``python experiments/public_calibration/serving.py [--limit N] [--prefill-from PATH]`` (after
``fetch_inferencemax.py``).

``lamport pd`` sizes capacity with the serving simulator (continuous batching, chunked prefill,
queueing). InferenceMAX measured that regime: ``vllm bench serve --max-concurrency C
--request-rate inf``, random lengths in [0.8L, L] with ``--ignore-eos``, 10*C measured
requests after any warm-up drains. We replay vLLM runs at concurrency >= 32 (nominal output
<= 1,024 tokens to bound run time) in a closed loop with the published model, TP and
formats, vLLM's default token budget, and the shipped public calibration (and the uncalibrated
model, for comparison). It compares, per run:

- median TTFT: never fitted at this concurrency (the prefill fit stops at 16), so out of sample;
- mean TPOT: the decode fit used these runs' TPOT, so in sample for the calibrated model;
- output tokens/s per GPU: never fitted.

Writes ``results/public_calibration/serving.json`` and prints a summary table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import tempfile
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from lamport import _core, machine, public
from lamport import simulate as sim

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "calibrations" / "public" / "corpus" / "inferencemax.yaml"
RESULTS = ROOT / "results" / "public_calibration"
BUDGET = 8192  # vLLM's default max-num-batched-tokens for online serving
MIN_CONCURRENCY = 32
MAX_OSL = 1024
# Fraction of peak HBM bandwidth for streaming activation kernels. Median of the
# A100/H100 Vidur slopes across TP widths (0.54063). See README for the independent
# operator measurements, assumptions about fusion and a check on a different model.
ACTIVATION_BW_FRACTION = 0.54


def _nominal(x: int) -> int:
    return round(x / 0.9)


def run_seed(run_id: str) -> int:
    """The replay's seed for a run: a stable hash of its id. Python's ``hash()`` is randomised per
    process (``PYTHONHASHSEED``), which made every replay draw different lengths."""
    return zlib.crc32(run_id.encode("utf-8")) & 0xFFFF


def requests(isl: int, osl: int, n: int, seed: int) -> list[sim.Req]:
    """``n`` requests with lengths uniform in [0.8L, L] (``--random-range-ratio 0.8``)."""
    rng = random.Random(seed)
    li, lo = _nominal(isl), _nominal(osl)
    return [sim.Req(0.0, rng.randint(int(0.8 * li), li), max(1, rng.randint(int(0.8 * lo), lo)))
            for _ in range(n)]  # fmt: skip


def _activation_bytes(p: public.Point, cfg: dict[str, Any]) -> float:
    """Logical bytes in serial vLLM kernels per prefill token on one TP rank, O(1).

    Count materialized intermediates only, outside the weight/attention roofline.
    No projection operands, KV history, model weights, collectives or launch times.
    The calibration plan uses BF16 activations, including with quantized projections.
    """
    kind = cfg.get("model_type")
    if (
        p.engine != "vllm"
        or p.dp != 1
        or p.pp != 1
        or p.expert_parallel
        or p.kv_format not in {"bf16", "fp8"}
        or kind not in {"llama", "gpt_oss"}
    ):
        return 0.0
    h, layers = int(cfg["hidden_size"]), int(cfg["num_hidden_layers"])
    heads = int(cfg["num_attention_heads"])
    dim = int(cfg.get("head_dim") or h // heads)
    q = heads // p.tp * dim
    kv = max(1, int(cfg.get("num_key_value_heads", heads)) // p.tp) * dim
    intermediate = int(cfg["intermediate_size"]) // p.tp

    # First RMSNorm reads and writes h. The remaining norms, including the final one,
    # also read and write the residual. Q and K rotate in place. Scatter K and V to KV.
    norms = (2 + 8 * layers) * h * 2
    per_layer = 4.0 * (q + kv) + 2 * kv * (2 + (1 if p.kv_format == "fp8" else 2))
    if kind == "llama":
        quant = {"fp8": 1.0, "nvfp4": 0.5 + 1 / 16, "mxfp4": 0.5 + 1 / 32}
        if p.weight_format not in quant or cfg.get("hidden_act") != "silu":
            return 0.0
        # SiLU-and-multiply consumes two branches and writes one. Quantize the inputs
        # to QKV, output, gate/up and down once each, including FP4 block scales.
        per_layer += 6 * intermediate
        per_layer += (2 + quant[p.weight_format]) * (2 * h + q + intermediate)
    elif p.weight_format != "bf16" or p.expert_format != "mxfp4":
        return 0.0
    elif p.engine_version.startswith("vllm/vllm-openai:") and public._software_dequant(p):
        # Marlin materializes the gated output and reduces top-k separate expert outputs.
        # Don't infer these buffers for fused or unknown MoE backends.
        top = int(cfg["num_experts_per_tok"])
        per_layer += 6 * top * intermediate + 2 * (top + 1) * h
    return float(norms + layers * per_layer)


def _prefill_token_s(
    p: public.Point, cfg: Path, calibration: Path | None, space: public.Space
) -> float:
    """Fallback only. End-to-end TTFT fits already price these kernels in prefill."""
    if calibration is not None:
        doc = json.loads(_core.load_calibration(str(calibration))[0])
        if "prefill" in doc["efficiency"]:
            return 0.0
    traffic = _activation_bytes(p, json.loads(cfg.read_text(encoding="utf-8")))
    return traffic / (space.nominal_bw * ACTIVATION_BW_FRACTION)


def replay(p: public.Point, calibration: Path | None) -> dict[str, float]:
    """Simulate the run behind TPOT point ``p``: median TTFT, mean TPOT, output tok/s per GPU."""
    cfg = ROOT / "models" / p.model / "config.json"
    cm = _core.CostModel(str(cfg), str(ROOT / "machines" / f"{p.machine}.yaml"), "{}",
                         None if calibration is None else str(calibration))  # fmt: skip
    base = machine.load(ROOT / "machines" / f"{p.machine}.yaml").data
    space = public.space(base, ())
    inst = sim.Instance(
        "colocated",
        public._plan(p, space.tier),
        p.concurrency,
        BUDGET,
        expert_popularity=public.expert_popularity(ROOT, base, p),
        prefill_token_s=_prefill_token_s(p, cfg, calibration, space),
    )
    c = p.concurrency
    reqs = requests(p.isl, p.osl, 12 * c, seed=run_seed(p.id))
    # InferenceX awaits every warm-up before starting its timer. Keep the same
    # seeded suffix, but let the first C measured requests compete for the full
    # prefill budget together. There is no persistent prefix cache in this model.
    measured = reqs[2 * c :]
    r = sim.simulate(sim.cached(cm.step_time), [inst], measured, concurrency=c)
    t0 = min(q.arrival for q in measured)
    t1 = max(q.finish or 0.0 for q in measured)
    out = sum(q.output for q in measured)
    return {"ttft": r.ttft["p50"], "tpot": r.tpot["mean"], "tput_per_gpu": out / (t1 - t0) / p.tp}


ProfileKey = tuple[str, str, str, str, str, str | None, bool, int, int]


def profile_key(p: public.Point) -> ProfileKey:
    """Share a prefill efficiency across TP sizes, not models, formats or engine images."""
    return (
        p.machine,
        p.engine_version,
        p.model,
        p.weight_format,
        p.kv_format,
        p.expert_format,
        p.expert_parallel,
        p.pp,
        p.dp,
    )


def _run_id(p: public.Point) -> str | None:
    """InferenceX links a GitHub Actions run, sometimes with an attempt suffix."""
    m = re.fullmatch(
        r"https://github\.com/[^/]+/[^/]+/actions/runs/(\d+)(?:/attempts/\d+)?/?",
        p.source.url,
    )
    return m[1] if m else None


def profile_groups(
    samples: list[public.Point], runs: list[public.Point]
) -> dict[ProfileKey, list[public.Point]]:
    """Exclude whole replay runs before reading fit values or applying a reporting limit."""
    held_out = {_run_id(p) for p in runs}
    if None in held_out:
        raise ValueError("prefill profiling requires InferenceX run URLs for all replay points")
    wanted = {profile_key(p) for p in runs}
    groups: dict[ProfileKey, list[public.Point]] = defaultdict(list)
    for p in samples:
        if p.engine != "vllm" or not public.prefill_point(p) or p.statistic != "median":
            continue
        run = _run_id(p)
        if run is not None and run not in held_out and profile_key(p) in wanted:
            groups[profile_key(p)].append(p)
    return groups


def fit_profiles(
    samples: list[public.Point], runs: list[public.Point], index: dict[str, Any], directory: Path
) -> dict[ProfileKey, Path]:
    """Override only identifiable prefill efficiencies in temporary copies for the replay."""
    profiles: dict[ProfileKey, Path] = {}
    for key, points in profile_groups(samples, runs).items():
        name = key[0]
        base = machine.load(ROOT / "machines" / f"{name}.yaml").data
        space = public.space(base, ())
        path = ROOT / "calibrations" / "public" / f"{name}.vllm.calib.yaml"
        doc = json.loads(_core.load_calibration(str(path))[0])
        fixed = {
            "bw": doc["tier_read_bytes_per_s"][space.tier]["value"] / space.nominal_bw,
            "hop": doc["alpha_s"][space.level]["value"],
            "t0": index[name + ".vllm"]["ttft"]["serving_overhead_s"],
        }
        if doc.get("c0_s") is not None:
            fixed["c0"] = doc["c0_s"]["value"]
        if doc.get("overhead_layer_s") is not None:
            fixed["layer"] = doc["overhead_layer_s"]["value"]
        sp = public.space(base, ("prefill",), fixed)
        predictor = public.Predictor(ROOT, base, sp)
        usable = []
        for p in points:
            try:
                predictor.predict(p, sp.start)
            except ValueError:
                continue  # Same infeasible-point filter as evaluate._usable.
            usable.append(p)
        if len(usable) < 2:
            continue
        fit = public.fit_points(ROOT, name, usable, ("prefill",), fixed=fixed)
        (eff,) = fit.estimates
        if not eff.identified:
            continue
        n = len(usable)
        doc["efficiency"]["prefill"] = dict(value=eff.value, lo=eff.lo, hi=eff.hi, n=n)
        digest = doc["data_sha256"] + public.corpus_sha256(usable)
        doc["data_sha256"] = hashlib.sha256(digest.encode()).hexdigest()
        doc["environment"] += f"; prefill replay only: {n} low-concurrency points"
        out = directory / f"profile-{len(profiles)}.yaml"
        public.write_calibration(doc, out)
        profiles[key] = out
        print(f"prefill {key}: {eff.value:.3f}, {n} points from {fit.sources} source(s)")
    return profiles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="at most this many runs per machine")
    ap.add_argument(
        "--prefill-from",
        type=Path,
        help="experiment with model-specific prefill from a saved InferenceX corpus, "
        "excluding every replay source",
    )
    args = ap.parse_args()
    pts = public.load_corpus(CORPUS)
    index = json.loads((ROOT / "calibrations" / "public" / "index.json").read_text("utf-8"))
    by_id = {p.id: p for p in pts}
    runs = [p for p in pts if p.engine == "vllm" and p.metric == "tpot"
            and p.concurrency >= MIN_CONCURRENCY and _nominal(p.osl) <= MAX_OSL]  # fmt: skip
    if args.prefill_from is None:
        return report(runs, by_id, index, args.limit, {})
    samples = public.load_corpus(args.prefill_from)
    with tempfile.TemporaryDirectory() as tmp:
        profiles = fit_profiles(samples, runs, index, Path(tmp))
        print(f"Experimental prefill profiles: {len(profiles)}. Unmatched runs use shipped values.")
        return report(runs, by_id, index, args.limit, profiles)


def report(
    runs: list[public.Point],
    by_id: dict[str, public.Point],
    index: dict[str, Any],
    limit: int,
    profiles: dict[ProfileKey, Path],
) -> int:
    per_machine: dict[str, list[public.Point]] = defaultdict(list)
    for p in sorted(runs, key=lambda q: q.id):
        per_machine[p.machine].append(p)
    rows: list[dict[str, Any]] = []
    skipped: dict[str, int] = defaultdict(int)
    for name, mine in sorted(per_machine.items()):
        cal = ROOT / "calibrations" / "public" / f"{name}.vllm.calib.yaml"
        for p in mine[: limit or None]:
            ttft = by_id.get(f"{p.id}-ttft")
            tput = by_id.get(f"{p.id}-tput")
            if ttft is None or tput is None:
                continue
            profile = profiles.get(profile_key(p), cal)
            try:
                got = {"calibrated": replay(p, profile), "uncalibrated": replay(p, None)}
            except ValueError:
                skipped[name] += 1  # the plan doesn't fit at this batch on Lamport's reserve
                continue
            want = {"ttft": ttft.value, "tpot": p.value, "tput_per_gpu": tput.value / p.tp}
            t0 = (index.get(f"{name}.vllm", {}).get("ttft") or {}).get("serving_overhead_s", 0.0)
            got["calibrated_plus_overhead"] = got["calibrated"] | {
                "ttft": got["calibrated"]["ttft"] + t0
            }
            rows.append({"machine": name, "id": p.id, "model": p.model, "tp": p.tp,
                         "concurrency": p.concurrency, "isl": _nominal(p.isl),
                         "osl": _nominal(p.osl), "published": want, **got})  # fmt: skip
    RESULTS.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"rows": rows, "skipped": skipped}
    if profiles:
        result["prefill_profiles"] = len(profiles)
    (RESULTS / "serving.json").write_bytes(json.dumps(result, indent=1).encode("utf-8"))
    print("| Machine | Runs | Median TTFT [uncal.] | TTFT + serving overhead | Mean TPOT [uncal.] "
          "| Output/GPU [uncal.] |")  # fmt: skip
    print("|---|---|---|---|---|---|")
    for name in sorted({r["machine"] for r in rows}):
        mine_rows = [r for r in rows if r["machine"] == name]

        def err(kind: str, metric: str, rs: list[dict[str, Any]] = mine_rows) -> str:
            e = [r[kind][metric] / r["published"][metric] - 1 for r in rs]
            return f"{100 * np.median(np.abs(e)):.0f}% ({100 * np.median(e):+.0f}%)"

        cells = [f"{err('calibrated', m)} [{err('uncalibrated', m)}]"
                 for m in ("ttft", "tpot", "tput_per_gpu")]  # fmt: skip
        cells.insert(1, err("calibrated_plus_overhead", "ttft"))
        print(f"| {name} | {len(mine_rows)} | " + " | ".join(cells) + " |")
    print("cells: median |error| (median signed error) calibrated [uncalibrated]")
    if skipped:
        print(f"skipped (plan doesn't fit at the run's batch): {dict(skipped)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
