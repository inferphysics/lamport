"""Replay published high-concurrency runs through Lamport's serving simulator.

Usage: ``python experiments/public_calibration/serving.py [--limit N] [--history]`` (after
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

The default replay uses only the shipped costs. --history opts into the separate
same-deployment history score. --prefill-from PATH runs the separate prefill experiment.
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
from datetime import date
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


def replay(
    p: public.Point, calibration: Path | None, timing: sim.ReplacementTiming | None = None
) -> dict[str, float]:
    """Simulate the run behind TPOT point ``p``: median TTFT, mean TPOT, output tok/s per GPU."""
    cfg = ROOT / "models" / p.model / "config.json"
    cm = _core.CostModel(str(cfg), str(ROOT / "machines" / f"{p.machine}.yaml"), "{}",
                         None if calibration is None else str(calibration))  # fmt: skip
    base = machine.load(ROOT / "machines" / f"{p.machine}.yaml").data
    tier = public.space(base, ()).tier
    inst = sim.Instance(
        "colocated",
        public._plan(p, tier),
        p.concurrency,
        BUDGET,
        expert_popularity=public.expert_popularity(ROOT, base, p),
    )
    c = p.concurrency
    reqs = requests(p.isl, p.osl, 12 * c, seed=run_seed(p.id))
    # InferenceX awaits every warm-up before starting its timer. Keep the same
    # seeded suffix, but let the first C measured requests compete for the full
    # prefill budget together. There is no persistent prefix cache in this model.
    measured = reqs[2 * c :]
    scale = timing.adjustment(cm.step_time, inst).scale if timing and calibration else 1.0
    clock = sim.cached(cm.step_time, prompt_scale=scale)
    r = sim.simulate(clock, [inst], measured, concurrency=c)
    t0 = min(q.arrival for q in measured)
    t1 = max(q.finish or 0.0 for q in measured)
    out = sum(q.output for q in measured)
    result = {"ttft": r.ttft["p50"], "tpot": r.tpot["mean"], "tput_per_gpu": out / (t1 - t0) / p.tp}
    if timing and calibration:
        result["prompt_scale"] = scale
    return result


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


def replacement_timings(
    samples: list[public.Point], runs: list[public.Point], index: dict[str, Any]
) -> dict[str, sim.ReplacementTiming]:
    """Exclude entire Actions runs, including attempts and rows beyond --limit, before matching."""
    held_out = {_run_id(p) for p in runs}
    if None in held_out:
        raise ValueError("replacement timing requires InferenceX run URLs for all replay points")

    def supported(p: public.Point) -> bool:
        return (p.engine == "vllm" and not p.single_batch and not p.expert_parallel
                and p.pp == p.dp == 1 and bool(p.source.date))  # fmt: skip

    def key(p: public.Point) -> tuple[Any, ...]:
        return (p.machine, p.model, p.weight_format, p.expert_format, p.kv_format, p.tp,
                p.isl, p.osl)  # fmt: skip

    groups: dict[tuple[Any, ...], list[public.Point]] = defaultdict(list)
    for p in samples:
        if (
            not supported(p)
            or p.statistic != "median"
            or p.concurrency < 16
            or not (p.metric == "itl" or (p.metric == "ttft" and p.concurrency == 16))
        ):
            continue
        source = _run_id(p)
        if source is not None and source not in held_out:
            groups[key(p)].append(p)

    timings = {}
    for p in runs:
        if not supported(p):
            continue
        points = [
            q
            for q in groups[key(p)]
            if date.fromisoformat(q.source.date) < date.fromisoformat(p.source.date)
        ]
        # Do not splice sweeps from different images, or choose among duplicate anchors.
        if len({q.engine_version for q in points}) != 1:
            continue
        anchors = [q for q in points if q.metric == "ttft"]
        reference = [q for q in points if q.metric == "itl" and q.concurrency == 16]
        intervals = sorted((q.concurrency, q.value) for q in points if q.metric == "itl")
        overhead = (index.get(p.machine + ".vllm", {}).get("ttft") or {}).get("serving_overhead_s")
        if (
            len(anchors) != 1
            or len(reference) != 1
            or reference[0].source.url != anchors[0].source.url
            or overhead is None
            or len({c for c, _ in intervals}) != len(intervals)
        ):
            continue
        timings[p.id] = sim.ReplacementTiming(
            p.tp, p.isl, p.osl, anchors[0].value, tuple(intervals), overhead
        )
    return timings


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
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument(
        "--history", action="store_true", help="score separately with same-deployment history"
    )
    mode.add_argument(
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
    if args.history:
        history = CORPUS.with_name("inferencemax-history.yaml")
        if not history.is_file():
            ap.error(
                "Missing inferencemax-history.yaml. Run fetch_inferencemax.py --history first."
            )
        timings = replacement_timings(public.load_corpus(history), runs, index)
        print(f"Earlier replacement measurements match {len(timings)}/{len(runs)} runs.")
        print(f"History SHA-256: {hashlib.sha256(history.read_bytes()).hexdigest()}")
        return report(runs, by_id, index, args.limit, {}, timings)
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
    timings: dict[str, sim.ReplacementTiming] | None = None,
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
                timing = (timings or {}).get(p.id)
                calibrated = replay(p, profile, timing) if timing else replay(p, profile)
                got = {"calibrated": calibrated, "uncalibrated": replay(p, None)}
            except ValueError:
                skipped[name] += 1  # the plan doesn't fit at this batch on Lamport's reserve
                continue
            scale = calibrated.pop("prompt_scale", None)
            want = {"ttft": ttft.value, "tpot": p.value, "tput_per_gpu": tput.value / p.tp}
            t0 = (index.get(f"{name}.vllm", {}).get("ttft") or {}).get("serving_overhead_s", 0.0)
            got["calibrated_plus_overhead"] = got["calibrated"] | {
                "ttft": got["calibrated"]["ttft"] + t0
            }
            rows.append({"machine": name, "id": p.id, "model": p.model, "tp": p.tp,
                         "concurrency": p.concurrency, "isl": _nominal(p.isl),
                         "osl": _nominal(p.osl), "published": want, **got})  # fmt: skip
            if scale is not None:
                rows[-1]["prompt_scale"] = scale
    RESULTS.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"rows": rows, "skipped": skipped}
    if timings is not None:
        result["with_same_deployment_history"] = True
        print("Separate replay with same-deployment history (--history).")
        applied = sum(r.get("prompt_scale", 1.0) != 1.0 for r in rows)
        print(f"Adjusted prompt increments in {applied}/{len(rows)} simulations.")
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
