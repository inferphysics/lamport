"""Replay published high-concurrency runs through Lamport's serving simulator.

Usage: ``python experiments/public_calibration/serving.py [--limit N] [--prefill-from PATH]`` (after
``fetch_inferencemax.py``).

``lamport pd`` sizes capacity with the serving simulator (continuous batching, chunked prefill,
queueing). InferenceMAX measured that regime: ``vllm bench serve --max-concurrency C
--request-rate inf``, random lengths in [0.8L, L] with ``--ignore-eos``, 10*C measured
requests after any warm-up drains. We replay vLLM runs at concurrency >= 32 (nominal output
<= 1,024 tokens to bound run time) in a closed loop with the published model, TP and
formats, vLLM's default token budget, and the frozen device profile (and the uncalibrated
model, for comparison). It compares, per run:

- median TTFT: never fitted at this concurrency (the prefill fit stops at 16), so out of sample;
- mean TPOT: the decode fit used these runs' TPOT, so in sample for the calibrated model;
- output tokens/s per GPU: never fitted.

Writes ``results/public_calibration/serving.json`` and prints a summary table.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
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


def _with_popularity(step: sim.StepTime, pop: tuple[float, ...] | None) -> sim.StepTime:
    """Bind a fixed distribution per replay. This runs only on cache misses."""
    if pop is None:
        return step

    def routed(plan: str, state: str) -> float | None:
        data = json.loads(state)
        data.setdefault("expert_popularity", pop)
        return step(plan, json.dumps(data))

    return routed


def family(p: public.Point) -> str:
    """Tensor formats affect the kernel, tensor parallelism affects its width."""
    return "/".join(
        (p.weight_format, p.expert_format or "-", p.kv_format, str(int(p.expert_parallel)))
    )


@functools.cache
def _hidden(model: str) -> int:
    return int(json.loads((ROOT / "models" / model / "config.json").read_bytes())["hidden_size"])


def feature(p: public.Point, basis: str) -> float:
    """Centered features in [-1/2, 1/2] on the supported shard widths."""
    if basis == "length":
        return p.isl / (p.isl + 1024) - 0.5
    if basis == "curve":
        return 4.5 * (math.log2(p.tp) / 3 - 0.5) ** 2 - 0.625
    if basis == "area":
        # Approximate the activation footprint per shard in elements.
        size = p.isl * _hidden(p.model) / p.tp
        return size / (size + 2**21) - 0.5
    raise ValueError(f"unknown serving basis {basis}")


def correction(p: public.Point, field: dict[str, Any], key: str, efficiency: float) -> float:
    """Reconstruct a bounded logit adjustment without any training-run metadata."""
    if not field:
        return efficiency
    q = math.log2(p.tp)
    group = family(p)
    x = math.log2(p.isl / 1024) if key == "prefill" or field["mode"] == "context" else 0.0
    effects = []
    for (column, kind, a, b), coefficient in zip(field["nodes"], field["weights"], strict=True):
        if key != column:
            continue
        if group == kind or (column == "bw" and field["mode"] == "pooled"):
            factor = 1.0
        elif field["kernel"] == "shared" and bool(p.expert_format) == (kind.split("/")[1] != "-"):
            factor = 0.5
        else:
            continue
        distance = math.sqrt(3.0) * math.hypot(x - a, q - b)
        effects.append(coefficient * factor * (1 + distance) * math.exp(-distance))
    if not effects:
        return efficiency
    return 1.0 / (1.0 + (1.0 / efficiency - 1.0) * math.exp(-math.fsum(effects)))


def busy_fraction(schedule: str, concurrency: int) -> float:
    """Probability of a run with one extra batch queued."""
    if schedule == "ordinary":
        return 0.0
    if schedule == "double":
        return 1.0
    if schedule == "half":
        return 0.5
    if schedule == "ratio":
        return (concurrency - 1) / (concurrency + 7)
    raise ValueError(f"unknown scheduler {schedule}")


def device_parameters(p: public.Point, entry: dict[str, Any]) -> dict[str, float] | None:
    """Evaluate one device profile, interpolating log efficiencies over TP 1 to 8.

    The fixed host overhead belongs to the report and the scorer. It never
    enters the step function or the throughput prediction.
    """
    profile = entry.get("serving_profile")
    if not profile or p.tp not in (1, 2, 4, 8) or p.dp != 1 or p.pp != 1:
        return None
    group = profile["formats"].get(family(p))
    if group is None:
        return None
    shared = profile["shared"]
    if shared["t0"] != entry["ttft"]["serving_overhead_s"]:
        raise ValueError("inconsistent serving overhead")
    x = math.log2(p.tp) / 3 - 0.5
    bw = group["bw"] * math.exp(group["db"] * x)
    prefill = group["prefill"] * math.exp(group["dp"] * x)
    if "basis" in group:
        prefill *= math.exp(group["ds"] * feature(p, group["basis"]))
    field = profile.get("field", {})
    prefill = correction(p, field, "prefill", prefill)
    bw = correction(p, field, "bw", bw)
    if not (0 < bw <= 1 and 0 < prefill <= 1):
        raise ValueError("invalid serving efficiency")
    return dict(bw=bw, prefill=prefill, hop=shared["hop"], c0=shared["c0"])


def replay(
    p: public.Point, calibration: Path | dict[str, float] | None, *, lookahead: bool = False
) -> dict[str, float]:
    """Simulate the run behind TPOT point p with one frozen device calibration."""
    base = machine.load(ROOT / "machines" / f"{p.machine}.yaml").data
    if isinstance(calibration, dict):
        space = public.space(base, (), calibration)
        cm = public.Predictor(ROOT, base, space)._cm(p.model, space.start)
    else:
        cfg = ROOT / "models" / p.model / "config.json"
        cm = _core.CostModel(str(cfg), str(ROOT / "machines" / f"{p.machine}.yaml"), "{}",
                             None if calibration is None else str(calibration))  # fmt: skip
    tier = public.space(base, ()).tier
    step = _with_popularity(cm.step_time, public._expert_popularity(ROOT, base, p))
    inst = sim.Instance("colocated", public._plan(p, tier), p.concurrency, BUDGET)
    c = p.concurrency
    reqs = requests(p.isl, p.osl, 12 * c, seed=run_seed(p.id))
    # InferenceX awaits every warm-up before starting its timer. Keep the same
    # seeded suffix, but let the first C measured requests compete for the full
    # prefill budget together. There is no persistent prefix cache in this model.
    measured = reqs[2 * c :]
    r = sim.simulate(sim.cached(step), [inst], measured, concurrency=c, lookahead=lookahead)
    if r.completed != len(measured) or r.rejected:
        raise ValueError(f"{p.id}: incomplete serving replay")
    t0 = min(q.arrival for q in measured)
    t1 = max(q.finish or 0.0 for q in measured)
    out = sum(q.output for q in measured)
    return {"ttft": r.ttft["p50"], "tpot": r.tpot["mean"], "tput_per_gpu": out / (t1 - t0) / p.tp}


def scheduled_replay(
    p: public.Point, profile: Path | dict[str, float], entry: dict[str, Any]
) -> dict[str, float]:
    """Mix whole runs with identical requests. Average elapsed time for rates."""
    if isinstance(profile, Path):
        return replay(p, profile)
    mode = entry["serving_profile"].get("scheduler", "ordinary")
    prob = busy_fraction(mode, p.concurrency)
    if prob == 1.0:
        return replay(p, profile, lookahead=True)
    first = replay(p, profile)
    if not prob:
        return first
    second = replay(p, profile, lookahead=True)
    latency = {k: first[k] + prob * (second[k] - first[k]) for k in ("ttft", "tpot")}
    rate = 1.0 / ((1.0 - prob) / first["tput_per_gpu"] + prob / second["tput_per_gpu"])
    return {**latency, "tput_per_gpu": rate}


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
            "c0": doc["c0_s"]["value"],
            "t0": index[name + ".vllm"]["ttft"]["serving_overhead_s"],
        }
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
    from serving_data import normalize_formats

    pts = normalize_formats(public.load_corpus(CORPUS))
    index = json.loads((ROOT / "calibrations" / "public" / "index.json").read_text("utf-8"))
    by_id = {p.id: p for p in pts}
    runs = [p for p in pts if p.engine == "vllm" and p.metric == "tpot"
            and p.concurrency >= MIN_CONCURRENCY and _nominal(p.osl) <= MAX_OSL]  # fmt: skip
    if args.prefill_from is None:
        return report(runs, by_id, index, args.limit, None)
    samples = normalize_formats(public.load_corpus(args.prefill_from))
    with tempfile.TemporaryDirectory() as tmp:
        profiles = fit_profiles(samples, runs, index, Path(tmp))
        print(f"Experimental prefill profiles: {len(profiles)}. Unmatched runs use shipped values.")
        return report(runs, by_id, index, args.limit, profiles)


def report(
    runs: list[public.Point],
    by_id: dict[str, public.Point],
    index: dict[str, Any],
    limit: int,
    profiles: dict[ProfileKey, Path] | None,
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
            # --prefill-from isolates its own low-load fit, including unmatched rows.
            profile: Path | dict[str, float]
            if profiles is None:
                profile = device_parameters(p, index.get(name + ".vllm", {})) or cal
            else:
                profile = profiles.get(profile_key(p), cal)
            try:
                got = {
                    "calibrated": scheduled_replay(p, profile, index.get(name + ".vllm", {})),
                    "uncalibrated": replay(p, None),
                }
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
