"""Build an experiment-local public calibration and two frozen queue forecasts."""

import heapq
import json
import math
import sys
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from design import CAL, CHECK, CONFIG, MACHINE, OUTPUT, TRAIN, cal_seed, offsets
from lamport import bench, disagg, machine, public
from replay_sums import summary_matches

PROFILE = Path(f"calibrations/public/{MACHINE}.vllm.calib.yaml")


def one_tier(spec):
    """Select the only resident tier explicitly, as in #285. Only used inside this fit."""
    (tier,) = spec["device"]["tiers"]
    assert spec["name"] == MACHINE and tier["kind"] == "lpddr"
    assert tier["name"] == "unified" and "weights" in tier["uses"]
    return tier


def corpus(raw, commit, date):
    url = (
        f"https://github.com/xieshubin2020/lamport/blob/{commit}/"
        "experiments/metal_arrivals/training.json"
    )
    points = []
    for i, ((c, p), result) in enumerate(zip(CAL, raw, strict=True)):
        assert result["seed"] == cal_seed(i) and result["concurrency"] == result["warmup"] == c
        records = [bench.Record(**row) for row in result["records"]]
        assert len(records) == 24
        assert all(
            r.ok and r.prompt_tokens == p and r.generated == r.output_tokens == 48 for r in records
        )
        summary = result["summary"]
        summary_matches(summary, records)
        points.append(
            {
                "id": f"cal-{i:02d}",
                "engine": "vllm",
                "engine_version": "0.35.0 + Metal 0.35.0",
                "source": {
                    "url": url,
                    "kind": "open-benchmark",
                    "date": date,
                    "evidence": "raw-file",
                },
                "model": CONFIG,
                "machine": MACHINE,
                "tp": 1,
                "metric": "tpot",
                "statistic": "mean",
                "unit": "s",
                "value": summary["tpot_s"]["mean"],
                "concurrency": c,
                "isl": p,
                "osl": 48,
            }
        )
    return {"points": points}


def clock_wait(times, hold):
    """Four FCFS slots, fixed service, unlimited waiting, initially empty."""
    available = [0.0] * 4
    waits = []
    for arrival in times:
        start = max(arrival, available[0])
        waits.append(start - arrival)
        heapq.heapreplace(available, start + hold)
    return mean(waits)


def forecast(raw):
    # The diagonal of two off-design cells has midpoint C=4, ISL=128.
    def service(cell):
        records = [bench.Record(**r) for r in raw[CAL.index(cell)]["records"]]
        return mean(r.ttft_s + (OUTPUT - 1) * r.tpot_s for r in records)

    hold = mean(service(cell) for cell in ((2, 192), (6, 64)))
    s, b = ([v / 1e6 for v in offsets(k)] for k in "SB")
    rate = (len(s) - 1) / s[-1]
    stationary = disagg.slot_wait(4, rate * hold, hold, 0.0)
    return {
        "hold_s": hold,
        "finite_gap_rate": rate,
        "poisson_4_s": stationary if math.isfinite(stationary) else "unstable",
        "clock_spread_s": clock_wait(s, hold),
        "clock_bunched_s": clock_wait(b, hold),
        "clock_interaction_s": clock_wait(b, hold) - clock_wait(s, hold),
    }


def fit(root):
    pts = public.load_corpus(root / "corpus.json")
    train = [p for p in pts if (p.concurrency, p.isl) in TRAIN]
    held = [p for p in pts if (p.concurrency, p.isl) in CHECK]
    assert len(train) == 8 and len(held) == 4
    spec = machine.load(root / "machines" / f"{MACHINE}.yaml").data
    # Upstream selects only HBM, GDDR and SRAM. No value, cost or optimizer is replaced.
    with patch.object(public, "_fast_tier", one_tier):
        fit = public.fit_points(root, MACHINE, train, ("c0",), engine="vllm")
        doc = public.to_calibration(fit, spec)
        space = public.space(spec, ("c0",), engine="vllm")
    predictor = public.Predictor(root, spec, space)
    baseline = space.start.copy()
    tuned = baseline.copy()
    (est,) = fit.estimates
    tuned[0] = est.value
    summary = {}
    for label, params in (("unfitted", baseline), ("fitted", tuned)):
        errors = {p.id: predictor.predict(p, params) / p.value - 1 for p in held}
        summary[label] = {
            "held_out_relative_errors": errors,
            "median_absolute_relative_error": median(map(abs, errors.values())),
        }
    return {k: v for k, v in doc.items() if v is not None}, summary


def create(commit):
    raw = json.loads(Path("training.json").read_text())
    date = json.loads(Path("training-evidence.json").read_text())["start"][:10]
    Path("corpus.json").write_text(json.dumps(corpus(raw, commit, date), indent=2) + "\n")
    profile, check = fit(Path.cwd())
    PROFILE.parent.mkdir(exist_ok=True, parents=True)
    PROFILE.write_text(json.dumps(profile, indent=2) + "\n")
    Path("forecast.json").write_text(
        json.dumps({"holdout": check, "queue": forecast(raw)}, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    create(sys.argv[1])
