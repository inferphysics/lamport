"""CPU-only fit, forecast and independent replay of all paired KV boundary observations."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import tempfile
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from statistics import median

import numpy as np
import yaml
from lamport import _core, machine, public

from experiments.hackathon import score
from experiments.rtx5060_kv import capture as cap

NAME = "rtx5060-laptop-bf16-1"
MODEL = "qwen3-0.6b-base"
CALIB = f"{NAME}.calib.yaml"
SOURCE = "https://github.com/yeliuben-cloud/lamport/blob/rtx5060-kv-boundary/experiments/rtx5060_kv"
ENV = "Windows x64, NVIDIA 596.36, llama.cpp b13708 CUDA 13.5, BF16 GGUF and KV, FA on"
X = np.zeros(0)


def padded_prompt(prompt):
    """Shift by the difference in mean rounded extent from an aligned fit prompt."""
    end = prompt + cap.STEPS
    if prompt <= 0 or end > cap.CELLS:
        raise ValueError("prompt outside cache")
    total = sum(256 * math.ceil(n / 256) for n in range(prompt + 1, end + 1))
    return total // cap.STEPS - 256


def read_csv(path, fields):
    with path.open(encoding="ascii", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != fields:
            raise ValueError(f"{path}: unexpected columns")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{path}: ragged rows")
    return rows


def load(folder, split):
    """Validate every block including warm-ups, then group per-step seconds by workload."""
    gpu = read_csv(folder / f"{split}-gpu.csv", cap.SENSORS)
    phases = list(itertools.product(range(cap.RUNS), ("pre", "post")))
    if [(int(g["block"]), g["phase"]) for g in gpu] != phases:
        raise ValueError("incomplete GPU telemetry")
    stamps = [datetime.fromisoformat(g["utc"]) for g in gpu]
    if stamps != sorted(stamps) or not all(cap.ready(g) for g in gpu[::2]):
        raise ValueError("out-of-order telemetry or GPU outside the start gate")
    raw = read_csv(folder / f"{split}.csv", cap.bench.FIELDS)
    prompts, batches = cap.GRID[split]
    size = (len(prompts) + 1) * len(batches)
    if len(raw) != cap.RUNS * size:
        raise ValueError("wrong number of measurements")
    times = {key: [] for key in itertools.product(batches, prompts)}
    for block in range(cap.RUNS):
        rows = raw[block * size : (block + 1) * size]
        cap.check_rows(rows, split, block)
        for row in rows:
            prompt = int(row["pp"])
            if prompt != cap.WARM:
                times[int(row["pl"]), prompt].append(float(row["t_tg"]) / cap.STEPS)
    return times, stamps[0], stamps[-1]


def point(split, key, value, date):
    batch, prompt = key
    return public.Point(
        id=f"kv-{split}-b{batch}-p{prompt}",
        source=public.Source(f"{SOURCE}/{split}.csv", "open-benchmark", date, "raw-file"),
        model=MODEL,
        machine=NAME,
        engine="llama.cpp",
        engine_version="b13708",
        weight_format="bf16",
        kv_format="bf16",
        tp=1,
        concurrency=batch,
        isl=prompt,
        osl=cap.STEPS,
        single_batch=True,
        metric="tpot",
        statistic="median",
        value=value,
    )


def predictor(calib=None):
    base = machine.load(score.ROOT / "machines" / f"{NAME}.yaml").data
    return score._FilePredictor(base, calib, NAME)


def save_yaml(path, data):
    path.write_bytes(yaml.safe_dump(data, sort_keys=False, width=175).encode())


def table(path, rows):
    with path.open("w", newline="", encoding="ascii") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def forecast(fit_times, date, out):
    stock = predictor()
    cm = stock._cm(MODEL, X)
    steps = []
    for key, obs in fit_times.items():
        p = point("fit", key, median(obs), date)
        state = json.dumps(
            {"contexts": [p.isl + p.osl / 2] * p.concurrency, "source_engine": p.engine}
        )
        step = json.loads(cm.step(public._plan(p, stock.sp.tier, stock.base), state))
        if not step["feasible"] or len(step["stage_times"]) != 1:
            raise ValueError(f"{p.id}: expected one resident stage")
        device = step["stage_times"][0]
        if not math.isclose(device + step["t_cpu"], stock.predict(p, X)):
            raise ValueError(f"{p.id}: device and host times disagree with scorer")
        steps.append(dict(batch=p.concurrency, seconds=p.value, predicted_device_seconds=device))

    kit = out / "measurements.yaml"
    save_yaml(kit, dict(machine=NAME, environment=ENV, steps=steps))
    (out / CALIB).write_bytes(_core.calibrate_fit(str(kit)).encode())
    fitted = predictor(out / CALIB)
    prompts, batches = cap.GRID["heldout"]
    forecasts = {}
    for batch, prompt in itertools.product(batches, prompts):
        # No recorded value is available to either predictor.
        p = point("heldout", (batch, prompt), math.nan, date)
        shifted = replace(p, isl=padded_prompt(prompt))
        forecasts[batch, prompt] = dict(
            batch=batch,
            prompt=prompt,
            shifted=shifted.isl,
            stock_s=stock.predict(p, X),
            fitted_s=fitted.predict(p, X),
            diagnostic_s=fitted.predict(shifted, X),
        )
    table(out / "forecast.csv", list(forecasts.values()))
    return forecasts


def error(rows, field):
    return median(abs(row[field] / row["observed_s"] - 1) for row in rows)


def results(times, predictions):
    rows = []
    for key, obs in times.items():
        center = median(obs)
        rows.append(
            {
                **predictions[key],
                "observed_s": center,
                "mad_s": median(abs(t - center) for t in obs),
            }
        )
    return rows


def contrasts(times, predictions):
    """Difference first, then take medians, so each contrast uses the same process."""
    rows = []
    for batch, boundary in itertools.product(cap.GRID["heldout"][1], (768, 1280)):
        keys = [(batch, boundary - offset) for offset in (64, 32, 0)]
        triples = list(zip(*(times[key] for key in keys), strict=True))
        left, _, right = (predictions[k] for k in keys)
        rows.append(
            dict(
                batch=batch,
                boundary=boundary,
                observed_delta_s=median(c - a for a, _, c in triples),
                fitted_delta_s=right["fitted_s"] - left["fitted_s"],
                diagnostic_delta_s=right["diagnostic_s"] - left["diagnostic_s"],
                middle_residual_s=median(b - (a + c) / 2 for a, b, c in triples),
                positive_pairs=sum(c > a for a, _, c in triples),
            )
        )
    return rows


def evaluate(folder, predictions, last_fit, out):
    times, start, _ = load(folder, "heldout")
    if start <= last_fit:
        raise ValueError("held-out measurements must follow fit collection")
    points = [
        point("heldout", k, median(obs), start.date().isoformat()) for k, obs in times.items()
    ]
    doc = []
    for p in points:
        row = asdict(p)
        for key in ("notes", "expert_format", "expert_parallel", "pp", "dp"):
            del row[key]
        doc.append({**row, "unit": "s"})
    save_yaml(out / "heldout.yaml", {"points": doc})
    if public.load_corpus(out / "heldout.yaml") != points:
        raise ValueError("corpus did not round-trip")
    rows = results(times, predictions)
    pairs = contrasts(times, predictions)
    table(out / "results.csv", rows)
    table(out / "contrasts.csv", pairs)
    print("   shape      n    stock    fitted   diagnostic")
    for phase in (None, 64, 32, 0):
        subset = [r for r in rows if phase is None or -r["prompt"] % 256 == phase]
        name = "all" if phase is None else f"B-{phase}"
        values = [error(subset, k) for k in ("stock_s", "fitted_s", "diagnostic_s")]
        print(f"{name:>8} {len(subset):6d}", *(f"{e:9.3%}" for e in values))
    for k in ("observed_delta_s", "fitted_delta_s", "diagnostic_delta_s", "middle_residual_s"):
        print(f"Median {k} in ms: {1000 * median(r[k] for r in pairs):.4f}")
    sensitivity = []
    for block in range(cap.RUNS):
        reduced = {k: v[:block] + v[block + 1 :] for k, v in times.items()}
        sensitivity.append(error(results(reduced, predictions), "fitted_s"))
    print(f"Omit one held-out process: {min(sensitivity):.3%} to {max(sensitivity):.3%}")


def replay(folder, out, fit_only):
    times, start, stop = load(folder, "fit")
    predictions = forecast(times, start.date().isoformat(), out)
    if fit_only:
        return
    # Never replace a forecast after seeing the held-out values.
    for name in ("measurements.yaml", CALIB, "forecast.csv"):
        if (out / name).read_bytes() != (folder / name).read_bytes():
            raise ValueError(f"frozen {name} differs from replay")
    evaluate(folder, predictions, stop, out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["fit", "evaluate", "check"])
    cli.add_argument("folder", nargs="?", type=Path, default=cap.HERE)
    args = cli.parse_args()
    folder = args.folder
    with tempfile.TemporaryDirectory() as work:
        out = Path(work)
        if args.action == "fit" and (folder / "heldout.csv").exists():
            cli.error("cannot create a new forecast after measurement")
        replay(folder, out, args.action == "fit")
        for path in sorted(out.iterdir()):
            dest = folder / path.name
            if args.action != "check" and not dest.exists():
                dest.write_bytes(path.read_bytes())
            if dest.read_bytes() != path.read_bytes():
                raise ValueError(f"{path.name} differs from replay")
        print(f"Verified {len(list(out.iterdir()))} generated files")


if __name__ == "__main__":
    main()
