"""Replay the MLX experiment from CSV files with the stock CPU planner."""

import argparse
import csv
import json
import statistics as stats
from pathlib import Path

import yaml
from design import FIELDS, GRID, STEPS, plan
from lamport import _core, public
from probe import dense_peak, read_samples

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MACHINE = "m1-max-24"
MODEL = "qwen3-0.6b-base"
MACHINE_FILE = ROOT / "machines" / f"{MACHINE}.yaml"
CONFIG = ROOT / "models" / MODEL / "config.json"
ENGINE = "0.32.2 (MLX 0.33.0)"
RAW = "https://github.com/A2ed/lamport/blob/a716c83dae0270aa622db256a730dfaee30d7274/experiments/m1_max"
ENVIRONMENT = f"macOS 27.0.1, Metal, MLX-LM {ENGINE}, FP16 weights and KV, synchronous decode"


def observations(path, split):
    by_cell = {cell: [] for cell in GRID[split]}
    with path.open(encoding="ascii", newline="") as f:
        rows = csv.reader(f)
        if tuple(next(rows, ())) != FIELDS:
            raise ValueError("unexpected CSV header")
        for row, expected in zip(rows, plan(split), strict=True):
            block, batch, length, steps, elapsed = map(int, row)
            if (block, batch, length) != expected or steps != STEPS or elapsed <= 0:
                raise ValueError(f"invalid run at {expected}")
            by_cell[batch, length].append(elapsed / (STEPS * 1e9))
    return by_cell


def point(split, cell, times, source):
    batch, length = cell
    return {
        "id": f"m1max-{split}-c{batch}-p{length}",
        "source": {
            "url": source,
            "kind": "open-benchmark",
            "evidence": "raw-file",
            "date": "2026-12-21",
        },
        "engine": "mlx-lm",
        "engine_version": ENGINE,
        "model": MODEL,
        "machine": MACHINE,
        "weight_format": "fp16",
        "kv_format": "fp16",
        "tp": 1,
        "single_batch": True,
        "concurrency": batch,
        "isl": length,
        "osl": STEPS,
        "metric": "tpot",
        "statistic": "median",
        "value": stats.median(times),
        "unit": "s",
    }


def step(model, p):
    # Same context convention as public.Predictor for a static decode batch.
    inputs = {"contexts": [p.isl + p.osl / 2] * p.concurrency}
    result = json.loads(model.step(public._plan(p, "unified"), json.dumps(inputs)))
    if not result["feasible"] or len(result["stage_times"]) != 1:
        raise ValueError(f"expected one feasible stage for {p.id}")
    return result


def save(path, document):
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")


def measurements(probe, points, out):
    hardware = yaml.safe_load(MACHINE_FILE.read_text(encoding="utf-8"))
    peak = hardware["device"]["compute"]["peak_flops_per_s"]["fp16"]
    if float(peak) != float(f"{dense_peak(probe):.3g}"):
        raise ValueError("dense peak differs from the measured three-significant-digit rate")
    doc = {"machine": MACHINE, "environment": ENVIRONMENT, "bandwidth": read_samples(probe)}
    reads = out / "bandwidth.yaml"
    save(reads, doc)
    calibration = out / "bandwidth.calib.yaml"
    calibration.write_text(_core.calibrate_fit(str(reads)), encoding="utf-8")
    model = _core.CostModel(str(CONFIG), str(MACHINE_FILE), "{}", str(calibration))
    doc["steps"] = [
        {
            "batch": p.concurrency,
            "seconds": p.value,
            "predicted_device_seconds": step(model, p)["stage_times"][0],
        }
        for p in points
    ]
    save(out / "measurements.yaml", doc)


def report(points, groups, calibration):
    base = _core.CostModel(str(CONFIG), str(MACHINE_FILE), "{}", None)
    fitted = _core.CostModel(str(CONFIG), str(MACHINE_FILE), "{}", str(calibration))
    print("Batch Prompt    TPOT      MAD     Base   Fitted     Error   (ms)")
    for p in points:
        times = groups[p.concurrency, p.isl]
        mad = stats.median(abs(t - p.value) for t in times)
        nominal = step(base, p)["cycle"]
        estimate = step(fitted, p)["cycle"]
        print(
            f"{p.concurrency:5} {p.isl:6} {p.value * 1e3:8.3f} {mad * 1e3:8.3f}"
            f" {nominal * 1e3:8.3f} {estimate * 1e3:8.3f} {estimate / p.value - 1:+9.2%}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=GRID)
    parser.add_argument("out", type=Path)
    parser.add_argument("--raw", type=Path, default=HERE)
    parser.add_argument("--url", help="permanent link to the raw split CSV")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    csv_path = args.raw / f"{args.split}.csv"
    groups = observations(csv_path, args.split)
    source = args.url or (f"{RAW}/{csv_path.name}" if args.raw == HERE else csv_path.name)
    corpus = args.out / f"{args.split}.yaml"
    save(corpus, {"points": [point(args.split, k, v, source) for k, v in groups.items()]})
    points = public.load_corpus(corpus)
    if args.split == "fit":
        probe = json.loads((args.raw / "probe.json").read_text(encoding="ascii"))
        measurements(probe, points, args.out)
    else:
        report(points, groups, args.out / f"{MACHINE}.calib.yaml")


if __name__ == "__main__":
    main()
