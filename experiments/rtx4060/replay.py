"""Rebuild the kit input first. Read the held-out file only in the second invocation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics as stats
import tempfile
from pathlib import Path

import yaml
from collect import BLOCKS, FIELDS, GRID, STEPS, WARM, check_rows
from lamport import _core, public

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MACHINE, MODEL = "rtx4060-1", "qwen3-0.6b-base"
MACHINE_PATH = ROOT / "machines" / f"{MACHINE}.yaml"
CONFIG = ROOT / "models" / MODEL / "config.json"
ENV = "Windows x64, NVIDIA 610.88, llama.cpp b13368 Vulkan, F16 GGUF, f16 KV, FA on"
RAW_REV = "c3b2a0a3f689c714cbe5ad442ed7ea16ec53d745"
SOURCE = f"https://github.com/a88132100/lamport/blob/{RAW_REV}/experiments/rtx4060"


def observations(split):
    prompts, batches = GRID[split]
    groups = {(pp, pl): [] for pp in prompts for pl in batches}
    with (HERE / f"{split}.csv").open(encoding="ascii", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"{split}: unexpected columns")
        rows = list(reader)
    if len(rows) != BLOCKS * (len(prompts) + 1) * len(batches):
        raise ValueError(f"{split}: wrong number of rows")
    for block in range(1, BLOCKS + 1):
        current = [row for row in rows if int(row["block"]) == block]
        check_rows(current, split, block)
        for row in current:
            pp, pl = int(row["pp"]), int(row["pl"])
            if pp != WARM:
                groups[pp, pl].append(float(row["t_tg"]) / STEPS)
    return groups


def point(split, pp, pl, times):
    return {
        "id": f"4060-{split}-c{pl}-p{pp}",
        "source": {
            "url": f"{SOURCE}/{split}.csv",
            "kind": "open-benchmark",
            "date": "2026-12-17",
            "evidence": "raw-file",
        },
        "engine": "llama.cpp",
        "engine_version": "b13368",
        "model": MODEL,
        "machine": MACHINE,
        "tp": 1,
        "weight_format": "fp16",
        "kv_format": "fp16",
        "single_batch": True,
        "concurrency": pl,
        "isl": pp,
        "osl": STEPS,
        "metric": "tpot",
        "statistic": "median",
        "value": stats.median(times),
        "unit": "s",
    }


def save(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False, width=180), encoding="utf-8")


def predict(calibration, p):
    # Match public.Predictor for a single, homogeneous decode batch. In this
    # one-stage case stage_times[0] excludes the scheduler terms c0 and c1.
    model = _core.CostModel(str(CONFIG), str(MACHINE_PATH), "{}", calibration)
    state = {"contexts": [p.isl + p.osl / 2] * p.concurrency}
    step = json.loads(model.step(public._plan(p, "gddr"), json.dumps(state)))
    if not step["feasible"] or len(step["stage_times"]) != 1:
        raise ValueError(f"{p.id}: expected one feasible resident stage")
    device = step["stage_times"][0]
    if not math.isclose(step["cycle"], device + step["t_cpu"]):
        raise ValueError("unexpected overlap")
    return device, step["cycle"]


def kit(points, tmp):
    probe = json.loads((HERE / "probe.json").read_text(encoding="ascii"))
    doc = {
        "machine": MACHINE,
        "environment": ENV,
        "bandwidth": [
            {"tier": "gddr", "bytes": int(mib) * 1024**2, "seconds": ms / 1000}
            for mib, samples in probe["read_mib_ms"].items()
            for ms in samples
        ],
    }
    bw, calib = tmp / "bw.yaml", tmp / "bw.calib.yaml"
    save(bw, doc)
    calib.write_text(_core.calibrate_fit(str(bw)), encoding="utf-8")
    doc["steps"] = [
        {
            "batch": p.concurrency,
            "seconds": p.value,
            "predicted_device_seconds": predict(str(calib), p)[0],
        }
        for p in points
    ]
    return doc


def report(points, groups, calib):
    print("C  ISL   ms/step  MAD ms    base ms   fit ms   signed error")
    for p in points:
        _, base = predict(None, p)
        _, fitted = predict(str(calib), p)
        mad = stats.median(abs(t - p.value) for t in groups[p.isl, p.concurrency])
        print(
            f"{p.concurrency} {p.isl:4} {1000 * p.value:9.4f} {1000 * mad:7.4f}"
            f" {1000 * base:10.4f} {1000 * fitted:8.4f} {fitted / p.value - 1:+10.2%}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=GRID)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    split = args.split
    args.out.mkdir(exist_ok=True, parents=True)
    calib = args.out / f"{MACHINE}.calib.yaml"
    if split == "heldout" and not calib.is_file():
        parser.error("fit and freeze the calibration first")
    groups = observations(split)
    data = {"points": [point(split, pp, pl, ts) for (pp, pl), ts in groups.items()]}
    with tempfile.TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        corpus = tmp / "fit.yaml" if split == "fit" else args.out / "heldout.yaml"
        save(corpus, data)
        points = public.load_corpus(corpus)
        if split == "fit":
            save(args.out / "measurements.yaml", kit(points, tmp))
        else:
            report(points, groups, calib)


if __name__ == "__main__":
    main()
