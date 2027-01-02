"""CPU-only reconstruction of the precommitted 4090 experiment."""

import argparse
import json
import math
import statistics
import tempfile
from collections import defaultdict
from itertools import chain
from pathlib import Path

import yaml
from capture import REVISION, digest, parse_plan, require
from check_capture import check_trace
from lamport import _core, public

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MACHINE = "rtx4090x4"
MODEL = "qwen3-0.6b-base"
MODEL_FILE = ROOT / "models" / MODEL / "config.json"
DEVICE = ROOT / "machines" / f"{MACHINE}.yaml"
ENV = f"1x RTX 4090, NVIDIA 621.24, llama.cpp {REVISION[:12]} CUDA, BF16 weights/KV, FA"
CAL = "step.calib.yaml"


def blocks(split):
    plan_file = HERE / f"{split}-plan.json"
    plan = parse_plan(json.loads(plan_file.read_bytes()))
    raw = (HERE / f"{split}.jsonl").read_bytes().splitlines()
    meta, *rows = map(json.loads, raw)
    require(meta["plan_sha256"] == digest(plan_file), "changed plan")
    check_trace(meta, rows, plan)
    require(plan["steps"] == 64 and plan["repeats"] == 7, "wrong sampling scheme")
    result = defaultdict(list)
    for row in rows:
        key = row["context"], row["batch"]
        result[key].append(row["elapsed_ns"] / row["steps"] / 1e9)
    return dict(sorted(result.items()))


def encode(data):
    return yaml.safe_dump(data, sort_keys=False, width=120).encode()


def corpus(samples, split, revision):
    url = f"https://github.com/zhaoziting733-bot/lamport/blob/{revision}"
    points = []
    for (length, batch), times in samples.items():
        points.append(
            {
                "id": f"ada-{split}-i{length}-b{batch}",
                "source": {
                    "url": f"{url}/experiments/rtx4090_context/{split}.jsonl",
                    "kind": "open-benchmark",
                    "date": "2026-12-29",
                    "evidence": "raw-file",
                },
                "engine": "llama.cpp",
                "engine_version": REVISION,
                "model": MODEL,
                "machine": MACHINE,
                "tp": 1,
                "weight_format": "bf16",
                "kv_format": "bf16",
                "single_batch": True,
                "concurrency": batch,
                "isl": length,
                "osl": 64,
                "metric": "tpot",
                "statistic": "median",
                "value": statistics.median(times),
                "unit": "s",
            }
        )
    return encode({"points": points})


def stage(point, calibration=None):
    """Use the scorer's static-batch midpoint. Keep host and device time separate."""
    cm = _core.CostModel(str(MODEL_FILE), str(DEVICE), "{}", calibration)
    contexts = [point.isl + point.osl / 2] * point.concurrency
    out = json.loads(cm.step(public._plan(point, "gddr"), json.dumps({"contexts": contexts})))
    require(out["feasible"] and len(out["stage_times"]) == 1, point.id)
    gpu = out["stage_times"][0]
    require(math.isclose(out["cycle"], gpu + out["t_cpu"]), "unexpected cycle")
    return gpu, out["cycle"]


def measurements():
    """This path needs only the training trace and plan."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fit.yaml"
        path.write_bytes(corpus(blocks("fit"), "fit", "HEAD"))
        rows = [
            {"batch": p.concurrency, "seconds": p.value, "predicted_device_seconds": stage(p)[0]}
            for p in public.load_corpus(path)
        ]
    require(len(rows) == 12, "wrong fit grid")
    return encode({"machine": MACHINE, "environment": ENV, "steps": rows})


def verify_fit():
    path = HERE / "measurements.yaml"
    require(measurements() == path.read_bytes(), "measurement mismatch")
    require(_core.calibrate_fit(str(path)).encode() == (HERE / CAL).read_bytes(), "fit mismatch")


TRACE_REV = "13e4d1ccc7ce1f2dc10ea3fdb16adb9b324089d4"
FIT_SHA = "9ac61969a29706bee42507fbcb14dcbf4a99a6423b489a4c066dda132881e236"


def check_split(train, test):
    for axis in (0, 1):
        require({key[axis] for key in train}.isdisjoint(key[axis] for key in test), "split leak")
    require(len(test) == 8 and len(train) == 12, "incomplete grid")


def report():
    require(digest(HERE / CAL) == FIT_SHA, "calibration changed after freeze")
    test = blocks("heldout")
    check_split(blocks("fit"), test)
    heldout = HERE / "heldout.yaml"
    require(corpus(test, "heldout", TRACE_REV) == heldout.read_bytes(), "held-out point mismatch")
    print("ISL  B    observed ms [min, max]     default    fitted    signed error")
    errors = defaultdict(list)
    for p in public.load_corpus(heldout):
        values = test[p.isl, p.concurrency]
        default = stage(p)[1]
        prediction = stage(p, str(HERE / CAL))[1]
        delta = prediction / p.value - 1
        print(
            f"{p.isl:4d} {p.concurrency:2d}   {1e3 * p.value:6.3f} "
            f"[{1e3 * min(values):6.3f}, {1e3 * max(values):6.3f}]"
            f"    {1e3 * default:6.3f}    {1e3 * prediction:6.3f}    {delta:+7.2%}"
        )
        errors[p.isl].append(delta)
    for name, group in [*errors.items(), ("all", list(chain.from_iterable(errors.values())))]:
        print(
            f"{name}: median signed {statistics.median(group):+.2%}, "
            f"median absolute {statistics.median(map(abs, group)):.2%}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, help="write only the training inputs")
    args = parser.parse_args()
    if args.measurements:
        with args.measurements.open("xb") as dest:
            dest.write(measurements())
    else:
        verify_fit()
        print("Step fit reproduced byte for byte.")
        report()
