"""Check the published tables against the logs, including all seven sensitivity refits."""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from statistics import linear_regression, median
from tempfile import TemporaryDirectory

import plan
import replay
from lamport import _core
from plan import HERE, RUNS, STEPS
from replay import read, require

HASHES = {
    "freeze": "a85ece3f2b41072b7aa353691ee783e2523595ff310c1416b5d40911627872b0",
    "heldout": "f01666865a5379365970683c759b45b92904883f04e1d4234f7362c94b0ade0d",
    "boundary": "376b66b5437ab8cf97c5d4d99e52a7828c35718c87828d61be9b4a0c32e1cfa7",
}


def compare(saved, fresh, path):
    """Keep discrete metadata exact and allow small numeric differences across builds."""
    require(type(saved) is type(fresh), f"{path}: wrong type")
    if isinstance(saved, dict):
        require(saved.keys() == fresh.keys(), f"{path}: different fields")
        for key, value in saved.items():
            compare(value, fresh[key], f"{path}.{key}")
    elif isinstance(saved, list):
        require(len(saved) == len(fresh), f"{path}: wrong length")
        for i, value in enumerate(saved):
            compare(value, fresh[i], f"{path}[{i}]")
    elif isinstance(saved, float):
        require(math.isclose(saved, fresh, rel_tol=1e-11, abs_tol=1e-14), f"{path}: wrong number")
    else:
        require(saved == fresh, f"{path}: value differs")


def chronological(heldout, boundary):
    end = heldout["blocks"][-1]["measurements"][-1]["end"]
    start = boundary["blocks"][0]["started"]
    require(datetime.fromisoformat(start) > datetime.fromisoformat(end), "overlapping grids")


def rows_by_shape(raw):
    return [
        {(r["batch"], r["prompt"]): r for r in block["measurements"]} for block in raw["blocks"]
    ]


def device_times(measured):
    """Query the uncalibrated Rust step directly, without using any reported predictions."""
    cfg = plan.ROOT / "models" / plan.MODEL / "config.json"
    cm = _core.CostModel(str(cfg), str(replay.MACHINE), "{}", None)
    layout = json.dumps(
        dict(
            tp=1,
            pp=1,
            dp=1,
            expert_parallel=False,
            weight_format="bf16",
            kv_format="bf16",
            act_format="bf16",
            default_placement={"vram": 1.0},
            placement={"kv": {"vram": 1.0}},
        )
    )
    times = {}
    for blocks in measured.values():
        for b, n in blocks[0]:
            state = json.dumps({"contexts": [n + 65 / 2] * b})
            step = json.loads(cm.step(layout, state))
            require(step["feasible"], f"unavailable device time at {b}, {n}")
            (times[b, n],) = step["stage_times"]
    return times


def verify_statistics(fit, evaluation, measured):
    """Recover each fit by OLS and each score from integer nanoseconds, outside replay."""
    times = device_times(measured)
    for omit, report in zip(
        [None, *range(RUNS)], [evaluation, *evaluation["omit_one"]], strict=True
    ):
        require(report.get("omit") == omit, "unexpected omission")
        seconds = {
            key: median(b[key]["elapsed_ns"] for i, b in enumerate(blocks) if i != omit)
            / (STEPS * 1e9)
            for blocks in measured.values()
            for key in blocks[0]
        }
        train = measured["fit"][0]
        line = linear_regression([b for b, _ in train], [seconds[k] - times[k] for k in train])
        params = fit if omit is None else report
        compare(params["c0_s"], line.intercept, "intercept")
        compare(params["c1_s"], line.slope, "slope")
        errors = {}
        for split in ("heldout", "boundary"):
            errors[split] = [
                abs((times[k] + line.intercept + line.slope * k[0]) / seconds[k] - 1)
                for k in measured[split][0]
            ]
        errors["combined"] = errors["heldout"] + errors["boundary"]
        for split, values in errors.items():
            result = report[split]
            require(not result["skipped"] and result["count"] == len(values), "missing points")
            compare(result["median_abs"], median(values), split)
            compare(result["max_abs"], max(values), split)


def paired_excess(block, predictions, batch):
    """First prompt measured, then observed minus predicted length penalty in ms/step."""
    short, long = (batch, 640), (batch, 1024)
    # rows_by_shape preserves the capture order checked in replay.observations.
    first = next(n for b, n in block if b == batch and n in (640, 1024))
    delta = 1000 * (predictions[long] - predictions[short])
    wall = (block[long]["elapsed_ns"] - block[short]["elapsed_ns"]) / (STEPS * 1e6)
    cuda = (block[long]["cuda_ms"] - block[short]["cuda_ms"]) / STEPS
    return first, wall - delta, cuda - delta


def inspect(held, points):
    """Descriptive comparisons after scoring. No selection or adjustment of the fit."""
    rows = [r for block in held for r in block.values()]
    gaps = [(r["elapsed_ns"] / 1000 - r["cuda_ms"] * 1000) / STEPS for r in rows]
    print(f"Wall minus CUDA in us/step, median {median(gaps):.3f}, max {max(gaps):.3f}")
    for phase in ("before", "after"):
        for key in ("temperature.gpu", "clocks.current.graphics", "clocks.current.memory"):
            values = [r[phase][key] for r in rows]
            print(phase, key, min(values), max(values))
    batches, lengths = plan.GRID["heldout"]
    for n in lengths:
        signed = [p["error"] for p in points if p["prompt"] == n]
        print(n, f"median signed {median(signed):+.2%}, overpredicted {sum(x > 0 for x in signed)}")
    predicted = {(p["batch"], p["prompt"]): p["fitted_s"] for p in points}
    base = {(p["batch"], p["prompt"]): p["base_s"] for p in points}
    errors = []
    improved = short_over = 0
    for block in held:
        for key, row in block.items():
            seconds = row["elapsed_ns"] / (STEPS * 1e9)
            error = predicted[key] / seconds - 1
            errors.append(abs(error))
            improved += abs(error) < abs(base[key] / seconds - 1)
            short_over += key[1] == 640 and error > 0
    print(f"Single timings: {improved}/{len(errors)} improved, {short_over} high at 640")
    print(f"Absolute error per timing: median {median(errors):.2%}, max {max(errors):.2%}")
    excess = [paired_excess(block, predicted, b) for block in held for b in batches]
    for prompt in (640, 1024):
        subset = [wall for first, wall, _ in excess if first == prompt]
        print(f"{prompt} first: {len(subset)} pairs, median excess {median(subset):.3f} ms/step")
    cuda = [gpu for _, _, gpu in excess]
    print(f"CUDA: {sum(x > 0 for x in cuda)}/{len(cuda)} positive, min {min(cuda):.3f} ms/step")
    print("Batch, predicted 1024 minus 640 ms, paired median ms, larger pairs")
    for b in batches:
        delta = predicted[b, 1024] - predicted[b, 640]
        pairs = [
            (block[b, 1024]["elapsed_ns"] - block[b, 640]["elapsed_ns"]) / (STEPS * 1e9)
            for block in held
        ]
        print(
            b, f"{1000 * delta:.3f}", f"{1000 * median(pairs):.3f}", sum(x > delta for x in pairs)
        )


def audit(out):
    require(out.resolve() != HERE.resolve(), "replay requires a separate directory")
    for name, sha in HASHES.items():
        require(plan.digest(HERE / f"{name}.json") == sha, f"{name} archive changed")
    raw = {name: read(HERE / f"{name}.json") for name in plan.GRID}
    groups, last = replay.observations(raw["fit"], "fit", replay.check_probes())
    chronological(raw["heldout"], raw["boundary"])
    tmp = out / "scratch"
    tmp.mkdir()
    frozen = replay.verify(groups, last, tmp)
    fit = replay.fit_report(groups, out, tmp)
    results = replay.evaluate(groups, frozen, out, tmp)
    for split in ("heldout", "boundary"):
        name = f"{split}.yaml"
        require((HERE / name).read_bytes() == (out / name).read_bytes(), f"{name} differs")
    compare(read(HERE / "fit-report.json"), fit, "fit-report")
    compare(read(HERE / "evaluation.json"), results, "evaluation")
    measured = {name: rows_by_shape(data) for name, data in raw.items()}
    verify_statistics(fit, results, measured)
    inspect(measured["heldout"], results["points"][: results["heldout"]["count"]])


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        audit(Path(directory))
