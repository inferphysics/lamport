"""Replay the frozen Qwen3 protocol on CPU. Only 'evaluate' opens the unseen grids.

Times are seconds per decode step. Signed error is predicted / measured - 1.
MAD is the median absolute deviation of wall timings from their median.
Each configuration gets one vote, regardless of batch size or prompt length.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import plan
import yaml
from lamport import _core, machine, public
from plan import GRID, HERE, MODEL, ROOT, RUNS, STEPS, digest

# Use the scorer's actual calibration loader for every point, including cross-validation.
sys.path.insert(0, str(ROOT))
from experiments.hackathon.score import _FilePredictor

# The capture ID and script hashes predate the single-device naming request on #390.
NAME = plan.NAME + "-1"
MACHINE = ROOT / "machines" / f"{NAME}.yaml"
CALIB = NAME + ".calib.yaml"
SOURCE = "https://github.com/luxujing0/lamport/blob/hackathon-2-rtx5060-decode/experiments/rtx5060_decode"
ENV = "Windows x64, NVIDIA 621.24, PyTorch 2.15.0+cu132, Transformers 5.27.0, BF16, CUDA graph"
X = np.zeros(0)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def frozen_files():
    """Preserve the capture manifest's key while reading the published filenames."""
    return {
        key: digest(HERE / (CALIB if key == plan.NAME + ".calib.yaml" else key))
        for key in plan.FROZEN
    } | {
        "machine": digest(MACHINE),
        "model_config": digest(ROOT / "models" / MODEL / "config.json"),
    }


def metadata(block, split, index, seal):
    expected = dict(
        process=index,
        split=split,
        seal=seal,
        scripts=plan.fingerprints(),
        machine=plan.NAME,
        gpu=plan.CARD,
        model=MODEL,
        revision=plan.REV,
        weights=plan.WEIGHTS,
        parameters=596_049_920,
        python="3.13.14",
        torch="2.15.0+cu132",
        transformers="5.27.0",
        cuda="13.2",
    )
    for key, value in expected.items():
        require(
            key in block and type(block[key]) is type(value) and block[key] == value,
            f"{split}/{index}: wrong {key}",
        )


def check_probes():
    check = read(HERE / "check.json")
    metadata(check, "check", 0, None)
    for row, (b, n) in zip(check["measurements"], plan.CHECKS, strict=True):
        require(
            (row["batch"], row["prompt"], row["first_agree"]) == (b, n, b),
            "off-grid first tokens disagree",
        )
        require(re.fullmatch("[0-9a-f]{64}", row["greedy_sha256"]), "missing probe digest")
    return datetime.fromisoformat(check["started"])


def observations(raw, split, after, seal=None):
    """Keep every process in index order. Reject omissions, substitutions and repeats."""
    require(raw["split"] == split and len(raw["blocks"]) == RUNS, f"{split}: expected seven blocks")
    groups = {shape: [] for shape in product(*GRID[split])}
    seen = set()
    for i, block in enumerate(raw["blocks"]):
        metadata(block, split, i, seal)
        start = datetime.fromisoformat(block["started"])
        require(start > after, f"{split}/{i}: early or overlapping capture")
        after = start
        for row, (b, n) in zip(block["measurements"], plan.order(split, i), strict=True):
            where = f"{split}/{i} batch {b} prompt {n}"
            require(
                (row["batch"], row["prompt"], row["seed"]) == (b, n, plan.seed(b, n, i)),
                f"{where}: unexpected order or seed",
            )
            end = datetime.fromisoformat(row["end"])
            require(end > after, f"{where}: non-monotone clock")
            after = end
            for key in ("input_sha256", "greedy_sha256"):
                require(re.fullmatch("[0-9a-f]{64}", row[key]), f"{where}: invalid {key}")
            require(row["input_sha256"] not in seen, f"{where}: repeated prompt")
            seen.add(row["input_sha256"])
            for status in (row["before"], row["after"]):
                require(
                    status["ac"] == "AC" and status["driver"] == "621.24",
                    f"{where}: wrong power source or driver",
                )
                for field in (
                    "temperature.gpu",
                    "clocks.current.graphics",
                    "clocks.current.memory",
                    "power.draw",
                ):
                    require(0 < status[field] < math.inf, f"{where}: invalid {field}")
            require(row["before"]["temperature.gpu"] <= 68, f"{where}: warm start")
            kv = plan.kv_bytes(b, n)
            require(
                row["kv_bytes"] == kv
                and row["free_bytes"] >= kv + 384 * 2**20
                and row["peak_bytes"] >= kv + 2 * block["parameters"],
                f"{where}: inconsistent memory",
            )
            require(
                type(row["elapsed_ns"]) is int
                and row["elapsed_ns"] > 0
                and type(row["cuda_ms"]) is float
                and 0 < row["cuda_ms"] < math.inf,
                f"{where}: invalid timing",
            )
            groups[b, n].append(row)
    return groups, after


def timings(rows, omit=None):
    require(len(rows) == RUNS and (omit is None or omit in range(RUNS)), "wrong process set")
    selected = [r for i, r in enumerate(rows) if i != omit]
    wall = [r["elapsed_ns"] / (STEPS * 1e9) for r in selected]
    center = median(wall)
    return dict(
        wall_s=center,
        mad_s=median(abs(x - center) for x in wall),
        cuda_s=median(r["cuda_ms"] / (STEPS * 1000) for r in selected),
    )


def corpus(split, groups, out, omit=None):
    points = []
    for (b, n), rows in groups.items():
        points.append(
            dict(
                id=f"5060lap-{split}-b{b}-n{n}",
                source=dict(
                    url=f"{SOURCE}/{split}.json",
                    kind="open-benchmark",
                    date=rows[-1]["end"][:10],
                    evidence="raw-file",
                ),
                engine="pytorch",
                engine_version="2.15.0+cu132",
                model=MODEL,
                machine=NAME,
                tp=1,
                weight_format="bf16",
                kv_format="bf16",
                single_batch=True,
                concurrency=b,
                isl=n,
                osl=STEPS + 1,
                metric="tpot",
                statistic="median",
                value=timings(rows, omit)["wall_s"],
                unit="s",
            )
        )
    path = out / f"{split}.yaml"
    save_yaml(path, {"points": points})
    return public.load_corpus(path)


def save_yaml(path, data):
    path.write_bytes(yaml.safe_dump(data, sort_keys=False, width=180).encode())


def predictor(calib=None):
    return _FilePredictor(machine.load(MACHINE).data, calib, NAME)


def kit(points):
    unc = predictor()
    cm = unc._cm(MODEL, X)
    steps = []
    for p in points:
        require(
            p.id == f"5060lap-fit-b{p.concurrency}-n{p.isl}"
            and p.concurrency in GRID["fit"][0]
            and p.isl in GRID["fit"][1],
            f"{p.id}: outside the fit grid",
        )
        state = json.dumps({"contexts": [p.isl + p.osl / 2] * p.concurrency})
        step = json.loads(cm.step(public._plan(p, unc.sp.tier), state))
        require(step["feasible"] and len(step["stage_times"]) == 1, f"{p.id}: infeasible")
        device = step["stage_times"][0]
        require(
            math.isclose(device + step["t_cpu"], unc.predict(p, X)),
            f"{p.id}: unexpected overlap or scorer mismatch",
        )
        steps.append(dict(batch=p.concurrency, seconds=p.value, predicted_device_seconds=device))
    return dict(machine=NAME, environment=ENV, steps=steps)


def fit(points, out):
    path, calib = out / "measurements.yaml", out / CALIB
    save_yaml(path, kit(points))
    calib.write_bytes(_core.calibrate_fit(str(path)).encode())
    return calib


def coefficients(calib):
    doc = json.loads(_core.load_calibration(str(calib))[0])
    return {key: doc[key]["value"] for key in ("c0_s", "c1_s")}


def errors(points, groups, calib, omit=None):
    unc, cal = predictor(), predictor(calib)
    rows = []
    for p in points:
        row = dict(
            id=p.id,
            batch=p.concurrency,
            prompt=p.isl,
            **timings(groups[p.concurrency, p.isl], omit),
        )
        require(row["wall_s"] == p.value, f"{p.id}: corpus disagrees with raw measurements")
        try:
            base, fitted = unc.predict(p, X), cal.predict(p, X)
        except ValueError as exc:
            row["skipped"] = str(exc)
        else:
            row.update(
                base_s=base,
                fitted_s=fitted,
                residual_s=p.value - fitted,
                base_error=base / p.value - 1,
                error=fitted / p.value - 1,
            )
        rows.append(row)
    return rows


def summary(rows):
    used = [r for r in rows if "skipped" not in r]
    require(used, f"No feasible points: {rows}")
    absolute = [abs(r["error"]) for r in used]
    return dict(
        count=len(used),
        skipped=[r["id"] for r in rows if "skipped" in r],
        uncalibrated=median(abs(r["base_error"]) for r in used),
        median_abs=median(absolute),
        max_abs=max(absolute),
    )


def fit_report(groups, out, tmp):
    points = corpus("fit", groups, tmp)
    calib = fit(points, out)
    rows = errors(points, groups, calib)
    folds = []
    for length in GRID["fit"][1]:
        train = [p for p in points if p.isl != length]
        test = [p for p in points if p.isl == length]
        fold = fit(train, tmp)
        result = errors(test, groups, fold)
        folds.append(dict(prompt=length, **coefficients(fold), **summary(result), points=result))
    return dict(**coefficients(calib), **summary(rows), points=rows, leave_prompt_out=folds)


def verify(groups, last_fit, tmp):
    seal = read(HERE / "freeze.json")
    require(seal["files"] == frozen_files(), "frozen bytes changed")
    frozen = datetime.fromisoformat(seal["utc"])
    require(frozen > last_fit, "freeze must follow fitting measurements")
    # Strict hashes above cover the original bytes. Compare replayed times numerically
    # so that the last floating-point bit on another platform need not match.
    original = yaml.safe_load((HERE / "measurements.yaml").read_text(encoding="utf8"))
    points = corpus("fit", groups, tmp)
    rebuilt = fit(points, tmp)
    fresh = yaml.safe_load((tmp / "measurements.yaml").read_text(encoding="utf8"))
    for a, b in zip(original["steps"], fresh["steps"], strict=True):
        require(
            math.isclose(
                a["predicted_device_seconds"], b["predicted_device_seconds"], rel_tol=1e-11
            ),
            "device prediction changed",
        )
        b["predicted_device_seconds"] = a["predicted_device_seconds"]
    require(original == fresh, "fit kit does not reproduce")
    actual = yaml.safe_load((HERE / CALIB).read_text(encoding="utf8"))
    expected = yaml.safe_load(_core.calibrate_fit(str(HERE / "measurements.yaml")))
    fitted, published = coefficients(rebuilt), coefficients(HERE / CALIB)
    for key in ("c0_s", "c1_s"):
        for field in ("value", "lo", "hi"):
            a, b = actual[key].pop(field), expected[key].pop(field)
            require(math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-14), f"{key}.{field} changed")
        require(
            math.isclose(fitted[key], published[key], rel_tol=1e-11, abs_tol=1e-14),
            f"recomputed {key} differs",
        )
    require(actual == expected, "calibration provenance or fields changed")
    return frozen


def evaluate(groups, frozen, out, tmp):
    seal = digest(HERE / "freeze.json")
    tests = {}
    for split in ("heldout", "boundary"):
        tests[split], _ = observations(read(HERE / f"{split}.json"), split, frozen, seal)
    inputs = [
        r["input_sha256"]
        for grid in (groups, *tests.values())
        for rows in grid.values()
        for r in rows
    ]
    require(len(inputs) == len(set(inputs)), "repeated prompt across splits")
    results = {}
    sensitivity = []
    for omit in [None, *range(RUNS)]:
        calib = HERE / CALIB if omit is None else fit(corpus("fit", groups, tmp, omit), tmp)
        subsets = {}
        for split, raw in tests.items():
            points = corpus(split, raw, out if omit is None else tmp, omit)
            subsets[split] = errors(points, raw, calib, omit)
        subsets["combined"] = subsets["heldout"] + subsets["boundary"]
        summaries = {key: summary(rows) for key, rows in subsets.items()}
        if omit is None:
            results = dict(**summaries, points=subsets["combined"])
        else:
            sensitivity.append(dict(omit=omit, **coefficients(calib), **summaries))
    ranges = {}
    for key in ("heldout", "boundary", "combined"):
        medians = [r[key]["median_abs"] for r in sensitivity]
        ranges[key] = [min(medians), max(medians)]
    return dict(**results, omit_one=sensitivity, median_abs_range=ranges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fit", "verify", "evaluate"])
    parser.add_argument("out", nargs="?", type=Path)
    args = parser.parse_args()
    if args.action != "verify":
        if args.out is None or args.out.resolve() == HERE:
            parser.error("use a separate output directory")
        args.out.mkdir(parents=True, exist_ok=True)
    groups, last_fit = observations(read(HERE / "fit.json"), "fit", check_probes())
    with TemporaryDirectory() as temporary:
        tmp = Path(temporary)
        if args.action == "fit":
            report = fit_report(groups, args.out, tmp)
            name = "fit-report.json"
            print("fit", summary(report["points"]), coefficients(args.out / CALIB))
            for fold in report["leave_prompt_out"]:
                print("withheld prompt", fold["prompt"], summary(fold["points"]))
        else:
            frozen = verify(groups, last_fit, tmp)
            print("Verified raw fit, kit, calibration and freeze at", frozen.isoformat())
            if args.action == "verify":
                return
            report = evaluate(groups, frozen, args.out, tmp)
            name = "evaluation.json"
            for split in ("heldout", "boundary", "combined"):
                print(split, report[split], "omit-one range", report["median_abs_range"][split])
        (args.out / name).write_bytes(
            (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
        )


if __name__ == "__main__":
    main()
