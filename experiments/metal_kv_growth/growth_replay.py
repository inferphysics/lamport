"""Rebuild the training kit or the held-out corpus from raw blocks. No Metal needed."""

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from growth_design import (
    ARRIVALS,
    BLOCKS,
    CONFIG,
    HERE,
    MACHINE,
    MACHINE_FILE,
    STEPS,
    STRIDE,
    SUITE,
    fingerprint,
    inputs,
    live,
    order,
    pairs,
    read,
    save,
)
from growth_device import build
from lamport import _core, machine, public

ROOT = HERE.parents[1]
MACHINE_PATH = ROOT / MACHINE_FILE
CALIB = f"{MACHINE}.calib.yaml"
sys.path.insert(0, str(SUITE))
sys.path.insert(0, str(ROOT))


def validate(row, key, block):
    b, t, arm = key
    assert (row["batch"], row["boundary"], row["arm"]) == key
    assert row["live"] == live(t, arm)
    assert row["capacity"] == [t, t + STRIDE * (arm == "R"), t + STRIDE * (arm != "W")]
    assert row["prompt_sha256"] == fingerprint(inputs(block, b, t, arm))
    assert re.fullmatch("[0-9a-f]{64}", row["tokens_sha256"])
    assert len(row["ns"]) == STEPS and all(type(n) is int and n > 0 for n in row["ns"])


def load(raw, split):
    """Check all rows including the unscored controls before reducing a split."""
    weights = next(
        p["Sha256"] for p in read(ARRIVALS / "checkpoint.json") if p["Path"] == "model.safetensors"
    )
    probe = read(raw / "device/device-2.json")
    previous = (
        probe["end"]
        if split == "fit"
        else read(raw / "fit" / f"block-{BLOCKS - 1:02d}.json")["end"]
    )
    last = datetime.fromisoformat(previous)
    host = None
    samples = defaultdict(list)
    paths = [raw / split / f"block-{i:02d}.json" for i in range(BLOCKS)]
    assert sorted((raw / split).glob("*.json")) == paths
    for i, path in enumerate(paths):
        data = read(path)
        assert (data["split"], data["block"], data["model_sha256"]) == (split, i, weights)
        host = host or data["host"]
        assert host == data["host"]
        assert all(host[k] == probe["host"][k] for k in ("gpu", "mlx", "os"))
        assert host["mlx"] == "0.32.5" and host["mlx-lm"] == "0.32.3.dev12+g4cfc64784"
        start, window, end = (
            datetime.fromisoformat(data[k]) for k in ("start", "measuring", "end")
        )
        assert last <= start <= window < end
        last = end
        assert 0 < data["peak_bytes"] <= probe["host"]["ram"]
        assert 30 <= data["pre"]["free_pct"] <= 100
        for k in ("Swapins", "Swapouts"):
            assert 0 <= data["pre"][k] <= data["post"][k]
        total = 0
        for row, key in zip(data["cells"], order(split, i), strict=True):
            validate(row, key, i)
            samples[key].append(row)
            total += sum(row["ns"])
        assert total * 1e-9 <= (end - window).total_seconds() + 0.001
    return dict(samples), host, last.date().isoformat()


def spec(split, b, t, arm):
    assert arm in ("W", "X") and (b, t) in pairs(split)
    return dict(
        id=f"m5-{split}-b{b}-t{t}-{arm}",
        engine="mlx-lm",
        engine_version="0.32.3.dev12+g4cfc64784",
        model=CONFIG,
        machine=MACHINE,
        weight_format="bf16",
        kv_format="bf16",
        tp=1,
        concurrency=b,
        isl=live(t, arm),
        osl=STEPS,
        metric="tpot",
        statistic="median",
        single_batch=True,
    )


def grid(split):
    return [(b, t, arm) for b, t in pairs(split) for arm in "WX"]


def aggregate(rows, omit=None):
    assert len(rows) == BLOCKS and (omit is None or omit in range(BLOCKS))
    return median(sum(r["ns"]) for i, r in enumerate(rows) if i != omit) / STEPS * 1e-9


def corpus(samples, split, rev, date):
    assert re.fullmatch("[a-f0-9]{40}", rev)
    url = f"https://github.com/yonabeya/lamport/tree/{rev}/experiments/metal_kv_growth/{split}"
    return {
        "points": [
            dict(
                **spec(split, *k),
                source=dict(url=url, kind="open-benchmark", date=date, evidence="raw-file"),
                value=aggregate(samples[k]),
                unit="s",
            )
            for k in grid(split)
        ]
    }


def bandwidth(raw, host):
    from suite import REPEATS, RESTARTS
    from suite import order as cases

    rows = []
    for i in range(RESTARTS):
        obj = read(raw / "device" / f"device-{i}.json")
        for case, times in zip(cases(i), obj["timings"], strict=True):
            if case.group == "read":
                rows.extend(
                    dict(tier="unified", bytes=case.work(), seconds=ns * 1e-9)
                    for ns in times["samples_ns"]
                )
    assert len(rows) == 3 * RESTARTS * REPEATS
    return {
        "machine": MACHINE,
        "environment": (
            f"MLX {host['mlx']}, MLX-LM {host['mlx-lm']}, "
            f"macOS {host['os']} ({obj['host']['build']}), Metal"
        ),
        "bandwidth": rows,
    }


def dump(path, data):
    with path.open("x", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, width=140)


def device_times(raw, host, points):
    return measurement_times(bandwidth(raw, host), points)


def measurement_times(doc, points):
    """Extract the stock model's device term after fitting only the supplied rates."""
    with TemporaryDirectory() as folder:
        bw, cal = (Path(folder) / f for f in ("bw.yaml", "bw.calib.yaml"))
        dump(bw, doc)
        cal.write_text(_core.calibrate_fit(str(bw)), encoding="utf-8")
        model = _core.CostModel(
            str(ROOT / "models" / CONFIG / "config.json"), str(MACHINE_PATH), "{}", str(cal)
        )
        times = []
        for p in points:
            state = {"contexts": [p.isl + p.osl / 2] * p.concurrency, "source_engine": p.engine}
            data = json.loads(model.step(public._plan(p, "unified"), json.dumps(state)))
            assert data["feasible"] and len(data["stage_times"]) == 1
            (device,) = data["stage_times"]
            assert math.isclose(data["cycle"], device + data["t_cpu"])
            times.append(device)
    return doc, times


def kit(doc, points, times):
    return {
        **doc,
        "steps": [
            dict(batch=p.concurrency, seconds=p.value, predicted_device_seconds=t)
            for p, t in zip(points, times, strict=True)
        ],
    }


def predict(calibration, points):
    from experiments.hackathon.score import _FilePredictor

    base = machine.load(MACHINE_PATH).data
    predictor = _FilePredictor(base, calibration, MACHINE)
    return {p.id: predictor.predict(p, np.zeros(0)) for p in points}


def prospective(calibration):
    # Dummy observation values stay NaN in memory. Only configuration enters predict().
    points = [
        public.Point(
            **spec("test", *k), source=public.Source("", "pending", "", ""), value=math.nan
        )
        for k in grid("test")
    ]
    return predict(calibration, points)


def generate(raw, out, split, rev):
    assert build(raw / "device") == yaml.safe_load(MACHINE_PATH.read_text())
    samples, host, date = load(raw, split)
    out.mkdir(parents=True, exist_ok=True)
    path = out / ("fit.yaml" if split == "fit" else "heldout.yaml")
    dump(path, corpus(samples, split, rev, date))
    points = public.load_corpus(path)
    assert len(points) == 12 and len({p.concurrency for p in points}) == (
        2 if split == "fit" else 3
    )
    if split == "fit":
        doc, times = device_times(raw, host, points)
        dump(out / "measurements.yaml", kit(doc, points, times))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "freeze", "test"))
    p.add_argument("--raw", type=Path, default=HERE)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rev", help="commit with the corresponding raw capture")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions for replay.")
    if args.action == "freeze":
        save(args.out / "predictions.json", prospective(args.out / CALIB), pretty=True)
    else:
        if not args.rev:
            p.error("provide the raw data revision")
        generate(args.raw, args.out, args.action, args.rev)


if __name__ == "__main__":
    main()
