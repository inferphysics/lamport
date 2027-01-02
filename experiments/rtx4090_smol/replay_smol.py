"""CPU-only fit and replay. No access to the evaluation file when fitting."""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import tempfile
from pathlib import Path

import smol_design as d
import yaml
from lamport import _core, public

SOURCE = "https://github.com/strongkeep-debug/lamport/blob/smol-decode/experiments/rtx4090_smol"
KIT = "measurements.yaml"


def read(path):
    return json.loads(path.read_bytes())


def save(path, doc):
    path.write_bytes(yaml.safe_dump(doc, sort_keys=False, width=180).encode())


def blocks(path: Path, phase: str, since):
    raw = read(path / f"{phase}.json")
    d.require(len(raw) == d.BLOCKS[phase], f"incomplete {phase}")
    runs = []
    for i, row in enumerate(raw):
        runs.append(d.check_block(row, phase, i))
        before, after = (d.check_sensor(row[k]) for k in ("before", "after"))
        d.require(since is None or before > since, "overlapping or reordered blocks")
        since = after
    return runs, since


def point(phase, c, p, date, seconds):
    return {
        "id": f"smol4090-{phase}-c{c}-p{p}",
        "source": {
            "url": f"{SOURCE}/{phase}.json",
            "kind": "open-benchmark",
            "date": str(date),
            "evidence": "raw-file",
        },
        "engine": "llama.cpp",
        "engine_version": "b13708",
        "model": d.MODEL,
        "machine": d.MACHINE,
        "tp": 1,
        "weight_format": "fp16",
        "kv_format": "fp16",
        "single_batch": True,
        "concurrency": c,
        "isl": p,
        "osl": d.STEPS,
        "metric": "tpot",
        "statistic": "median",
        "value": seconds,
        "unit": "s",
    }


def corpus(tmp, phase, rows, end):
    records = [
        point(phase, c, p, end.date(), st.median(r[c, p] for r in rows)) for c, p in sorted(rows[0])
    ]
    path = tmp / f"{phase}.yaml"
    save(path, {"points": records})
    return records, public.load_corpus(path)


def predict(calibration, p):
    path = None if calibration is None else str(calibration)
    model = _core.CostModel(str(d.CONFIG), str(d.PROFILE), "{}", path)
    payload = json.dumps({"contexts": [p.isl + p.osl / 2] * p.concurrency})
    step = json.loads(model.step(public._plan(p, "gddr"), payload))
    d.require(step["feasible"] and len(step["stage_times"]) == 1, "expected one feasible stage")
    device = step["stage_times"][0]
    d.require(math.isclose(step["cycle"], device + step["t_cpu"]), "unexpected overlap")
    return device, step["cycle"]


def fit(tmp, doc, target):
    save(tmp / KIT, doc)
    target.write_bytes(_core.calibrate_fit(str(tmp / KIT)).encode())
    params = json.loads(_core.load_calibration(str(target))[0])
    d.require(params["machine"] == d.MACHINE, "kit machine")
    d.require(params["tier_read_bytes_per_s"]["gddr"]["n"] == 33, "kit read count")
    if "steps" in doc:
        d.require(params["c0_s"]["n"] == params["c1_s"]["n"] == 9, "kit step count")
    return params


def train(tmp, readings, rows, end):
    _, points = corpus(tmp, "fit", rows, end)
    doc = dict(machine=d.MACHINE, environment=d.ENV, bandwidth=readings)
    base = tmp / "bandwidth.calib.yaml"
    fit(tmp, doc, base)
    doc["steps"] = [
        dict(batch=p.concurrency, seconds=p.value, predicted_device_seconds=predict(base, p)[0])
        for p in points
    ]
    return fit(tmp, doc, tmp / d.CAL)


def freeze(src, tmp):
    _, pilot_end = blocks(src, "pilot", None)
    probe = read(src / "bandwidth.json")
    readings = d.bandwidth(probe)
    d.require(d.check_sensor(probe["before"]) > pilot_end, "check probe order")
    rows, end = blocks(src, "fit", d.check_sensor(probe["after"]))
    params = train(tmp, readings, rows, end)
    names = ("pilot.json", "bandwidth.json", "fit.json")
    paths = [src / n for n in names] + [tmp / KIT, tmp / d.CAL]
    inputs = [
        d.PROFILE,
        d.CONFIG,
        d.PROBE,
        d.HERE / "PROTOCOL.md",
        d.HERE / "smol_design.py",
        d.HERE / "collect_smol.py",
        Path(__file__).resolve(),
    ]
    manifest = {
        "last_fit_utc": end.isoformat(),
        "files": {p.name: d.sha(p) for p in paths},
        "inputs": {p.relative_to(d.ROOT).as_posix(): d.sha(p) for p in inputs},
    }
    (tmp / "freeze.json").write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    )
    return readings, rows, end, params


def deviation(calibration, p):
    return predict(calibration, p)[1] / p.value - 1


def report(calibration, points, runs):
    print("set       C   ISL  median ms   MAD ms  base ms   fit ms   base err  fit err")
    errors = {}
    for p in points:
        c, n = p.concurrency, p.isl
        mad = st.median(abs(r[c, n] - p.value) for r in runs)
        a, b = (predict(path, p)[1] for path in (None, calibration))
        kind = "boundary" if c in d.BOUNDARY else "test"
        es = (a / p.value - 1, b / p.value - 1)
        errors.setdefault(kind, []).append(es)
        print(
            f"{kind:8s} {c:2} {n:5} {p.value * 1000:10.4f} {mad * 1000:8.4f}"
            f" {a * 1000:8.4f} {b * 1000:8.4f} {es[0]:10.3%} {es[1]:9.3%}"
        )
    errors["combined"] = errors["test"] + errors["boundary"]
    for name, group in errors.items():
        for k, series in enumerate(("base", "fit")):
            err = [abs(pair[k]) for pair in group]
            print(
                f"{name:8s} {series}: n={len(err)}, median {st.median(err):.4%}, "
                f"worst {max(err):.4%}"
            )


def leave_one_out(tmp, readings, rows, end, runs, last, points, calibration):
    def score(ps, cal):
        return st.median(abs(deviation(cal, p)) for p in ps if p.concurrency not in d.BOUNDARY)

    for phase, group in (("fit", rows), ("evaluation", runs)):
        medians = []
        for i in range(len(group)):
            rest = group[:i] + group[i + 1 :]
            if phase == "fit":
                train(tmp, readings, rest, end)
                medians.append(score(points, tmp / d.CAL))
            else:
                _, ps = corpus(tmp, phase, rest, last)
                medians.append(score(ps, calibration))
        print(
            f"Drop one {phase} block, eight test points: {min(medians):.4%} to {max(medians):.4%}"
        )


def compare(tmp, src, names, write):
    for name in names:
        wanted = (tmp / name).read_bytes()
        if write:
            with (src / name).open("xb") as f:
                f.write(wanted)
        d.require((src / name).read_bytes() == wanted, f"{name} differs")


def replay(src, tmp, evaluate=False, write=False):
    readings, rows, end, params = freeze(src, tmp)
    compare(tmp, src, [KIT, d.CAL, "freeze.json"], write and not evaluate)
    print(f"Read rate: {params['tier_read_bytes_per_s']['gddr']['value'] / 1e9:.3f} GB/s")
    for k in ("c0_s", "c1_s"):
        raw = params[k]["value"]
        print(f"{k}: fit {raw:.9g}, loaded {max(raw, 0):.9g}")
    if not evaluate:
        return
    runs, last = blocks(src, "evaluation", end)
    records, points = corpus(tmp, "evaluation", runs, last)
    test = [r for r in records if r["concurrency"] not in d.BOUNDARY]
    d.require(len(test) == 8 and len(points) == 12, "wrong split")
    save(tmp / "heldout.yaml", {"points": test})
    save(tmp / "combined.yaml", {"points": records})
    compare(tmp, src, ["heldout.yaml", "combined.yaml"], write)
    report(src / d.CAL, points, runs)
    leave_one_out(tmp, readings, rows, end, runs, last, points, src / d.CAL)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    parser.add_argument("--data", type=Path, default=d.HERE)
    parser.add_argument("--write", action="store_true", help="create new derived files exclusively")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as scratch:
        replay(args.data, Path(scratch), args.phase == "evaluate", args.write)
