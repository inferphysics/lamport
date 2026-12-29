"""CPU-only replay, including independent checks of rates, queue times and evidence."""

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from statistics import geometric_mean, median

import fit
from analysis import assess, balanced, clock_summary, closed_ratio, interaction
from collect import LAUNCH, PLAN, reversed_slots
from design import (
    CAL,
    CLOCK,
    CLOSED,
    CONFIG,
    EXTRA,
    HERE,
    MACHINE,
    MODEL,
    PAIRS,
    SHAMS,
    C,
    blocks,
    closed_seed,
    manifest,
    slots,
)
from lamport import bench, serve
from replay_sums import comparison_matches
from witness import validate_log


def load(file):
    return file.read_text() if file.suffix == ".txt" else json.loads(file.read_text())


def equal(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k, value in a.items():
            equal(value, b[k])
    elif isinstance(a, list):
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-12), (a, b)
    else:
        assert a == b, (a, b)


def witness(file):
    doc = load(file)
    assert datetime.fromisoformat(doc["start"]) < datetime.fromisoformat(doc["stop"])
    assert doc["before"]["ac"] and doc["after"]["ac"]
    assert doc["agx"] and all(t >= 0 and 0 <= u <= 100 for t, u in doc["agx"])
    return doc


def frozen(root):
    import device

    assert json.loads(json.dumps(manifest())) == load(HERE / "schedule.json")
    machine = Path(f"machines/{MACHINE}.yaml")
    assert device.machine_file(root) == (root / machine).read_text()
    raw = load(root / "training.json")
    proof = witness(root / "training-evidence.json")
    validate_log(proof["server"], "D", sum(24 + c for c, _ in CAL))
    corpus = load(root / "corpus.json")
    commit = corpus["points"][0]["source"]["url"].split("/blob/")[1].split("/")[0]
    assert len(commit) == 40
    assert fit.corpus(raw, commit, proof["start"][:10]) == corpus
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        files = (machine, fit.PROFILE, Path("corpus.json"))
        for file in files:
            (work / file).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(root / file, work / file)
        subdir = Path("models") / CONFIG
        (work / subdir).mkdir(parents=True)
        shutil.copyfile(HERE.parent.parent / subdir / "config.json", work / subdir / "config.json")
        profile, checks = fit.fit(work)
        equal(profile, load(work / fit.PROFILE))
        equal({"queue": fit.forecast(raw), "holdout": checks}, load(root / "forecast.json"))
        subprocess.run(
            [*PLAN, "--calibration", "public", "-o", "plan.json"],
            cwd=work,
            stdout=subprocess.PIPE,
            check=True,
        )
        for name in ("plan.json", LAUNCH["P"]):
            equal(load(work / name), load(root / name))
    launches = {k: serve.load(str(root / file)) for k, file in LAUNCH.items()}
    d, p = launches["D"], launches["P"]
    assert bench.baseline_launch(p) == d
    assert p["args"] == [*d["args"][:2], "--max-num-seqs", str(C), *d["args"][2:]]
    cfg = load(root / "backend.json")
    for arm, cap in (("P", 4), ("D", 256)):
        assert cfg[arm].pop("argv") == launches[arm]["args"]
        assert cfg[arm].pop("max_num_seqs") == cap
        assert cfg[arm]["platform"] == "MetalPlatform" and cfg[arm]["model"] == MODEL
    assert cfg["D"] == cfg["P"]
    return launches


def closed(root, launches):
    pairs = []
    for i, order in enumerate(PAIRS):
        file = "ab.json" if i == 0 else f"closed/{i:02d}.json"
        obs = load(root / file)
        side = witness(root / f"evidence/pair-{i:02d}.json")
        published = obs
        if order == "PD":
            obs = reversed_slots(published, side["as_run_comparison"])
            comparison_matches(published["comparison"], published["baseline"], published["plan"])
            assert reversed_slots(obs, published["comparison"]) == published
        raw = (json.dumps(obs, indent=2) + "\n").encode()
        assert hashlib.sha256(raw).hexdigest() == side["cli_sha256"]
        command = side["argv"]
        assert command[:4] == ["lamport", "bench", "ab", LAUNCH[order[1]]]
        assert command[-len(EXTRA) :] == EXTRA
        assert ("--baseline" in command) == (order != "DP")
        for key, arm in zip(("baseline", "plan"), order, strict=True):
            data = obs[key]
            validate_log(side[key], arm, C + CLOSED)
            assert data["launch"] == {k: launches[arm][k] for k in ("args", "env", "replicas")}
            assert data["seed"] == closed_seed(i) and data["model"] == MODEL
            assert data["urls"] == [f"http://127.0.0.1:{side[key]['args']['port']}"]
        x, lo, hi = closed_ratio(obs, order, recorded_on_312=True)
        scored = published["comparison"]["metrics"]["output_tok_s"]
        assert math.isclose(scored["ratio"], x)
        pairs.append(
            {"order": order, "ratio": x, "ci95": [lo, hi], "published_ci95": scored["ci95"]}
        )
    strata = {
        k: geometric_mean(row["ratio"] for row in pairs if row["order"] == k) for k in ("DP", "PD")
    }
    center, lo, hi = balanced([(r["order"], r["ratio"]) for r in pairs])
    return {"pairs": pairs, "by_order": strata, "balanced": center, "ci95": [lo, hi]}


def diagnostic(root):
    rows, shams = [], []
    for k in range(len(blocks())):
        cells = {}
        for label, arm, pattern in slots(k):
            run = f"{k:02d}-{label}"
            meta = witness(root / f"evidence/clock-{run}.json")
            assert meta["arm"] == arm and meta["pattern"] == pattern
            validate_log(meta["server"], arm, C + CLOCK)
            cells[label] = clock_summary(load(root / f"clock/{run}.json"), k, pattern)
        (shams if k in SHAMS else rows).append(cells)
    keys = (
        "ttft_ms",
        "from_send_ms",
        "request_queue_time_ms",
        "request_prefill_time_ms",
        "time_to_first_token_ms",
        "p95_ms",
        "tpot_ms",
        "e2e_ms",
        "good_pct",
    )
    contrasts = {key: [interaction(row, key) for row in rows] for key in keys}
    medians = {
        label: {key: median(row[label][key] for row in rows) for key in keys} for label in "ABCD"
    }
    prediction = load(root / "forecast.json")["queue"]["clock_interaction_s"] * 1000
    q = contrasts["request_queue_time_ms"]
    return {
        "assessment": assess(rows, shams),
        "medians": medians,
        "contrasts": contrasts,
        "queue_median_absolute_error_ms": {
            "gap_order": median(abs(prediction - v) for v in q),
            "invariant": median(map(abs, q)),
        },
        "blocks": rows,
        "shams": shams,
    }


if __name__ == "__main__":
    assert __debug__, "Run with assertions enabled"
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--stage", choices=["freeze", "closed", "all"], default="all")
    options = parser.parse_args()
    path = options.root.resolve()
    settings = frozen(path)
    output = {"freeze": "verified"}
    if options.stage != "freeze":
        output["closed"] = closed(path, settings)
    if options.stage == "all":
        output["clock"] = diagnostic(path)
    print(json.dumps(output, indent=2, allow_nan=False))
