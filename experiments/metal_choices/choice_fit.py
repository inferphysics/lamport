"""Independent training pass. Only the public fit needs a one-tier LPDDR selector."""

import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median
from unittest.mock import patch

from choice_engine import evidence, server, snapshot, validate
from choices_design import (
    ARRIVALS,
    CAL,
    CALIBRATION,
    CAP,
    CHECK,
    CONFIG,
    HERE,
    LAUNCH,
    MACHINE,
    MACHINE_FILE,
    MODEL,
    C,
    plan_args,
    read,
    save,
    stage_model,
)
from lamport import bench, machine, public, serve


def collect():
    stage_model(Path.cwd())
    subprocess.run([*plan_args(C), "-o", "dry.json"], check=True)
    default = bench.baseline_launch(serve.load("dry.vllm.json"))
    run = {"before": snapshot(), "cells": []}
    with server(default, "training.log") as url:
        for i, (clients, length) in enumerate(CAL):
            print(f"training cell {i} / C={clients}, ISL={length}", flush=True)
            requests = [bench.Request(length, 48)] * (24 + clients)
            result = bench.measure([url], MODEL, requests, clients, seed=11020 + i, timeout=90)
            run["cells"].append(result)
    run.update(after=snapshot(), server=evidence("training.log"))
    save("training.json", run)
    validate(run["server"], "D", sum(24 + clients for clients, _ in CAL))


# #430's helper checks 3.12 reductions exactly and accounts for older sum() algorithms.
sums = runpy.run_path(str(ARRIVALS / "replay_sums.py"))


def check_cell(cell, seed, clients, length, output, count):
    assert cell["schema"] == "bench-result-v1" and cell["model"] == MODEL
    assert cell["seed"] == seed and cell["concurrency"] == cell["warmup"] == clients
    rows = [bench.Record(**row) for row in cell["records"]]
    assert len(rows) == count
    for row in rows:
        assert (
            row.ok and row.prompt_tokens == length and row.generated == row.output_tokens == output
        )
        assert 0 <= row.start_s <= row.first_s < row.end_s
    sums["summary_matches"](cell["summary"], rows)


def make_corpus(data, commit):
    # Fresh collections use a relative reference, never the original submitter's URL.
    url = "training.json"
    if commit is not None:
        assert re.fullmatch("[a-f0-9]{40}", commit)
        assert data == read(HERE / "training.json")
        url = f"https://github.com/yonabeya/lamport/blob/{commit}/experiments/metal_choices/training.json"
    validate(data["server"], "D", sum(24 + c for c, _ in CAL))
    source = {
        "url": url,
        "kind": "open-benchmark",
        "date": data["before"]["utc"][:10],
        "evidence": "raw-file",
    }
    points = []
    for i, ((clients, length), cell) in enumerate(zip(CAL, data["cells"], strict=True)):
        check_cell(cell, 11020 + i, clients, length, 48, 24)
        points.append(
            {
                "id": f"metal-{i:02d}",
                "engine": "vllm",
                "engine_version": "0.35.0 + Metal 0.35.0",
                "source": source,
                "model": CONFIG,
                "machine": MACHINE,
                "tp": 1,
                "metric": "tpot",
                "statistic": "mean",
                "unit": "s",
                "value": cell["summary"]["tpot_s"]["mean"],
                "concurrency": clients,
                "isl": length,
                "osl": 48,
            }
        )
    return {"points": points}


def unified(spec):
    # Same narrow adapter as #285 and #430. No HBM or alternate memory path exists here.
    (tier,) = spec["device"]["tiers"]
    assert spec["name"] == MACHINE and tier["kind"] == "lpddr"
    assert "weights" in tier["uses"] and tier["name"] == "unified"
    return tier


def refit(root):
    points = public.load_corpus(root / "corpus.json")
    train = [p for p in points if p.concurrency not in CHECK]
    controls = [p for p in points if p.concurrency in CHECK]
    assert len(train) == 8 and len(controls) == 4
    spec = machine.load(root / MACHINE_FILE).data
    with patch.object(public, "_fast_tier", unified):
        fit = public.fit_points(root, MACHINE, train, ("c0",), engine="vllm")
        doc = public.to_calibration(fit, spec)
        space = public.space(spec, ("c0",), engine="vllm")
    (est,) = fit.estimates
    predictor = public.Predictor(root, spec, space)
    fitted = space.start.copy()
    fitted[0] = est.value
    check = {}
    for k, params in (("unfitted", space.start), ("fitted", fitted)):
        err = {p.id: predictor.predict(p, params) / p.value - 1 for p in controls}
        check[k] = {"relative_errors": err, "median_abs": median(map(abs, err.values()))}
    return {k: v for k, v in doc.items() if v is not None}, check


def verify_launches(root):
    d = read(root / LAUNCH["D"])
    assert d == bench.baseline_launch(read(root / LAUNCH["R"]))
    for arm, filename in LAUNCH.items():
        obj = serve.load(root / filename)
        assert obj["realisable"] and not (obj["unrealised"] or obj["approximations"] or obj["env"])
        assert obj["replicas"] == obj["devices_per_replica"] == 1 and obj["engine"] == "vllm"
        limit = [] if arm == "D" else ["--max-num-seqs", str(CAP[arm])]
        assert obj["args"] == [
            "--tensor-parallel-size",
            "1",
            *limit,
            "--max-model-len",
            "2048",
            "--dtype",
            "bfloat16",
            "--kv-cache-dtype",
            "bfloat16",
        ]


def freeze(commit):
    stage_model(Path.cwd())
    save("corpus.json", make_corpus(read("training.json"), commit), pretty=True)
    calibration, checks = refit(Path.cwd())
    save(CALIBRATION, calibration, pretty=True)
    save("heldout.json", checks, pretty=True)
    for arm in ("R", "S"):
        output = LAUNCH[arm].replace(".vllm.json", ".json")
        subprocess.run([*plan_args(CAP[arm]), "--calibration", "public", "-o", output], check=True)
    save(LAUNCH["D"], bench.baseline_launch(read(LAUNCH["R"])), pretty=True)
    verify_launches(Path.cwd())
    python = Path(shutil.which("vllm")).with_name("python")
    subprocess.run([python, HERE / "choice_engine.py"], check=True)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    elif sys.argv[1] == "freeze":
        freeze(sys.argv[2] if len(sys.argv) > 2 else None)
    else:
        raise SystemExit("Use collect or freeze [archived-training-commit]")
