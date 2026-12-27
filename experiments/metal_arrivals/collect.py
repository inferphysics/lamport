"""Run from a fresh staging directory with offline.sh. Logs stay local."""

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import clocked
import fit
from design import (
    CAL,
    CLOSED,
    CONFIG,
    EXTRA,
    HERE,
    MACHINE,
    MODEL,
    OUTPUT,
    PAIRS,
    PROMPT,
    C,
    cal_seed,
    clock_seed,
    closed_seed,
    manifest,
    slots,
)
from lamport import bench, serve
from witness import evidence, observe, port, server, utc, validate_log, write

LAUNCH = {"D": "default.vllm.json", "P": "plan.vllm.json"}
PLAN = [
    "lamport",
    "plan",
    "--model",
    f"models/{CONFIG}",
    "--machine",
    f"machines/{MACHINE}.yaml",
    "--devices",
    "1",
    "--concurrency",
    str(C),
    "--context",
    str(PROMPT + OUTPUT),
    "--max-model-len",
    "1024",
    "--engine",
    "vllm",
]


def verify_model():
    for entry in json.loads((HERE / "checkpoint.json").read_text()):
        if entry["Path"] == "LICENSE":
            continue
        source = Path(MODEL) / entry["Path"]
        assert source.stat().st_size == entry["Size"]
        h = hashlib.sha256()
        with source.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        assert h.hexdigest() == entry["Sha256"]


def engine_python():
    return Path(shutil.which("vllm")).with_name("python")


def training():
    verify_model()
    for i in range(3):
        with Path(f"device-{i}.json").open("x") as f:
            subprocess.run([engine_python(), HERE / "device.py", str(i)], stdout=f, check=True)
    Path("machines").mkdir(exist_ok=True)
    with Path(f"machines/{MACHINE}.yaml").open("x") as f:
        subprocess.run([sys.executable, HERE / "device.py"], stdout=f, check=True)
    subprocess.run([*PLAN, "-o", "dry.json"], check=True)
    launch = bench.baseline_launch(serve.load("dry.vllm.json"))
    cells = []
    with observe("training-evidence.json") as run:
        with server(launch, "training.log") as (url, _):
            for i, (c, p) in enumerate(CAL):
                print("training cell", i, flush=True)
                reqs = [bench.Request(p, 48)] * (24 + c)
                cells.append(bench.measure([url], MODEL, reqs, c, seed=cal_seed(i), timeout=90))
        write("training.json", cells)
        run["server"] = evidence("training.log")
        validate_log(run["server"], "D", sum(24 + c for c, _ in CAL))


def freeze(commit):
    fit.create(commit)
    subprocess.run([*PLAN, "--calibration", "public", "-o", "plan.json"], check=True)
    p = serve.load(LAUNCH["P"])
    d = bench.baseline_launch(p)
    assert p == serve.load("dry.vllm.json") | {"provenance": p["provenance"]}
    assert p["realisable"] and not p["approximations"] and not p["unrealised"]
    assert p["args"] == [*d["args"][:2], "--max-num-seqs", str(C), *d["args"][2:]]
    write(LAUNCH["D"], d)
    subprocess.run([engine_python(), HERE / "backend.py"], check=True)
    backend = json.loads(Path("backend.json").read_text())
    assert backend["D"]["max_num_seqs"] == 256 and backend["P"]["max_num_seqs"] == C
    for k in ("D", "P"):
        assert backend[k].pop("argv") == serve.load(LAUNCH[k])["args"]
        del backend[k]["max_num_seqs"]
    assert backend["D"] == backend["P"]


def reversed_slots(raw, comparison=None):
    """Reorder complete arms without touching records or changing the stock comparator."""
    first, second = raw["plan"], raw["baseline"]
    if comparison is None:
        comparison = bench.compare(first, second)
    return {**raw, "baseline": first, "plan": second, "comparison": comparison}


def pair(index):
    order = PAIRS[index]
    out = Path("ab.json" if index == 0 else f"closed/{index:02d}.json")
    out.parent.mkdir(exist_ok=True)
    published = out
    if order == "PD":
        out = out.with_suffix(".raw")
    assert not out.exists() and not published.exists()
    leader = [] if order == "DP" else ["--baseline", LAUNCH[order[0]]]
    args = [
        "lamport",
        "bench",
        "ab",
        LAUNCH[order[1]],
        *leader,
        "--model",
        MODEL,
        "--concurrency",
        str(C),
        "--prompt-tokens",
        str(PROMPT),
        "--output-tokens",
        str(OUTPUT),
        "--requests",
        str(CLOSED),
        "--seed",
        str(closed_seed(index)),
        "--startup-timeout",
        "240",
        "--port",
        str(port()),
        "-o",
        str(out),
        "--",
        *EXTRA,
    ]
    with observe(f"evidence/pair-{index:02d}.json") as run:
        run["argv"] = args
        subprocess.run(args, check=True)
        result = json.loads(out.read_text())
        run["cli_sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
        if order == "PD":
            run["as_run_comparison"] = result["comparison"]
            write(published, reversed_slots(result))
        for name, arm in zip(("baseline", "plan"), order, strict=True):
            run[name] = evidence(f"{out.with_suffix('')}.{name}.0.log")
            validate_log(run[name], arm, C + CLOSED)
            rows = result[name]["records"]
            assert len(rows) == CLOSED and all(row["generated"] == OUTPUT for row in rows)
        assert not result["comparison"]["warnings"]


def cell(block, label):
    pattern_arm = {k: (a, s) for k, a, s in slots(block)}
    arm, pattern = pattern_arm[label]
    name = f"{block:02d}-{label}"
    out = Path(f"clock/{name}.json")
    out.parent.mkdir(exist_ok=True)
    assert not out.exists()
    log = out.with_suffix(".log")
    with observe(f"evidence/clock-{name}.json") as run:
        run.update(arm=arm, pattern=pattern)
        with server(serve.load(LAUNCH[arm]), log) as (url, p):
            run["request_start"] = utc()
            result = clocked.measure(url, p, clock_seed(block), pattern)
            run["request_stop"] = utc()
            write(out, result)
        run["server"] = evidence(log)
        validate_log(run["server"], arm, C + clocked.CLOCK)
        assert "after" in result and all(
            isinstance(row, list)
            and row[2] is not None
            and row[4:] == [PROMPT, OUTPUT, "length", True]
            for row in result["rows"]
        )


def ordered_jobs():
    """A pair is one job, as is a single scheduled server."""
    for index in range(len(PAIRS)):
        yield f"pair-{index:02d}", pair, (index,)
    for block in range(len(manifest()["clock"])):
        for label, _, _ in slots(block):
            yield f"clock-{block:02d}-{label}", cell, (block, label)


def series(start, stop):
    verify_model()
    jobs = list(ordered_jobs())
    assert 0 <= start < stop <= len(jobs)
    for index, (name, function, inputs) in enumerate(jobs):
        if index >= stop:
            return
        evidence_file = Path(f"evidence/{name}.json")
        if index < start:
            assert evidence_file.is_file(), f"missing earlier job {name}"
            continue
        assert not evidence_file.exists(), f"refusing to repeat {name}"
        print(utc(), index, name, "start", flush=True)
        function(*inputs)
        print(utc(), index, name, "done", flush=True)


if __name__ == "__main__":
    assert __debug__, "Run with assertions enabled"
    assert json.loads((HERE / "schedule.json").read_text()) == json.loads(json.dumps(manifest()))
    Path("evidence").mkdir(exist_ok=True)
    action, *args = sys.argv[1:]
    if action == "training":
        training()
    elif action == "freeze":
        freeze(*args)
    elif action == "series":
        series(*map(int, args))
    elif action == "verify":
        verify_model()
    elif action == "pair":
        pair(int(args[0]))
    elif action == "cell":
        cell(int(args[0]), args[1])
    else:
        raise ValueError(action)
