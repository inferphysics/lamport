"""Audit the published run without vLLM, network access or a GPU."""

import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import median

from closed_loop import HERE
from contrasts import effects, forecast, report
from corpus import corpus, load_lines
from design import ORDERS, stock, trials
from direct import verify
from evidence import check_launch, sha
from lamport import bench, public, serve
from server import DEFAULT, EXTRA, PLANNED, check, command
from tables_extra import tables

RAW_VERSION = "37a93d2aa5b6a2e178de69f258cc54f8d93a365f"


def read(file):
    return json.loads((HERE / file).read_text(encoding="utf-8"))


def manifest(path, base, expected):
    actual = set()
    for entry in path.read_text(encoding="utf-8").splitlines():
        digest, name = entry.split("  ")
        check(name in expected and name not in actual, "manifest entries")
        check(sha((base / name).read_bytes()) == digest, f"checksum: {name}")
        actual.add(name)
    check(actual == expected, "incomplete manifest")


def frozen():
    names = {
        "FREEZE.md",
        "PROTOCOL.md",
        "calibrations/public/rtx4090-admission.vllm.calib.yaml",
        "capture.py",
        "checkpoint.sha256",
        "closed_loop.py",
        "contrasts.py",
        "corpus.py",
        "corpus.yaml",
        "delivery.py",
        "design.py",
        "evidence.py",
        "fit.json",
        "gpus.csv",
        "plan.json",
        "plan.vllm.json",
        "predictions.json",
        "server-requirements.txt",
        "server.py",
        "step.json",
        "streaming.py",
        "test_contrasts.py",
        "test_delivery.py",
        "test_design.py",
        "test_streaming.py",
        "topology.txt",
        "training-host.json",
        "training.jsonl",
        "uncalibrated.vllm.json",
        "../../machines/rtx4090-admission.yaml",
    }
    manifest(HERE / "frozen.sha256", HERE, names)
    rows = load_lines(HERE / "training.jsonl")
    check(corpus(rows, RAW_VERSION) == read("corpus.yaml"), "training record mismatch")
    launch = serve.load(HERE / "plan.vllm.json")
    check(launch["args"] == PLANNED == read("uncalibrated.vllm.json")["args"], "launch changed")
    check(bench.baseline_launch(launch)["args"] == DEFAULT, "default changed")
    for item in (launch, bench.baseline_launch(launch)):
        command(item, 9231)
    fit = read("fit.json")
    check(
        public.corpus_sha256(public.load_corpus(HERE / "corpus.yaml")) == fit["data_sha256"],
        "fit data",
    )
    check(fit["points"] == 9 and set(fit["estimates"]) == {"bw"}, "fit shape")
    check(fit["output"] == "calibrations/public/rtx4090-admission.vllm.calib.yaml", "fit file")
    digest = sha((HERE / fit["output"]).read_bytes())
    machine = sha((HERE / "../../machines/rtx4090-admission.yaml").read_bytes())
    for p, ctx in ((launch, 1024), (read("plan.json"), 1024), (read("step.json"), 160)):
        prov = p["provenance"]
        check(
            prov["machine_sha256"] == machine
            and prov["calibration"] == digest
            and prov["workload"] == {"concurrency": 8, "mean_context": ctx},
            "prediction inputs",
        )
    predicted = forecast(read("step.json")["prediction"]["tpot_s"] * 1000)
    check(predicted == read("predictions.json"), "forecasts")
    train = read("training-host.json")
    check(train["returncode"] == 0 and train["kv_tokens"] > 0, "training conditions")
    timeline([train, *rows], train["pre"][0]["utc"])
    return predicted, train["post"]["utc"]


def stamp(t):
    return datetime.fromisoformat(t)


def timeline(rows, previous):
    host, *batches = rows
    check(host["extra"] == EXTRA, "common flags")
    pre = host["pre"]
    check(
        len(pre) == 3
        and all(
            x["free_mib"] >= 17700
            and x["busy_pct"] <= 10
            and x["temp_c"] <= 57
            and x["ram_mib"] >= 9100
            for x in pre
        ),
        "start threshold",
    )
    times = [previous, *[x["utc"] for x in pre], host["ready"]["utc"]]
    for row in batches:
        times.append(row["start"])
        if "finish" in row:
            times.append(row["finish"])
        times.append(row["audit"]["after"]["utc"])
    times.append(host["post"]["utc"])
    check(times == sorted(times, key=stamp), "launch timeline")
    return times[-1]


def canonical(order, arms):
    check(len(arms) == 2 and order in ("DP", "PD", "DD"), "pair")
    (d, dc), (p, pc) = arms[::-1] if order == "PD" else arms
    check(d["seed"] == p["seed"], "different prompts")
    check(
        d["launch"]["args"] == DEFAULT
        and p["launch"]["args"] == (DEFAULT if order == "DD" else PLANNED),
        "reversed results",
    )
    cmp = bench.compare(d, p)
    prompt, output, _, _, _ = stock(1)
    _, info = bench.requests_from(
        0, d["seed"], prompt_tokens=prompt, output_tokens=output, max_model_len=1024
    )
    return (
        {"baseline": d, "plan": p, "comparison": cmp, "requests_from": info},
        effects(dc),
        effects(pc),
    )


def check_pairs(folder, predictions, previous, export=None):
    names = {f"run-{i:02}-{j}.jsonl" for i in range(1, len(ORDERS) + 1) for j in (1, 2)}
    manifest(folder.parent / "observations.sha256", folder, names)
    check({p.name for p in folder.glob("*.jsonl")} == names, "unexpected observations")
    pairs = []
    allrows = []
    missed = []
    for i, order in enumerate(ORDERS, 1):
        raw = [load_lines(folder / f"run-{i:02}-{j}.jsonl") for j in (1, 2)]
        arms = []
        for slot, rows in enumerate(raw, 1):
            previous = timeline(rows, previous)
            timed, cells = check_launch(rows, i, slot)
            arms.append((timed, cells))
            allrows.append((i, slot, order[slot - 1], rows, cells))
            for cell, on, _ in trials(i):
                if cells[cell.label, on]["active"] != cell.n:
                    missed.append((i, slot, cell.label, on))
        result, a, b = canonical(order, arms)
        if i == 1:
            if export is not None:
                with export.open("x", encoding="utf-8") as f:
                    json.dump(result, f, indent=2, allow_nan=False)
                    f.write("\n")
            else:
                check(result == read("ab.json"), "first pair and ab.json differ")
        cmp = result["comparison"]
        m = cmp["metrics"]["output_tok_s"]
        ratio = m["ratio"]
        if cmp["warnings"]:
            print("benchmark warnings", cmp["warnings"])
        pairs.append((order, ratio, a, b))
        lo, hi = m["ci95"]
        print(
            f"{i:2} {order} {m['baseline']:.2f} {m['plan']:.2f} {ratio:.6f} "
            f"[{lo:.6f}, {hi:.6f}] {m['verdict']}"
        )
    print("missed releases", missed)
    report(pairs, predictions)
    audit(allrows)
    tables(pairs, predictions, allrows)
    return pairs, allrows


def audit(allrows):
    # Include all probes, warm-ups and scored requests in engine counts.
    rows = [r for _, _, _, launch, _ in allrows for r in launch[1:]]
    totals = {k: sum(r["audit"]["delta"][k] for r in rows) for k in rows[0]["audit"]["delta"]}
    print("engine counts", totals)
    print("input offered", sum(r["audit"]["input_offered"] for r in rows))
    print("KV capacities", sorted({launch[0]["kv_tokens"] for _, _, _, launch, _ in allrows}))
    print("cached IDs on probes", sum(r["cached"] for *_, cells in allrows for r in cells.values()))
    lags = [v["lag"] for *_, cells in allrows for (k, on), v in cells.items() if on]
    print("trigger lag ms median, p95, max", median(lags), bench.percentile(lags, 95), max(lags))
    for flag in ("D", "P"):
        rows = [r for _, _, arm, launch, _ in allrows if arm == flag for r in launch[1:]]
        for field in ("sm_mhz", "temp_c", "free_mib", "ram_mib", "watts", "busy_pct"):
            vals = [r["audit"]["after"][field] for r in rows]
            print(flag, field, min(vals), median(vals), max(vals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help="create the official result at a fresh path")
    parser.add_argument("--inputs-only", action="store_true", help="check just the frozen inputs")
    opts = parser.parse_args()
    predictions, previous = frozen()
    print("verified frozen inputs")
    if not opts.inputs_only:
        check_pairs(HERE / "observations", predictions, previous, opts.export)
        if opts.export is None:
            print("separate CLI verification")
            print(bench.report(verify(read("direct.json"))))
