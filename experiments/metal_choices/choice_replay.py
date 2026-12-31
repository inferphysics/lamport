"""CPU audit for the M5 Ultra experiment, from the root of a Lamport checkout."""

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import yaml
from choice_analysis import effects, followup, spread, stock, waves
from choice_device import build
from choice_engine import verify_backend
from choice_fit import make_corpus, refit, verify_launches
from choice_waves import where
from choices_design import (
    CALIBRATION,
    CONFIG,
    HERE,
    LAUNCH,
    MACHINE_FILE,
    ORDERS,
    SHAMS,
    SHAPES,
    SUITE,
    plan_args,
    read,
)

TRAINING = "8f796774fba5c370a86c1690d64f67302b117b02"


def equivalent(a, b):
    """Allow final-bit platform noise in floating-point fields, never in IDs or argv."""
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equivalent(a[k], b[k])
    elif isinstance(a, list):
        for i, j in zip(a, b, strict=True):
            equivalent(i, j)
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-14), (a, b)
    else:
        assert a == b, (a, b)


def setup(root):
    sys.path.insert(0, str(SUITE))
    try:
        machine = build(root)
    finally:
        sys.path.pop(0)
    assert machine == yaml.safe_load((root / MACHINE_FILE).read_text())
    training = read(root / "training.json")
    commit = TRAINING if training == read(HERE / "training.json") else None
    assert read(root / "corpus.json") == make_corpus(training, commit)
    verify_launches(root)
    verify_backend(root, read(root / "backend.json"))
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        config = Path("models") / CONFIG / "config.json"
        for base, name in (
            (root, MACHINE_FILE),
            (root, CALIBRATION),
            (root, Path("corpus.json")),
            (HERE.parents[1], config),
        ):
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / name, work / name)
        fitted, checks = refit(work)
        equivalent(read(root / CALIBRATION), fitted)
        equivalent(read(root / "heldout.json"), checks)
        for arm, cap in (("R", 4), ("S", 16)):
            out = LAUNCH[arm].replace(".vllm.json", ".json")
            cmd = [*plan_args(cap), "--calibration", "public", "-o", out]
            subprocess.run(cmd, check=True, cwd=work, stdout=subprocess.DEVNULL)
            for name in (out, LAUNCH[arm]):
                equivalent(read(root / name), read(work / name))
    return checks


def stock_table(root):
    pairs, means = stock(root)
    print("Stock throughput     first   second    R/D (DD is second/first)")
    for p in pairs:
        print(
            f"{p['id']:2} {p['order']:2}              "
            f"{p['first']:7.2f}  {p['second']:7.2f}  {p['ratio']:7.4f}"
        )
    print("Geometric means", {k: round(v, 5) for k, v in means.items()})
    changed = swapouts(root, [f"proof/stock-{i:02d}.json" for i in range(len(pairs))])
    active = [p["ratio"] for p in pairs if p["id"] not in changed and p["order"] != "DD"]
    if active:
        print(
            "Sensitivity, unchanged swap counter only",
            len(active),
            round(math.prod(active) ** (1 / len(active)), 5),
        )
    print(
        "Leave one active pair out",
        [
            round(
                math.prod(r["ratio"] for r in pairs if r["order"] != "DD" and r != d) ** (1 / 7), 5
            )
            for d in pairs
            if d["order"] != "DD"
        ],
    )


def swapouts(root, files):
    changed = {}
    for i, path in enumerate(files):
        info = read(root / path)
        delta = info["after"]["swapouts"] - info["before"]["swapouts"]
        assert delta >= 0
        if delta:
            changed[i] = delta
            print("System swap-out counter change", path, delta)
    return changed


def diagnostics(root):
    data, matches = waves(root)
    print(
        "G4/U4 token fingerprint matches",
        matches,
        "total",
        sum(matches.values()),
        "/",
        len(data) * 64,
    )
    print("Per-block differences in ms, nominal order, including controls at either end")
    print(" #   order   G4 last R-D     G4 last S-R    G4 first R-D    G4 queue R-D    G4 wave R-D")
    for b, order in enumerate(ORDERS):
        d, r, s = (data[b, k]["G4"] for k in "DRS")
        diff = [
            r["last_ms"] - d["last_ms"],
            s["last_ms"] - r["last_ms"],
            r["first_ms"] - d["first_ms"],
            r["queue_ms"] - d["queue_ms"],
            r["wave_ms"] - d["wave_ms"],
        ]
        print(f"{b:2}   {order}", *[f"{v:14.2f}" for v in diff])
    for shape in SHAPES:
        print(shape, "medians of paired differences [3rd, 10th], ms across 12 blocks")
        for key in ("first_ms", "last_ms", "token_ms", "queue_ms"):
            row = []
            for pair in ("DR", "RS", "DS"):
                val, lo, hi = spread(effects(data, shape, key, pair))
                row.append(f"{pair[1]}-{pair[0]} {val:.2f} [{lo:.2f}, {hi:.2f}]")
            print(key, " | ".join(row))
        for label in "DRS":
            group = [
                sample[shape] for (b, k), sample in data.items() if b not in SHAMS and k == label
            ]
            fields = ("first_ms", "last_ms", "queue_ms", "earliest_set_ms", "wave_ms", "span_ms")
            med = [median(g[k] for g in group) for k in fields]
            cache = [sum(g[k] for g in group) for k in ("hits", "queries", "preemptions")]
            print(
                label,
                "medians (first, last, queue, earliest set, wave, span ms)",
                [round(v, 2) for v in med],
                "hits, queries, preemptions",
                cache,
                "worst release ms",
                round(max(g["max_release_ms"] for g in group), 2),
            )
    print("Exploratory paired differences (ms). Positive and negative counts omit ties.")
    contrasts = [followup(data, b) for b in range(len(ORDERS))]
    for name in contrasts[0]:
        values = [x[name] for x in contrasts]
        print(name, "shams", *(round(values[b], 2) for b in sorted(SHAMS)))
        for lo in (1, 5):
            v = values[lo:13]
            print(
                f"   {lo}-12 median {median(v):.2f}",
                "positive",
                sum(x > 0 for x in v),
                "negative",
                sum(x < 0 for x in v),
            )
    units = [(i, label) for i, order in enumerate(ORDERS) for label in order]
    changed = swapouts(root, [where(*unit) for unit in units])
    affected = {units[i][0] for i in changed}
    keep = [b for b in range(1, 13) if b not in affected]
    if keep:
        for pair in ("DR", "RS"):
            diff = effects(data, "G4", "last_ms", pair)
            print(
                "Sensitivity, unchanged blocks",
                len(keep),
                pair,
                round(median(diff[b - 1] for b in keep), 2),
            )
    return data


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run this audit with assertions enabled.")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=HERE)
    ap.add_argument("--until", choices=("plans", "stock", "waves"), default="waves")
    ns = ap.parse_args()
    print("Calibration controls", setup(ns.root))
    if ns.until in ("stock", "waves"):
        stock_table(ns.root)
    if ns.until == "waves":
        diagnostics(ns.root)
