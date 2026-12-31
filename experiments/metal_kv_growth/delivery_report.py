"""Report all policies on the same test launches, with one predeclared primary."""

import argparse
import math
import re
from pathlib import Path
from statistics import mean, median

import yaml
from delivery import BATCHES, BLOCKS, POLICIES, WIDTH
from delivery_replay import RAW, corpus, forecasts, read, samples, validate
from lamport import public


def contrast(launch, b):
    """Two adjacent pairs per batch with opposite presentation order."""
    streams = [s for s in launch["streams"] if s["batch"] == b]
    assert len(streams) == 4
    diffs = {}
    for j in (0, 2):
        pair = streams[j : j + 2]
        means = {r["policy"]: mean(ns for _, ns, _ in r["windows"]) / WIDTH / 1e6 for r in pair}
        diffs[pair[0]["policy"]] = means["S"] - means["P"]
    assert set(diffs) == set(POLICIES)
    return diffs["S"], diffs["P"]


def summarize(pairs):
    assert len(pairs) == BLOCKS
    first, second = zip(*pairs, strict=True)
    both = list(map(mean, pairs))
    ranked = sorted(both)
    positive = sum(v > 0 for v in both)
    hit = positive >= 20 and min(median(first), median(second), median(both)) > 0
    return (
        hit,
        positive,
        [median(both), ranked[9], ranked[20], median(first), median(second), min(both), max(both)],
        [median(both[i : i + 5]) for i in range(0, BLOCKS, 5)],
    )


def paired(blocks):
    print("Batch positive med   r10    r21    Sfirst Pfirst min    max | 5-launch medians (ms)")
    passed = 0
    for b in BATCHES["test"]:
        hit, count, stats, segments = summarize([contrast(launch, b) for launch in blocks])
        passed += hit
        print(
            f"{b:5} {count:3}/{BLOCKS}",
            *(f"{v:+.3f}" for v in stats),
            "|",
            *(f"{v:+.3f}" for v in segments),
        )
    print(f"Delivery criterion: {passed}/5 batches, pass={passed >= 4}")


def inspect_means(values, split):
    """Post hoc diagnostic. Include every P window in collection order."""
    print("P observed ms/step, batch mean max-window | means of consecutive five-launch groups")
    for b in BATCHES[split]:
        columns = [series for (batch, _, p), series in values.items() if batch == b and p == "P"]
        by_pair = [mean(pair) / WIDTH / 1e6 for pair in zip(*columns, strict=True)]
        worst = max(map(max, columns)) / WIDTH / 1e6
        print(
            b,
            f"{mean(by_pair):.3f}",
            f"{worst:.3f}",
            "|",
            *(f"{mean(by_pair[i : i + 10]):.3f}" for i in range(0, 2 * BLOCKS, 10)),
        )


def audit(archive, out, split):
    launches = read(archive / f"{split}.json")
    date = validate(archive, split, launches)
    values = samples(launches)
    points = {}
    for p in POLICIES:
        path = out / f"{p}-{split}.yaml"
        doc = yaml.safe_load(path.read_text())
        rev = re.search(r"blob/([0-9a-f]{40})/", doc["points"][0]["source"]["url"])
        assert rev and doc == corpus(split, values, p, rev[1], date)
        points[p] = public.load_corpus(path)
    peak = max(v["peak_bytes"] for v in launches)
    free = min(v[k]["free_pct"] for v in launches for k in ("pre", "post"))
    swaps = [v["post"]["Swapouts"] - v["pre"]["Swapouts"] for v in launches]
    print(
        f"{split}: paired windows {sum(len(group) for group in values.values()) // 2} "
        f"peak MLX bytes {peak}, min free {free}%, swapouts {sum(swaps)} "
        f"in {sum(bool(s) for s in swaps)} launches"
    )
    inspect_means(values, split)
    return launches, points


def score(pts, predictions):
    print("Target B Live actual stock Sfit Pfit (ms) | signed errors stock Sfit Pfit")
    for target in "PS":
        rows = pts[target]
        for pt in rows:
            predicted = [predictions[k][pt.id] for k in ("stock", "S", "P")]
            print(
                target,
                pt.concurrency,
                pt.isl,
                *(f"{v * 1000:.4f}" for v in (pt.value, *predicted)),
                "|",
                *(f"{v / pt.value - 1:+.2%}" for v in predicted),
            )
        for name, values in predictions.items():
            errors = [abs(values[p.id] / p.value - 1) for p in rows]
            seen = [e for p, e in zip(rows, errors, strict=True) if p.concurrency in BATCHES["fit"]]
            new = [
                e for p, e in zip(rows, errors, strict=True) if p.concurrency not in BATCHES["fit"]
            ]
            print(
                f"{name} -> {target}: median {median(errors):.4%}, "
                f"seen B {median(seen):.4%}, new B {median(new):.4%}, worst {max(errors):.4%}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Directory built by delivery_replay.py")
    parser.add_argument("--archive", type=Path, default=RAW)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    audit(args.archive, args.out, "fit")
    predictions = read(args.out / "predictions.json")
    current = forecasts(args.out)
    assert predictions.keys() == current.keys()
    for key, values in current.items():
        assert values.keys() == predictions[key].keys()
        assert all(math.isclose(predictions[key][k], v, rel_tol=1e-12) for k, v in values.items())
    launches, points = audit(args.archive, args.out, "test")
    score(points, predictions)
    paired(launches)


if __name__ == "__main__":
    main()
