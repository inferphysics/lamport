"""Audit the frozen predictions, both corpora and the post-score diagnostics."""

import math
from dataclasses import replace
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import yaml
from growth_design import BLOCKS, HERE, STEPS, pairs, read
from growth_device import build
from growth_replay import (
    CALIB,
    MACHINE_PATH,
    aggregate,
    corpus,
    device_times,
    dump,
    grid,
    kit,
    load,
    predict,
)
from lamport import _core, public

TRAIN_REV = "6824c1445f38252a97c2dbb08aebe0309663ac24"
TEST_REV = "f9a318c89fb67a91057764311bb84ba2747918fc"
FROZEN = HERE / "frozen"


def audit():
    assert build(HERE / "device") == yaml.safe_load(MACHINE_PATH.read_text())
    fit, host, date = load(HERE, "fit")
    test, second, end = load(HERE, "test")
    assert host == second
    train_path, test_path = FROZEN / "fit.yaml", HERE / "heldout.yaml"
    assert corpus(fit, "fit", TRAIN_REV, date) == yaml.safe_load(train_path.read_text())
    assert corpus(test, "test", TEST_REV, end) == yaml.safe_load(test_path.read_text())
    train, held = map(public.load_corpus, (train_path, test_path))
    measures = FROZEN / "measurements.yaml"
    doc, times = device_times(HERE, host, train)
    assert kit(doc, train, times) == yaml.safe_load(measures.read_text())
    dest = FROZEN / CALIB
    assert _core.calibrate_fit(str(measures)) == dest.read_text()
    preds = read(FROZEN / "predictions.json")
    current = predict(dest, held)
    assert len(preds) == 12 and current.keys() == preds.keys()
    assert all(math.isclose(current[k], p, rel_tol=1e-12) for k, p in preds.items())
    return train, held, fit, test, doc, times, preds


def reduced(points, samples, split, omit):
    return [
        replace(p, value=aggregate(samples[k], omit))
        for p, k in zip(points, grid(split), strict=True)
    ]


def sensitivity(train, held, fit, test, doc, times):
    # Each alternative uses a private directory, never the frozen calibration.
    for i in range(BLOCKS):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub.yaml"
            dump(path, kit(doc, reduced(train, fit, "fit", i), times))
            cal = Path(tmp) / "sub.calib.yaml"
            cal.write_text(_core.calibrate_fit(str(path)), encoding="utf-8")
            points = reduced(held, test, "test", i)
            preds = predict(cal, points)
            yield median(abs(preds[p.id] / p.value - 1) for p in points)


def paired(cross, other):
    assert len(cross) == len(other) == STEPS
    diffs = [(x - y) / 1e6 for x, y in zip(cross, other, strict=True)]
    return mean(diffs[:-1]), diffs[-1], mean(diffs)


def contrast(test, arm):
    assert arm in ("W", "R")
    print(f"X minus {arm}, ms: B T first63 last all64 last_positive all_positive")
    total = matches = 0
    for b, t in pairs("test"):
        a, c = test[b, t, "X"], test[b, t, arm]
        deltas = []
        for left, right in zip(a, c, strict=True):
            if arm == "R":
                assert left["prompt_sha256"] == right["prompt_sha256"]
                matches += int(left["tokens_sha256"] == right["tokens_sha256"])
            total += 1
            deltas.append(paired(left["ns"], right["ns"]))
        early, last, whole = zip(*deltas, strict=True)
        print(
            b,
            t,
            *(f"{median(v):+.5f}" for v in (early, last, whole)),
            sum(z > 0 for z in last),
            sum(z > 0 for z in whole),
        )
    if arm == "R":
        print(f"X/R token fingerprints: {matches}/{total} agree")


def diagnostics(test):
    # Descriptive checks defined after capture. No selection based on these.
    for arm in "WXR":
        rows = [r["ns"] for k in test if k[2] == arm for r in test[k]]
        print(arm, "last step strictly slowest", sum(x[-1] > max(x[:-1]) for x in rows))
        print(arm, "last ms min/max", *(op(x[-1] for x in rows) / 1e6 for op in (min, max)))
    for b, t in pairs("test"):
        means = [mean(r["ns"]) / 1e6 for r in test[b, t, "W"]]
        print(b, t, "W range (ms)", f"{min(means):.4f}", f"{max(means):.4f}")
    for split in ("fit", "test"):
        files = [read(p) for p in sorted((HERE / split).glob("block-*.json"))]
        for k in ("Swapins", "Swapouts"):
            print(split, k, sum(f["post"][k] - f["pre"][k] for f in files))


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    train, held, fit, test, doc, times, preds = audit()
    base = predict(None, held)
    print("ID observed_ms predicted_ms signed_error before_error")
    errors = {"W": [], "X": []}
    for p in held:
        error = preds[p.id] / p.value - 1
        errors[p.id[-1]].append(abs(error))
        print(
            p.id,
            f"{p.value * 1e3:.5f} {preds[p.id] * 1e3:.5f}",
            f"{error:+.4%} {base[p.id] / p.value - 1:+.4%}",
        )
    all_errors = errors["W"] + errors["X"]
    print(f"MedAPE {median(all_errors):.5%} worst {max(all_errors):.5%}")
    print("Uncalibrated", f"{median(abs(base[p.id] / p.value - 1) for p in held):.5%}")
    for arm, values in errors.items():
        print(arm, f"{median(values):.5%}")
    contrast(test, "R")
    contrast(test, "W")
    diagnostics(test)
    print("Omit paired indices 0..11, refit")
    print(*(f"{z:.5%}" for z in sensitivity(train, held, fit, test, doc, times)))


if __name__ == "__main__":
    main()
