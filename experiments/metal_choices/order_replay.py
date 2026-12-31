"""Audit the running order, match every request and reduce by launch on CPU."""

import argparse
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from choice_analysis import interval
from choice_engine import validate
from choice_waves import check_metrics, fingerprint
from choices_design import HERE, OUTPUT, PROMPT, read
from order_design import (
    LAUNCHES,
    NAMES,
    PICKS,
    SPACING_US,
    STAIR_MS,
    clocks,
    forecast,
    requests,
    schedule,
    where,
)


def old_steps(root):
    """Recover the predictions from earlier grouped waves only."""
    rows = []
    for block in range(1, 13):
        raw = read(root / "waves" / f"{block:02d}-R.json")
        waves = [
            sorted(max(kid[1] for kid in call[-1]) for call in w["calls"])
            for w in raw["waves"]
            if w["rep"] >= 0 and w["shape"] == "G4"
        ]
        assert len(waves) == 4 and all(len(v) == 4 for v in waves)
        rows.append([mean(v) / 1000 for v in zip(*waves, strict=True)])
    return tuple(round(median(v), 3) for v in zip(*rows, strict=True))


def reduce_wave(calls, batch):
    sent = 0
    errors = []
    stamps = []
    outputs = {}
    for i, (row, case) in enumerate(zip(calls, batch, strict=True)):
        g, c, seed, digest, start, write, first, last, done, n_in, n_out, signature = row
        grp, candidate, ids, expected = case
        assert (g, c, seed, digest) == (grp, candidate, expected, fingerprint(ids))
        assert (n_in, n_out) == (PROMPT, OUTPUT) and re.fullmatch("[a-f0-9]{24}", signature)
        assert sent <= start <= write <= first <= last <= done
        assert (g, c) not in outputs
        outputs[g, c] = signature
        sent = write
        errors.append(abs(start - i * SPACING_US) / 1000)
        stamps.append(last / 1000)
    assert len(outputs) == 16
    ranked = sorted(range(16), key=stamps.__getitem__)
    return {
        "time": clocks([x[0] for x in batch], stamps),
        "all": max(stamps),
        "rank": sum(k // 4 == i // 4 for k, i in enumerate(ranked)),
        "last_send": sent / 1000,
        "dispatch_error": max(errors),
        "overlap": sent < min(stamps) * 1000,
        "outputs": outputs,
    }


def gaps(est):
    """Positive means the policy picked before collection wins."""
    return {
        (k, other): est[other, k] - est[own, k]
        for k, own in PICKS.items()
        for other in PICKS.values()
        if own != other
    }


def launch(root, b, arm):
    raw = read(root / where(b, arm))
    assert (raw["block"], raw["arm"]) == (b, arm)
    validate(raw["server"], arm, 16 * 20)
    prev = raw["initial"]
    assert prev["queued"] == prev["finished"] == prev["output"] == 0
    results = defaultdict(list)
    diagnostics = defaultdict(list)
    completions = defaultdict(dict)
    for w, (rep, method) in zip(raw["waves"], schedule(b), strict=True):
        assert (w["rep"], w["method"]) == (rep, method)
        diff = check_metrics(prev, w["counters"], 16)
        assert all(math.isfinite(v) for v in diff.values())
        prev = w["counters"]
        batch = requests(b, rep, method)
        obs = reduce_wave(w["calls"], batch)
        if rep < 0:
            continue
        completions[rep][method] = obs["outputs"]
        for k, t in obs["time"].items():
            results[method, k].append(t)
        diagnostics["hits"].append(diff["hits"])
        diagnostics["preemptions"].append(diff["preempted"])
        for key in ("last_send", "dispatch_error", "overlap", "rank"):
            diagnostics[key].append(obs[key])
        diagnostics[method + "-wave"].append(obs["all"])
        if method == "random":
            for k, y in forecast(batch).items():
                t = obs["time"][k]
                diagnostics["stair_error"].append(abs(t - y))
                diagnostics["flat_error"].append(abs(t - mean(STAIR_MS)))
    for match in completions.values():
        reference = match["single"]
        for order in NAMES[1:]:
            diagnostics["matches"].append(
                sum(match[order][i] == sig for i, sig in reference.items())
            )
    means = {key: mean(group) for key, group in results.items()}
    return interval(raw), means, diagnostics


def summary(root):
    assert old_steps(HERE) == STAIR_MS
    last = None
    data = {}
    diag = {}
    print("block order    min R    min R-D    min R-S    max |D|    max |S|")
    for b, order in enumerate(LAUNCHES, 1):
        for arm in order:
            (start, end), data[b, arm], diag[b, arm] = launch(root, b, arm)
            assert last is None or last <= start
            last = end
        r, d, s = (gaps(data[b, a]) for a in "RDS")
        line = (
            min(r.values()),
            min(r[k] - d[k] for k in r),
            min(r[k] - s[k] for k in r),
            max(map(abs, d.values())),
            max(map(abs, s.values())),
        )
        print(b, order, *(f"{v:.2f}" for v in line))
    blocks = range(1, len(LAUNCHES) + 1)
    vals = sorted(min(gaps(data[b, "R"]).values()) for b in blocks)
    print(
        "primary min, median, max, order interval, count >100",
        min(vals),
        median(vals),
        max(vals),
        vals[2],
        vals[-3],
        sum(x > 100 for x in vals),
    )
    for arm in "RDS":
        runs = [data[b, arm] for b in blocks]

        def samples(key, a=arm):
            return [v for b in blocks for v in diag[b, a][key]]

        for method in NAMES:
            print(
                arm,
                method,
                "k=1 2 4, wave",
                *(round(median(row[method, k] for row in runs), 2) for k in PICKS),
                round(median(mean(diag[b, arm][method + "-wave"]) for b in blocks), 2),
            )
        print(
            arm,
            "gap medians",
            {key: round(median(gaps(row)[key] for row in runs), 2) for key in gaps(runs[0])},
        )
        print(
            arm,
            "hits, preemptions, same rank quartile, matching outputs",
            *(sum(samples(k)) for k in ("hits", "preemptions", "rank", "matches")),
        )
        print(
            arm,
            "max dispatch error, last send, overlapped waves",
            max(samples("dispatch_error")),
            max(samples("last_send")),
            sum(samples("overlap")),
        )
        if arm == "R":
            for key in ("stair_error", "flat_error"):
                print(
                    arm,
                    key,
                    "mean, median launch error",
                    mean(samples(key)),
                    median(mean(diag[b, arm][key]) for b in blocks),
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    summary(parser.parse_args().root)
