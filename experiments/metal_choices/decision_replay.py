"""Archive and replay caller policies on a CPU. See DECISION.md for precommitment."""

import argparse
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

from choice_analysis import interval
from choice_engine import validate
from choice_waves import check_metrics
from choices_design import HERE, read
from decision import (
    LAUNCHES,
    RULES,
    WEIGHTS,
    combine,
    evaluate,
    finishes,
    forecast,
    requests,
    schedule,
    where,
)
from order_design import STAIR_MS
from order_replay import old_steps, reduce_wave

NAMES = tuple(RULES) + tuple(WEIGHTS)


def assigned(runs):
    """Worst needs tied to persistent caller IDs across all four repetitions."""
    avg = {m: [combine([r[g] for r, _ in rows]) for g in range(4)] for m, rows in runs.items()}
    clocks = {m: combine([t for _, t in rows]) for m, rows in runs.items()}
    for name, items in WEIGHTS.items():
        avg[name] = [combine([avg[m][g] for m in items]) for g in range(4)]
        clocks[name] = combine([clocks[m] for m in items])
    worst = {m: 0.0 for m in avg}
    for k in product(range(1, 5), repeat=4):
        target = sorted(k)
        idx = [sum(target[: j + 1]) - 1 for j in range(4)]
        for m, per_user in avg.items():
            seen = sum(row[n - 1] for row, n in zip(per_user, k, strict=True))
            floor = sum(clocks[m][i] for i in idx)
            worst[m] = max(worst[m], (seen - floor) / 4)
    return worst


def launch(raw, b, arm):
    assert (raw["block"], raw["arm"]) == (b, arm)
    validate(raw["server"], arm, 320)
    start, end = interval(raw)
    a, z = raw["before"], raw["after"]
    assert 30 <= a["pressure_free_pct"] <= 100 and 0 <= z["pressure_free_pct"] <= 100
    assert 0 <= a["swapouts"] <= z["swapouts"]
    prev = raw["initial"]
    assert prev["queued"] == prev["finished"] == prev["output"] == 0
    evidence = defaultdict(list)
    evidence["free"] += [a["pressure_free_pct"], z["pressure_free_pct"]]
    evidence["swap"].append(z["swapouts"] - a["swapouts"])
    evidence["warnings"].append(raw["server"]["warning_counts"]["total"])
    runs = {m: [] for m in RULES}
    matches = defaultdict(dict)
    elapsed = 0
    for w, (rep, m) in zip(raw["waves"], schedule(b), strict=True):
        assert (w["rep"], w["method"]) == (rep, m)
        now = w["counters"]
        change = check_metrics(prev, now, 16)
        assert all(map(math.isfinite, change.values()))
        prev = now
        cases = requests(b, rep, m)
        obs = reduce_wave(w["calls"], cases)
        elapsed += max(c[8] for c in w["calls"])
        if rep < 0:
            continue
        for key in ("hits", "preempted"):
            evidence[key].append(change[key])
        for key in ("overlap", "last_send", "dispatch_error", "rank"):
            evidence[key].append(obs[key])
        matches[rep][m] = obs["outputs"]
        runs[m].append(
            finishes([row[0] for row in w["calls"]], [row[7] / 1000 for row in w["calls"]])
        )
    assert elapsed <= (end - start).total_seconds() * 1e6 + 2_000
    for values in matches.values():
        for name in ("full", "split", "fixed"):
            evidence["matches"].append(sum(values[name][k] == v for k, v in values["pair"].items()))
    assert len(matches) == 4 and all(len(seq) == 4 for seq in runs.values())
    return (start, end), runs, evidence


def results(runs):
    times, loss = evaluate(runs)
    _, shared = evaluate(runs, shared=True)
    worst = {k: max(v.values()) for k, v in loss.items()}
    pooled = {k: max(v.values()) for k, v in shared.items()}
    identified = assigned(runs)
    return dict(worst=worst, shared=pooled, assigned=identified, times=times)


def archive(path, raw):
    """One file per block, one JSON object per line for the three launches."""
    order = [(b, arm) for b, seq in enumerate(LAUNCHES, 1) for arm in seq]
    files = [raw / where(b, arm) for b, arm in order]
    assert sorted((raw / "decision-raw").glob("*.json")) == sorted(files)
    path.mkdir(parents=True, exist_ok=False)
    last = None
    for b, seq in enumerate(LAUNCHES, 1):
        lines = []
        for arm in seq:
            obj = read(raw / where(b, arm))
            (start, end), _, _ = launch(obj, b, arm)
            assert last is None or last <= start
            last = end
            lines.append(json.dumps(obj, allow_nan=False, separators=(",", ":")))
        with (path / f"{b:02d}.json").open("x", encoding="utf-8") as f:
            f.write("[\n" + ",\n".join(lines) + "\n]\n")


def contrast(record, alternative="half", metric="worst"):
    return record[metric][alternative] - record[metric]["mix"]


def passed(primary, controls):
    assert len(primary) == len(LAUNCHES)
    ok = median(primary) > 30 and sum(v > 0 for v in primary) >= 10
    assert set(controls) == {"D", "S"}
    for control in controls.values():
        gaps = [r - c for r, c in zip(primary, control, strict=True)]
        ok = ok and abs(median(control)) < 30 and median(gaps) > 0
    return ok


def summary(path):
    assert old_steps(HERE) == STAIR_MS
    assert sorted(path.glob("*.json")) == [
        path / f"{b:02d}.json" for b in range(1, len(LAUNCHES) + 1)
    ]
    by_arm = {a: [] for a in "RDS"}
    logs = {a: defaultdict(list) for a in "RDS"}
    last = None
    print("Prior forecast", *(f"{k} {max(v.values()):.3f}" for k, v in forecast()[1].items()))
    print("block order R D S R-D R-S fixed-minus-mix pooled-gap assigned-gap R-swapouts")
    for b, seq in enumerate(LAUNCHES, 1):
        for obj, arm in zip(read(path / f"{b:02d}.json"), seq, strict=True):
            (start, end), runs, evidence = launch(obj, b, arm)
            assert last is None or last <= start
            last = end
            for key, rows in evidence.items():
                logs[arm][key] += rows
            by_arm[arm].append(results(runs))
        r, d, s = (contrast(by_arm[a][-1]) for a in "RDS")
        row = by_arm["R"][-1]
        cells = (
            r,
            d,
            s,
            r - d,
            r - s,
            contrast(row, "fixed"),
            contrast(row, metric="shared"),
            contrast(row, metric="assigned"),
        )
        print(f"{b:2} {seq}", *(f"{v:.3f}" for v in cells), logs["R"]["swap"][-1])
    primary = [contrast(x) for x in by_arm["R"]]
    controls = {a: [contrast(x) for x in by_arm[a]] for a in "DS"}
    print("Primary pass", passed(primary, controls))
    for arm, rows in by_arm.items():
        print(arm, "rule med-worst k1 k2 k3 k4 | paired gap to mix, ranks 3 and 10, wins for mix")
        for m in NAMES:
            gap = sorted(contrast(r, m) for r in rows)
            vals = [
                median(r["worst"][m] for r in rows),
                *(median(r["times"][m][k] for r in rows) for k in range(4)),
            ]
            print(
                m,
                *(f"{t:.3f}" for t in vals),
                "|",
                *(f"{t:.3f}" for t in (median(gap), gap[2], gap[-3])),
                sum(t > 0 for t in gap),
            )
        for k in ("shared", "assigned"):
            g = [contrast(r, metric=k) for r in rows]
            print(arm, k, "gap", f"{median(g):.3f}", sum(t > 0 for t in g))
        log = logs[arm]
        print(
            arm,
            "max pacing error and send",
            max(log["dispatch_error"]),
            max(log["last_send"]),
            "free",
            min(log["free"]),
            max(log["free"]),
            "swap launches",
            sum(x > 0 for x in log["swap"]),
        )
        for k in ("warnings", "hits", "preempted", "rank", "matches", "overlap"):
            print(arm, k, sum(log[k]), "over", len(log[k]))
    for arm, ctrl in controls.items():
        v = [r - c for r, c in zip(primary, ctrl, strict=True)]
        print("R-" + arm, f"{median(v):.3f}", sum(x > 0 for x in v))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=HERE / "decision")
    p.add_argument("--pack", type=Path, help="Fresh run directory to pack first")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    if args.pack:
        archive(args.archive, args.pack)
    summary(args.archive)


if __name__ == "__main__":
    main()
