"""Printable per-pair table and small checks supplementary to the fixed analysis."""

from math import exp, log
from statistics import mean, median

from contrasts import contrasts, errors, fmt, paired
from design import CELLS


def tables(pairs, predictions, allrows):
    print(
        "pair,order,ratio,step_ttft,step_queue,step_first,"
        "step_service,step_finish,relief_ttft,relief_queue,step_drain,step_stall"
    )
    for i, (order, ratio, a, b) in enumerate(pairs, 1):
        diff = paired(a, b)
        keys = [("step", m) for m in ("ttft", "queue", "first", "service", "finish")]
        keys += [
            ("relief", "ttft"),
            ("relief", "queue"),
            ("step", "drain_cost"),
            ("step", "stall_cost"),
        ]
        values = [contrasts(diff, m)[k] for k, m in keys]
        print(i, order, round(ratio, 6), *(round(v, 3) for v in values), sep=",")
    real = [(o, a, b) for o, _, a, b in pairs if o != "DD"]
    actual = [paired(a, b) for _, a, b in real]
    p = [b for _, _, b in real]
    print("Saturated P: raw vs observed first completion")
    for c in CELLS:
        k = c.label
        if c.n == 8:
            print(
                k,
                "queue",
                fmt([b[k]["queue"] for b in p]),
                "residual",
                fmt([b[k]["residual"] for b in p]),
            )
            for rule, t in predictions[k].items():
                print(
                    rule,
                    "forecast",
                    round(t, 3),
                    "MAE",
                    round(mean(abs(b[k]["queue"] - t) for b in p), 3),
                )
        else:
            print(k, "below-cap queue MAE", round(mean(abs(b[k]["queue"]) for b in p), 3))
    for m in ("first", "service", "finish"):
        print(m, "step", fmt([contrasts(d, m)["step"] for d in actual]))
    for order in ("DP", "PD"):
        diffs = [paired(a, b) for o, a, b in real if order == o]
        print(order, "relief", fmt([contrasts(d, "ttft")["relief"] for d in diffs]))
    print("Progress and delivery")
    for arm in ("D", "P"):
        probes = [row for _, _, f, rows, _ in allrows if arm == f for row in rows[2:]]
        values = [
            v for _, _, f, _, cells in allrows if arm == f for (_, on), v in cells.items() if on
        ]
        offsets = [v["ttft"] - v["first"] for v in values]
        print(arm, "visible minus ID ms", fmt(offsets))
        print(
            arm, "coalesced events", sum(len(s["multi"]) for row in probes for s in row["streams"])
        )
        for c in CELLS:
            items = [cells[c.label, True] for _, _, f, _, cells in allrows if f == arm]
            print(
                arm,
                c.label,
                "extra progress over trigger",
                min(v["min_progress"] - c.trigger for v in items),
                max(v["max_progress"] - c.trigger for v in items),
            )
    print("Arrival order, by release within the cell")
    for c in CELLS:
        for arrival_first in (False, True):
            diffs = []
            for i, slot, _, rows, _ in allrows:
                if slot != 1:
                    continue
                o, _, a, b = pairs[i - 1]
                if o == "DD":
                    continue
                if next(r["arrival"] for r in rows[2:] if r["cell"] == c.label) == arrival_first:
                    diffs.append(paired(a, b)[c.label]["ttft"])
            print(c.label, "arrival first" if arrival_first else "control first", fmt(diffs))
    print("MAE per saturated launch (first, mean, zero)")
    for index, (order, _, _, b) in enumerate(pairs, 1):
        if order != "DD":
            print(index, *(round(x, 3) for x in errors(b, predictions).values()))
    print("Delete-one geometric means")
    logs = [log(r) for order, r, _, _ in pairs if order != "DD"]
    print(*(round(exp((sum(logs) - v) / 7), 6) for v in logs))
    print("Both arms, stock workload, using real pairs only")
    for arm in ("D", "P"):
        runs = [r[1]["bench"] for i, _, f, r, _ in allrows if f == arm and pairs[i - 1][0] != "DD"]
        print(
            arm,
            "run medians: throughput, mean TPOT, median TTFT, p99 TTFT",
            median(r["summary"]["output_tok_s"] for r in runs),
            *(
                1000 * median(r["summary"][k][s] for r in runs)
                for k, s in [("tpot_s", "mean"), ("ttft_s", "p50"), ("ttft_s", "p99")]
            ),
        )
