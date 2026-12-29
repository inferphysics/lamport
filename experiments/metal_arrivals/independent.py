"""Standard-library verification. Pass the experiments/metal_arrivals directory."""

import itertools
import json
import math
import random
import statistics as st
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(sys.argv[1])


def read(path):
    return json.loads((ROOT / path).read_text())


def window_rates(arm):
    rows = arm["records"]
    assert len(rows) == 128
    assert all(
        r["generated"] == r["output_tokens"] == 64
        and r["prompt_tokens"] == 128
        and r["error"] is None
        for r in rows
    )
    start = min(row["start_s"] for row in rows)
    stop = max(row["end_s"] for row in rows)

    def total(t):
        return sum(
            64 * min(1, max(0, (t - row["first_s"]) / (row["end_s"] - row["first_s"])))
            for row in rows
        )

    width = (stop - start) / 10
    samples = [total(start + i * width) for i in range(11)]
    rates = [(b - a) / width for a, b in itertools.pairwise(samples)]
    assert math.isclose(st.fmean(rates), 8192 / (stop - start), rel_tol=1e-8)
    return rates


def closed():
    ratios = []
    for i in range(10):
        data = read(f"closed/{i:02d}.json" if i else "ab.json")
        default = window_rates(data["baseline"])
        plan = window_rates(data["plan"])
        assert "--max-num-seqs" not in data["baseline"]["launch"]["args"]
        assert ("--max-num-seqs" in data["plan"]["launch"]["args"]) == (i not in (2, 7))
        rng = random.Random(0)
        values = []
        for _ in range(2000):
            d = st.fmean(rng.choices(default, k=10))
            p = st.fmean(rng.choices(plan, k=10))
            values.append(p / d)
        breakpoints = st.quantiles(values, n=40, method="inclusive")
        result = data["comparison"]["metrics"]["output_tok_s"]
        assert not data["comparison"]["warnings"]
        estimate = (st.fmean(plan) / st.fmean(default), breakpoints[0], breakpoints[-1])
        assert all(
            math.isclose(x, y, rel_tol=1e-8)
            for x, y in zip(estimate, [result["ratio"], *result["ci95"]], strict=True)
        )
        ratios.append(estimate)
    return ratios


def clock():
    spec = read("schedule.json")
    times = spec["offsets_us"]
    for stamps in times.values():
        assert stamps[0] == 0 and stamps[-1] == 32490000
        assert Counter(b - a for a, b in itertools.pairwise(stamps)) == {20000: 72, 1350000: 23}
    out = []
    for k, row in enumerate(spec["clock"]):
        measurements = {}
        for name, arm, shape in row["slots"]:
            data = read(f"clock/{k:02d}-{name}.json")
            proof = read(f"evidence/clock-{k:02d}-{name}.json")
            assert proof["arm"] == arm and proof["server"]["post_200"] == 100
            assert data["pattern"] == shape and data["prompt_sha256"] == row["prompt_sha256"]
            lines = data["rows"]
            assert len(lines) == 96 and all(
                record[4:] == [128, 64, "length", True] for record in lines
            )
            wait = [a[2] - t for a, t in zip(lines, times[shape], strict=True)]

            def change(key, data=data):
                return data["after"][key] - data["before"][key]

            assert change("request_queue_time_seconds_count") == 96
            assert (
                change("prompt_tokens_total") == 96 * 128
                and change("generation_tokens_total") == 96 * 64
            )
            measurements[name] = (
                st.fmean(wait) / 1000,
                change("request_queue_time_seconds_sum") / 0.096,
            )
        out.append(
            [
                sum(
                    measurements[tag][j] * factor
                    for tag, factor in zip("ABCD", [1, -1, -1, 1], strict=True)
                )
                for j in (0, 1)
            ]
        )
    assert len(out) == 14
    effects = sorted(x for x, _ in out[1:-1])
    return dict(
        blocks_ms=out,
        median_ms=st.median(effects),
        sign_interval_ms=[effects[2], effects[-3]],
        median_queue_ms=st.median(q for _, q in out[1:-1]),
    )


if __name__ == "__main__":
    assert __debug__
    result = {"throughput": closed()}
    if "--closed" not in sys.argv:
        result["clock"] = clock()
    print(json.dumps(result, indent=2))
