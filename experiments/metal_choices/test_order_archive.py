"""CPU acceptance checks for the release-order archive, including warm-ups."""

import xml.etree.ElementTree as ET
from collections import Counter

from choices_design import HERE, OUTPUT, PROMPT, read
from order_design import LAUNCHES, where
from order_plot import draw, slowest, table
from order_replay import summary


def test_last_uses_kth_finish_for_each_caller():
    # Completions deliberately arrive out of order. Caller 3 finishes first,
    # caller 0 last. No need to identify which stream carried the kth reply.
    rows = [
        [g, i, None, None, None, None, None, 1000 * (10 * (4 - g) - i)]
        for i in range(4)
        for g in range(4)
    ]
    assert [slowest(rows, k) for k in (1, 2, 4)] == [37, 38, 40]


def test_lifecycle():
    expected = {where(b, arm) for b, order in enumerate(LAUNCHES, 1) for arm in order}
    assert expected == {p.relative_to(HERE) for p in (HERE / "order").glob("*.json")}
    warm, scored = 0, 0
    warnings = Counter()
    swaps = Counter()
    pressure = []
    for path in sorted(expected):
        raw = read(HERE / path)
        before, after = raw["before"], raw["after"]
        assert before["pressure_free_pct"] >= 30
        pressure.extend([before["pressure_free_pct"], after["pressure_free_pct"]])
        swaps[raw["arm"]] += after["swapouts"] - before["swapouts"]
        warnings.update(raw["server"]["warning_counts"])
        total = raw["waves"][-1]["counters"]
        assert total["finished"] == total["queued"] == 320
        assert total["prompt"] == 320 * PROMPT and total["output"] == 320 * OUTPUT
        for w in raw["waves"]:
            if w["rep"] < 0:
                warm += len(w["calls"])
            else:
                scored += len(w["calls"])
    assert (warm, scored) == (2304, 9216)
    print("pressure range", min(pressure), max(pressure), "swapouts", swaps, "warnings", warnings)
    summary(HERE)  # checks the seeds, clocks, launch order and every wave


def test_chart():
    actual = (HERE / "order.svg").read_text()
    ET.fromstring(actual)
    assert actual == draw(table(HERE))
