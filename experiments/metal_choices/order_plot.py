"""Summarize the four-slot arm. The last-caller statistic is exploratory."""

import argparse
import math
from statistics import mean, median

from choices_design import HERE, read
from order_design import LAUNCHES, PICKS, where
from order_replay import gaps, launch


def slowest(calls, k):
    """Time by which even the last caller has k choices, in milliseconds."""
    by_caller = [[] for _ in range(4)]
    for row in calls:
        by_caller[row[0]].append(row[7] / 1000)
    assert all(len(ts) == 4 for ts in by_caller)
    return max(sorted(ts)[k - 1] for ts in by_caller)


def table(root, *, details=False):
    swap_gaps = {False: [], True: []}
    last_diff = []
    samples = {(method, k): [] for method in PICKS.values() for k in PICKS}
    for b in range(1, len(LAUNCHES) + 1):
        _, times, _ = launch(root, b, "R")
        data = read(root / where(b, "R"))
        swapped = data["after"]["swapouts"] > data["before"]["swapouts"]
        swap_gaps[swapped].append(min(gaps(times).values()))
        for (method, k), rows in samples.items():
            last = [
                slowest(w["calls"], k)
                for w in data["waves"]
                if w["method"] == method and w["rep"] >= 0
            ]
            assert len(last) == 4 and mean(last) >= times[method, k]
            rows.append((times[method, k], mean(last)))
        last_diff.append(samples["pair", 2][-1][1] - samples["single", 2][-1][1])
    if details:
        print(
            "Last caller to two, pair minus single, ms",
            median(last_diff),
            min(last_diff),
            max(last_diff),
            sum(v > 0 for v in last_diff),
        )
        for changed, vals in swap_gaps.items():
            print(
                "R swapouts increased",
                changed,
                len(vals),
                "median gap, ms",
                median(vals) if vals else None,
            )
    return {key: tuple(map(median, zip(*v, strict=True))) for key, v in samples.items()}


INK, TEAL, WARM = "#192f44", "#007669", "#aa411f"


def draw(stats):
    # Shared axis. Each glyph is a median of launch means.
    top = math.ceil(max(v[1] for v in stats.values()) / 1000)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 445" width="1120" '
        'height="445" role="img" aria-labelledby="title desc">',
        '<title id="title">Four callers sharing four slots</title>',
        '<desc id="desc">Time to receive one, two or four choices per caller. '
        "Each row changes the order of the same sixteen requests. "
        "Dots mark the average caller. Rings mark the last.</desc>",
        '<rect width="1120" height="445" fill="white"/>',
        f'<g font-family="system-ui, sans-serif" fill="{INK}">',
    ]

    def label(x, y, msg, size=17, weight=450, anchor="start", color=INK):
        svg.append(
            f'<text x="{x:.1f}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{color}">{msg}</text>'
        )

    def marker(x, y, last):
        fill = "white" if last else TEAL
        stroke = WARM if last else TEAL
        r = 9 if last else 4.5
        svg.append(
            f'<circle cx="{x:.1f}" cy="{y}" r="{r}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="2.5"/>'
        )

    label(28, 41, "Four callers sharing four slots", 25, 700)
    for x, msg, last in ((620, "Mean caller wait", False), (846, "Last caller ready", True)):
        marker(x, 34, last)
        label(x + 20, 40, msg, 18, 550)

    label(28, 91, "Write order", 18, 650)
    for row, method in enumerate(PICKS.values()):
        y = 170 + 86 * row
        label(28, y - 5, method.title(), 18, 650)
        order = ("ABCD" * 4, "AABBCCDD" * 2, "AAAABBBBCCCCDDDD")[row]
        for j, group in enumerate(order):
            color = (INK, TEAL, "#4052ad", WARM)["ABCD".index(group)]
            label(28 + 11 * j + 5 * (j // 4), y + 20, group, 14, 650, color=color)
    for col, k in enumerate(PICKS):
        left = 261 + 293 * col
        label(left + 112, 91, f"{k} ready", 19, 650, "middle")
        for i in range(top + 1):
            x = left + 224 * i / top
            label(x, 120, f"{i} s", 15, 450, "middle")
            svg.append(f'<path d="M{x:.1f} 130v248" stroke="#dbe4ec"/>')
        for row, method in enumerate(PICKS.values()):
            y = 170 + 86 * row
            avg, last = stats[method, k]
            a, b = [left + 224 * v / (top * 1000) for v in (avg, last)]
            svg.append(f'<path d="M{a:.1f} {y}H{b:.1f}" stroke="#95a9b8" stroke-width="3"/>')
            marker(b, y, True)
            marker(a, y, False)
            label(a, y + 30, f"{avg / 1000:.2f}", 16, 650, "middle", TEAL)

    label(
        560,
        418,
        "Seconds from release   /   Labels show mean wait   /   "
        "Medians across 12 server launches, 4 waves per order in each",
        16,
        450,
        "middle",
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = table(HERE, details=True)
    for key, (avg, last) in data.items():
        print(*key, "mean and last caller, ms", round(avg, 2), round(last, 2))
    path = HERE / "order.svg"
    result = draw(data)
    if args.check:
        assert path.read_text() == result
    else:
        path.write_text(result)
