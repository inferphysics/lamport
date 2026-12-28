"""Render the scheduled gaps and every measured interaction from audit.py's JSON."""

import json
import math
import sys
from pathlib import Path
from statistics import median

from analysis import interaction
from design import HERE, offsets


def positions():
    """Descriptive only. Read all six cycles per measured block, excluding shams."""
    out = {}
    for label in "CD":
        values = [[] for _ in range(16)]
        for block in range(1, 13):
            doc = json.loads((HERE / "clock" / f"{block:02d}-{label}.json").read_text())
            assert doc["pattern"] == "B"
            for i, (t, row) in enumerate(zip(offsets("B"), doc["rows"], strict=True)):
                values[i % 16].append((row[2] - t) / 1000)
        assert all(len(v) == 72 for v in values)
        out[label] = [median(v) for v in values]
    return out


def render(data):
    rows = [data["shams"][0], *data["blocks"], data["shams"][1]]
    points = [
        (interaction(row, "ttft_ms"), interaction(row, "request_queue_time_ms")) for row in rows
    ]
    assert len(points) == 14
    model = json.loads((HERE / "forecast.json").read_text())["queue"]["clock_interaction_s"] * 1000
    extent = [model, *[x for row in points for x in row]]
    lo = math.floor(min(-100, min(extent) - 15) / 100) * 100
    hi = math.ceil(max(100, max(extent) + 40) / 100) * 100
    assert hi - lo <= 1600
    ink, teal, blue, grey = "#172940", "#007972", "#304E9B", "#51647B"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 935" role="img">',
        "<title>Four slots under two arrival schedules</title>",
        "<desc>First cycle of each request clock. Points below show the extra cap cost "
        "when short gaps come in runs, with default-only controls at both ends. "
        "The final panel shows median time to first text by request position.</desc>",
        '<rect width="960" height="935" fill="#fff"/>',
        '<g font-family="Arial,Helvetica,sans-serif" font-size="15">',
    ]
    add = svg.append

    def label(x, y, s, size=15, anchor="start", fill=ink, bold=False):
        weight = "bold" if bold else "normal"
        add(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{fill}">{s}</text>'
        )

    def line(a, b, x, y, color, width=1, dash=""):
        stroke = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<path d="M{a} {b}L{x} {y}" stroke="{color}" stroke-width="{width}"{stroke}/>')

    def mark(x, y, queue=False):
        if queue:
            add(f'<rect x="{x - 5}" y="{y - 5:.1f}" width="10" height="10" fill="{blue}"/>')
        else:
            add(f'<circle cx="{x}" cy="{y}" r="5.5" fill="{teal}"/>')

    def height(v):
        return round(475 - 245 * (v - lo) / (hi - lo), 1)

    label(32, 36, "Same requests, same gaps, different order", 24, bold=True)
    label(
        32,
        62,
        "First 16 releases of each 96-request schedule. Each tick is one request.",
        16,
        fill=grey,
    )
    for shape, name, y in (("S", "Spread", 94), ("B", "Bunched", 124)):
        label(32, y + 5, name, 16, bold=True)
        line(144, y, 913, y, "#B9C4D2")
        for offset in offsets(shape)[:16]:
            x = round(144 + 769 * offset / 5_640_000, 1)
            line(x, y - 9, x, y + 9, ink, 1.7)
    label(144, 154, "0 s", 14, "middle", grey)
    label(913, 154, "5.64 s", 14, "middle", grey)
    label(
        32,
        184,
        "Additional delay from the four-sequence cap when requests bunch (ms)",
        19,
        bold=True,
    )
    mark(41, 207)
    label(55, 212, "First text")
    mark(177, 207, True)
    label(191, 212, "Server queue")
    line(339, 207, 369, 207, "#A35912", 2, "6 4")
    label(380, 212, f"Queue forecast ({model:.0f} ms)")
    add(
        f'<rect x="82" y="{height(100)}" width="840" height="{height(-100) - height(100):.1f}" '
        'fill="#EDF2F6"/>'
    )
    for target in range(lo, hi + 1, 100):
        if (hi - lo) > 1000 and target % 200:
            continue
        y = height(target)
        label(66, y + 5, str(target), 14, "end", grey)
        line(82, y, 922, y, grey if target == 0 else "#D5DDE5")
    line(82, height(model), 922, height(model), "#A35912", 2, "6 4")
    for i, (client, queue) in enumerate(points):
        x = 112 + 60 * i
        mark(x - 7, height(client))
        mark(x + 7, height(queue), True)
        label(x, 498, "DD" if i in (0, 13) else str(i), 15, "middle", ink, True)
    label(
        32,
        531,
        "Each block compares plan minus default under bunched arrivals versus spread arrivals.",
        16,
    )
    label(
        32,
        555,
        "DD uses defaults throughout. The shaded band is the ±100 ms first-text margin.",
        15,
        fill=grey,
    )
    line(32, 576, 928, 576, "#D5DDE5")
    label(32, 609, "Bunched arrivals by position in the cycle", 20, bold=True)
    label(
        32,
        634,
        "Median time to first text (ms), pooled over 72 cycles. Descriptive follow-up.",
        15,
        fill=grey,
    )
    phase = positions()
    high = 500 * math.ceil(max(max(v) for v in phase.values()) / 500)

    def scale(t):
        return round(855 - 170 * t / high, 1)

    mark(42, 659)
    label(56, 664, "Default")
    mark(170, 659, True)
    label(185, 664, "Four-sequence cap")
    line(388, 659, 418, 659, "#A35912", 2, "6 4")
    label(428, 664, "500 ms first-text target")
    for target in range(0, high + 1, 500):
        y = scale(target)
        label(66, y + 4, f"{target:,}", 14, "end", grey)
        if target == 500:
            line(82, y, 922, y, "#A35912", 2, "6 4")
        else:
            line(82, y, 922, y, "#D5DDE5")
    for i, (default, cap) in enumerate(zip(phase["C"], phase["D"], strict=True)):
        x = 112 + 52 * i
        mark(x - 6, scale(default))
        mark(x + 6, scale(cap), True)
        label(x, 878, str(i + 1), 15, "middle", ink, True)
    line(762, 684, 762, 888, "#8293A9", 1, "3 3")
    label(420, 911, "Requests 1 to 13 arrive 20 ms apart", 15, "middle", grey)
    label(840, 911, "1.35 s gaps", 15, "middle", grey)
    return "\n".join([*svg, "</g></svg>"])


if __name__ == "__main__":
    print(render(json.loads(Path(sys.argv[1]).read_text())["clock"]))
