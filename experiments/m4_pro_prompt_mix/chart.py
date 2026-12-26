"""Render audit.py's stdout as a static SVG. Only numeric values come from the input."""

from __future__ import annotations

import json
import math
import sys
from html import escape

from design import CONDITIONS, pair

INK = "#14263e"
SOFT = "#51677e"
FIRST = {"baseline": "#006e72", "plan": "#ac4a14"}
width = 203
svg = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 564" width="1180" height="564">',
    "<title>Plan over default across seven matched restarts per workload</title>",
    '<rect x="0" y="0" width="1180" height="564" fill="#f9fbfd"/>',
    '<g font-family="Arial, Helvetica, sans-serif" fill="#14263e">',
]


def label(
    x: float,
    y: float,
    s: str,
    size: int = 16,
    color: str = INK,
    bold: bool = False,
    align: str = "start",
) -> None:
    svg.append(
        f'<text x="{x}" y="{y}" font-weight="{700 if bold else 400}" fill="{color}" '
        f'font-size="{size}" text-anchor="{align}">{escape(s)}</text>'
    )


def point(x: float, y: float, r: float, c: str) -> None:
    svg.append(f'<circle cx="{x:.2f}" cy="{y}" r="{r}" fill="{c}"/>')


def line(x: float, y: float, u: float, v: float, w: int, c: str) -> None:
    svg.append(f'<path d="M{x:.2f} {y} L{u:.2f} {v}" stroke="{c}" stroke-width="{w}"/>')


def chart() -> None:
    data = json.load(sys.stdin)["replication"]
    label(30, 44, "Plan / default across seven matched restarts", 27, bold=True)
    for x, (arm, c) in zip((809, 997), FIRST.items(), strict=True):
        point(x, 36, 5, c)
        label(x + 12, 42, ("Default" if arm == "baseline" else "Plan") + " first", 16, c, True)
    label(30, 98, "Workload", 18, bold=True)
    label(30, 123, "clients \u00d7 input tokens", 15, SOFT)
    for i, (k, (clients, prompt)) in enumerate(CONDITIONS.items()):
        y = 182 + i * 80
        line(30, y - 40, 1150, y - 40, 1, "#dbe3ea")
        label(30, y + 6, k, 17, bold=True)
        label(64, y + 6, f"{clients} \u00d7 {prompt:,}", 18)
    panels = [
        ("output_tok_s", "Output rate", "higher is better", 1.25),
        ("ttft_p50_s", "Median time to first text", "lower is better", 6.0),
        ("tpot_mean_s", "Mean time per token", "lower is better", 1.25),
    ]
    for col, (metric, name, direction, upper) in enumerate(panels):
        x = 232 + 319 * col

        def pos(v: float, left: int = x, high: float = upper) -> float:
            if not 0.5 <= v <= high:
                raise ValueError("extend the plot to cover all observations")
            return left + width * math.log(2 * v) / math.log(2 * high)

        label(x, 98, name, 18, bold=True)
        label(x, 123, direction, 15, SOFT)
        for tick in (0.5, 1.0, upper):
            z = pos(tick)
            line(z, 142, z, 462, 1, "#7a8b9e" if tick == 1 else "#dbe3ea")
            label(round(z), 486, f"{tick:g}\u00d7", 15, SOFT, align="middle")
        for i, k in enumerate(CONDITIONS):
            s = data[k]["ratios"][metric]
            y = 182 + i * 80
            for j, value in enumerate(s["pairs"]):
                first = pair(j)[0][0]
                point(pos(value), y - 30 + j * 8, 3.5, FIRST[first])
            low, high = s["ci95"]
            line(pos(low), y + 29, pos(high), y + 29, 4, INK)
            point(pos(s["geomean"]), y + 29, 5, INK)
            label(x + width + 13, y + 5, f"{s['geomean']:.3f}\u00d7", 16, bold=True)
    label(
        30,
        529,
        "Dots run from pair 1 to 7, top to bottom. Dark marks show the "
        "geometric mean and 95% paired interval. Log scales.",
        16,
        SOFT,
    )
    print("\n".join([*svg, "</g></svg>"]))


if __name__ == "__main__":
    chart()
