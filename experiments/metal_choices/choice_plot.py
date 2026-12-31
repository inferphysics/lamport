"""Draw the prompt-level empirical CDFs from the public clocks. Standard library only."""

import argparse
import math
from pathlib import Path

from choices_design import HERE, ORDERS, SHAMS, read


def distribution(root, label, shape, reduction):
    values = []
    for b in range(len(ORDERS)):
        if b in SHAMS:
            continue
        data = read(root / f"waves/{b:02d}-{label}.json")
        for wave in data["waves"]:
            if wave["rep"] < 0 or wave["shape"] != shape:
                continue
            groups = [[] for _ in range(4)]
            for request in wave["calls"]:
                groups[request[0]].extend(row[1] for row in request[-1])
            for t in groups:
                assert len(t) == 4
                values.append(reduction(t) / 1e6)
    assert len(values) == 192
    return sorted(values)


def draw(root):
    # The R / G4 line appears in both panels, for a shared reference.
    default = distribution(root, "D", "G4", max)
    planned = distribution(root, "R", "G4", max)
    resized = distribution(root, "S", "G4", max)
    preview = distribution(root, "R", "U4", min)
    complete = distribution(root, "R", "U4", max)
    limit = math.ceil(max(default + planned + resized + preview + complete))
    ink, red, teal, blue = "#192f44", "#b93e24", "#007669", "#4052ad"
    rows = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 442" '
        'width="1120" height="442" role="img" aria-labelledby="title desc">',
        '<title id="title">How many prompts have a finished result?</title>',
        '<desc id="desc">Fraction of prompts by time from release. Left compares '
        "three caps. Right compares first and last finishes from separate calls "
        "to the last finish of grouped calls, all at four slots.</desc>",
        '<rect width="1120" height="442" fill="white"/>',
        f'<g font-family="system-ui, sans-serif" fill="{ink}">',
    ]

    def label(x, y, text, size=15, weight=450, anchor="start"):
        rows.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" '
            f'font-size="{size}" font-weight="{weight}">{text}</text>'
        )

    def line(path, color, dash="", width=1):
        style = f' stroke-dasharray="{dash}"' if dash else ""
        rows.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}"{style}/>'
        )

    panel_a = [
        ("D  Default", ink, "", default),
        ("S  16 slots", teal, "6 4", resized),
        ("R  4 slots", red, "", planned),
    ]
    panel_b = [
        ("U4  First", blue, "", preview),
        ("U4  Last", teal, "6 4", complete),
        ("G4  Last", red, "", planned),
    ]
    for left, title, series in (
        (80, "All four choices ready per prompt (G4)", panel_a),
        (636, "Four slots, separate (U4) or grouped (G4)", panel_b),
    ):
        label(left, 38, title, 20, 700)
        for step in range(5):
            y = 346 - 62 * step
            line(f"M{left} {y}h440", "#d1dbe0")
            label(left - 12, y + 5, f"{step * 25}%", anchor="end")
        for tick in range(limit + 1):
            x = round(left + 440 * tick / limit, 1)
            line(f"M{x} 98v248", "#e2e9ec")
            label(x, 370, f"{tick} s", anchor="middle")
        for i, (name, color, dash, values) in enumerate(series):
            x = left + i * 151
            line(f"M{x} 69h25", color, dash, 3)
            label(x + 33, 74, name)
            path = [f"M{left} 346"]
            for index, v in enumerate(values, 1):
                path.append(f"H{left + v * 440 / limit:.1f}V{346 - index * 248 / len(values):.1f}")
            line("".join(path) + f"H{left + 440}", color, dash, 2.6)
    label(
        560,
        413,
        "Seconds from common release   /   192 prompts per curve, 48 waves in 12 blocks",
        16,
        500,
        "middle",
    )
    return "\n".join([*rows, "</g>", "</svg>", ""])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=HERE)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    svg = draw(args.root)
    if args.check:
        assert svg == (args.root / "finishes.svg").read_text()
    else:
        print(svg, end="")
