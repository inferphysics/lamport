"""CPU-only plot of paired launch comparisons. All values are Half minus Mix."""

import argparse
import math
from statistics import median

from choices_design import HERE
from decision_limits import collect

INK, TEAL, WARM, MUTED = "#192f44", "#007669", "#aa411f", "#506577"


def draw(rows):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 586" width="1140" height="586" '
        'role="img" aria-labelledby="title desc">',
        '<title id="title">Choosing an order for unknown caller needs</title>',
        '<desc id="desc">Paired differences between Half and Mix in milliseconds. '
        "The left panel is worst delay relative to reassignment. The right panel gives actual "
        "time differences for callers waiting for each of four ranks on R.</desc>",
        '<rect width="1140" height="586" fill="white"/>',
        '<g font-family="system-ui, sans-serif">',
    ]

    def label(x, y, msg, size=17, color=INK, weight=450, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}" '
            f'fill="{color}" font-weight="{weight}">{msg}</text>'
        )

    def panel(x, name, sub, keys, step):
        label(x, 145, name, 22, weight=700)
        label(x, 174, sub, 16, MUTED)
        series = [[r[key] for r in rows[arm]] for arm, key, _ in keys]
        widest = max(abs(v) for vs in series for v in vs)
        limit = step * max(1, math.ceil(widest / step))
        left, zero, right = x + 103, x + 264, x + 425
        for v, at in ((-limit, left), (0, zero), (limit, right)):
            mark = f"{v:+}" if v else "0"
            label(at, 216, mark, 16, MUTED, align="middle")
            stroke = "#8295a6" if not v else "#d7e0e7"
            svg.append(f'<path d="M{at} 226 V462" stroke="{stroke}" stroke-width="1.4"/>')
        label(x + 514, 216, "Median", 16, MUTED, align="end")
        for i, ((_, _, key), values) in enumerate(zip(keys, series, strict=True)):
            assert len(values) == 12
            y = 254 + i * 60
            label(x, y + 6, key, 18, weight=550)
            svg.append(f'<path d="M{left} {y} H{right}" stroke="#d7e0e7"/>')
            for j, v in enumerate(values):
                cx = zero + 161 * v / limit
                cy = y + 3 * (j - 5.5)
                color = TEAL if v >= 0 else WARM
                svg.append(
                    f'<circle cx="{cx:.1f}" cy="{cy}" r="2.6" fill="{color}" opacity="0.65"/>'
                )
            mid = median(values)
            mx = zero + 161 * mid / limit
            svg.append(
                f'<path d="M{mx:.1f} {y - 8} l8 8 -8 8 -8 -8z" fill="{INK}" '
                'stroke="white" stroke-width="1.4"/>'
            )
            label(x + 514, y + 6, f"{mid:+.1f}", 18, INK, 650, "end")

    label(34, 47, "How do the two queueing rules divide the wait?", 30, weight=700)
    label(34, 84, "Half minus Mix, in ms", 19, MUTED)
    label(308, 84, "Negative favors Half", 18, WARM, 600)
    label(568, 84, "Positive favors Mix", 18, TEAL, 600)
    svg.append('<path d="M34 107 H1105 M570 128 V472 M34 493 H1105" stroke="#d7e0e7"/>')
    panel(
        34,
        "Worst delay over 35 combinations",
        "Compared with reassigning the same finish times.",
        [("R", "gain", "4 slots"), ("D", "gain", "Default"), ("S", "gain", "16 slots")],
        25,
    )
    panel(
        596,
        "Actual caller wait on four slots",
        "Mean wait across callers for each answer below.",
        [("R", f"k{k}", word) for k, word in enumerate(("First", "Second", "Third", "Fourth"), 1)],
        50,
    )
    label(
        34,
        529,
        "Each row has 12 paired blocks, earliest at the top. "
        "Diamonds show medians. The horizontal scales differ.",
        17,
        MUTED,
    )
    label(
        34,
        559,
        "Half draws Pair or Full equally. Mix draws Split twice as often as Full. "
        "Each draw sets the whole wave.",
        17,
        MUTED,
    )
    return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = draw(collect(HERE / "decision")[0])
    path = HERE / "decision.svg"
    if args.check:
        assert path.read_text(encoding="utf-8") == result
    else:
        path.write_text(result, encoding="utf-8")
