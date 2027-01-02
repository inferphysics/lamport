"""Draw figure.svg from the output of analysis.py. Needs only the standard library.

python experiments/two_gpu_split/figure.py data/analysis.json figure.svg
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

SERIES = [("dp2", "DP2, one copy per GPU", "#257de0"),
          ("pp2", "PP2, half the layers per GPU", "#f47230"),
          ("pd-direct", "P/D, one GPU reads, one writes", "#00b894")]  # fmt: skip
PANELS = [("More users (1,024-token prompts)", "users", [(1024, 256, u) for u in (32, 64, 96, 128)],
           ["32", "64", "96", "128"]),
          ("Longer prompts (128 users)", "prompt tokens",
           [(p, 256, 128) for p in (64, 256, 1024, 2048)],
           ["64", "256", "1,024", "2,048"])]  # fmt: skip
INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
LOW, HIGH = 0.6, 2.0
WIDTH, HEIGHT, TOP, TALL, WIDE = 920, 452, 112, 268, 372


def y(ratio: float) -> float:
    return TOP + TALL * (HIGH - ratio) / (HIGH - LOW)


def text(x: float, at: float, words: str, size: int = 13, fill: str = SOFT, **more: str) -> str:
    extra = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in more.items())
    return f'<text x="{x:.1f}" y="{at:.1f}" font-size="{size}" fill="{fill}"{extra}>{words}</text>'


def panel(left: float, spec: tuple[str, str, list[Any], list[str]], data: dict[Any, Any],
          ) -> list[str]:  # fmt: skip
    title, unit, points, ticks = spec
    out = [text(left, TOP - 14, title, 14, INK, font_weight="600")]
    for tick in (0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0):
        out.append(f'<line x1="{left}" x2="{left + WIDE}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" '
                   f'stroke="{GRID}"/>')  # fmt: skip
        out.append(text(left - 8, y(tick) + 4, f"{tick:.1f}x", 12, text_anchor="end"))
    out.append(f'<line x1="{left}" x2="{left + WIDE}" y1="{y(1):.1f}" y2="{y(1):.1f}" '
               f'stroke="{SOFT}" stroke-width="1.5" stroke-dasharray="6 4"/>')  # fmt: skip
    xs = [left + 46 + i * (WIDE - 92) / (len(points) - 1) for i in range(len(points))]
    for x, name in zip(xs, ticks, strict=True):
        out.append(text(x, TOP + TALL + 20, name, 12, text_anchor="middle"))
    out.append(text(left + WIDE / 2, TOP + TALL + 40, unit, 12, text_anchor="middle"))
    for k, (setup, _, color) in enumerate(SERIES):
        at = [(x + 6 * (k - 1), data[setup, p]) for x, p in zip(xs, points, strict=True)]
        line = " ".join(f"{x:.1f},{y(r['ratio']):.1f}" for x, r in at)
        out.append(f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2" '
                   'stroke-linejoin="round" stroke-linecap="round"/>')  # fmt: skip
        for x, r in at:
            lo, hi = (y(v) for v in r["ci95"])
            caps = f"M{x:.1f} {lo:.1f}V{hi:.1f}M{x - 3:.1f} {lo:.1f}h6M{x - 3:.1f} {hi:.1f}h6"
            out.append(f'<path d="{caps}" stroke="{color}" stroke-width="1.5"/>')
            out.append(f'<circle cx="{x:.1f}" cy="{y(r["ratio"]):.1f}" r="4.5" fill="{color}" '
                       'stroke="#ffffff" stroke-width="2"/>')  # fmt: skip
        if setup == "dp2":
            x, r = at[-1]
            above = min(y(r["ratio"]), y(r["ci95"][1])) - 10
            out.append(text(x, above, f"{r['ratio']:.2f}x", 13, INK, text_anchor="middle",
                            font_weight="600"))  # fmt: skip
    return out


def main(source: Path, out: Path) -> None:
    rows = json.loads(source.read_text("utf-8"))["ratios"]
    data = {(r["setup"], tuple(r["point"])): r for r in rows}
    body = [f'<rect width="{WIDTH}" height="{HEIGHT}" fill="#ffffff"/>',
            text(24, 30, "Output tokens/s compared with TP2, the split lamport plan picks", 17, INK,
                 font_weight="600"),
            text(24, 50, "Qwen3-4B on 2x L40S, vLLM 0.34.0. Four blocks; bars show 95% intervals. "
                 "Above the dashed line is faster than TP2.")]  # fmt: skip
    x = 24.0
    for _, name, color in SERIES:
        body += [f'<circle cx="{x + 5:.1f}" cy="70" r="4.5" fill="{color}"/>',
                 text(x + 16, 74, name, 13)]  # fmt: skip
        x += 40 + 6.7 * len(name)
    body.append(f'<line x1="{x}" x2="{x + 26}" y1="70" y2="70" stroke="{SOFT}" '
                'stroke-width="1.5" stroke-dasharray="6 4"/>')  # fmt: skip
    body.append(text(x + 34, 74, "TP2 = 1.0x", 13))
    for i, spec in enumerate(PANELS):
        body += panel(64 + i * (WIDE + 80), spec, data)
    label = "DP2, PP2 and prefill/decode throughput relative to TP2, by users and prompt length"
    out.write_text(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
        f'aria-label="{label}" font-family="system-ui, -apple-system, Segoe UI, Arial, sans-serif">'
        + "\n".join(body) + "</svg>\n", "utf-8")  # fmt: skip


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
