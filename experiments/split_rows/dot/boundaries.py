"""Check the fixed pin map and one-step setup/hold bounds on adjacent blocks.

Run with run.sh from a new build directory. Units are ps, fF and nm.
"""

from __future__ import annotations

import re
from itertools import pairwise
from pathlib import Path

PATCH, FEED, END = "patch", "feed", "finish_dot"
SIZES = {PATCH: (35424, 35640), FEED: (35424, 2700), END: (17712, 55080)}
CORNERS = ("ss", "ff", "tt")
SLACK = re.compile(r"(-?[\d.]+)\s+slack \((?:VIOLATED|MET)\)")


def pins(name: str) -> dict[str, tuple[str, int, int]]:
    text = (Path(name) / "lane.def").read_text()
    w, h = SIZES[name]
    assert f"DIEAREA ( 0 0 ) ( {w} {h} ) ;" in text
    ports = text.split("\nPINS ")[1].split("END PINS")[0]
    found = {}
    for line in ports.split("\n    - ")[1:]:
        if "USE SIGNAL" in line or "USE CLOCK" in line:
            key = line.split()[0]
            match = re.search(r"\+ LAYER (M\d+) .*?\+ FIXED \( (\d+) (\d+) \)", line, re.DOTALL)
            assert match and key not in found, key
            found[key] = (match[1], int(match[2]), int(match[3]))
    return found


def wiring() -> None:
    p, f, e = (pins(d) for d in SIZES)
    assert (len(p), len(f), len(e)) == (469, 50, 140)
    for left, right, n in (
        ("left", "right", 16),
        ("first", "next_first", 2),
        ("shift", "next_shift", 2),
    ):
        for i in range(n):
            layer, x, y = p[f"{left}[{i}]"]
            assert layer == "M4" and x == 42
            assert p[f"{right}[{i}]"] == (layer, 35424 - x, y)

    def pair(lo: str, hi: str, j: int) -> int:
        layer, x, y = p[f"{lo}[{j}]"]
        assert layer == "M5" and y == 42
        assert p[f"{hi}[{j}]"] == (layer, x, 35640 - y)
        return x

    occupied = set()
    assert f["clk"][2] != f["paths"][2]
    for i in range(16):
        x = pair("down", "up", i)
        assert f[f"x[{i}]"] == ("M5", x, 2700 - 42)
        assert f[f"z[{i}]"] == ("M5", x, 42)
        assert f[f"y[{i}]"] == ("M5", x + 1440, 2700 - 42)
        assert e[f"scale[{i % 8}]"] == ("M5", x + 1440 - (i // 8) * 17712, 55080 - 42)
        occupied.update([x, x + 1440])
    drains = set()
    assert len(occupied) == 32
    for col in range(2):
        for suffix, width, off in (("a", 50, 0), ("b", 49, 1)):
            for i in range(width):
                x = pair("row_" + suffix, "drain_" + suffix, col * width + i)
                local = x - 17712 * col
                assert e[f"{suffix}[{i + off}]"] == ("M5", local, 55080 - 42)
                assert x not in occupied
                occupied.add(x)
                drains.add(x)
    assert len(occupied) == 230
    assert len(drains) == 198
    order = sorted(drains)
    assert min(b - a for a, b in pairwise(order)) == 96
    # Check both reserved tracks and actual routes, including power and vias.
    text = (Path(FEED) / "lane.def").read_text()
    for low, high in ((3312, 12744), (21024, 30456)):
        assert f"LAYER M5 RECT ( {low} 0 ) ( {high} 2700 )" in text
        wires = [x for x in drains if low + 12 <= x <= high - 12]
        assert len(wires) == 99 and all(x % 48 == 12 for x in wires)
    n = 0
    for line in text.split("SPECIALNETS 2 ;")[1].splitlines():
        if re.search(r"\bM5\b|VIA45|VIA56", line):
            xs = re.findall(r"\( (\d+) ", line)
            assert xs and len(set(xs)) == 1, line
            sep = min(abs(int(xs[0]) - x) for x in drains)
            assert sep >= (144 if "STRIPE" in line else 96)
            n += 1
    assert n >= 96
    print("234 repeated pins checked, including 198 drain wires reserved on M5")


def timing(name: str) -> dict[str, tuple[float, float, float, float]]:
    folder = Path(name)
    log = (folder / "layout.log").read_text()
    assert (folder / "lane.drc").stat().st_size == 0
    assert all(f"All shapes on net {n} are connected." in log for n in ("VDD", "VSS"))
    rows = (folder / "boundary.log").read_text()
    assert "VIOLATED" not in rows.split("Xfer ")[0]
    assert len(rows.split("Xfer ")) == 7
    bounds = {}
    for c in CORNERS:
        slacks = SLACK.findall(log.split(f"Timing {c}\n")[1].split("Timing ")[0])
        assert len(slacks) == 2 and min(map(float, slacks)) >= 0
        lib = (folder / f"{c}.lib").read_text()
        caps = re.findall(r'pin\("(.*?)"\) \{\s*direction : input;\s*capacitance : ([0-9.]+)', lib)
        assert len(caps) == {PATCH: 236, FEED: 35, END: 109}[name]
        load = max(float(val) for key, val in caps if key not in ("paths", "clk"))
        slew = (folder / f"out-{c}-max.txt").read_text()
        transitions = [float(s.split()[0]) for s in slew.splitlines() if "(out)" in s]
        assert len(transitions) == 2 * {PATCH: 234, FEED: 16, END: 32}[name]
        if name != END:
            assert max(transitions) <= 150
        basis = []
        for mode in ("max", "min"):
            data = rows.split(f"Xfer {c} {mode}\n")[1].split("Xfer ")[0]
            to_port, from_port = map(float, SLACK.findall(data))
            basis.extend([to_port, from_port])
        period = 1000 if name == END else 500
        # Latest output/arrival, earliest output/allowed arrival.
        bounds[c] = (period - basis[0], basis[1], basis[2], -basis[3])
        print(name, c, "input fF", load, "slew ps", max(transitions))
        assert load + 1.0 < 3.5
    return bounds


def main() -> None:
    wiring()
    data = {k: timing(k) for k in SIZES}
    for a, b in ((PATCH, PATCH), (PATCH, FEED), (FEED, PATCH), (PATCH, END)):
        for c in CORNERS:
            # Check the worst pin of either block. Reserve a separate 5 ps for the join.
            tx, rx = data[a][c], data[b][c]
            setup = rx[1]
            if b == END:
                setup -= 500
            setup -= tx[0] + (50 if b == END else 25) + 5
            hold = tx[2] - rx[3] - (25 if b == END else 18 if FEED in (a, b) else 12.5)
            print(a, b, c, "setup and hold ps", round(setup, 3), round(hold, 3))
            assert min(setup, hold) > 0


if __name__ == "__main__":
    main()
