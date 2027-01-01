"""Check slow-corner drive on the local wires from one burst register.

Use the ASAP7 RVT SS cell tables for delay/slew vs load. Add distributed
wire resistance in series. Report estimates for named paths, separately
from the ideal-wire gate check. Units ps, fF, ohm and um.
"""

from __future__ import annotations

import argparse
import math
import runpy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


@dataclass(frozen=True)
class Cell:
    area: float
    cap: float
    limit: float
    blocks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]

    def evaluate(self, slew: float, load: float) -> tuple[float, float]:
        """Upper envelope of the two polarities at the same transition and load."""
        vals = []
        for tbl in ("cell_rise", "cell_fall", "rise_transition", "fall_transition"):
            xs, ys, z = self.blocks[tbl]
            if slew > xs[-1] or load > min(ys[-1], self.limit):
                raise ValueError((slew, load))
            vals.append(float(np.interp(slew, xs, [np.interp(load, ys, r) for r in z])))
        return max(vals[:2]), max(vals[2:])


def parse(raw: str, name: str) -> Cell:
    body = raw.split(f"  cell ({name}_ASAP7_75t_R) {{", 1)[1].split("\n  }", 1)[0]

    def number(key: str) -> float:
        return float(
            next(line for line in body.splitlines() if line.strip().startswith(key + " : "))
            .split(":")[1]
            .strip()
            .rstrip(";")
        )

    def row(line: str) -> np.ndarray:
        return np.array([float(x) for x in line.split('"')[1].split(",")])

    blocks = {}
    for tbl in ("cell_rise", "cell_fall", "rise_transition", "fall_transition"):
        section = body.split(" " + tbl + " (", 1)[1].split("}", 1)[0]
        x, y = [row(v) for v in section.splitlines() if "index_" in v]
        z = np.stack([row(v) for v in section.split("values (", 1)[1].splitlines() if '"' in v])
        assert z.shape == (len(x), len(y))
        blocks[tbl] = (x, y, z)
    return Cell(number("area"), number("capacitance"), number("max_capacitance"), blocks)


def load_lib(root: Path) -> dict[str, Cell]:
    tools = runpy.run_path(str(Path(__file__).resolve().parents[1] / "screen/synth.py"))
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        tools["libraries"](root, d)
        text = (d / "INVBUF_SS.lib").read_text()
        return {k: parse(text, k) for k in ("BUFx4", "BUFx8", "BUFx12", "BUFx16f", "BUFx24")}


def hop(
    buf: Cell,
    slew: float,
    length: float,
    extra: float,
    *,
    r: float,
    c: float,
    scale: float = 1.0,
    via: float = 0.0,
) -> tuple[float, float, float]:
    """Use the full wire load on the cell. Put lumped extras at the far end."""
    lump = c * length + extra
    delay, edge = buf.evaluate(slew, lump)
    tau = (r * length * (0.5 * c * length + extra) + via * lump) / 1000
    return scale * delay + math.log(2) * tau, math.hypot(scale * edge, math.log(9) * tau), lump


def trunk(
    length: float, *, copies: int = 2, tap: float = 4.0, resistance: float = 24.0
) -> tuple[float, float, float, float]:
    """One active run and an equal-length idle-wafer stub.

    Put the whole unused branch capacitance at the far end, plus both
    sides of each join, three ties and four inactive/receiver pins.
    Return far load in fF, distributed R and C per um, lumped series ohm.
    """
    if length <= 0 or copies not in (1, 2) or min(tap, resistance) < 0:
        raise ValueError
    r, c = 8.89556 / copies, 0.0928446 * copies
    lands = 2 * 2 * (12 + 0.32) + 3 * 20 * 0.2
    return lands + 4 * tap + length * c, r, c, resistance


def serial(lib: dict[str, Cell]) -> None:
    """Length and pin-loading sensitivity at the worst tabulated input edge."""
    for copies, tap, length in (
        (1, 4, 145),
        (2, 4, 145),
        (2, 4, 156),
        (2, 4, 168),
        (2, 6, 145),
        (2, 6, 156),
        (2, 8, 145),
    ):
        extra, r, c, resistance = trunk(length, copies=copies, tap=tap)
        d, s, load = hop(lib["BUFx24"], 320, length, extra, r=r, c=c, scale=2, via=resistance)
        print(
            "two runs, copies/pin/um",
            copies,
            tap,
            length,
            "ps delay/edge, fF",
            round(d, 3),
            round(s, 3),
            round(load, 3),
        )
        # A check on this specific library. Not a process guarantee.
        assert (s <= 320) == (
            copies == 2 and ((length <= 156 and tap == 4) or (length <= 145 and tap == 6))
        )


def sweep(lib: dict[str, Cell]) -> None:
    """Side inputs are at the 7 nm cell pins. Scale the memory buffer delays by two."""
    buf = lib["BUFx4"]
    a, b = buf.evaluate(80, 23.04), buf.evaluate(80, 46.08)
    print(
        "BUFx4 incremental resistance, delay and slew in ohms",
        (b[0] - a[0]) * 1000 / 23.04 / math.log(2),
        (b[1] - a[1]) * 1000 / 23.04 / math.log(9),
    )
    serial(lib)
    # Control: isolate the idle branch and retain its tap.
    # Two contacts on each of two boundaries, three cross-ties,
    # two wafer taps and two logic-side loads (4 fF each).
    pads = 2 * 2 * (12 + 0.32) + 3 * 20 * 0.2
    full = pads + 4 * 4
    for length in (145, 156, 168):
        for transition in (120, 320):
            d, s, load = hop(
                lib["BUFx24"],
                transition,
                length,
                full,
                r=8.89556,
                c=0.0928446,
                scale=2,
                via=24,
            )
            print(
                "loaded",
                length,
                "um, input",
                transition,
                "ps, delay and edge ps",
                round(d, 3),
                round(s, 3),
                "fF",
                round(load, 3),
            )
            assert (s <= 320) == (length < 168)
    # 1.2 V is the switching energy check for the risers only.
    # M9 0.63 V test with the 10-90% transition from the library.
    for length, extra, key in (
        (168, 61.28, "BUFx24"),
        (196, 61.28, "BUFx24"),
        (210, 61.28, "BUFx24"),
        (168, 61.28, "BUFx8"),
        (168, 2 * 61.28, "BUFx24"),
    ):
        d, s, load = hop(lib[key], 120, length, extra, r=8.89556, c=0.0928446, scale=2, via=24.0)
        print("serial", key, length, "um", load, "fF", round(d, 3), "ps", round(s, 3), "ps edge")
    print(
        "Logic skip buffer, 110 um, ps, ps, fF",
        hop(lib["BUFx4"], 120, 110, 4, r=8.89556, c=0.0928446),
    )
    # Longest trunk, with no tap loads at all, still has a slew problem.
    print(
        "Single-ended M6, no taps, ps, ps and fF",
        hop(lib["BUFx24"], 120, 738, 0, r=11.8796, c=0.187426, scale=2),
    )
    for k in ("BUFx4", "BUFx24"):
        print(k, "area", lib[k].area, "um2, input", lib[k].cap, "fF")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lib", type=Path)
    sweep(load_lib(ap.parse_args().lib))
