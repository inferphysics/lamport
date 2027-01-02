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


def parse(raw: str, name: str, arc: int = 0) -> Cell:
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

    caps = [
        float(v.split(":")[1].strip().rstrip(";"))
        for v in body.splitlines()
        if v.strip().startswith("capacitance : ")
    ]
    blocks = {}
    for tbl in ("cell_rise", "cell_fall", "rise_transition", "fall_transition"):
        section = body.split(" " + tbl + " (")[arc + 1].split("}", 1)[0]
        x, y = [row(v) for v in section.splitlines() if "index_" in v]
        z = np.stack([row(v) for v in section.split("values (", 1)[1].splitlines() if '"' in v])
        assert z.shape == (len(x), len(y))
        blocks[tbl] = (x, y, z)
    return Cell(number("area"), caps[arc], number("max_capacitance"), blocks)


def load_lib(root: Path) -> dict[str, Cell]:
    tools = runpy.run_path(str(Path(__file__).resolve().parents[1] / "screen/synth.py"))
    with TemporaryDirectory() as tmp:
        d = Path(tmp)
        tools["libraries"](root, d)
        text = (d / "INVBUF_SS.lib").read_text()
        lib = {k: parse(text, k) for k in ("BUFx4", "BUFx8", "BUFx12", "BUFx16f", "BUFx24")}
        other = (d / "SIMPLE_SS.lib").read_text()
        for arc in (0, 1):
            lib[f"AND{arc}"] = parse(other, "AND2x2", arc)
        return lib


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
    """One pair of pads and through-silicon vias, plus a cross-tie at each end.

    Count both receivers and two inactive outputs. Put the entire tap
    load at the far end for timing even on a wire driven from that end.
    """
    if length <= 0 or copies not in (1, 2) or min(tap, resistance) < 0:
        raise ValueError
    r, c = 8.89556 / copies, 0.0928446 * copies
    lands = 2 * (3 + 0.32) + 2 * 10 * 0.2
    return lands + 4 * tap, r, c, resistance


def select(
    lib: dict[str, Cell],
    *,
    pairs: int = 66,
    gate: float = 1.5,
    branches: int = 3,
    span: float = 50,
    arc: int = 0,
) -> tuple[float, ...]:
    """One pulse tree per physical phase, eight in each tile.

    A root buffer feeds local branches along the tile. One AND per
    physical group masks this phase with the stable page decode. Each
    AND drives four switches on each of two mats. Count wire capacitance
    across the full tile width. Conservative series resistance to the
    far endpoint, including the load on the other side of the source.
    """
    if min(branches, pairs, span, gate) <= 0 or arc not in (0, 1):
        raise ValueError
    a, b, g = lib["BUFx8"], lib["BUFx8"], lib[f"AND{arc}"]
    opt = dict(r=11.8796, c=0.187426, scale=2.0)
    pin = max(lib["AND0"].cap, lib["AND1"].cap) * 2
    # Root, then one branch per section, then a local leaf.
    d, s, f = hop(a, 320, 108, 2 * b.cap * branches, **opt)
    n = math.ceil(pairs / branches)
    u, t, h = hop(b, s, 108 / branches, n * pin, **opt)
    p, e, leaf = hop(g, t, span, 8 * gate, **opt)
    # The static page select sees at most five groups per tile.
    w, j, k = hop(b, 320, 108, 8 * math.ceil(pairs / 16) * pin, **opt)
    tree = 8 * (a.area + branches * b.area + pairs * g.area)
    # 16 group and 8 phase registers, each preceded by one decode
    # gate, plus 16 buffers for the vertical page nets.
    area = (tree + 24 * (0.2916 + 0.10206) + 16 * b.area) * (12 / 7) ** 2 / 0.4
    cap = f + h * branches
    active = 16 * cap + pairs * leaf
    # Worst page address activity including unbalanced group sets.
    watts = 16 * 8 * (active / 4 + 16 * k / 32) * 0.77**2 / 1e6
    return d, s, u, t, p, e, w, j, cap, leaf, k, area, watts


def sweep(lib: dict[str, Cell]) -> None:
    buf = lib["BUFx4"]
    a, b = buf.evaluate(80, 23.04), buf.evaluate(80, 46.08)
    print(
        "BUFx4 incremental resistance, delay and slew in ohms",
        (b[0] - a[0]) * 1000 / 23.04 / math.log(2),
        (b[1] - a[1]) * 1000 / 23.04 / math.log(9),
    )
    for copies, tap, length in (
        (1, 4, 132),
        (2, 4, 132),
        (2, 4, 156),
        (2, 8, 132),
        (2, 8, 168),
        (1, 12, 240),
        (2, 12, 240),
    ):
        far, r, c, via = trunk(length, copies=copies, tap=tap)
        d, s, load = hop(lib["BUFx24"], 320, length, far, r=r, c=c, scale=2, via=via)
        print("serial copies/pin/um", copies, tap, length, "ps delay/edge, fF", d, s, load)
        if tap == 4 and length <= 156:
            assert d < 500 and s < 320

    for opts in ({}, {"branches": 2}, {"branches": 4}, {"gate": 2.0}, {"gate": 3}, {"span": 64}):
        for arc in (0, 1):
            result = select(lib, arc=arc, **opts)
            d, s, u, t, p, e, w, j, cap, leaf, page, area, power = result
            print("select", opts, arc, "edges", s, t, e, j)
            print(
                "ps to last edge, page edge, fF, um2, W",
                d + u + p + e,
                w + j,
                cap,
                leaf,
                page,
                area,
                power,
            )
            if not opts:
                # Launch the nominal phase ~0.21 ns after the pack
                # boundary, then trim by path. Before trim, check
                # the nominal delay and the full transition length.
                print("phase flight, AND input / output 50% ps", d + u, d + u + p)
                assert max(s, t, e, j) < 320 and w + j < 750
                assert abs(212.5 + d + u + p - 937.5) < 90
                assert 937.5 - 90 - p - t > 375
                assert 212.5 + d + u + p + e < 1312.5
    print("Logic skip buffer, 110 um, ps, ps, fF", hop(buf, 120, 110, 4, r=8.89556, c=0.0928446))
    for k in ("BUFx4", "BUFx12", "BUFx16f", "BUFx24"):
        print(k, "area", lib[k].area, "um2, input", lib[k].cap, "fF")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("lib", type=Path)
    sweep(load_lib(ap.parse_args().lib))
