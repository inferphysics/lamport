"""Screen the mapped parity logic against three pinned TT Liberty files.

No routing, input driver, clock tree, hold or PVT closure. Only understands
this library revision and the single-bit cells produced by map.sh.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_left
from collections import defaultdict
from functools import lru_cache
from pathlib import Path


def parts(text, name, indent):
    space = " " * indent
    return re.findall(rf"^{space}{name} \((\w*)\) \{{\n(.*?)^{space}\}}", text, re.M | re.S)


def axis(s):
    return [float(a) for a in s.split(",")]


def lut(timing, kind):
    for _, group in parts(timing, kind, 8):
        xs, ys, *data = map(axis, re.findall(r'"([^"]*)"', group))
        assert len(data) == len(xs) == 7 and all(len(row) == len(ys) == 7 for row in data)
        yield xs, ys, data


def intrinsics(names):
    # Run in the same directory as area.py. Recheck the pinned libraries.
    from area import areas

    assert names <= areas().keys()
    cells = {}
    for filename in ("SIMPLE", "INVBUF", "SEQ"):
        lib = Path("lib", filename + ".lib").read_text()
        assert 'time_unit : "1ps"' in lib and "capacitive_load_unit (1,ff)" in lib
        for cell, data in parts(lib, "cell", 2):
            if cell not in names:
                continue
            result = None
            cap, delay, slew, setup = {}, [], [], []
            for pin, body in parts(data, "pin", 4):
                if "direction : output;" in body:
                    assert result is None
                    result = pin
                else:
                    values = re.findall(r"^      capacitance : ([\d.]+);", body, re.M)
                    assert len(values) == 1
                    cap[pin] = float(values[0])
                for _, arc in parts(body, "timing", 6):
                    if "timing_type : setup_rising;" in arc:
                        for sign in ("rise", "fall"):
                            setup.extend(lut(arc, sign + "_constraint"))
                    for sign in ("rise", "fall"):
                        delay.extend(lut(arc, "cell_" + sign))
                        slew.extend(lut(arc, sign + "_transition"))
            assert result is not None
            assert delay and len(delay) == len(slew)
            assert bool(setup) == ("CLK" in cap) == cell.startswith("DFF")
            cells[cell] = result, cap, {"delay": delay, "slew": slew, "setup": setup}
    assert names == cells.keys()
    return cells


def bound(table, u, v):
    # Take the worst knot up to and including the upper neighbor on both
    # axes. This includes all four corners of any internal interpolation.
    # Use the first row/column for requests below the first knot.
    xs, ys, values = table
    i, j = bisect_left(xs, u), bisect_left(ys, v)
    if i == len(xs) or j == len(ys):
        raise ValueError(f"out of range: {u:.3f} x {v:.3f}")
    return max(max(row[: j + 1]) for row in values[: i + 1])


def path(top, library, wire, edge=40.0):
    @lru_cache(None)
    def maximum(cell, which, u, v):
        return max(bound(table, u, v) for table in library[cell][2][which])

    arrival, gates = {}, {}
    ends = []
    load = defaultdict(float)
    for p in top["ports"].values():
        if p["direction"] == "input":
            for net in p["bits"]:
                arrival[net] = 0.0, edge, 0
        else:
            for net in p["bits"]:
                ends.append((net, None))
                load[net] += 2.0
    for info in top["cells"].values():
        cell = info["type"]
        if cell == "$scopeinfo":
            continue
        out, caps, _ = library[cell]
        links = info["connections"]
        assert caps.keys() | {out} == links.keys()
        (q,) = links[out]
        pred = []
        for pin, ff in caps.items():
            (b,) = links[pin]
            load[b] += ff
            if pin != "CLK":
                pred.append(b)
        if cell.startswith("DFF"):
            (d,) = pred
            ends.append((d, cell))
            pred = []
        assert q not in gates
        gates[q] = cell, pred

    def discover(net):
        if net in arrival:
            return arrival[net]
        cell, pred = gates[net]
        time, slew, depth = 0.0, edge if not pred else 0.0, 0
        for key in pred:
            t, s, n = discover(key)
            time, slew, depth = max(time, t), max(slew, s), max(depth, n)
        cap = load[net] + wire
        delay = maximum(cell, "delay", slew, cap)
        transition = maximum(cell, "slew", slew, cap)
        arrival[net] = time + delay, transition, depth + 1
        return arrival[net]

    slow = 0.0
    for net, endpoint in ends:
        time, slew, _ = discover(net)
        if endpoint:
            time += maximum(endpoint, "setup", slew, edge)
        slow = max(slow, time)
    assert gates.keys() <= arrival.keys()
    total = sum(load.values()) + len(gates) * wire
    # Assume one 0->1 charge per cell net every nanosecond at 0.77 V.
    # Include the pin input loads but no upstream wires. W across 16 ports.
    dynamic = 16 * total * 1e-15 * 0.77**2 * 1e9
    return dict(
        endpoints=len(ends),
        depth=max(v[2] for v in arrival.values()),
        max_ps=slow,
        max_slew_ps=max(v[1] for v in arrival.values()),
        charge_w=dynamic,
    )


if __name__ == "__main__":
    data = json.loads(Path("stripe_port.json").read_bytes())["modules"]["stripe_port"]
    lib = intrinsics({v["type"] for v in data["cells"].values()} - {"$scopeinfo"})
    for budget in (1.0, 3.0, 6.0):
        try:
            print(budget, path(data, lib, budget))
        except ValueError as exc:
            if budget < 6.0 or "out of range:" not in str(exc):
                raise
            print(budget, "No estimate.", exc)
