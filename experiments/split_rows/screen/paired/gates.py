"""Check the order and timing logic, plus a separate bank decoder.

Use the same Liberty files and library subsets as ../synth.py.
Check a 1 GHz launch and sampling slice plus 500 MHz control.
The full path includes one representative decoder. Price another 64
standalone decoders, one per port and plane, counting the sample twice.
"""

from __future__ import annotations

import argparse
import re
import runpy
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
BASE = runpy.run_path(str(HERE.parent / "synth.py"))
ORDER = "stage group_id scan sweep address port elapsed extra step sub burst index last"
ROOT = "tick layer which half dwell wait_left"
STATE = ["o_" + k for k in ORDER.split()] + ["t_" + k for k in ROOT.split()]
INPUTS = "reset start swap force_cold full_open short_chain links_only"
CONTROL = "raw_test"
DECODE = "test_decode"
PHASE = "shift_pair"
LIBS = "-liberty SIMPLE_TT.lib -liberty INVBUF_TT.lib"


def yosys(work: Path, name: str, script: str) -> str:
    (work / name).write_text(script)
    return subprocess.check_output(["yosys", "-QT", "-s", name], cwd=work, text=True)


def prepare(work: Path) -> None:
    # Give each state variable a simple identifier before mapping. The
    # functional comparison exposes these same bits on gold and gate.
    for rtl in ("order.v", "timing.v", "raw.v", "shift.v"):
        shutil.copyfile(HERE / rtl, work / rtl)
    lines = [
        "read_verilog -sv order.v timing.v raw.v",
        "hierarchy -top raw_test",
        "proc",
        "flatten",
        "opt_clean",
        "cd raw_test",
    ]
    for name in STATE:
        instance = "order_unit" if name[0] == "o" else "root_unit"
        lines.append(f"rename {instance}.{name[2:]} {name}")
    lines.extend(["cd ..", "write_verilog -noattr whole.v"])
    yosys(work, "join.ys", "\n".join(lines) + "\n")
    (work / "constraint").write_text("set_driving_cell BUFx4_ASAP7_75t_R\nset_load 4\n")


def pad(work: Path, flops: int) -> float:
    """Add a three-HB4 chain after each register, as in the base controller."""
    pads: list[str] = []

    def protect(m: re.Match[str]) -> str:
        tap = f"tap{len(pads)}"
        name = tap
        pads.append(f"  wire {tap};")
        for j in range(3):
            pin = m[2] if j == 2 else f"delay{len(pads)}"
            if j != 2:
                pads.append(f"  wire {pin};")
            pads.append(f"  HB4xp67_ASAP7_75t_R pad{len(pads)}(.A({name}),.Y({pin}));")
            name = pin
        return m[1] + tap + ")"

    pattern = r"(DFFHQNx1_ASAP7_75t_R \w+ \([^;]*?\.QN\()(\w+(?:\[\d+\])?)\)"
    code, n = re.subn(pattern, protect, (work / "net.v").read_text())
    if n != flops:
        raise ValueError(f"Unexpected number of mapped flops: {n}")
    (work / "post.v").write_text(code.replace("endmodule", "\n".join(pads) + "\nendmodule"))
    return n * 3 * 0.10206


def build(work: Path, abc: str, top: str) -> float:
    ctl = top == CONTROL
    phase = top == PHASE
    rtl = "whole.v" if ctl else "shift.v" if phase else "timing.v"
    names = STATE if ctl else ["prev", "odd", "older"] if phase else []
    state = " ".join(f"{top}/w:{name}" for name in names)
    keep = "setattr -set keep 1 " + state if state else ""
    script = f"""read_verilog -sv {rtl}
hierarchy -check -top {top}
{keep}
synth -top {top} -noabc
check -assert
dfflibmap -liberty SEQ_TT.lib
abc -D 1200 -constr constraint -exe {abc} {LIBS}
stat -liberty SEQ_TT.lib {LIBS}
write_verilog -noattr -noexpr -nodec -simple-lhs net.v
"""
    run = yosys(work, "map.ys", script)
    (area,) = re.findall(r"Chip area for module .+?: ([\d.]+)", run)
    cells = float(area)
    if state:
        cells += pad(work, 166 if ctl else 96)
    else:
        if "DFF" in (work / "net.v").read_text():
            raise ValueError("Expected a combinational decoder")
        shutil.copyfile(work / "net.v", work / "post.v")
    expose = "expose " + state if state else ""
    steps = (
        "sat -seq 2 -set-at 1 in_reset 1 -prove trigger 0 -verify -prove-skip 1 check\n"
        "sat -seq 2 -set-at 1 trigger 0 -prove trigger 0 -verify -prove-skip 1 check"
        if ctl
        else "sat -prove trigger 0 -verify check"
    )
    if phase:
        steps = (
            "sat -seq 4 -set in_next_pair 1 -prove trigger 0 -verify -prove-skip 3 check\n"
            "sat -seq 2 -set-at 1 trigger 0 -prove trigger 0 -verify -prove-skip 1 check"
        )
    proof = f"""
read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch SEQ_TT.lib
read_liberty -ignore_miss_func -ignore_miss_dir SIMPLE_TT.lib
read_liberty -ignore_miss_func -ignore_miss_dir INVBUF_TT.lib
read_verilog post.v
hierarchy -top {top}
proc
flatten
{expose}
opt_clean
rename {top} gate
design -stash netlist
read_verilog -sv {rtl}
hierarchy -top {top}
proc
memory_map
{expose}
opt_clean
rename {top} gold
design -copy-from netlist -as gate gate
miter -equiv -flatten -make_outputs gold gate check
hierarchy -top check
opt -full
check -assert
{steps}
"""
    proofs = yosys(work, "check.ys", proof)
    if proofs.count("SAT proof finished - no model found: SUCCESS!") != 1 + int(bool(state)):
        raise ValueError("Unexpected proof count")
    print(top, f"{cells:.6f} um^2 with buffers", flush=True)
    return cells


def timing(work: Path, top: str, corner: str) -> tuple[float, float]:
    ctl = top == CONTROL
    clock = BASE["CLOCK"].replace("INPUTS", INPUTS if ctl else "code*")
    if top == PHASE:
        clock = BASE["CLOCK"].replace("INPUTS", "next_pair launch* sense*")
        clock = clock.replace("period 2000", "period 1000")
        clock = clock.replace("-setup 100", "-setup 60").replace("-hold 50", "-hold 25")
        clock = clock.replace("-max 300", "-max 180").replace("-min 100", "-min 80")
        clock = clock.replace("-min -50", "-min -25")
    elif not ctl:
        # Virtual clock at the endpoints of a combinational path.
        clock = clock.replace(" [get_ports clk]", " -name clk")
    head = (
        f"foreach lib [glob *_{corner}.lib] {{ read_liberty $lib }}\n"
        f"read_verilog post.v\nlink_design {top}\n"
    )
    (work / "case.tcl").write_text(head + clock)
    out = subprocess.check_output(
        ["sta", "-no_init", "-exit", "case.tcl"], cwd=work, text=True, stderr=subprocess.STDOUT
    )
    count = 7 if ctl else 49 if top == PHASE else 4
    if f"count {count}\n" not in out or re.search(r"warning|error|unsupported|violated", out, re.I):
        raise RuntimeError(out)
    setup, hold = re.findall(r"(-?[\d.]+)\s+slack \(MET\)", out)
    return float(setup), float(hold)


def run(lib_dir: Path) -> None:
    abc = shutil.which("yosys-abc") or shutil.which("berkeley-abc")
    if not abc or not re.fullmatch(r"[/a-zA-Z0-9._+-]+", abc):
        raise ValueError("Need a simple path to yosys-abc")
    with TemporaryDirectory() as root:
        work = Path(root)
        BASE["libraries"](lib_dir, work)
        prepare(work)
        area = 0.0
        for top, copies in ((CONTROL, 1), (DECODE, 4 * 16), (PHASE, 65 * 16)):
            area += copies * build(work, abc, top)
            for corner in BASE["CORNERS"]:
                print(corner, *timing(work, top, corner))
    # Single largest lane from ../synth.py and the three routed monitor types.
    total = (area + 2 * 16 * 1031.199660) / 0.40
    total += 4 * 9.936 * 9.990 + 4 * 8.640**2 + 128 * 6.912 * 8.640
    print(f"Controls {area:.6f} um^2, total with lanes and monitors {total / 1e6:.9f} mm^2")
    assert total < 290000


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib_dir", type=Path)
    run(parser.parse_args().lib_dir)
