"""Optional standard-cell sizing and ideal-wire timing for the test hardware.

Supply a local directory with the specified ASAP7 Liberty files, plain or gzipped.
Requires yosys, yosys-abc (or berkeley-abc) and OpenSTA (sta). No network or PDK
setup script. Check before using a different mapper or library revision.
"""

from __future__ import annotations

import argparse
import gzip
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
CORNERS = ("TT", "SS", "FF")
CLOCK = """create_clock -period 2000 [get_ports clk]
set_clock_uncertainty -setup 100 [get_clocks clk]
set_clock_uncertainty -hold 50 [get_clocks clk]
set inputs [get_ports {INPUTS}]
puts "count [llength $inputs]"
set_input_transition 25 $inputs
set_input_delay -clock clk -max 300 $inputs
set_input_delay -clock clk -min 100 $inputs
set_output_delay -clock clk -max 300 [all_outputs]
set_output_delay -clock clk -min -50 [all_outputs]
set_load 4 [all_outputs]
check_setup -verbose
report_checks -path_delay max -digits 3
report_checks -path_delay min -digits 3
exit
"""


def libraries(root: Path, work: Path) -> None:
    for corner in CORNERS:
        for family, rev in (
            ("INVBUF", 220122),
            ("SEQ", 220123),
            ("SIMPLE", 250407 if corner == "FF" else 211120),
        ):
            lib = root / f"asap7sc7p5t_{family}_RVT_{corner}_nldm_{rev}.lib"
            dest = work / f"{family}_{corner}.lib"
            if lib.is_file():
                shutil.copyfile(lib, dest)
            else:
                with gzip.open(str(lib) + ".gz", "rb") as inp, dest.open("wb") as out:
                    shutil.copyfileobj(inp, out)


def state(control: bool) -> str:
    top = "screen_order" if control else "memory_lane"
    names = (
        "stage group_id scan sweep address port elapsed write_back rewrite extra index last"
        if control
        else "part"
    )
    return " ".join(f"{top}/w:{name}" for name in names.split())


def prove(work: Path, port: int | None) -> None:
    """Induction over all state bits and outputs, including the hold buffers."""
    control = port is None
    regs = state(control)
    top = "screen_order" if control else "memory_lane"
    rtl = "order.v" if control else "lane.v"
    param = "" if control else f"chparam -set PORT {port} {top}"
    clear = "in_reset 1" if control else "in_clear 1 -set-at 1 in_read_test 0"
    proof = f"""
read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch SEQ_TT.lib
read_liberty -ignore_miss_func -ignore_miss_dir SIMPLE_TT.lib
read_liberty -ignore_miss_func -ignore_miss_dir INVBUF_TT.lib
read_verilog post.v
hierarchy -top {top}
proc
flatten
expose {regs}
opt_clean
rename {top} gate
design -stash netlist
read_verilog -sv {rtl}
{param}
hierarchy -top {top}
proc
memory_map
expose {regs}
opt_clean
rename {top} gold
design -copy-from netlist -as gate gate
miter -equiv -flatten -make_outputs gold gate check
hierarchy -top check
opt -full
check -assert
sat -seq 2 -set-at 1 {clear} -prove trigger 0 -verify -prove-skip 1 check
sat -seq 2 -set-at 1 trigger 0 -prove trigger 0 -verify -prove-skip 1 check
"""
    (work / "proof.ys").write_text(proof)
    log = subprocess.check_output(["yosys", "-Q", "-T", "-s", "proof.ys"], cwd=work, text=True)
    if log.count("SAT proof finished - no model found: SUCCESS!") != 2:
        raise ValueError("Expected two successful proofs")


def map_rtl(work: Path, abc: str, port: int | None) -> float:
    top = "screen_order" if port is None else "memory_lane"
    param = "" if port is None else f"chparam -set PORT {port} {top}"
    rtl = "order.v" if port is None else "lane.v"
    (work / "constraint").write_text("set_driving_cell BUFx4_ASAP7_75t_R\nset_load 4\n")
    keep = "setattr -set keep 1 " + state(port is None)
    lib = "-liberty SIMPLE_TT.lib -liberty INVBUF_TT.lib"
    (work / "map.ys").write_text(f"""read_verilog -sv {rtl}
{param}
hierarchy -check -top {top}
{keep}
synth -top {top} -noabc
check -assert
dfflibmap -liberty SEQ_TT.lib
abc -D 1200 -constr constraint -exe {abc} {lib}
stat -liberty SEQ_TT.lib {lib}
write_verilog -noattr -noexpr -nodec -simple-lhs net.v
""")
    log = subprocess.check_output(["yosys", "-Q", "-T", "-s", "map.ys"], cwd=work, text=True)
    (area,) = re.findall(r"Chip area for module .+?: ([\d.]+)", log)
    return float(area)


def pad_hold(work: Path, control: bool) -> float:
    """Delay short paths. Fail on a different netlist structure."""
    pads: list[str] = []
    area = 0.0

    def chain(pin: str, stages: int, output: str | None = None) -> str:
        nonlocal area
        cell = "HB4" if stages == 3 else "HB2"
        for i in range(stages):
            name = f"delay{len(pads)}"
            if i == stages - 1 and output is not None:
                name = output
            else:
                pads.append(f"  wire {name};")
            pads.append(f"  {cell}xp67_ASAP7_75t_R pad{len(pads)}(.A({pin}),.Y({name}));")
            area += 0.10206 if stages == 3 else 0.0729
            pin = name
        return pin

    def protect(m: re.Match[str]) -> str:
        if control:
            net = f"qtap{len(pads)}"
            pads.append(f"  wire {net};")
            chain(net, 3, m[2])
        else:
            net = chain(m[2], 1)
        return m[1] + net + ")"

    s = (work / "net.v").read_text()
    pin = "QN" if control else "D"
    pattern = rf"(DFFHQNx1_ASAP7_75t_R \w+ \([^;]*?\.{pin}\()(\w+(?:\[\d+\])?)\)"
    s, n = re.subn(pattern, protect, s)
    if n != (66 if control else 34):
        raise ValueError(f"Unexpected {pin} pin count {n}")
    if not control:
        s, n = re.subn(r"assign bad = (\w+);", lambda m: f"assign bad = {chain(m[1], 3)};", s)
        if n != 1:
            raise ValueError(f"Unexpected bad driver count {n}")
    (work / "post.v").write_text(s.replace("endmodule", "\n".join(pads) + "\nendmodule"))
    return area


def timing(work: Path, control: bool, corner: str) -> tuple[float, float]:
    top = "screen_order" if control else "memory_lane"
    inputs = (
        "reset start complete extended"
        if control
        else "clear write_test read_test pattern* inverse row* "
        "pair_id* plane* beat* walking* fifo_out* memory_in*"
    )
    count = 4 if control else 2113
    header = (
        f"foreach lib [glob *_{corner}.lib] {{ read_liberty $lib }}\n"
        f"read_verilog post.v\nlink_design {top}\n"
    )
    (work / "case.tcl").write_text(header + CLOCK.replace("INPUTS", inputs))
    out = subprocess.check_output(
        ["sta", "-no_init", "-exit", "case.tcl"], cwd=work, text=True, stderr=subprocess.STDOUT
    )
    if f"count {count}\n" not in out or re.search(r"warning|error|unsupported|violated", out, re.I):
        raise RuntimeError(out)
    setup, hold = re.findall(r"(-?[\d.]+)\s+slack \(MET\)", out)
    return float(setup), float(hold)


def run(root: Path, *, verify: bool = False, lane: int | None = None) -> None:
    abc = shutil.which("yosys-abc") or shutil.which("berkeley-abc")
    if not abc or not re.fullmatch(r"[/a-zA-Z0-9._+-]+", abc):
        raise ValueError(
            "Put yosys-abc on PATH in a directory without spaces or shell metacharacters."
        )
    results: dict[str, list[tuple[float, float]]] = {c: [] for c in CORNERS}
    areas = []
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        libraries(root, work)
        for name in ("lane.v", "order.v"):
            shutil.copyfile(HERE / name, work / name)
        for port in [lane] if lane is not None else [None, *range(16)]:
            control = port is None
            base = map_rtl(work, abc, port)
            area = base + pad_hold(work, control)
            if control or verify:
                prove(work, port)
            areas.append(area)
            print(
                "controller" if control else f"port {port}",
                f"{base:.6f} -> {area:.6f} um^2",
                flush=True,
            )
            for c in CORNERS:
                results[c].append(timing(work, control, c))
    if lane is not None:
        return
    print(
        "area um^2",
        f"{sum(areas):.6f}",
        "with 16 worst lanes",
        f"{areas[0] + 16 * max(areas[1:]):.6f}",
    )
    for c, items in results.items():
        print(c, "setup and hold ps", min(x for x, _ in items), min(y for _, y in items))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib_dir", type=Path)
    parser.add_argument("--prove", action="store_true", help="Also prove each of the 16 data lanes")
    parser.add_argument("--lane", type=int, choices=range(16), help="Only this lane")
    options = parser.parse_args()
    run(options.lib_dir, verify=options.prove, lane=options.lane)
