"""Synthesize one prefetch lane and prove the buffered gate netlist equivalent."""

from __future__ import annotations

import argparse
import os
import re
import runpy
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
TOOLS = runpy.run_path(str(HERE.parent / "screen/synth.py"))


def synth(work: Path, abc: str) -> float:
    (work / "constraint").write_text("set_driving_cell BUFx4_ASAP7_75t_R\nset_load 4\n")
    lib = "-liberty SIMPLE_TT.lib -liberty INVBUF_TT.lib"
    (work / "map.ys").write_text(f"""read_verilog -sv burst8.v
hierarchy -check -top burst8
setattr -set keep 1 burst8/w:bits
synth -top burst8 -noabc
check -assert
dfflibmap -liberty SEQ_TT.lib
abc -D 400 -constr constraint -exe {abc} {lib}
stat -liberty SEQ_TT.lib {lib}
write_verilog -noattr -noexpr -nodec -simple-lhs net.v
""")
    log = subprocess.check_output(["yosys", "-Q", "-T", "-s", "map.ys"], cwd=work, text=True)
    (area,) = re.findall(r"Chip area for module .+?: ([\d.]+)", log)
    pads: list[str] = []

    def protect(m: re.Match[str]) -> str:
        tap = f"tap{len(pads)}"
        pads.append(f"  wire {tap};")
        pads.append(f"  HB4xp67_ASAP7_75t_R pad{len(pads)}(.A({tap}),.Y({m[2]}));")
        return m[1] + tap + ")"

    pattern = r"(DFFHQNx1_ASAP7_75t_R \w+ \([^;]*?\.QN\()(\w+(?:\[\d+\])?)\)"
    out, n = re.subn(pattern, protect, (work / "net.v").read_text())
    if n != 16:
        raise ValueError(f"Expected 16 registered outputs, found {n}")
    (work / "post.v").write_text(out.replace("endmodule", "\n".join(pads) + "\nendmodule"))
    return float(area) + n * 0.10206


def prove(work: Path) -> None:
    # No reset required. After one parallel load followed by eight
    # serial inputs and a commit both state vectors are defined.
    # Expose 'bits' and 'to_array' (already a port) for the inductive step.
    proof = """read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch SEQ_TT.lib
read_liberty -ignore_miss_func -ignore_miss_dir SIMPLE_TT.lib
read_liberty -ignore_miss_func -ignore_miss_dir INVBUF_TT.lib
read_verilog post.v
hierarchy -top burst8
proc
flatten
expose burst8/w:bits
opt_clean
rename burst8 gate
design -stash netlist
read_verilog -sv burst8.v
hierarchy -top burst8
proc
expose burst8/w:bits
opt_clean
rename burst8 gold
design -copy-from netlist -as gate gate
miter -equiv -flatten -make_outputs gold gate check
hierarchy -top check
opt -full
check -assert
sat -seq 10 -set in_fetch 0 -set-at 1 in_fetch 1 -set-at 9 in_commit 1 \
-prove trigger 0 -verify -prove-skip 9 check
sat -seq 2 -set-at 1 trigger 0 -prove trigger 0 -verify -prove-skip 1 check
"""
    (work / "proof.ys").write_text(proof)
    log = subprocess.check_output(["yosys", "-Q", "-T", "-s", "proof.ys"], cwd=work, text=True)
    if log.count("SAT proof finished - no model found: SUCCESS!") != 2:
        raise ValueError("Expected base and induction proofs")


def timing(work: Path, corner: str) -> tuple[float, float]:
    # Half period as a guard for peripheral scaling. Local pins, ideal clock and wires.
    setup = """create_clock -period 500 [get_ports clk]
set_clock_uncertainty -setup 50 [get_clocks clk]
set_clock_uncertainty -hold 15 [get_clocks clk]
set inputs [get_ports {fetch commit from_array* from_logic}]
puts "count [llength $inputs]"
set_input_transition 25 $inputs
set_input_delay -clock clk -max 60 $inputs
set_input_delay -clock clk -min 30 $inputs
set_output_delay -clock clk -max 60 [all_outputs]
set_output_delay -clock clk -min -15 [all_outputs]
set_load 4 [all_outputs]
check_setup -verbose
report_checks -path_delay max -digits 3
report_checks -path_delay min -digits 3
exit
"""
    header = (
        f"foreach f [glob *_{corner}.lib] {{read_liberty $f}}\n"
        "read_verilog post.v\nlink_design burst8\n"
    )
    (work / "case.tcl").write_text(header + setup)
    out = subprocess.check_output(
        ["sta", "-no_init", "-exit", "case.tcl"], cwd=work, text=True, stderr=subprocess.STDOUT
    )
    if "count 11\n" not in out or re.search(r"warning|error|unsupported|violated", out, re.I):
        raise RuntimeError(out)
    maximum, minimum = re.findall(r"(-?[\d.]+)\s+slack \(MET\)", out)
    return float(maximum), float(minimum)


def simulate(work: Path, model: list[str], *, power: bool = False) -> None:
    subprocess.run(
        ["iverilog", "-g2012", "-s", "check_burst", "-o", "trace", *model, "test.v"],
        cwd=work,
        check=True,
    )
    mode = ["+power"] if power else []
    out = subprocess.check_output(["vvp", "trace", *mode], cwd=work, text=True)
    expect = "PASS switching 1024 bytes each way" if power else "PASS bytes per direction 24576"
    if expect not in out:
        raise RuntimeError(out)
    print(expect)


def watts(work: Path, platform: Path) -> None:
    (work / "logic.ys").write_text("""
read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch -ignore_buses SEQ_TT.lib
read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch -ignore_buses SIMPLE_TT.lib
read_liberty -ignore_miss_func -ignore_miss_dir -ignore_miss_data_latch -ignore_buses INVBUF_TT.lib
write_verilog -noattr cells.v
""")
    subprocess.check_output(["yosys", "-Q", "-T", "-s", "logic.ys"], cwd=work)
    gates = ["cells.v", "post.v"]
    simulate(work, gates)
    simulate(work, gates, power=True)
    shutil.copyfile(HERE / "power.tcl", work / "power.tcl")
    env = dict(os.environ, PDK7=str(platform.resolve()))
    out = subprocess.check_output(
        ["openroad", "-no_splash", "-no_init", "-threads", "2", "-exit", "power.tcl"],
        cwd=work,
        env=env,
        text=True,
        stderr=subprocess.STDOUT,
    )
    if not re.search(r"(?m)^unannotated\s+0$", out):
        raise ValueError("Incomplete power activity")
    for line in set(re.findall(r"(?m)^\[WARNING [^]]+\]", out)):
        print(line)
    print("All pins annotated. Total register power SS, FF, TT in W")
    rows = [line.split()[4] for line in out.splitlines() if line.startswith("Total ")]
    assert len(rows) == 3
    print(*rows)


def run(root: Path, power: bool) -> None:
    abc = shutil.which("yosys-abc") or shutil.which("berkeley-abc")
    if not abc or not re.fullmatch(r"[/a-zA-Z0-9._+-]+", abc):
        raise ValueError("Place the mapper on a path without spaces or special characters")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        TOOLS["libraries"](root, work)
        shutil.copyfile(HERE / "burst8.v", work / "burst8.v")
        shutil.copyfile(HERE / "test.v", work / "test.v")
        simulate(work, ["burst8.v"])
        area = synth(work, abc)
        prove(work)
        print("Gate proof passed. Area including sixteen hold buffers", area)
        for c in TOOLS["CORNERS"]:
            print(c, "setup and hold slack in ps", timing(work, c))
        if power:
            watts(work, root.parents[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument(
        "--power", action="store_true", help="simulate at gate level and run OpenROAD"
    )
    args = parser.parse_args()
    run(args.lib, args.power)
