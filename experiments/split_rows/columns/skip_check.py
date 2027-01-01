"""Prove the column permutation and check map area, delay and switching."""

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


def check(root: Path, *, power: bool = False) -> None:
    abc = shutil.which("yosys-abc") or shutil.which("berkeley-abc")
    if not abc or not re.fullmatch(r"[/a-zA-Z0-9._+-]+", abc):
        raise ValueError("Mapper path")
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        TOOLS["libraries"](root, work)
        for name in ("skip.v", "skip_test.v"):
            shutil.copyfile(HERE / name, work / name)
        (work / "constraint").write_text("set_driving_cell BUFx4_ASAP7_75t_R\nset_load 4\n")

        def run(*args: str) -> str:
            ret = subprocess.run(
                args,
                cwd=work,
                env=dict(os.environ, PDK7=str(root.resolve().parents[1])),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            if ret.returncode:
                raise RuntimeError(ret.stdout[-2000:])
            return ret.stdout

        flags = "-liberty SIMPLE_TT.lib -liberty INVBUF_TT.lib"
        (work / "use.ys").write_text(f"""read_verilog -sv skip.v
prep -top prove_skip -flatten
sat -prove valid 1 -verify
design -reset
read_verilog -sv skip.v
synth -noabc -top skip_group
check -assert
abc -D 500 -constr constraint -exe {abc} {flags}
stat {flags}
write_verilog -noattr -noexpr -nodec -simple-lhs post.v
design -reset
read_liberty -ignore_miss_func -ignore_miss_dir SIMPLE_TT.lib
read_liberty -ignore_miss_func -ignore_miss_dir INVBUF_TT.lib
write_verilog -noattr cells.v
read_verilog post.v
hierarchy -top skip_group
proc
flatten
opt_clean
rename skip_group gate
design -stash net
read_verilog -sv skip.v
prep -top skip_group
design -copy-from net -as gate gate
miter -equiv -flatten skip_group gate proof
hierarchy -top proof
opt_clean
check -assert
sat -prove trigger 0 -verify
""")
        out = run("yosys", "-Q", "-T", "-s", "use.ys")
        assert out.count("SAT proof finished - no model found: SUCCESS!") == 2
        (area,) = re.findall(r"Chip area for module .+?: ([\d.]+)", out)
        print("Arbitrary corruption of one skipped wire and gate equivalence passed. Area", area)
        for src in (["skip.v"], ["cells.v", "post.v"]):
            run("iverilog", "-g2012", "-s", "check_skip", "-o", "trace", *src, "skip_test.v")
            assert "PASS 17160" in run("vvp", "trace")
        print("17160 directed cases passed in RTL and gates")
        for corner in TOOLS["CORNERS"]:
            script = f"""foreach f [glob *_{corner}.lib] {{read_liberty $f}}
read_verilog post.v
link_design skip_group
create_clock -period 1000 -name ref
set_clock_uncertainty -setup 50 [get_clocks ref]
set_input_delay -clock ref -max 260 [all_inputs]
set_output_delay -clock ref -max 260 [all_outputs]
set_input_transition 40 [all_inputs]
set_load 4 [all_outputs]
report_checks -path_delay max -digits 3
report_checks -path_delay max -digits 3 -from [get_ports {{sense* send*}}]
exit
"""
            (work / "path.tcl").write_text(script)
            log = run("sta", "-no_init", "-exit", "path.tcl")
            if re.search(r"warning|error|unsupported", log, re.I):
                raise RuntimeError(log)
            slacks = re.findall(r"(-?[\d.]+)\s+slack \(MET\)", log)
            assert len(slacks) == 2 and min(map(float, slacks)) > 0
            print(corner, "ps slack overall, data", slacks)
        if not power:
            return
        assert "PASS switching" in run("vvp", "trace", "+power")
        t = (HERE / "power.tcl").read_text()
        t = t.replace("burst8", "skip_group").replace("check_burst/uut", "check_skip/dut")
        t = t.replace("[get_ports clk]", "-name ref")
        t = t.replace("[get_ports {fetch commit from_logic from_array*}]", "[all_inputs]")
        (work / "timing.tcl").write_text(t)
        log = run("openroad", "-no_splash", "-no_init", "-threads", "2", "-exit", "timing.tcl")
        if not re.search(r"(?m)^unannotated\s+0$", log):
            raise RuntimeError(log[-1400:])
        rows = [line.split()[4] for line in log.splitlines() if line.startswith("Total ")]
        assert len(rows) == 3
        print("All pins annotated. W per group, SS FF TT", *rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lib", type=Path)
    parser.add_argument("--power", action="store_true")
    args = parser.parse_args()
    check(args.lib, power=args.power)
