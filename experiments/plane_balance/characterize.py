"""Optional offline edge controller mapping. See CIRCUIT.md for versions and limits."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = ("AO", "INVBUF", "OA", "SIMPLE", "SEQ")
REVISIONS = ("211120", "220122", "211120", "211120", "220123")


def libraries(root: Path, corner: str, out: Path) -> dict[str, str]:
    data = {}
    for kind, rev in zip(KINDS, REVISIONS, strict=True):
        version = "250407" if (kind, corner) == ("SIMPLE", "FF") else rev
        path = root / f"asap7sc7p5t_{kind}_RVT_{corner}_nldm_{version}.lib"
        if path.is_file():
            data[kind] = path.read_text()
        else:
            with gzip.open(str(path) + ".gz", "rt") as f:
                data[kind] = f.read()
        (out / f"{corner}_{kind}.lib").write_text(data[kind])
    return data


def mapped_area(tt: dict[str, str], out: Path) -> None:
    # INVx1 in the specified TT library has a newline instead of a trailing semicolon.
    pattern = r"\bcell\s*\(\s*(\w+)\s*\)\s*\{[^{}]*?\barea\s*:\s*([.\d]+)(?=\s*;|\n)"
    area = {name: float(a) for t in tt.values() for name, a in re.findall(pattern, t)}
    cells = json.loads((out / "area.json").read_text())["modules"]["edge_issue"]["cells"]
    count = Counter(c["type"] for c in cells.values())
    total = sum(area[name] * n for name, n in count.items())
    print(sum(count.values()), "cells", count["DFFHQNx1_ASAP7_75t_R"], "FF")
    print(f"{total:.6f} um2, {total * 4 / 0.4:.6f} um2 for four copies at 40%")
    assert total * 4 / 0.4 <= 2 * 35.424 * 35.64


def sta_script(corner: str, period: int) -> str:
    header = "".join(f"read_liberty {corner}_{kind}.lib\n" for kind in KINDS)
    return (
        header
        + """read_verilog mapped.v
link_design edge_issue
create_clock -name core -period PERIOD [get_ports clk]
set_clock_uncertainty -setup 50 [get_clocks core]
set_clock_uncertainty -hold 25 [get_clocks core]
set inputs [all_inputs -no_clocks]
set_input_delay -max 150 -clock core $inputs
set_input_delay -min 50 -clock core $inputs
set_input_transition 40 $inputs
set_output_delay -max 150 -clock core [all_outputs]
set_output_delay -min -10 -clock core [all_outputs]
set_load 5 [all_outputs]
check_setup -verbose
report_checks -path_delay max -digits 3
report_checks -path_delay min -digits 3
report_worst_slack -max -digits 3
report_worst_slack -min -digits 3
report_power -digits 6
exit
""".replace("PERIOD", str(period))
    )


def characterize(root: Path, out: Path, sta: bool) -> None:
    def run(*cmd: str) -> str:
        p = subprocess.run(
            cmd, check=False, cwd=out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        if p.returncode:
            raise RuntimeError(p.stdout[-2000:])
        return p.stdout

    for name in ("edge_issue.v", "edge_test.sv"):
        shutil.copyfile(HERE / name, out / name)
    tt = libraries(root, "TT", out)
    # ABC in the reference Yosys takes one combinational library. The four
    # TT files have matching timing templates. Leave flops in their own file.
    with (out / "comb.lib").open("w") as f:
        for kind in KINDS[:-1]:
            data = tt[kind].rstrip()
            assert data.endswith("}")
            start = 0 if kind == "AO" else data.index("  cell (")
            f.write(data[start:-1])
        f.write("}\n")
    run(
        "yosys",
        "-p",
        "read_verilog edge_issue.v; synth -top edge_issue -noabc; "
        "dfflibmap -liberty TT_SEQ.lib; abc -D 850 -liberty comb.lib; clean; "
        "stat; write_json area.json; write_verilog -noattr -noexpr mapped.v",
    )
    mapped_area(tt, out)
    flags = "-ignore_miss_func -ignore_miss_data_latch -ignore_miss_dir"
    run(
        "yosys",
        "-p",
        f"read_liberty {flags} comb.lib; read_liberty {flags} TT_SEQ.lib; "
        "write_verilog -noattr cells.v",
    )
    run("iverilog", "-g2012", "-s", "edge_test", "-o", "sim", "cells.v", "mapped.v", "edge_test.sv")
    print(run("vvp", "sim").splitlines()[0])
    if sta:
        for corner in ("TT", "SS", "FF"):
            if corner != "TT":
                libraries(root, corner, out)
            for period in (1000, 2000):
                (out / "timing.tcl").write_text(sta_script(corner, period))
                log = run("sta", "-no_init", "-no_splash", "-exit", "timing.tcl")
                if "Error:" in log or "worst slack" not in log:
                    raise RuntimeError(log[-2000:])
                print(corner, period)
                print(log)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "lib", type=Path, help="ASAP7 platform lib/NLDM directory, compressed or plain"
    )
    parser.add_argument(
        "--sta", action="store_true", help="also run OpenSTA without wire parasitics"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as path:
        characterize(args.lib, Path(path), args.sta)
