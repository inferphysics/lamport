"""Check routed next-state and output functions against the mapped netlist.

Compare all inputs and all possible register contents, including unreachable
states. Register names survive physical synthesis in this flow. Expose both
the D pin and actual clock input so that the check includes clock buffers.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

CELL = re.compile(
    r"DFFHQNx[123]_ASAP7_75t_R (\w+)\s*\(\s*\.CLK\((.*?)\),\s*"
    r"\.D\((.*?)\),\s*\.QN\((.*?)\)\s*\);"
)


def expose(top: str, filename: str, n: int) -> list[str]:
    data = Path(f"{filename}.v").read_text()
    bits = sorted(CELL.findall(data))
    names = [a for a, *_ in bits]
    assert len(set(names)) == len(bits) == data.count("DFF") == n
    assert data.count("module ") == 1 and data.count("endmodule") == 1
    head, rest = data.split(");", 1)
    assert f"module {top}" in head
    body = [
        head + ", state_qn, d_probe, clk_probe);",
        f"  input [{n - 1}:0] state_qn;",
        f"  output [{n - 1}:0] d_probe, clk_probe;",
        CELL.sub("", rest).split("endmodule")[0],
    ]
    for i, (_, clock, d, qn) in enumerate(bits):
        body.extend(
            (
                f"  assign {qn} = state_qn[{i}];",
                f"  assign d_probe[{i}] = {d};",
                f"  assign clk_probe[{i}] = {clock};",
            )
        )
    Path(f"{filename}_comb.v").write_text("\n".join([*body, "endmodule", ""]))
    return names


def prove(top: str, n: int) -> None:
    assert expose(top, "net", n) == expose(top, "routed", n)
    prepare = """
read_verilog -sv ../cells.v NAME_comb.v
hierarchy -check -top TOP
proc
flatten
opt_clean
splitnets
check -assert
scc -expect 0
rename TOP NAME
"""
    proof = (
        prepare.replace("NAME", "net")
        + "design -stash before\n"
        + prepare.replace("NAME", "routed")
        + """
design -copy-from before -as net net
miter -equiv -flatten net routed compare
hierarchy -check -top compare
opt -full
check -assert
sat -verify -prove trigger 0 compare
"""
    ).replace("TOP", top)
    Path("match.ys").write_text(proof)
    with Path("match.log").open("w") as log:
        subprocess.run(["yosys", "-Q", "-T", "-s", "match.ys"], stdout=log, check=True)
    assert "SAT proof finished - no model found: SUCCESS!" in Path("match.log").read_text()
    print(top, n, "mapped and routed state transitions match")


if __name__ == "__main__":
    name = Path.cwd().name
    counts = {"patch": 1036, "feed": 16, "finish_dot": 1032, "rotate_ports": 518, "stagger": 288}
    prove(name, counts[name])
