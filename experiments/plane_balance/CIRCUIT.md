# Shared edges and command admission

The six-plane design can give up independent ACT commands. Every normal
transfer selects the same plane, bank half and row on all ports. Four
vertically adjacent ports can therefore use the **same physical wordline**
at each of their three internal boundaries. All four must also refresh
and restore together. A partial write changes the selected output lanes
only. This is more restrictive than an ordinary banked memory.

[seams.py](seams.py) checks the common selection. [edge_issue.v](edge_issue.v)
checks addresses and masks and generates a row phase, wordline, plane,
local mat indices, I/O enables and collective open/restore strobes. Four
instances cover the site. [edge_test.sv](edge_test.sv) drives one instance
with legal transactions and deliberately broken commands.

## Why an internal boundary can store both halves

[DRAMScope Fig. 9](https://scale.snu.ac.kr/papers/2024-04-Conference-ISCA-DRAMScope.pdf#page=8) describes how
two half-used edge regions provide a whole access. See also the shared
sense circuits in [WO2020159800A1](https://patents.google.com/patent/WO2020159800A1/en).
Keep the bank and wire assignment of
[#455](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/ARRAY.md#open-bitlines).
Use the following **physical** numbering down a column of four ports.

~~~text
port               0             1              2             3
physical mats     0 ... 64      64 ... 128    128 ... 192   192 ... 256
sense strips      0 ... 63      64 ... 127    128 ... 191   192 ... 255
shared mat                 64             128            192
~~~

With bank pair b from 0 to 31 and row r from 0 to 967,

~~~text
phase = 2 floor(b / 16) + floor(r / 484)
code  = 4 (b mod 16) + phase
local wordline = r mod 484
~~~

On port p, the odd half is in mat `64p + code` and uses the following
strip. The even half is in the same mat unless code is zero, in which case
it is in mat `64p + 64`. It uses the preceding strip. Therefore at code zero
the low port uses even bitlines of a seam and the high port uses its odd
bitlines. Only the two outermost half-rows are idle. All physical mats in
one activation have the same index modulo four. Every active sense circuit
has a passive reference on its other side. Consecutive, independently
chosen addresses on opposite sides of a seam can break this property.

The checker enumerates the 512 assigned half-rows of a column, all four
phases, all 16 port masks and 4,096 updates of tagged halves. It compares
the active physical sensors with the logical requests, including every
masked destination. It also checks controls with two or four independent
segments, respectively 258 or 260 mat rows. It proves a logical assignment
given independent write gating. The actual local mux, reference stability,
read disturb, cell repair and restoration current need characterization.
Retire a defective shared group collectively. Never substitute a different
wordline on just one side. No screening or repair gain enters the yield.

## Command checks

A layer begins at main stripe `2144 i`. Its side starts at `175536 + 11 i`.
The side sequencer increments by 11 when idle, carries into the plane
counter and wraps plane 5 into the other bank half. A second small adder
selects one of 11 stripes for that layer. Slot zero contains metadata.
For a new KV token t, use slots `1 + 2 floor(t / 16)` and the next one.
A group crossing requires a new ACT. The two final model scale stripes
use the ordinary address path.

The bench opens all 11,616 groups, reads and writes all 185,856 stripes
and exercises every side stripe on the counter path. A second calculation
divides the stripe number to check the selected address. It also tries
partial opens and closes, out-of-range and mismatched addresses, a zero
data mask, advancing a live or exhausted layer counter and data without
activation. A violation suppresses digital strobes and latches a fault
until reset. Fault containment, refresh in the stopped state and safe
analog recovery are external requirements. The block accepts transactions
from a timed sequencer and has no DRAM delay line or stall recovery of its
own. The test exercises command order, with arbitrary spacing.

## Reproduce the optional circuit checks

From this directory on a machine with Icarus Verilog 12.0 and Yosys 0.33
including ABC, use a fresh writable scratch directory.

~~~sh
work=$(mktemp -d)
iverilog -g2012 -Wall -s edge_test -o "$work/rtl" edge_issue.v edge_test.sv
vvp "$work/rtl"
yosys -p "read_verilog edge_issue.v; synth -top edge_issue; check -assert; stat; write_verilog -noattr $work/net.v"
iverilog -g2012 -s edge_test -o "$work/sim" "$work/net.v" edge_test.sv
vvp "$work/sim"
~~~

Both print `PASS 398405 legal commands, 44 invalid + latched cases`.
Generic synthesis used 364 cells here. For a separate technology mapping,
point `LIB` at the [ASAP7 NLDM directory](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/platforms/asap7/lib/NLDM)
from the pinned revision. The script accepts the original gzip or plain
library files. No external files are downloaded by the experiment.

~~~sh
python characterize.py "$LIB"
python characterize.py "$LIB" --sta
~~~

The first command maps the 76 registers and the combinational logic
using the TT RVT libraries. ABC gets a target of 850 ps. It reports
478 cells with total area 52.86708 µm². A third simulation uses functional
models read from Liberty. It gives the same result. Four copies at 40%
utilization need 528.67 µm² compared with the 2,525.02 µm² allocated as
two controller-sized blocks in [the ledger](layout.py). The ledger also
retains the original six command/repair blocks and sixteen selectors.

The second command includes ideal-clock static timing using
[OpenSTA 3.2.0](https://github.com/The-OpenROAD-Project/OpenSTA/tree/80ffd6de1bec95ecd3b2db9fecfd841543eb8b07)
on the mapped netlist, at the fast, typical and slow library corners.
Use 40 ps input transitions, 150/50 ps max/min input delays, 150/−10 ps
output delays, 5 fF external pin load, 50 ps setup and 25 ps hold
uncertainty. Values below are worst slacks in ps with no wire model.

| Corner | 1 GHz setup | 500 MHz setup | Hold, both | 500 MHz estimated mW |
| --- | ---: | ---: | ---: | ---: |
| TT | 131.635 | 1131.635 | 26.964 | 0.0521 |
| SS | **−231.691** | 768.309 | 28.831 | 0.0415 |
| FF | 318.952 | 1318.952 | 10.361 | 0.0665 |

The side index path fails at 1 GHz under SS. Use **500 MHz** for this
controller. Two control ticks add 4 ns to the 100 ns row interval. A
32 ns data burst spans 16 controller ticks. The payload, checking and
FIFO clocks are unchanged. [audit.py](audit.py) checks strobe spacing
and ownership of every scheduled read in the two templates.

The TT/SS/FF reports are pre-layout and use default switching estimates.
Four times the largest 500 MHz value fits inside the 2.0301 mW increment.
This covers the control study only. The SIMPLE libraries produce timing
warnings about groups from output pins. Check the full logs when changing
the library revision. Neither the small positive hold slack nor the
vectorless power is a sign-off result. Clock distribution, wire load,
routing to all ports, the 2 GHz arithmetic path and shared analog array
remain to be implemented together.
