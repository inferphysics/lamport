# Shared edges and command admission

The five-plane design can give up independent ACT commands. Every normal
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

With bank pair b from 0 to 31 and row r from 0 to 1159,

~~~text
phase = 2 floor(b / 16) + floor(r / 580)
code  = 4 (b mod 16) + phase
local wordline = r mod 580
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

## Shared pins

A single transaction here addresses at most one plane. In each port use a
common vertical bus and qualify it with a private plane select. The
controller registers the one-hot select alongside its address and strobes.
On an idle tick, layer advance, reset or rejected command every select
is low. An unselected plane ignores the bus. It holds its local open state
until a qualified close. No new serialized control beat enters the schedule.

| Per port | Pins |
| --- | ---: |
| Wordline 10, even mat 7, odd mat 6, phase 2 | 25 |
| Open, restore, read and write strobes for this port | 4 |
| Reset and differential clock | 3 |
| Select, test mode, ready and error for each of five planes | 20 |
| Payload and checks | 1036 |
| **Total** | **1088** |

Use the existing plane-local test path for raw data before repair.
On a partial transfer, the other ports see the select but neither
I/O strobe. At code zero the neighbors still open and restore together.
The four-port decoder is tested down to its registered outputs. Local
strobe gates, the clock tree, test entry and return signals are interface
requirements. They have no timing model here. Return flags are for
supervision. The nominal service program has no retries or stalls.

The electrical budget retains the six-plane control's 19,648-net
allowance for `16 × 1088 = 17408` nets. As a fanout check, charge each
of the 32 common pins four more loads per port at the full per-net
38.08 fF. This gives 19,456 equivalent loads within that allowance.
It leaves little margin for repeaters or longer routes. The timing
check below stops at a **5 fF logic load** before the output driver.
The bond capacitance and the receiver setup times need a separate
driver and extraction study. [The adverse timing cases](CHECKS.md)
include slower openings and slower bursts.

## Command checks

A layer begins at main stripe `2144 i`. Its side starts at `175536 + 9 i`.
The side sequencer increments by 9 when idle, carries into the plane
counter and wraps plane 4 into the other bank half. A second small adder
selects one of nine stripes for that layer. Slot zero contains metadata.
For a new KV token t, use slots `1 + 2 floor(t / 16)` and the next one.
A group crossing requires a new ACT. The two final model scale stripes
use the ordinary address path.

Side stripes end at `175536 + 80 × 9 − 1 = 176255`. Dividing by 160
gives rows 1097 through 1101, always in the upper half. Store only a
three-bit displacement from row 1097. Add it to 517 for the local
wordline. Compare both possible side groups to the open group before
selecting on the low address carry. This keeps the carry off the
full-width row subtractor. The invariant assumes reset and the checked
layer and slot ranges. Counter upset protection is outside this RTL.

The bench opens all 11,600 groups, reads and writes all 185,600 stripes
and exercises every side stripe on the counter path, crossing
between direct and side commands in both directions. A second calculation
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

Both print `PASS 399383 legal commands, 52 invalid + latched cases`.
Generic synthesis used 373 cells here. For a separate technology mapping,
point `LIB` at the [ASAP7 NLDM directory](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/platforms/asap7/lib/NLDM)
from the pinned revision. The script accepts the original gzip or plain
library files. No external files are downloaded by the experiment.

~~~sh
python characterize.py "$LIB"
python characterize.py "$LIB" --sta
~~~

The first command maps the 73 registers and the combinational logic
using the TT RVT libraries. ABC gets a target of 850 ps. It reports
443 cells with total area 48.95964 µm². A third simulation uses functional
models read from Liberty. It gives the same result. Four copies at 40%
utilization need 489.5964 µm² compared with the 2,525.02 µm² allocated as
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
| TT | 169.710 | 1169.710 | 25.862 | 0.0492 |
| SS | **−139.000** | 861.000 | 30.937 | 0.0392 |
| FF | 335.004 | 1335.004 | 9.162 | 0.0628 |

An initial full-row counter gave −604.042 ps at 1 GHz under SS.
The smaller counter helps but still misses the target. Use **500 MHz** for this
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
