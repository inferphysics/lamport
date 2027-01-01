# FP8 dot product and result path

One panel performs 2,048 FP8 multiply-accumulates every 500 ps during
issue. This directory tests the arithmetic, moves results off **all**
32 rows, and bounds local area, timing and power. The whole panel
amounts to 0.41075195904 mm² at the block outlines below. The
[card study](../README.md) charges 14 of these panels per stack.

There are three different checks.

1. Run the RTL against integer and binary32 references, including a
   32 × 64 composition with a stalled input stream.
2. Map, place and route one example of **each** repeated block in the
   predictive [ASAP7 platform](https://asap.asu.edu/). Extract local
   wire parasitics. Time all three liberty corners, compare the mapped
   and routed logic, then simulate with cell functions.
3. Check boundary pins and one-hop timing separately. This allows a
   tighter estimate than cell area divided by an assumed utilization.
   It leaves global clocks, the power distribution above the blocks,
   SRAM, global steering, other logic and the routes between blocks to
   a future full design. No inference workload or foundry sign-off
   has been run on a physical device.

## Arithmetic

Use finite E4M3 as in [OCP MX, §5](https://www.opencompute.org/documents/ocp-microxcaling-mx-specification-v1-1-0/#page=11).
Exclude both NaN encodings before issue. Signed zero counts as zero.
In units of 2⁻⁹ a subnormal has unsigned magnitude `fraction`. A normal
has magnitude `(8 + fraction) << (exponent − 1)`. The largest finite
magnitude is 448 in real units. Both signed zero codes, subnormals and
the finite part of exponent 15 are included in the tests.

* [lane.v](lane.v) multiplies two 4-bit significands in parts, signs
  the result and shifts by the combined unbiased amount in steps of
  1, 4 and 16 bits. It holds 50 bits of A and **12** carries.
  Carry j has weight 2^(4j+4). Each group of four bits adds
  its digit of A, its digit of the sign-extended product and
  the **old** carry into that group. There is no carry from
  the preceding digit's addition on the same edge. Store
  four result bits and one carry to the next digit. The last
  two bits wrap. The represented sum modulo 2⁵⁰ is a signed
  integer in units of 2⁻¹⁸. Even the worst partial sum satisfies
  `8192 × 448² × 2¹⁸ = 431008558088192 < 2⁴⁹`.
* Remove the start-of-dot input. A pause supplies zeros with
  `shift` low. Raising `shift` selects the preceding row's pair,
  with zero tied to the first row. The input to either operation
  reaches the accumulator update seven edges later. Discard all
  outputs outside their scheduled slots.
* [strip.v](strip.v) expands the carry field at the converter by
  tying the 37 unused B inputs to zero. [finish.v](finish.v)
  registers this pair. It combines five 10-bit
  sections, takes a signed magnitude, counts leading zeros, normalizes,
  rounds ties to even and handles carry into the exponent. The input
  exponents for fixed power-of-two quantization each lie in [−32,32].
  A signed scale sum in [−64,64] applies **once per complete dot**.
  For the stated range a nonzero answer lies between 2⁻⁸² and 2⁹⁵,
  so no binary32 overflow or subnormal output is required. Exact
  cancellation returns positive zero. Latency from capture is 15
  periods of 1 ns, with one new result accepted per period per column.

This is exact accumulation of **already quantized** products followed
by one conversion. It says nothing about the quality of the initial
quantization. No rescale, readout or dependence on the vector unit is
needed at 64-element page boundaries.

## Issue and drain

[patch.v](patch.v) has two columns and two rows. Both data streams
advance one cell per edge. The eastbound stream also carries the
shift bit for each row. [pair.v](pair.v) registers two bytes once
per eight rows, selecting either the preceding stream or new data for
the next group of eight rows. This choice is fixed through a wave.
[strip.v](strip.v) puts 16 patches and four such selectors above two
independent converters. Tile the strip 32 times horizontally.

Take the first input edge as zero. For dense products, delay the
left operand of row r by `1 + r + floor(r / 8)` half-ns edges. For
four independent paths, start fresh data at each selector and use
`1 + r % 8`. Delay top operand c by c edges. Thus both operands meet
at each cell, even across a pause, with the extra selector cycles
already included. All rows
of one column drain together. Supply `shift` directly at the west
edge of every row, with matching pipeline depth to the injection
point. Never advance it with the row delays.

**Initialization.** Starting from arbitrary accumulator contents,
supply zeros on both operands for 128 edges and request a shift
on edges 0 through 31 at the west side of all rows. Each column
receives all shifts at its local phase. In column c the first
clears the top pair at edge c+7. After j shifts its cleared prefix
has length at least j. An intervening zero product retains
both vectors of each zero pair. Shift 32 clears row 31 on edge
c+38, at latest 101. Horizontally align zeros with every request
to keep residual inputs from reentering. During service the 32
output shifts do this same work. No clear pass between waves.
On cold start the 64 ns window fits under even the first 120 ns
embedding read before the first matrix issue. Repeat it after any
interruption that invalidates the drain schedule.

If S is the input span including stalls, define B as the smallest
even integer ≥ `S + 35 + 7` for dense or ≥ `S + 8 + 7` for independent
paths. Row 31 is ready by edge B−1 at column 0. The rounder for
column c captures row 31 on B+c, then row 30 on B+c+2, and so on,
ending on B+c+62. The west edge starts shifts on B−7 and every other
edge thereafter. Sampling takes place **before** that edge's register
updates. The intervening zeros preserve the sum of the two vectors.
Even and odd columns use opposite phases of the divided clock.
A final shift clears the bottom pair. Ignored slots need no special
zero result. The latest output is at B+63+62+30. The C++ test prints
the final edge, 197 after the span for even dense spans and 171 after
even four-path spans. Round odd spans conservatively.

At a dependency or gather the [replay](../replay.py) gives dense
products `ceil((94 + 7 + 4)/2) + 32 + 16 = 101 ns` beyond the
injection span, plus 16 ns for delivery. For attention the 128 issue edges
and tail take under 153 ns together, plus 16 ns of steering in
a 192 ns slot. It leaves room for reads and destination registers.
The 64 columns finish in staggered groups, overlapping for up to
32 ns. Size the receiver for 64 binary32 values per ns per panel.
Arrange the scratch banks by panel and column, with even and odd
beats interleaved in pairs.

Between independent dense waves of the same product, allow
104 half-ns edges. The next wave can enter after the last shift
without waiting for the preceding conversions. Alternate the two
output tiles. For column pair p and row r the relative output
tick is 31 + p − r. Use bank floor(p / 8), word (31 + p − r)
mod 32 and lane p mod 8. All writes in a bank in a tick have
the same word. Each tile has four 32-word banks with 512 bits per
word and eight independent 64-bit masks. [drain.py](../drain.py)
checks 1,024 unique pairs in 156 masked writes and inverts the
mapping. Omitting p gives 868 word conflicts. This requires
mask support, the phase join and a receiver for both edges.
They are implementation targets outside the routed blocks.

## Operand delivery

The old approach delayed the top operand by c half-ns clocks
for column c, replicated over 32 paths. The 516,096 register
positions alone overstate the number of paths in simultaneous
use, yet say little about the wiring. Make the first part of
the delay a [choice of SRAM read time](../ARRAY.md#queue-banks).
Use the following stages for the **top** operand. Keep row delay
registers on the left.

* Split each 128-byte queue beat into eight 16-byte slices. In
  slice s pack columns 8s through 8s+7 of two successive rows
  of the operand, low row first. Read slice s at t + 4s ns.
  In a 4 KiB page, beat b supplies rows 2b and 2b+1 of the
  64 × 64 product input. For attention, concatenate two pages
  to cover a 128-long reduction on each path.
* Align ports to panels with [rotate_ports.v](rotate_ports.v).
  Use 128 identical copies for the 16 bytes of eight slices,
  each rotating one byte across 16 ports in four registered
  steps at 1 GHz. For page origin f, lane d takes port
  (f + d) mod 16. Increment the source slot for ports that
  wrap. Pass the next bits of f along with each stage. Each
  slice takes its own delayed start. A new first page may be
  issued every 32 ns.
* Dense panels 0 through 14 use the same-numbered lanes, with
  inactive receivers gated. For attention use panels h = 0…3
  for K and 4…7 for V. Path j = 0…3 of panel h takes lane
  (h + 4j) mod 16. Request 2(h mod 4) + floor(j/2) gets two paths.
  Cache layout uses this permutation and an aligned page origin.
  The first eight paths at j = 0 share the dense connections.
  This gives **39** destinations and at most three taps per lane.
  For the last four packets supply the current K and V locally,
  with zero padding as in the [attention workload](../README.md#sharing-the-read-path).
  Gate unused rows or columns. There is no 32-page read from
  the queue for one locally stored token.
* [stagger.v](stagger.v) holds the last 0–7 clocks at 2 GHz.
  Each path gets eight blocks, one per slice. Select the low
  half on the first edge, then the high half. Unused inputs
  become zeros. Hold both data and enable for both edges.
  The lower byte for column 0 enters the local register at
  15.5 ns and reaches the first feed at 16 ns. Column 8 waits
  another 4 ns for its SRAM access. In half-ns ticks, byte i of
  beat b and slice s reaches the feed at
  `32 + 2b + floor(i/8) + 8s + i mod 8` relative to the start.
  [distribution.py](../distribution.py) checks all byte offsets
  then composes the mapping with every packet in both programs.

Budget 5 ns for address, SRAM and capture, 4 ns for rotation,
4 ns of transport on the 16 lanes, 2 ns on the 39 branches and
1 ns at the receiver. This is the existing 16 ns operand delay.
Keep 4 × 16 × 1,024 plus 2 × 39 × 1,024 transport bits and
two more 16,384-bit register equivalents for retiming and control.
With 86,400 left operand stages this gives 264,576 registers,
in addition to the two kinds of routed block. A 0.2916 µm²
register and 40% utilization give 0.192875904 mm². Charge
0.08026325 mm² for rotation and 0.12169378 mm² for staggering.
This budget assumes pipelined SRAM and replication where needed.
It leaves the macro connections, local bypass, large-scale fanout,
clock phases, select generation and all long wires unverified.
Queue timing depends on fixed latency.

## Physical blocks

The [previous patch](https://github.com/strongkeep-debug/lamport/tree/a58513878139236d80f0c4553b9089a3fea505a7/experiments/split_rows/dot)
used 888 registers. Dropping the start bit and its pipeline
removes seven per lane. Reusing the drain also removes logic from
the accumulator input. At the new packing density, shortening
the patch from 25.380 to 20.520 µm saves 0.081697 mm² per panel
and 1.144 mm² across fourteen. Two converter widths still span
one patch. The smallest local margins across all blocks remain
below 5 ps on the rotator and feed.

| Block | Width × height in µm | Instances per panel | Registers per instance | Final cell area, µm² |
| --- | --- | ---: | ---: | ---: |
| patch | 32.832 × 20.520 | 512 | 860 | 523 |
| feed | 32.832 × 2.700 | 128 | 16 | 12 |
| finish_dot | 16.416 × 51.840 | 64 | 1,032 | 535 |

The panel is 1,050.624 × 390.96 µm. The area charge is the full
rectangle including rails and whitespace. There are 32 × 64 lanes.
Counting multiplication and addition separately gives
`2048 × 2 × 2 GHz = 8.192 TFLOP/s` for continuous operands. The
normalization in the price book is area in µm² divided by 8,192
to get mm² per PFLOP/s. Sustained rate is lower even for long jobs.

[physical.tcl](physical.tcl) uses TT mapping, RVT cells, global and
detailed placement, local clock synthesis, setup and hold repair,
detailed routing and OpenRCX extraction. The floorplan and power
grids use M1, M2, M5 and M6 for supplies. Clocks use M4 through
M7 and signals M2 through M7. For feed, move the vertical power
stripes away from the drains and block the router on two windows
of M5. Keep the original 99-track windows with 96 nm pitch
and 24 nm wires. Two sets of 62 drain bits pass through,
landing on all A pins and every fourth carry input at the
converter. Of 158 repeated pins checked on one side of a
patch, 124 serve drains. Also check the selector, scale and
clock pin offsets. Allow local constant drivers for unused
inputs in the non-core budget. Their placement still needs
checking. The through wires have an estimated joining load.
They have not been routed and extracted at panel level.

| Delivery block | Width × height in µm | Instances per stack | Registers | Final cells, µm² |
| --- | ---: | ---: | ---: | ---: |
| rotate_ports | 24.192 × 25.920 | 128 | 518 | 339 |
| stagger | 131.328 × 2.970 | 312 | 288 | 162 |

One stagger spans four feeds. Reserve room on M5 for vertical
connections across it. The pin check covers 64 outputs and
560 through tracks. Four stagger rows in addition to the four feed
rows raise the tallest panel to 402.84 µm. The sum of areas counts
the delivery blocks under fixed logic even when the panel count
changes.

### Timing

Slack in ps after extraction for each block in isolation.
All three scenes use the same extracted RC. Each cell entry gives
setup / hold. Positive is within the specific constraints below.

| Library | patch | feed | finish_dot |
| --- | ---: | ---: | ---: |
| SS, 0.63 V, 100 °C | 18.368 / 21.686 | 24.251 / 17.751 | 32.540 / 21.666 |
| TT, 0.70 V, 25 °C | 61.174 / 29.517 | 84.901 / 36.306 | 48.929 / 38.092 |
| FF, 0.77 V, 0 °C | 71.418 / 15.708 | 93.469 / 4.827 | 58.605 / 19.799 |

| Library | rotate_ports | stagger |
| --- | ---: | ---: |
| SS | 4.622 / 35.269 | 20.484 / 25.472 |
| TT | 210.649 / 51.089 | 87.647 / 57.211 |
| FF | 324.216 / 28.227 | 128.617 / 39.403 |

The 1 ns rotator uses 50 / 25 ps setup / hold uncertainty,
140–350 ps input delay, 5–100 ps input slew and 0.1–5 fF output
load. The 500 ps stagger uses 25 / 15 ps, 135–212 ps, 1–100 ps
and 0.01–3.5 fF respectively. External drivers must meet these
budgets. In particular, the 4.18 fF rotator input and long
distribution wires need buffered segments.

Use 25 / 12.5 ps setup / hold uncertainty on the patch, 25 / 18
on the selector and 50 / 25 on the converter. The 18.368 ps
patch path is register to register at SS. The place and route run warns
about unachieved repair targets before final routing. Check the
**final** extracted timing for each scene, including min delays.

[boundaries.py](boundaries.py) also checks how two blocks work
together. Delay each data input by zero and use its setup slack as
the latest allowable arrival. Negating the hold slack gives the earliest
arrival. Take the worst launch pin and worst receiving pin at each
corner. Reserve 5 ps for the join on setup and neglect any beneficial
wire delay on hold. Subtract the larger uncertainty of the two blocks
once. A half-speed converter must accept the result within 500 ps,
with a hold check at the coincident edge. The apparent hold failures
for zero external data delay in boundary.log are inputs to this
calculation. The driver supplies that delay.

| From → to | Minimum setup across corners, ps | Minimum hold, ps |
| --- | ---: | ---: |
| patch → patch | 74.737 | 45.138 |
| patch → feed | 80.348 | 83.067 |
| feed → patch | 97.693 | 30.347 |
| patch → finish_dot | 67.213 | 68.491 |
| stagger → feed | 84.107 | 73.352 |

Bracket input slew at 0.1 and 150 ps and outgoing load at 0.01
and 3.5 fF for the short joins. Use 1 µm of M4 at 0.178475 fF/µm for eastbound
data and control, covering the 84 nm pin-center gap on a common
track. Count 5.754 µm of M5 at 0.164264 fF/µm through a feed and
stagger for other short joins. The largest load including wire
is 2.652 fF. Peak source slew on patch, feed and stagger is below
91 ps. This assumes one receiver,
short joins and a common parent clock within budget. It excludes
the long external operand and scale networks. Set the selector
before a wave. Provide a receiver for each rounder output with
5 fF load allowing 248 ps slew in the slow library, 250 ps of
external setup cost and 60 ps of external hold.

All five detailed routing reports were empty and local VDD and VSS
shapes were connected with terminal checks disabled. Keep the logs.
OpenROAD reports 36 LEF grid roundings, output-port timing groups,
unused macro grids and a physical tap cell without a timing model.
The vectorless activity estimate limits some pins by slew. There
are separate switching runs below. The checks leave global skew,
variation, IR drop, electromigration, noise, antenna, density,
reliability and foundry rules open.

## Switching power

[Switching stimulus](switch.v) and [selector test](feed_check.v)
record 1,024 clocks after 64 warm-up clocks with Icarus and routed
cell functions. The patch consumes pseudorandom finite codes with
continuously active arithmetic. The unselected vertical inputs also
vary. The converter sees random pairs with scale zero, and the
selector changes mode every 128 clocks. Import the VCD into a
separate timing run. The annotated / unannotated pin counts are
12,947 / 108 for patch, 348 / 0 for feed and 9,952 / 35 for the
converter. The tool estimates remaining activity. Include internal,
switching and leakage power.

| Library | patch mW | feed mW | finish_dot mW | Panel W | pJ/FLOP |
| --- | ---: | ---: | ---: | ---: | ---: |
| SS | 3.82346 | 0.0979942 | 2.22618 | 2.11263 | 0.25789 |
| TT | 4.86072 | 0.123953 | 2.82480 | 2.68534 | 0.32780 |
| FF | 6.33082 | 0.159318 | 3.66836 | 3.49655 | 0.42682 |

Divide `512 × patch + 128 × feed + 64 × finish_dot` in mW by
8,192 to get pJ/FLOP. Use the largest value rounded up to 0.43.
That includes the full converter draw even between drains. External
delay stages are charged separately in fixed power. The traces
omit glitch power and cannot bound peak activity or predict an
inference average.

For the new delivery blocks [moving.v](moving.v) checks 4,128
input clocks including walking inputs, the rotation offsets,
idle alignment slots and 2,048 clocks of switching activity.
The VCD gives 8,413 / 20 annotated / unannotated pins for
rotation and 3,379 / 2 for stagger. Charge 128 × 2.42303 mW
plus 312 × 2.29805 mW, or 1.027139 W, at FF under fixed
power. The SS figures are 1.48330 and 1.40763 mW. TT gives
1.87733 and 1.78529 mW.

## Reproduction

From this directory on Linux, use Python 3.11, Verilator 5.032,
GNU Make and a C++ compiler. The script needs a new output
directory per invocation. Leave Python assertions on.

~~~sh
out=$(mktemp -d)
env -u PDK7 bash run.sh "$out/rtl"
~~~

[dot_test.cpp](dot_test.cpp) checks **420,546** single-lane
updates, **420,538** conversions and 27 two-by-two products.
Inputs include all 254² finite pairs, 8,192 maximum same-sign
products, cancellation, pauses, drain data and random scales.
The reference scales an exact signed integer and converts it to
binary32 using IEEE rounding to nearest with ties to even.
[strip_test.cpp](strip_test.cpp) feeds the recorded east outputs of
one strip to the next on the following tick. It checks **24,576**
values from 12 full-panel products including long dense reductions,
128-position attention, a single valid token and randomized stalls.
No later strip feeds back to an earlier strip. Each top operand passes
through a simulated rotator and stagger block before the strip. The
test reuses each block in time. It exercises wrapped dense origins
and both attention routes. It models fixed transport and SRAM
delays and supplies the data directly.

The consecutive-wave fixture adds 81,920 outputs including
deliberately short gaps. Three 1,024-deep products at 104 edges
give 6,144 correct results, 3,552 during the next wave. In the
same test 98 edges still work but 96 corrupt 105 results. The
104-edge test with six mixed-depth products and pauses overlaps
8,880 of 12,288 outputs. The fixture also checks readback against
the inverse permutation and a deliberately unskewed control.

With Icarus and vvp present, [boot.v](boot.v) runs a four-state
test with no forced initial values inside the strip. Delay left
data and shift by 62 edges, including unknowns, to check the
last two columns. Both vectors must become exactly zero at every
row after 32 shifts. The first 64 signed results must then match
bit for bit. A control with 31 shifts must still see unknown bits
at the bottom.

For physical checks add Icarus 12.0, Yosys and yosys-abc 0.52,
[OpenROAD version 26Q4-5064-g53b84b1bfd](https://github.com/The-OpenROAD-Project/OpenROAD/releases/tag/26Q4-5064-g53b84b1bfd)
and the local
[ASAP7 platform at 3dd5892](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/platforms/asap7).
The SHA-256 of the Linux x86-64 OpenROAD archive used was
`06b8a2b4218ed028017c926a1b0a8c2b9171e4d9d9555693cb2543ca63d397c3`.
Include the LEF, Tcl, RC and NLDM files at the revisions in
[run.sh](run.sh), including any submodule contents. TT and SS use
SIMPLE revision 211120 and FF uses 250407. With executables
and shared libraries on the normal search paths, run

~~~sh
PDK7=/path/to/flow/platforms/asap7 bash run.sh "$out/physical"
~~~

The script repeats RTL simulation and uses three OpenROAD threads.
Yosys runs two proofs in `carry.ys`. With arbitrary starting
state, pipeline term and arriving pair, verify the next represented
value against full-width addition or shift in two steps. Also
check both induction cases for clearing. A zero predecessor copies
as zero on a shift. A zero pair stays exactly zero on a zero
product. After seven input stages, an independent history checks
shift priority and that a zero multiplicand produces zero. Only
checker enables start initialized. The harness keeps data arbitrary
and does not require a reset. The nonzero multiply and final
conversion are checked in simulation.
Look for `layout.log`, `lane.def`, `lane.spef`, `boundary.log`,
`match.log` and `power.log` in each block directory. Versions of
the mapper, router and platform can change timing and power.

[match.py](match.py) pairs the flip-flops in mapped and routed
Verilog by exact instance name. It exposes each data input,
clock pin and inverted output. Yosys SAT compares every
next-state, clock and output function with arbitrary inputs and
identical arbitrary register contents on both sides. This checks
logic preservation through placement, sizing and clock insertion
under ideal edges and two-state data. The final test repeats
the arithmetic simulation with the **routed patch and rounder**.
A separate full-strip simulation repeats all 24,576 output checks
using routed rotation and stagger with the RTL strip. The standalone
lane and strip remain RTL. The selector has its own 1,088-cycle gate
test. RTL to mapped correctness is supported by simulation only.
