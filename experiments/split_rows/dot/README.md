# FP8 dot product and result path

One panel performs 2,048 FP8 multiply-accumulates every 500 ps during
issue. This directory tests the arithmetic, moves results off **all**
32 rows, and bounds local area, timing and power. The whole panel
amounts to 0.57414500352 mm² at the block outlines below. The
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
   SRAM, input steering, other logic and the routes between blocks to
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
  1, 4 and 16 bits. It holds two vectors, A and the high 49 bits of
  B (bit zero is zero). Each clock compresses A, B and the aligned
  product into a new pair without propagating carries up the word.
  The sum modulo 2⁵⁰ represents a signed integer in units of 2⁻¹⁸.
  Even the worst partial sum satisfies
  `8192 × 448² × 2¹⁸ = 431008558088192 < 2⁴⁹`.
* `first` discards the previous pair for the first product. A pause
  supplies zero on both data streams with both control bits clear.
  `shift` instead takes the preceding row's pair. Align either control
  with the operand slots. It takes seven more edges to update A and B.
  The first useful slot must assert `first` even on a reused panel.
  Ignore output until its scheduled slot. No value depends on an
  assumed power-on sum.
* [finish.v](finish.v) registers the pair. It combines five 10-bit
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
advance one cell per edge. The eastbound stream also carries the two
control bits for each row. [pair.v](pair.v) registers two bytes once
per eight rows, selecting either the preceding stream or new data for
the next group of eight rows. This choice is fixed through a wave.
[strip.v](strip.v) puts 16 patches and four such selectors above two
independent converters. Tile the strip 32 times horizontally.

Take the first input edge as zero. For dense products, delay the
left operand of row r by `1 + r + floor(r / 8)` half-ns edges. For
four independent paths, start fresh data at each selector and use
`1 + r % 8`. Delay top operand c by c edges. Thus both operands meet
at each cell, even across a pause, with the extra selector cycles
already included. The `first` pulse follows the left delay. All rows
of one column drain together. Supply `shift` directly at the west
edge of every row, with matching pipeline depth to the injection
point. Never advance it with the row delays.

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

The [replay](../replay.py) gives dense waves
`ceil((94 + 7 + 4)/2) + 32 + 16 = 101 ns` beyond the injection span,
then allows 16 ns for delivery. For attention the 128 issue edges
and tail take under 153 ns together, plus 16 ns of steering in
a 192 ns slot. It leaves room for reads and destination registers.
The 64 columns finish in staggered groups, overlapping for up to
32 ns. Size the receiver for 64 binary32 values per ns per panel.
Arrange the scratch banks by panel and column, with even and odd
beats interleaved in pairs.

## Physical blocks

This revision shortens the patch by 5.4 µm and narrows it by
2.592 µm. It also reduces the outline of the final converter.
The cell logic stays fixed. Move both drain windows, the power
stripes and the clock and operand pins to fit. Two converter
widths still span exactly one patch. Net area per panel falls
20.38% at unchanged arithmetic throughput. The limiting setup
and hold margins below are both under 5 ps.

| Block | Width × height in µm | Instances per panel | Registers per instance | Final cell area, µm² |
| --- | --- | ---: | ---: | ---: |
| patch | 32.832 × 30.240 | 512 | 1,036 | 631 |
| feed | 32.832 × 2.700 | 128 | 16 | 12 |
| finish_dot | 16.416 × 51.840 | 64 | 1,032 | 535 |

The panel is 1,050.624 × 546.48 µm. The area charge is the full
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
of M5. Each window spans 99 tracks spaced 96 nm apart, for wires
24 nm wide. Even when a selector is present, all 198 drain bits
can continue down the columns. The input, output, selector,
scale and clock pins are checked for the intended offsets.
The through wires are reserved, with an estimated joining load.
They have not been routed and extracted at panel level.

### Timing

Slack in ps after extraction for each block in isolation.
All three scenes use the same extracted RC. Each cell entry gives
setup / hold. Positive is within the specific constraints below.

| Library | patch | feed | finish_dot |
| --- | ---: | ---: | ---: |
| SS, 0.63 V, 100 °C | 4.695 / 16.713 | 24.251 / 17.751 | 32.540 / 21.666 |
| TT, 0.70 V, 25 °C | 50.806 / 25.068 | 84.901 / 36.306 | 48.929 / 38.092 |
| FF, 0.77 V, 0 °C | 63.611 / 14.936 | 93.469 / 4.827 | 58.605 / 19.799 |

Use 25 / 12.5 ps setup / hold uncertainty on the patch, 25 / 18
on the selector and 50 / 25 on the converter. The 4.695 ps path
ends at an east output under a budget of 110 ps after that port.
It leaves little room for error. The place and route run warns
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
| patch → patch | 43.891 | 31.232 |
| patch → feed | 63.668 | 70.530 |
| feed → patch | 83.527 | 28.978 |
| patch → finish_dot | 50.533 | 55.954 |

Bracket input slew at 0.1 and 150 ps and outgoing load at 0.01
and 3.5 fF on the first two blocks. The largest receiver data pin
is 2.3802 fF. A 2.7 µm wire through a feed adds 0.444 fF at the
platform's M5 value of 0.164264 fF/µm. The largest internal interface
output slew is 104.419 ps rounded up. This assumes one receiver,
short joins and a common parent clock within budget. It excludes
the long external operand and scale networks. Set the selector
before a wave. Provide a receiver for each rounder output with
5 fF load allowing 248 ps slew in the slow library, 250 ps of
external setup cost and 60 ps of external hold.

All three detailed routing reports were empty and local VDD and VSS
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
16,913 / 84 for patch, 348 / 0 for feed and 9,952 / 35 for the
converter. The tool estimates remaining activity. Include internal,
switching and leakage power.

| Library | patch mW | feed mW | finish_dot mW | Panel W | pJ/FLOP |
| --- | ---: | ---: | ---: | ---: | ---: |
| SS | 4.86476 | 0.0979942 | 2.22618 | 2.64578 | 0.32297 |
| TT | 6.17508 | 0.123953 | 2.82480 | 3.35829 | 0.40995 |
| FF | 7.99232 | 0.159318 | 3.66836 | 4.34724 | 0.53067 |

Divide `512 × patch + 128 × feed + 64 × finish_dot` in mW by
8,192 to get pJ/FLOP. Use the largest value rounded up to 0.54.
That includes the full converter draw even between drains. External
delay stages are charged separately in fixed power. The traces
omit glitch power and cannot bound peak activity or predict an
inference average.

## Reproduction

From this directory on Linux, use Python 3.11, Verilator 5.032,
GNU Make and a C++ compiler. The script needs a new output
directory per invocation. Leave Python assertions on.

~~~sh
out=$(mktemp -d)
env -u PDK7 bash run.sh "$out/rtl"
~~~

[dot_test.cpp](dot_test.cpp) checks **355,953** single-lane
updates, **355,945** conversions and 27 two-by-two products.
Inputs include all 254² finite pairs, 8,192 maximum same-sign
products, cancellation, pauses, drain data and random scales.
The reference scales an exact signed integer and converts it to
binary32 using IEEE rounding to nearest with ties to even.
[strip_test.cpp](strip_test.cpp) feeds the recorded east outputs of
one strip to the next on the following tick. It checks **24,576**
values from 12 full-panel products including long dense reductions,
128-position attention, a single valid token and randomized stalls.
No later strip feeds back to an earlier strip.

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
The standalone lane and full strip are still RTL. The selector
has its own 1,088-cycle gate test. RTL to mapped correctness
is supported by simulation only.
