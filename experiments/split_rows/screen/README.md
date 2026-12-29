# Testing eight ports at a time

[Design and costing](../README.md) · [Order](order.v) · [Datapath](lane.v) · [Fault cases](screen.py) · [Synthesis](synth.py)

One 6.672 mm stack has 24 independent paths. Their interfaces to
the three planes share wires vertically. This study parallelizes
across ports, never across planes on a shared path. Both memory
passes remain in the program. The price depends on a tester that
can give the array work this parallelism. The serial control in
the design note prices the same stack without that saving.

## Time budget

Use one block of 5.34187008 s per die-sized check as in the
[serial control](../README.md#test-policy-and-risk). Keep the whole
logic block, six array blocks at 1/8 time each and a separate
1/100 block per interface. The last ratio follows the Taouil
cost model. The blocks are allowances. The following independent
count checks that the data movement and comparisons can fit.

| Step | Page commands | Refresh sweeps | At 200 ns, s | Reserved, s |
| --- | ---: | ---: | ---: | ---: |
| Two passes on two backgrounds | 14,883,840 | 204 | 3.134909 | |
| Coordinate tags and inverses | 1,488,384 | 24 | 0.316282 | |
| **Arrays** | **16,372,224** | **228** | **3.451190** | **4.006403** |
| Serial walking patterns | 294,912 | 72 | 0.114797 | |
| Wire signatures | 12 | 3 | 0.002328 | |
| **Interfaces** | **294,924** | **75** | **0.117125** | **0.160256** |
| **Data total** | **16,667,148** | **303** | **3.568315** | **4.166659** |
| Logic and external links | | | Unmeasured | 5.341870 |
| **Total budget** | | | | **9.508529** |

A command uses 100 ns for a cold activation and 64 ns for 32 beats
of 1,024 bits. Allow 36 ns for command distribution, turnaround,
completion and compare drain. The time includes a full refresh at
75,000 commands or the end of a stage, whichever comes first. One
refresh visits both groups in 1,292 rows on three planes at 100 ns
each, across all ports in parallel. This takes 775,200 ns. A row
waits at most 15.7752 ms at the proposed access time, allowing for
the sweep itself. At 225 ns both time budgets still hold. At 250 ns
the data alone take 4.402 s and exceed the 4.167 s allowance. At
either time the refresh interval remains below 32 ms. Extra stalls
must also respect retention.

This is a command schedule on the normal 4 KiB transfer path. A
page may open its entire 16-pair group. Read or write only the
specified pair. Require a write to settle before the next access.
The controller must supply raw row and spare access, independent
port enables, burst counters, uncached reads, data direction,
turnaround and refresh. Bypass repair remapping and correction
during the raw test. Handling, loading, repair, retest and any
extra process corners need quotes. None of these times measures
a production tester.

## Commands and pairs

[Wang, Vasudevan and Lee, §4.2](https://hsienhsinlee.github.io/MARS/pub/3dic12.pdf#page=4)
test independent layers in parallel. Here the independent resource
is a port. [Tulsyan et al.](https://research.google/pubs/enhancements-in-memory-test-for-improved-diagnosability-and-comprehensive-multi-bank-test/)
discuss concurrent bank stress and power limits. Neither paper
provides this port schedule or a price for this device.

1. Issue a word-oriented March C− sequence on one plane. Write a
   background up, read and invert up, read and restore up, repeat
   those two steps down, finally read up. For each read/write
   step keep both commands of a pair together. Visit all 41,344
   pages per port, including reserves. Each direction orders first
   by local page then by group. Reverse both on the way down.
   Use uniform, alternating, uniform and alternating backgrounds.
   The total is 119,070,720 individual port accesses.
2. Fill **all planes** with coordinate tags before reading them
   back. Repeat with complemented tags. In each 64-bit word the
   low 32 bits encode port, plane, row, bank pair, beat and slot
   in 5, 2, 11, 5, 5 and 4 bits. The high half is the complement.
   A consistent bijective relabeling on reads and writes is
   externally invisible. The tag test targets collisions and
   inconsistent remapping.
3. For each plane and port, write and read page zero with each
   walking one and zero. This phase runs one port at a time.
4. Write and read an identification page on each plane and repeat
   inverted, using all ports as in a normal full stripe. Give each
   wire a different 15-bit index, plus a common zero. Send one bit
   and its complement in adjacent beats. For any of the 301,977,600
   wire pairs, a differing bit gives opposite transitions. The
   common bit gives equal transitions. The second page reverses
   both. This proves the stimulus at the digital outputs. Analog
   settling, shorts and path observability still need physical tests.

The four scans through each plane partition the ports differently.
Assign each port a slot in the permutation in [screen.py](screen.py).
Group the slots into eight triples. For triple numbers 1 through 8
let a and b be their two base-three digits. For position c within
a triple use groups

~~~text
c, c+a, c+b, c+a-b       (modulo 3)
~~~

All groups contain eight ports. Two different slots agree in at
most two scans. The permutation also gives each of the 68 adjacent
pairs on the 6 × 4 grid, including diagonals, a shared scan. Four
partitions into only two groups can encode at most 16 different
histories. At least two of the 24 ports would always move together.
Eight is the largest equal group size avoiding that problem for
these four scans. The sequencer stores 12 masks, three per scan. The C++ reference reconstructs them from the formula.

## What the fault experiment tests

A fixed group can miss a fault that only affects an idle neighbor.
For each ordered pair of ports select two bit parities independently,
a rising or falling edge at the first port, and one of three effects
on the idle victim (force low, force high, invert). Simulate both
cells and check reads, starting from zero. The generator projects
the command stream onto those two cells. An independent check
compares the projection to the full order on three addresses.

| Case | Alarms / injected |
| --- | ---: |
| Same address on two ports, fixed groups | 9,216 / 13,248 |
| Same address, rotating groups | 13,248 / 13,248 |
| Same address, one port at a time | 13,248 / 13,248 |
| Different addresses in either order, rotating | 26,496 / 26,496 |
| Stuck and blocked transitions on a four-page model | 768 / 768 |
| Read, write or two-way aliases on a 96-word model | 27,360 / 27,360 |
| Consistent read and write swaps on that model | 0 / 4 |

These are counts of synthetic cases. There is no population
weighting. The two-cell model excludes simultaneous analog
disturbances, intra-word interactions, retention defects,
multiple faults and faults in the tester. A bit that fails
only with some other ports switching can escape. The tag
experiment uses deterministic last-write-wins storage for
colliding writes. Real collisions can have different outcomes.

## Hardware boundary

[order.v](order.v) supplies one stable descriptor per transfer.
Start after reset. While `run` is high, `refresh` takes priority
over a page command. Pulse `complete` only after finishing that
operation. Clear the error flags with reads disabled before
starting. Give the selected [lane](lane.v) the burst beat and
read or write strobe. It forwards normal writes outside test.
The read path compares 32 chunks and accumulates a sticky error
per port. Leave a cycle after the final comparison before
sampling the flags. The host must check all 24 flags and
completion, including timeouts. The simulation delays selected
acknowledgments to check backpressure. It counts operations,
not the analog access times assigned above.

Map each specialized lane and one sequencer against the predictive
[ASAP7 RVT libraries](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/tree/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/platforms/asap7/lib/NLDM).
Use the TT sequential, simple and buffer cells with ABC's
1,200 ps target, a BUFx4 driver and 4 fF load. Preserve internal
state names for equivalence checks. An early mapping had short
hold paths. Add three HB4 cells at each sequencer register output
and at each error flag and one HB2 at each lane register input.
The totals below include those delay cells.

| Cell area including delay cells | µm² |
| --- | ---: |
| 64-register controller | 82.989360 |
| Largest of 24 lanes | 1,011.808260 |
| Actual sum with controller | 23,680.223640 |
| Controller and 24 largest lanes | 24,366.387600 |

Use the [40% utilization setting for ASAP7 ibex](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/designs/asap7/ibex/config.mk)
as a placement allowance. Round 0.060916 mm² up to 0.07 mm².
This is a transfer from an academic library and floorplan.
For the 500 MHz boundary use 2,000 ps between clock edges,
100/50 ps setup/hold uncertainty, inputs arriving 100–300 ps
after the edge with 25 ps transition, output delays from −50 to
300 ps and a 4 fF load. Minimum reported slack over all 25 blocks
in ps follows.

| Library corner | Setup | Hold |
| --- | ---: | ---: |
| TT | 691.284 | 44.945 |
| SS | 380.803 | 59.636 |
| FF | 863.823 | 25.830 |

These are ideal-wire local paths. A sequencer output is a local
handoff to the existing command distribution. Long wires and
fanout to remote lanes would need separate distribution buffers. The data path includes the normal write mux.
Placement, routing, skew, clock tree, distribution across ports,
voltage drop and the integration with the controller remain
unverified. Testing must run with compute idle and provisioned
cooling. The per-stack power model is for inference. The added
cells share the die's existing static allowance. No switching
power or simultaneous activation limit has been measured for test.

## Reproduce

The main score requires only Lamport. From this directory the
fault study uses Python 3.11 or later. The remaining commands
are optional hardware checks. I used Icarus 12.0, Verilator
5.032, Yosys and yosys-abc 0.52 and OpenSTA 2.0.17 on Ubuntu.

~~~sh
python screen.py
work=$(mktemp -d)
iverilog -g2012 -Wall -s tb -o "$work/vectors" lane.v lane_tb.v
vvp "$work/vectors"
verilator --cc --exe --build -j 2 --top-module screen_order \
    --Mdir "$work/obj" order.v "$PWD/order_test.cpp"
"$work/obj/Vscreen_order"
~~~

The lane test expects 55,392 vectors and 40,960 injected data
mismatches. The controller test compares every command and
expects 16,667,148 transfers and 303 refresh sweeps. For
mapping, set `LIB` to the pinned NLDM directory linked above.
Files may be plain or gzipped. The FF SIMPLE file uses revision
250407. The script runs synthesis in a temporary directory and
checks the expected register counts and timing reports.

~~~sh
python synth.py "$LIB"
python synth.py "$LIB" --prove
~~~

The first command proves the controller and times all blocks.
The second also proves the data lanes. Use `--lane 0 --prove`
for one lane. These checks compare the gate functions after
buffer insertion with the register-transfer code. They expose
the internal state, check that reset (clear with reads disabled
for a lane) establishes equality and that equality implies
equality after an arbitrary next input. They are two-state
logic checks at active clock edges. They do not establish
the quality of the memory or a physical timing guarantee.
