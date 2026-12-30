# Testing eight memory ports at a time

[Design and costing](../README.md) · [Order](order.v) · [Datapath](lane.v) · [Fault cases](screen.py) · [Synthesis](synth.py)

One 4.752 × 4.064 mm stack has 16 independent paths. Their interfaces to
the six planes share wires vertically. This study parallelizes
across ports, never across planes on a shared path. Both memory
passes remain in the program. The price depends on a tester that
can give the array work this parallelism. The serial control in
the design note prices the same stack without that saving.
The [parallel contacts](../README.md#two-paths-per-signal) connect
to one logical net. A logic test can miss an open on one member
when the other member still conducts. The paired paths carry the
same patterns and receive a single pass/fail result.

## Time budget

One interval is 2.31745536 s at six seconds per 50 mm². Keep
one full logic interval and fourteen array intervals at one-eighth
time. Keep the fourteen even on six wafers. A reduction to twelve
would leave 3.47618304 s for an array program requiring 3.5791872 s.
Allow 1.8% per boundary for the separate interconnect program.
Using 1% on each of six planes would give only 0.139047 s. Use the same 200 ns command model as
the [previous design](https://github.com/strongkeep-debug/lamport/tree/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/screen).
Round the complete tester bill up to $0.38 per stack.

| Step | Page commands | Refresh sweeps | Measured count × 200 ns plus refresh, s | Allowed, s |
| --- | ---: | ---: | ---: | ---: |
| Two passes on two backgrounds | 14,991,360 | 216 | 3.251251 | |
| Coordinate tags and inverses | 1,499,136 | 24 | 0.327936 | |
| **Arrays** | **16,490,496** | **240** | **3.579187** | **4.055547** |
| Serial walking patterns | 397,824 | 96 | 0.192000 | |
| Wire signatures | 24 | 6 | 0.007032 | |
| **Interfaces** | **397,848** | **102** | **0.199032** | **0.250285** |
| **Data total** | **16,888,344** | **342** | **3.778219** | **4.305832** |
| Logic, external links and setup | | | Unmeasured | 2.317455 |
| **Total budget** | | | | **6.623287** |

Run the test in single-edge mode at 500 MHz, half the proposed
1 Gb/s per pin in service. A command uses 100 ns for a cold open
and 64 ns for 32 beats of 1,036 bits. Allow 36 ns for distribution,
completion and compare drain. Schedule a full refresh after
75,000 commands or at the end of a stage, whichever comes first.
One sweep visits both groups in 976 rows on six planes at
100 ns each across all ports in parallel. That takes 1,171,200 ns.
With the same refresh order a row waits up to 16.1712 ms. At
228 ns per command both budgets still hold. At 229 ns the arrays
alone take 4.057411584 s and exceed 4.055547 s even though the link
time fits. Additional stalls must respect retention too.
These settings require a part qualified for the longer window.
For a 16 ms requirement, see the alternative below and the
[service schedule](../control/README.md#refresh-interval).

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
   step keep both commands of a pair together. Visit all 31,232
   pages per port, including reserves. Each direction orders first
   by local page then by group. Reverse both on the way down.
   Use uniform, alternating, uniform and alternating backgrounds.
   For the second and fourth scans use the physical checkerboard
   before spare remapping. The parity of a physical line equals that
   of the logical row. The parity of a bitline is beat parity XOR
   mat parity, including the twelve check positions. See the
   [cell map](../ARRAY.md#open-bitlines). Unassigned spares, dummies
   and half-occupied ends need separate process tests. The total is
   119,930,880 individual port accesses.
2. Fill **all planes** with coordinate tags before reading them
   back. Repeat with complemented tags. In each 64-bit word the
   low 32 bits encode port, plane, row, bank pair, beat and slot
   in 4, 3, 11, 5, 5 and 4 bits. The high half is the complement.
   A consistent bijective relabeling on reads and writes is
   externally invisible. The tag test targets collisions and
   inconsistent remapping. On the twelve extra wires send the low
   two row bits, pair and beat. This pattern can alias on the extra
   wires alone. It is separate from the normal [codec](../ecc/README.md).
3. For each plane and port, write and read page zero with each
   walking one and zero. This phase runs one port at a time.
4. Write and read an identification page on each plane and repeat
   inverted, using all ports as in a normal full stripe. Give each
   wire a different 15-bit index and one common zero. Send a bit
   and its complement in adjacent beats. For any of the 137,373,600
   wire pairs, a differing bit gives opposite transitions. The
   common bit gives equal transitions. The second page reverses
   both. This proves the stimulus at the digital outputs. Analog
   settling, shorts and path observability still need physical tests.

The four scans through each plane partition the ports differently.
Number ports p in row-major order. Assign p when p < 8 and
23 − p otherwise. Partition on bit 0 in the first scan and move
one bit higher each scan. In hex, use the following masks.

| Scan | First group | Second group | Background |
| --- | --- | --- | --- |
| 0 | aa55 | 55aa | uniform |
| 1 | cc33 | 33cc | alternating |
| 2 | f00f | 0ff0 | uniform |
| 3 | 00ff | ff00 | alternating |

The eight stored masks each have eight set bits.
[order_test.cpp](order_test.cpp) reconstructs them from the rule.
All 16 histories differ, so every pair is separated at least once.
Complementary histories are two grid rows apart. All 42 neighboring
pairs, including diagonals, are also active together at least once.
For equal disjoint batches of the 16 ports, the only larger width
is 16. That would move every pair together in every scan.

Switching all ports at once would still check each cell. However,
it removes the idle-neighbor opportunities in the experiment below.
Using fewer ports requires longer, but may help if simultaneous
activation exceeds electrical limits. The time for the data portion
with four active ports is 7.329 s at 200 ns per command. The
[card study](../README.md) gives both price sensitivities.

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
| Same address, all ports active | 0 / 5,760 |
| Same address on two ports, fixed groups | 3,072 / 5,760 |
| Same address, rotating groups | 5,760 / 5,760 |
| Same address, one port at a time | 5,760 / 5,760 |
| Different addresses in either order, rotating | 11,520 / 11,520 |
| Stuck and blocked transitions on a four-page model | 512 / 512 |
| Read, write or two-way aliases on a 192-word model | 110,016 / 110,016 |
| Consistent read and write swaps on that model | 0 / 4 |

These are counts of synthetic cases. This model deliberately
requires an idle victim. At the same address an all-active
March scan cannot trigger this particular fault. The counts
say nothing about other fault classes, later test phases or
the frequency of any of these faults. There is no population
weighting. The two-cell model excludes simultaneous analog
disturbances, intra-word interactions, retention defects,
multiple faults and faults in the tester. A bit that fails
only with some other ports switching can escape. The tag
experiment uses deterministic last-write-wins storage for
colliding writes. Real collisions can have different outcomes.

## Locating an error

An accumulated bad flag alone does not give an address. For
diagnostics use the same comparator and hold the descriptor through
the final comparison. Capture the 16 flags against the current
request, clear them together with reads off and then advance.
One extra clock drains the compare pipeline, one samples and
clears it. At 500 MHz these two clocks take 4 ns. Reserve 16 ns
extra per command for a 216 ns diagnostic trace. Keep 75,000
commands between sweeps for a maximum
row wait of 17.3712 ms including refresh. [Recomputing](screen.py)
gives 3.843035 s on arrays
and 0.205398 s on interfaces. The two time budgets still hold.
This uses the existing hardware divider and requires retention
at the longer interval. A shorter test window is a separate control. For 16 ms including
the 1.1712 ms refresh, fit at most 68,651 commands at 216 ns.
Each 624,640-command scan then needs ten blocks instead of nine.
The other stages still fit one block each. Adding 24 sweeps
raises the array time to 3.871144 s, still inside the budget.
This would require changing the hardware divider and rechecking
the sequencer. Only the 75,000-command version was synthesized.

Report a 32-bit record per command containing the port mask of
failures, a valid bit, a link-test indicator and a 14-bit group ID.
The result path must drain at 20 MB/s per stack at 200 ns, or supply
equivalent buffering. Retain a sticky aggregate in the tester as
well. The external reporting link and driver are requirements.
Do not continue with dropped records, interface errors or timeouts.

~~~text
group = (2 × row + floor(pair/16)) × 6 + plane
~~~

[diagnose_tb.v](diagnose_tb.v) uses the actual comparator on one
port. For each of 11,712 groups flip a bit on beat zero and, on
a different read, on beat 31. Change the wire with the group ID.
Follow each faulty page with a clean one. The test checks all
23,424 alarms and 23,424 clean reads, including check wires.
It tests address reporting against a held descriptor. It does
not recreate the underlying physical faults.

An alarm identifies a **suspect read**. A bad wire, bad write,
coupling, misaddressed operation or other cause can produce the
same observation. The [repair study](../control/README.md#replacing-damaged-groups)
requires an independently confirmed list of isolated defects and
tested spares. It does not automatically repair every alarm.

## Hardware boundary

[order.v](order.v) supplies one stable descriptor per transfer.
Start after reset. While `run` is high, `refresh` takes priority
over a page command. Pulse `complete` only after finishing that
operation. Clear the error flags with reads disabled before
starting. Give the selected [lane](lane.v) the burst beat and
read or write strobe. It forwards normal writes outside test.
The read path compares 32 data chunks plus one check chunk and accumulates a sticky error
per port. Leave a cycle after the final comparison before
sampling the flags. The host must check all 16 flags and
completion, including timeouts. The simulation delays selected
acknowledgments to check backpressure. It counts operations. The analog access times above are assumptions.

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
| 64-register controller | 78.454980 |
| Largest of 16 lanes | 1,031.199660 |
| Actual sum with controller | 16,133.878080 |
| Controller and 16 largest lanes | 16,577.649540 |

Use the [40% utilization setting for ASAP7 ibex](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/designs/asap7/ibex/config.mk)
as a placement allowance. Round 0.041444 mm² up to 0.05 mm².
This is a transfer from an academic library and floorplan.
For the 500 MHz boundary use 2,000 ps between clock edges,
100/50 ps setup/hold uncertainty, inputs arriving 100–300 ps
after the edge with 25 ps transition, output delays from −50 to
300 ps and a 4 fF load. Minimum reported slack over all 17 blocks
in ps follows.

| Library corner | Setup | Hold |
| --- | ---: | ---: |
| TT | 693.640 | 44.945 |
| SS | 380.822 | 59.636 |
| FF | 863.917 | 24.851 |

These are ideal-wire local paths. A sequencer output is a local
handoff to the existing command distribution. Long wires and
fanout to remote lanes would need separate distribution buffers. The data path includes the normal write mux.
Placement, routing, skew, clock tree, distribution across ports,
voltage drop and the integration with the controller remain
unverified. Testing must run with compute idle and provisioned
cooling. The per-stack power model is for inference. The added
cells share the die's existing static allowance. No switching
power or simultaneous activation limit has been measured for test.
A failure that appears only at the faster service rate can escape.
An at-speed loopback and tests at process and temperature extremes
would be important before relying on the part. No defective-parts
per million estimate can be inferred from this schedule.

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
iverilog -g2012 -Wall -s diagnose_tb -o "$work/report" lane.v diagnose_tb.v
vvp "$work/report"
verilator --cc --exe --build -j 2 --top-module screen_order \
    --Mdir "$work/obj" order.v "$PWD/order_test.cpp"
"$work/obj/Vscreen_order"
~~~

The lane test expects 42,400 vectors and 27,626 injected data
mismatches. The controller test compares every command and
expects 16,888,344 transfers and 342 refresh sweeps. For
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
