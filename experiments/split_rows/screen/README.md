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
would leave 3.47618304 s for a program requiring 3.6431872 s including two holds.
Allow 1.8% per boundary for the separate interconnect program.
Using 1% on each of six planes would give only 0.139047 s. Use the same 200 ns command model as
the [previous design](https://github.com/strongkeep-debug/lamport/tree/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/screen).
Round the complete tester bill up to $0.38 per stack.

| Step | Page commands | Refresh sweeps | Modeled time at 200 ns plus refresh and holds, s | Allowed, s |
| --- | ---: | ---: | ---: | ---: |
| Two passes on two backgrounds | 14,991,360 | 216 | 3.251251 | |
| Coordinate tags and inverses | 1,499,136 | 24 | 0.327936 | |
| Two retention holds with second sweeps | 0 | 2 | 0.064000 | |
| **Arrays** | **16,490,496** | **242** | **3.643187** | **4.055547** |
| Serial walking patterns | 397,824 | 96 | 0.192000 | |
| Wire signatures | 24 | 6 | 0.007032 | |
| **Interfaces** | **397,848** | **102** | **0.199032** | **0.250285** |
| **Raw total with holds** | **16,888,344** | **344** | **3.842219** | **4.305832** |
| Logic, external links and setup | | | Unmeasured | 2.317455 |
| **Total budget** | | | | **6.623287** |

Run the test in single-edge mode at 500 MHz, half the proposed
1 Gb/s per pin in service. A command uses 100 ns for a cold open
and 64 ns for 32 beats of 1,036 bits. Allow 36 ns for distribution,
completion and compare drain. Schedule a full refresh after
75,000 commands or at the end of a stage, whichever comes first.
One sweep visits both groups in 976 rows on six planes at
100 ns each across all ports in parallel. That takes 1,171,200 ns.
Outside the two intentional holds, a row waits up to 16.1712 ms at
200 ns per command. At 225 ns the array time with holds is
4.0554496 s, just 97.28 µs within budget. At 226 ns it exceeds
the allowance at 4.071940096 s. The separate service-rate burst
below uses the remaining interface time. Stalls must respect both
the ordinary refresh window and the tester budget.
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
activation exceeds electrical limits. With four active ports at
200 ns per command, the raw data portion takes 7.329 s before
holds and 7.393 s with them. The [card study](../README.md) gives both price sensitivities.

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

## Holding both values

The ordinary scan can refresh a group within 16.1712 ms. The
[service trace](../control/README.md#refresh-interval) can leave it
for 19.843232 ms, so an 18 ms cell could pass and then lose data.
Adapt the paired sweeps in [Liu et al., Fig. 3](https://pdl.cmu.edu/ftp/NVM/dram-retention_isca13.pdf#page=4)
to the coordinate tags, twice per stack. The **32 ms** target uses
the same ISSI comparison as the service schedule. It is a test
condition for this study. There is no retention specification for
the proposed stack.

* Write all tagged pages on all planes without remapping. After
  the final write to plane 5, the tester extends one refresh request.
  It visits all 11,712 groups in order, waits 30.8288 ms, visits
  them again in the same order, then acknowledges the request.
  No reads, writes or other refreshes may intervene. Keep error
  correction and automatic background operations off.
* Read and compare all pages. Repeat with all 1,036 bits inverted
  on every beat. This also inverts each check position. Fail on a
  mismatch, a missed sweep, a timing or reporting error or a timeout.
  The tester must track phase, issue the sweeps, time the interval
  and check completion independently. The chip supplies the existing
  stalled request, tag source and comparator.
* At 100 ns per group, the first visit to group g starts at 100g ns.
  The second starts at 1,171,200 + 30,828,800 + 100g ns. Each gap
  is exactly 32 ms between starts in this model. Only **one** of
  the two sweeps is extra per polarity. The first sweep is
  already in the count of 342 requests. The two extended requests add 64 ms,
  leaving 412.36 ms in the array allowance at 200 ns per command.

[The command simulation](order_test.cpp) observes every tag
descriptor, checks each of 2,998,272 page addresses per polarity
for one write and one read and holds off acknowledgement for
16 million extra 500 MHz cycles twice. It checks stable requests
and a timestamp model of the tester sweeps. This covers the
schedule for 2,998,272 × 32 × 1,036 = **99,398,713,344 bit
positions** per polarity, including addressable reserves. It does
not simulate the charge on those cells or test inaccessible
spares. The local refresh operation must restore the sensed
value. A decay to the wrong value must persist to readback.

[The comparator simulation](hold_tb.v) samples one bit on port 15
in each group, varying beat and wire. Model a cell that flips
if its sensitive state is held past its limit. Try each possible
weak state with the tag and its inverse. The 23,424 cases below
count group and weak state. Each gets two page reads.

| Limit | Gap | Cases that raise an alarm |
| ---: | ---: | ---: |
| 18 ms | 16.1712 ms | 0 / 23,424 |
| 18 ms | 32 ms | 23,424 / 23,424 |
| 32 ms | 32 ms | 0 / 23,424 |

The test runs 140,544 page reads with 23,424 alarms, 264 on
check positions. The pass at equality is a convention of the
threshold model. Real parts need characterization and guard
time. [Pattern dependence and changing retention times](https://pdl.cmu.edu/ftp/NVM/dram-retention_isca13.pdf#page=9)
can defeat a one-time pair of patterns. Process and temperature
corners and the rates of false rejects and escapes are unknown.
If a lot only supports a 16 ms target, the test needs both a
shorter ordinary interval and a shorter deliberate gap.

## Locating an error

An accumulated bad flag alone does not give an address. For
diagnostics use the same comparator and hold the descriptor through
the final comparison. Capture the 16 flags against the current
request, clear them together with reads off and then advance.
One extra clock drains the compare pipeline, one samples and
clears it. At 500 MHz these two clocks take 4 ns. Reserve 16 ns
extra per command for a 216 ns diagnostic trace. Keep 75,000
commands between ordinary sweeps for a maximum row wait of
17.3712 ms outside the two holds, including refresh. [Recomputing](screen.py)
gives 3.907035 s on arrays including the two holds
and 0.205398 s on interfaces. The two time budgets still hold.
This uses the existing hardware divider. A shorter window is
a separate control. For 16 ms including
the 1.1712 ms refresh, fit at most 68,651 commands at 216 ns.
Each 624,640-command scan then needs ten blocks instead of nine.
The other stages still fit one block each. Adding 24 sweeps
raises the array time to 3.871144 s before intentional holds.
Using two 16 ms gaps brings that to 3.903144 s, still inside the budget.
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
operation, including both sweeps on an extended request. Clear
the error flags with reads disabled before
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
as a placement allowance. Add the four monitor outlines below to
0.041444 mm² and round up to 0.05 mm².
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
The following burst checks an additional class of failures.
Tests at process and temperature extremes still need actual parts. No defective-parts
per million estimate can be inferred from this schedule.

## Service-rate burst

The raw test compares the assigned data and check cells at 500 MHz. It can miss a
signal that arrives late only at the normal transfer rate. Follow
it with a short test using the [normal sequencer](../control/README.md)
and the [normal codec](../ecc/README.md) at 1 GHz. Run it on the
stack before inference. All 16 ports move together here. Each
plane gets one group of 16 pages per port, just **1 MiB** out
of 1,952 MiB on that plane. This checks all data and check wires
but only samples the array.

### Program and data

1. Load one 1 MiB pattern and 50 command words. Start with empty
   queues and no replacements. Use the word order in [speed.cpp](speed.cpp),
   with the standard C++ mt19937 engine seeded with 3417. Reuse
   the data across all six planes. The normal encoder generates
   different checks for their addresses.
2. Select rows 0, 1, 487, 488, 919 and 920 respectively. On even
   planes use pairs 0–15 and on odd planes use pairs 16–31. Use
   logical stack ID 3 in test mode on each stack. Each direction
   transfers 512 beats without a gap. Issue one group open at
   tick 0, then 16 writes starting at tick 100 spaced by 32 ticks.
   Repeat at 820 and 920 for reads. There are 34 commands and
   16 queue reads. Keep other stages idle. No other DRAM data
   needs to survive this test.
3. Supply each intended beat address two ticks before its data
   reaches the codec. Write data enters eight clocks before launch.
   Return data takes 16 transport clocks and eight codec edges.
   Start draining the queue 65 clocks after the first read starts
   at the local controller. This gives time for a whole page and
   keeps reads and fills on opposite banks. Reserve 256 source and
   256 destination pages in scratch, plus 384 queue and 32 command
   pages, 928 in all. The local buffers need 2,048 B/ns
   for each stream in its active phase.
4. Read back and compare all payload bits off chip. Reject any
   correction, uncorrectable error, mismatch, lost status, timeout,
   collision or incomplete burst. Require the expected completion
   time. The [local monitor](observe.v) keeps one correction and
   one fatal flag per port through readout. Each group has four
   ports, a completion flag and a protocol flag. Clock it from
   the previous registered receive strobes and codec results.
   Sample the result on edge 24 after the transfer edge. Ignore
   inactive pipeline outputs. Clear only with the pipeline empty.

### Simulation and limits

Use the same launch times for all 16 ports. Simulate their data
separately with a behavioral store. The test checks the real
sequencer, group controller, address selector, codec and monitor.
The code drives SRAM returns, transport delay, data steering,
expected results and flag readout. The C++ model verifies queue
requests but omits the SRAM circuits, off-chip comparison link,
supervisor and analog channel.

* At each of the 511 boundaries a wire can stay low, rise, fall or stay
  high. For each plane, check that every one of the 137,373,600
  unordered wire pairs sees all 16 combinations, including pairs
  involving check bits. This counts digital patterns on a clean
  channel. It does not show that a receiver will see each transition.
* For each of 16,576 wires hold its previous value on one rise and
  one fall, on writes and returns separately. Inject at most one
  held bit per port per beat. Test all six planes. Every one of
  the 397,824 substituted bits was corrected and flagged. A
  payload-only comparison would miss those faults. This is an
  isolated one-beat delay model. Multiple concurrent failures,
  defects inside a strobe and persistent timing shifts can behave
  differently.
* Both simulations give 1,663,200 clocks for 1,056 runs, with
  540,672 beats in each direction. These include ten injected
  runs per port and plane as well as a clean run. A separate
  check applies each single flag on each of 512 beats and every
  port of one monitor, 4,096 cases. It also checks four partial
  masks, a missing final transfer and an extra transfer.

The [control flow](../control/run.sh) routes one 42-register
monitor in 35.424 × 35.64 µm. Mapping gives 19.201860 µm² and
the routed cells occupy 36 µm². The final local DRC report is
empty. Local setup / hold margins are 106.641 / 32.453 ps at SS,
259.846 / 54.278 ps at TT and 343.477 / 29.464 ps at FF.
The worst vectorless estimate is 0.0984375 mW per group. The
four outlines add 0.00505004544 mm² to the 0.04144412385 mm²
raw test budget, within 0.05 mm². The transition check matches
the mapped and routed monitor. Inter-block wires and clock skew
still need sign-off.

### Tester time

One production pass runs **only the clean program** on all ports
in parallel, once per plane. Allow 1,575 ns per plane including
reset, mapping setup, issue, distribution and drain. Each plane
gets two 1 MiB transfers to and from the tester plus 512 bytes
for command words, disabled table entries and status, 12,585,984
bytes per stack. Budget one additional millisecond per plane
for setup. This is a condition for the equipment, not a measured
setup time. The test does not wait for the external link between
the write and read bursts.

| Per stack | Time |
| --- | ---: |
| Raw interface test at 200 ns per page | 199.032 ms |
| Six local programs | 0.00945 ms |
| Setup allowance | 6.000 ms |
| Tester transfers at 512 MB/s effective | 24.582 ms |
| Total | 229.62345 ms |
| Interface allowance | 250.28518 ms |

The required sustained tester payload rate is 245.62 MB/s with
zero extra setup or **278.19 MB/s** with the setup allowance,
both rounded up. A 256 MB/s interface exceeds the
time budget. At 20 MB/s the interface program would take 834.34 ms.
Charging the excess at the same tester rate and rounding the
stack price up again gives $0.41 per stack or **$137.46 per
card**. This sensitivity assumes no change in the hourly tester
rate. Higher speed can change the equipment price too. The proposed
12 GB/s host link on the card gives no guarantee about a tester's
contacts, firmware, buffer path or rate on an unpackaged stack.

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
for tb in diagnose_tb hold_tb; do
    verilator --binary --timing -j 2 --top-module "$tb" --Mdir "$work/$tb" lane.v "$tb.v"
    "$work/$tb/V$tb"
done
verilator --cc --exe --build -j 2 --top-module screen_order \
    --Mdir "$work/obj" order.v "$PWD/order_test.cpp"
"$work/obj/Vscreen_order"
~~~

The lane test expects 42,400 vectors and 27,626 injected data
mismatches. The controller test compares every command and
expects 16,888,344 transfers and 342 refresh requests. The tester
model extends two of them for a total of 344 sweeps. For
mapping, set `LIB` to the pinned NLDM directory linked above.
Files may be plain or gzipped. The FF SIMPLE file uses revision
250407. The script runs synthesis in a temporary directory and
checks the expected register counts and timing reports.

~~~sh
python synth.py "$LIB"
python synth.py "$LIB" --prove
~~~

The first synthesis command proves the controller and times all blocks.
The second also proves the data lanes. Use `--lane 0 --prove`
for one lane. These checks compare the gate functions after
buffer insertion with the register-transfer code. They expose
the internal state, check that reset (clear with reads disabled
for a lane) establishes equality and that equality implies
equality after an arbitrary next input. They are two-state
logic checks at active clock edges. They do not establish
the quality of the memory or a physical timing guarantee.

For the service-rate experiment use the [control](../control/README.md#reproduce)
and [ECC](../ecc/README.md#reproduce) tool versions and a C++17
compiler. Give [speed.sh](speed.sh) both build directories and
an unused output directory. From here run

~~~sh
work=$(mktemp -d)
bash ../control/run.sh "$work/control"
bash ../ecc/run.sh "$work/ecc"
bash speed.sh "$work/control" "$work/ecc" "$work/burst"
~~~

Without `PDK7` this uses RTL only. With the same `PDK7` exported
for both builds, the last step also runs the routed gates and
compares both reports. The outputs include six lines with
137,373,600 pairs and 2,197,977,600 combinations per plane,
followed by

~~~text
PASS 1663200 clocks, 1056 runs, 540672 writes, 540672 reads, 397824 corrections
~~~
