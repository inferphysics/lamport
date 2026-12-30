# Testing eight memory ports at a time

[Design and costing](../README.md) · [Order](order.v) · [Datapath](lane.v) · [Fault cases](screen.py) · [Synthesis](synth.py)

One 4.476 × 4.064 mm stack has 16 independent paths. Their interfaces to
the six planes share wires vertically. This study parallelizes
across ports, never across planes on a shared path. Both memory
passes remain in the program. The price depends on a tester that
can give the array work this parallelism. The serial control in
the design note prices the same stack without that saving.
The [parallel contacts](../README.md#two-paths-per-signal) connect
to one logical net. The test can miss an open on one member
when the other still conducts. The [bank-selective program](paired/README.md)
adds distinct closed-bank and cross-plane cases. Its controller
area is included. Its time is shown separately.

## Time budget

One interval is 2.18285568 s at six seconds per 50 mm². Reserve
one logic interval and a floor of fourteen array intervals at
one-eighth time. Twelve would give just 3.27428352 s. Charge
the longer actual array program below. Keep 1.8% per boundary
for the interconnect program. Using 1% on each of six planes
would give only 0.130971 s. Keep the 200 ns raw page model of
the [previous design](https://github.com/strongkeep-debug/lamport/tree/1a5672d99ac7f8924b38e347de4685278e9bbdfd/experiments/split_rows/screen).
Round the tester bill up to $0.36 per stack. See
[pricing](../PROCESS.md#test-time) for slower equipment and extra patterns.

| Step | Raw commands | Refresh sweeps | Modeled seconds | Charged seconds |
| --- | ---: | ---: | ---: | ---: |
| Two passes on two backgrounds | 14,991,360 | 216 | 3.251251 | |
| Coordinate tags and inverses | 1,499,136 | 24 | 0.327936 | |
| Two retention holds with second sweeps | 0 | 2 | 0.064000 | |
| Normal path through all usable groups | | | 0.287749 | |
| **Arrays** | **16,490,496** | **242** | **3.930936** | **3.930936** |
| Serial walking patterns | 397,824 | 96 | 0.192000 | |
| Wire signatures | 24 | 6 | 0.007032 | |
| Six full-rate interface bursts | | | 0.030592 | |
| **Interfaces** | **397,848** | **102** | **0.229624** | **0.235748** |
| Logic, external links and setup | | | Unmeasured | 2.182856 |
| **Total budget** | | | | **6.349540** |

Run the test in single-edge mode at 500 MHz, half the proposed
1 Gb/s per pin in service. A command uses 100 ns for a cold open
and 64 ns for 32 beats of 1,036 bits. Allow 36 ns for distribution,
completion and compare drain. Schedule a full refresh after
75,000 commands or at the end of a stage, whichever comes first.
One sweep visits both groups in 976 rows on six planes at
100 ns each across all ports in parallel. That takes 1,171,200 ns.
Outside the two intentional holds, a row waits up to 16.1712 ms at
200 ns per command. With the full-rate check the array needs
110.939 ms more than the 3.81999744 s floor. At 193 ns it takes
3.815503 s. At 194 ns it takes 3.831993 s. Charge all excess at
the same tester rate. Stalls must respect the refresh window.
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

## Same-value writes

A write can disturb another cell even when the first cell already
holds the value being written. The standard sequence flips it
immediately after each read. The optional `extended` input on
[order.v](order.v) inserts a write of the original value first.
A paired operation on background b becomes read b, write b,
write its complement. Keep the order, direction and eight-port
masks. Sample the mode at start. Neither program omits the raw
tag, hold or interface tests.

Extend the two-cell model to four event types, two source levels
and three effects on the idle cell. Apply each fault **every**
time its condition holds. A second inversion can hide the first.
These counts start from two zeros. Each column in a row uses
the same cases.

| Trigger | Equal address, standard / extended | Different addresses, standard / extended |
| --- | ---: | ---: |
| Transition to the selected value | 5,760 / 5,760 | 11,520 / 11,520 |
| Rewrite of that value | 1,005 / 5,760 | 2,160 / 11,520 |
| Read of that value | 5,760 / 5,760 | 11,520 / 11,520 |
| Either kind of write | 5,760 / 5,760 | 11,520 / 11,520 |

[screen.py](screen.py) checks all four initial states with the
extended program, both page orders and equal addresses. All
276,480 cases raised alarms. Combining both groups for the
initial fill and final read of the **standard** scans drops the
1,005 to zero. Combining paired reads as well misses 1,344
transition cases. Keep the split accesses. As above, these are
synthetic cases. A rewrite that never physically occurs cannot
exercise the proposed trigger.

### Time for the extra writes

The extended controller issues 22,884,888 commands with
414 refresh requests and 416 sweeps. At a cold open on
every command this takes 5.1258544 s including holds. The array
time including full-rate work is 5.214571248 s. Scale its floor
by the 60/44 raw page count ratio to 5.209087418 s. Charge
the longer time. Leave logic and link time intact for **$0.44 per stack**.

There is a faster conditional option. Reuse a page **only** for
a paired write at the same plane, row, pair and mask. Every
read still opens the page afresh. Never keep a page through a
refresh. The controller exposes `reuse_row` on qualifying writes.
[order_test.cpp](order_test.cpp) reconstructs the decision from
the previous accepted command, including waits and refreshes.
It counts 5,996,544 hits after reads and 5,996,304 after writes.
[page_hits](screen.py) independently counts the 240 interruptions
by locating 75,000-command boundaries inside the triplets.

Assume a hit saves the 100 ns open. Keep the full 64 ns transfer
and 36 ns for turnaround, write recovery and control. The next
opposite write must reach the cells separately. The [CROW DRAM
background, §2](https://ghose.web.illinois.edu/papers/19isca_crow.pdf#page=3)
describes the restoration needed after a write to an open row.
It does not establish these timings for this stack. The device
must disable write combining and auto-precharge where applicable.
An idle neighbor on another port must stay idle. If these
conditions fail, use cold commands. Even with correct final data,
coalescing the two writes can remove the intended disturbance.

For time savings D on raw page commands, multiply the original
array allowance by max(1, 60/44 − D/(16,490,496 × 200 ns)).
Charge the larger of that and actual scheduled array time.
The 100 ns case needs **4.015286448 s** in this bucket, above
the scaled allowance. This costs one cent more per stack.
Charge the standard cold program in the entry.

| Extended option | Array work with service check, s | USD/stack | USD/card |
| --- | ---: | ---: | ---: |
| All qualifying writes at 100 ns | 4.015286 | 0.37 | 128.93 |
| 102 ns | 4.039272 | 0.37 | 128.93 |
| 120 ns | 4.255143 | 0.38 | 129.02 |
| 100 ns only immediately after reads | 4.614917 | 0.40 | 129.19 |
| No reuse | 5.214571 | 0.44 | 129.54 |

## Holding both values

The ordinary scan can refresh a group within 16.1712 ms. The
[service trace](../control/README.md#refresh-interval) can leave it
for 19.844480 ms, so an 18 ms cell could pass and then lose data.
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
  leaving 176.810 ms before the full-rate check at 200 ns per command.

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
and 0.205398 s on interfaces. With the full-rate checks, charge
$0.38 for this diagnostic program, or $129.02 per card.
This uses the existing hardware divider. A shorter window is
a separate control. For 16 ms including
the 1.1712 ms refresh, fit at most 68,651 commands at 216 ns.
Each 624,640-command scan then needs ten blocks instead of nine.
The other stages still fit one block each. Adding 24 sweeps
raises the array time to 3.871144 s before intentional holds.
Using two 16 ms gaps brings that to 3.903144 s before full-rate work.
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
| 66-register controller | 81.312660 |
| Largest of 16 lanes | 1,031.199660 |
| Actual sum with controller | 16,136.735760 |
| Controller and 16 largest lanes | 16,580.507220 |

Use the [40% utilization setting for ASAP7 ibex](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/designs/asap7/ibex/config.mk)
as a placement allowance. Start with 0.04145126805 mm². With the
three kinds of monitor below this fits in 0.05 mm². Charge 0.06 mm²
instead to cover the [optional controller](paired/README.md#implementation-boundary).
This is a transfer from an academic library and floorplan.
For the 500 MHz boundary use 2,000 ps between clock edges,
100/50 ps setup/hold uncertainty, inputs arriving 100–300 ps
after the edge with 25 ps transition, output delays from −50 to
300 ps and a 4 fF load. Minimum reported slack over all 17 blocks
in ps follows.

| Library corner | Setup | Hold |
| --- | ---: | ---: |
| TT | 693.640 | 44.945 |
| SS | 380.822 | 67.100 |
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
The following program checks an additional class of failures.
Tests at process and temperature extremes still need actual parts. No defective-parts
per million estimate can be inferred from this schedule.

## Service-rate burst

The 500 MHz raw test can miss a wire that arrives late at 1 GHz,
a wrong queue entry or an error covered up by correction.
Run two full-rate checks with all ports active, the [inference
sequencer](../control/README.md) and [codec](../ecc/README.md).
One uses six different physical groups and an off-chip comparison
to test the wires. The other uses a local comparator and covers
every group that can serve the workload, including replacements.
Run both before loading the model. Neither needs to preserve other
DRAM data. Each trip writes and reads one group of 16 pages per
port, 1 MiB in all. The checks are destructive.

### Six interface bursts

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
   256 destination pages in scratch, plus 256 queue and 32 command
   pages, 800 in all. The local buffers need 2,048 B/ns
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

### Wire simulation and limits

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
* Both simulations give 1,689,600 clocks for 1,056 runs, with
  540,672 beats in each direction. These include ten injected
  runs per port and plane as well as a clean run. A separate
  check applies each single flag on each of 512 beats and every
  port of one monitor, 4,096 cases. It also checks four partial
  masks, a missing final transfer and an extra transfer.

### All usable groups

Visit both halves of six planes on rows 0–920 and all 16
[replacement rows](../control/README.md#replacing-damaged-groups)
960–975. The 468 groups on rows 921–959 cannot be used by this
controller. They still get the raw tests. For a replacement at
row 960+j, temporarily program slot j with source row j on that
plane and half. Form the codeword from the original address.
Restore a verified table before service. Test mode needs permission
to reset and reload the table independently of field operation.
The enumeration in C++ visits the halves of a plane consecutively.
The group number for reports is still 12 × row + 6 × half + plane.

For each of 11,244 groups make four destructive trips. Load two
1 MiB source images, A and its complement, once. Use the same
command times as the interface bursts but check payloads **after**
the FIFO with [return_check.v](return_check.v). The test drains
all slices together. Reuse the two images across all groups.
The two templates, 256 queue pages, 32 command pages and two
extra pages use 802 of 912 allowed pages.

* Within a group let p be the port and n the beat 0–511. Start
  A with bytes 55 hex if n XOR p is even, AA otherwise. In
  128-bit slices j = 1–7, toggle bit 1 using bits 1–4 and 6–8
  of n in that order. In slices 0–6 toggle bit 121 using bit
  j mod 4 of p. Finally toggle data positions 1 and 1,017
  together using bit 5 of n. These tags distinguish all 8,192
  port and beat pairs within one pass.
* Write and check A, its complement, A from position n XOR 32,
  then A again. The third pass swaps adjacent stripes **at the
  source** with the destination and check address unchanged.
  It changes just data bits 1 and 1,017 relative to A. For a
  fixed address the successive check XORs are 807, FFF and 7F8
  hex. Every assigned data and check bit changes in both directions
  over the four writes. This is a stimulus property. The physical
  cells, unassigned bits and analog paths are outside the proof.
* The 2,048-clock slot starts with two reset clocks, two passes
  over the 16 entries to load and verify, then lock and setup.
  Prepare at 36 and use clock 63 as local tick zero. As above,
  enqueue 24 clocks after each received beat, drain at +65, take
  16 more clocks to the comparator. Sample ticks 1,001–1,512.
  Keep the queue read and write on opposite banks. A dropped
  word must propagate a missing valid indicator.
* Start [return_window.v](return_window.v) from the first registered
  open one edge after tick zero. It loads 25 so the required
  valid interval corresponds to counter 1,024–1,535. Check all
  valid masks outside the interval too. [observe.v](observe.v)
  latches any correction or rejection before the queue. The
  timer, each 128-bit comparator and the flags must be cleared
  while idle. Flush at least two edges after the final word.
  Reject missing completion, malformed status or any alarm.

[The simulation](speed.cpp) drives all 44,976 trips through one
of four identical command blocks. It checks 92,110,848 clocks
and 23,027,712 full-width beat times per direction. The full
program would move 47,160,754,176 payload bytes **each way** per
stack. It targets 95,426,838,528 assigned physical bit positions
including checks. Direct requests to all 660 reserved groups
instead raised an issue error at cycle 48.

Simulate payloads on a sample, using one port at a time and
behavioral storage. Take rows 0, 1, 487, 488, 919, 920 and the
sixteen replacement targets, all twelve plane and half choices
and all four passes. Select port (row index + 7 × (2 × plane +
half)) mod 16. With one clean and fourteen injected conditions
per case this gives 15,840 trials on both RTL and routed blocks.

| Condition | Trials |
| --- | ---: |
| Clean | 1,056 |
| Single, double, triple, quartet, three check bits, two other data bits or eight data bits | 7,392 |
| Queue corruption, beat swap or other port's data | 3,168 |
| One lane missing, entire beat missing, extra beat or late sequence | 4,224 |

All 14,784 injections produced an alarm. There were 3,168
correction and 2,112 rejection indications and 11,616 payload
mismatches, with overlap. In **5,280** trials only the payload
check caught the error. These were the selected four- and
eight-bit errors, queue faults, swaps and other-port words.
A correction indication on a multiple-bit fault can accompany
wrong data. Separately check 2,564 damaged valid sequences,
including every single lane drop and missing beat, and all
128 input bits plus a clean case for eight comparator settings.

Identical stimulus across groups cannot identify every group
alias. A common fault in address generation or in timing of
the observer and data can also escape. Keep the coordinate-tag,
wire and retention tests. There is no simulation here of a
particular manufacturer's DRAM, tester, supervisor or SRAM.

### Service test hardware

Use the [control flow](../control/run.sh) to map, place, route
and extract three local blocks. Each has an empty final local
DRC report. The mapped and routed transitions match.

| Block | Copies × outline, µm | SS setup / hold ps | TT | FF |
| --- | --- | ---: | ---: | ---: |
| Flags | 4 × 9.936 × 9.990 | 108.518 / 30.920 | 260.950 / 56.043 | 344.267 / 30.582 |
| Timer | 4 × 8.640 × 8.640 | 61.615 / 33.314 | 228.798 / 59.179 | 320.526 / 32.564 |
| Slice | 128 × 6.912 × 8.640 | 133.986 / 46.983 | 277.419 / 55.678 | 356.283 / 29.980 |

Combined with the raw test logic the outlines give
0.04979102805 mm². Worst vectorless reports of 0.0979809,
0.0480217 and 0.0301012 mW per block add 4.437 mW per stack.
This omits inter-block extraction and test-mode power sign-off.

### Tester time

Production runs the clean programs only. Allow a continuous
local clock, a separate millisecond of setup per plane for
each program and **512 MB/s** effective tester payload.
The interface program sends two 1 MiB images plus 512 bytes
of commands and status per plane, 12,585,984 bytes total.
At 1,600 ns per local run, the six runs, setup and transfers
add 30.5916 ms to 199.032 ms raw. The 235.74841344 ms allowance
requires at least 342.88 MB/s at zero setup or **409.88 MB/s**
with setup, rounded up. A 256 MB/s tester costs the same rounded
price after charging its longer program.

The array program uses two images plus 8,192 bytes for commands
and tables and 64 bytes per trip. Fit 128 slice flags and
the two monitors' per-port and group results into a 32-byte
status, with another 32 bytes for control and acknowledgement.
Use table and command templates already resident on chip.
Allow 4 µs of local control overhead per trip. In total,

~~~text
2 × 1,048,576 + 8,192 + 44,976 × 64 = 4,983,808 bytes
4,983,808 / (512 × 10⁶) = 9.734 ms
44,976 × (2,048 + 4,000) ns + 6 ms + 9.734 ms = 287.748848 ms
~~~

At 20 MB/s these schedules take 4.170392 s and 0.834341 s
including raw commands and holds. At the same rate per hour
this gives $0.41 per stack or **$129.28 per card**. Speed may
also affect the hourly price. Neither control latency nor
effective rate follows from the 12 GB/s host link on a card.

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
expects 16,888,344 transfers and 342 refresh requests in standard
mode, then 22,884,888 and 414 in extended mode. Add two sweeps
in each. It checks the open-page hint under backpressure. For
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
wire test 1689600 ticks 1056 runs 540672 beats each way 397824 corrections
PASS 92110848 control ticks, 44976 trips, 23027712 full-width beats each way
trips 15840 payload 11616 corrected 3168 rejected 2112 only-local 5280
~~~
