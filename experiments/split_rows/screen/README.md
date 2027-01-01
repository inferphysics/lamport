# Screening and diagnostics for four memory planes

[Design and costing](../README.md) · [Order](order.v) · [Datapath](lane.v) · [Fault cases](screen.py) · [Synthesis](synth.py)

One 2.880 × 5.040 mm stack has 16 independent paths. Test
ports in parallel but share wires vertically across four
logical planes on one memory wafer. The **scored** program uses the [bank-selective
order](paired/README.md), two copies of the raw lane per port and both 1 GHz
checks below. It adds an alternate column map on a second
wire test. The standard and extended programs here are
controls with one column map and a simpler sequencer. Pick one sequencer at build
time. [Duplicate contacts](../README.md#two-paths-per-signal)
carry one logical signal. A single open can escape detection.

## Time budget

For the standard control allow 120 ns to open a group,
64 ns for 32 beats on 1,036 wires at 500 MHz and 36 ns
for control, turnaround and recovery. The standard program
opens every page. After at most 75,000 commands and at
stage boundaries, restore 11,648 groups at 120 ns across
all ports. Outside the two intentional holds the maximum
gap is 17.89776 ms. The [selected program](paired/README.md#timing)
has shorter blocks and a 15.81568 ms maximum. Both require
qualification at the corresponding temperature and voltage.

| Standard control | Raw commands | Sweeps | Time, s |
| --- | ---: | ---: | ---: |
| Two passes on two backgrounds | 14,909,440 | 208 | 3.570811 |
| Coordinate tags and inverses | 1,490,944 | 32 | 0.372736 |
| Two retention holds with second sweeps | 0 | 2 | 0.064000 |
| Normal path through usable groups | | | 0.284267 |
| **Arrays** | **16,400,384** | **242** | **4.291814** |
| Serial walking patterns | 265,216 | 64 | 0.147804 |
| Wire signatures | 16 | 4 | 0.005595 |
| Four full-rate interface bursts | | | 0.020394 |
| **Interfaces** | **265,232** | **68** | **0.173793** |

The [price model](../PROCESS.md#test-time) charges at least
3.048192 s on arrays and 0.188116992 s on interfaces.
With 1.741824 s for logic the standard test needs 6.221755200 s.
Round up to **$0.36 per stack**. The bank-selective program
needs 4.234323992 billed seconds and **$0.24** with the second
walk and partial overlap, or $0.29 with no simultaneous logic test.

This is a command schedule on the normal 4 KiB transfer path. A
page may open its entire 16-pair group. Read or write only the
specified pair. Require a write to settle before the next access.
The controller must supply raw row and spare access, independent
port enables, burst counters, uncached reads, data direction,
turnaround and refresh. Bypass row remapping, the pair XOR
and correction during the raw test. Keep the column shift
and beat permutation. Handling, loading, repair, retest and any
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
   step keep both commands of a pair together. Visit all 46,592
   pages per port, including reserves. Each direction orders first
   by local page then by group. Reverse both on the way down.
   Use uniform, alternating, uniform and alternating backgrounds.
   For the second and fourth scans use the physical checkerboard
   with row substitution off. One side XOR the vertical level
   gives logical row parity XOR mat parity. Beat remapping
   changes only bit 4. The payload permutation and column
   shift preserve mat parity. This gives a checkerboard
   in all three cell coordinates. See the
   [cell map](../ARRAY.md#open-bitlines). Unassigned spares,
   dummies and unused levels need separate process tests. The total is
   119,275,520 individual port accesses.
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
220 ns per command, the raw program takes 7.995764 s before
holds. See the [cost comparison](../PROCESS.md#test-time).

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
| Read, write or two-way aliases on a 128-word model | 48,768 / 48,768 |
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

The extended controller issues 22,629,392 commands with
388 refresh requests. At 220 ns per command this takes
5.58479712 s including both holds. Array work including
service takes 5.715665728 s. Scale its floor by the 60/44
raw page count ratio to 4.503010909 s. Charge the longer
time. With logic and link time unchanged this gives **$0.44**.

There is a faster conditional option. Reuse a page **only** for
a paired write at the same plane, row, pair and mask. Every
read still opens the page afresh. Never keep a page through a
refresh. The controller exposes `reuse_row` on qualifying writes.
[order_test.cpp](order_test.cpp) reconstructs the decision from
the previous accepted command, including waits and refreshes.
It counts 5,963,776 hits after reads and 5,963,536 after writes.
[page_hits](screen.py) independently counts the 240 interruptions
by locating 75,000-command boundaries inside the triplets.

Assume a hit saves the 120 ns open. Keep the full 64 ns transfer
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
array allowance by max(1, 60/44 − D/(16,400,384 × 220 ns)).
Charge the greater of the allowance and the actual array
time below.

| Extended control | Array incl. service, s | Stack test USD | Card USD |
| --- | ---: | ---: | ---: |
| All qualifying writes at 100 ns | 4.284388 | 0.36 | 39.51 |
| 102 ns | 4.308243 | 0.36 | 39.51 |
| 120 ns | 4.522935 | 0.37 | 39.60 |
| 100 ns only immediately after reads | 5.000013 | 0.40 | 39.86 |
| No reuse | 5.715666 | 0.44 | 40.20 |

## Holding both values

The ordinary scan can refresh a group within 17.89776 ms. The
[service trace](../control/README.md#refresh-interval) can leave it
for 19.739665 ms, so an 18 ms cell could pass and then lose data.
Adapt the paired sweeps in [Liu et al., Fig. 3](https://pdl.cmu.edu/ftp/NVM/dram-retention_isca13.pdf#page=4)
to the coordinate tags, twice per stack. The **32 ms** target uses
the same ISSI comparison as the service schedule. It is a test
condition for this study. There is no retention specification for
the proposed stack.

* Write all tagged pages on all planes without remapping. After
  the final write to plane 3, the tester extends one refresh request.
  It visits all 11,648 groups in order, waits 30.60224 ms, visits
  them again in the same order, then acknowledges the request.
  No reads, writes or other refreshes may intervene. Keep error
  correction and automatic background operations off.
* Read and compare all pages. Repeat with all 1,036 bits inverted
  on every beat. This also inverts each check position. Fail on a
  mismatch, a missed sweep, a timing or reporting error or a timeout.
  The tester must track phase, issue the sweeps, time the interval
  and check completion independently. The chip supplies the existing
  stalled request, tag source and comparator.
* For group g the first visit starts at 120g ns. The second
  starts at 1,397,760 + 30,602,240 + 120g ns. Each gap is
  exactly 32 ms between starts. The first sweep already counts
  in the request total. Extending two requests adds 64 ms.

[The command simulation](order_test.cpp) observes every tag
descriptor, checks each of 2,981,888 page addresses per polarity
for one write and one read and holds off acknowledgement for
16 million extra 500 MHz cycles twice. It checks stable requests
and a timestamp model of the tester sweeps. This covers the
schedule for 2,981,888 × 32 × 1,036 = **98,855,550,976 bit
positions** per polarity, including addressable reserves. It does
not simulate the charge on those cells or test inaccessible
spares. The local refresh operation must restore the sensed
value. A decay to the wrong value must persist to readback.

[The comparator simulation](hold_tb.v) samples one bit on port 15
in each group, varying beat and wire. Model a cell that flips
if its sensitive state is held past its limit. Try each possible
weak state with the tag and its inverse. The 23,296 cases below
count group and weak state. Each gets two page reads.

| Limit | Gap | Cases that raise an alarm |
| ---: | ---: | ---: |
| 18 ms | 16.39776 ms | 0 / 23,296 |
| 18 ms | 32 ms | 23,296 / 23,296 |
| 32 ms | 32 ms | 0 / 23,296 |

The test runs 139,776 page reads with 23,296 alarms, 264 on
check positions. The shorter case waits 15 ms after one sweep.
The pass at equality is a convention of the
threshold model. Real parts need characterization and guard
time. [Pattern dependence and changing retention times](https://pdl.cmu.edu/ftp/NVM/dram-retention_isca13.pdf#page=9)
can defeat a one-time pair of patterns. Process and temperature
corners and the rates of false rejects and escapes are unknown.
For a 16 ms retention limit change the two holds too and
check ordinary refresh at the shorter interval.

## Locating an error

An accumulated bad flag alone does not give an address. For
diagnostics use the same comparator and hold the descriptor through
the final comparison. Capture the 16 flags against the current
request, clear them together with reads off and then advance.
One extra clock drains the compare pipeline, one samples and
clears it. At 500 MHz these two clocks take 4 ns. Reserve
16 ns extra per command for a separate 236 ns diagnostic run
on a rejected stack. With the standard controller's 75,000
commands per block that requires 19.09776 ms plus the ability
to survive the two intentional holds. With the 1 GHz checks
[the model](screen.py) gives 4.554220352 s of array work and
0.178036832 s of link work. The test costs $0.37 if used in
place of the normal test. Recovery and retest are extra.
On a part that cannot hold that long, reduce the block length
before using diagnostic results.

Report a 32-bit record per command containing the port mask of
failures, a valid bit, a link-test indicator and a 14-bit group ID.
The result path must drain at 20 MB/s per stack for the 236 ns run, or supply
equivalent buffering. Retain a sticky aggregate in the tester as
well. The external reporting link and driver are requirements.
Do not continue with dropped records, interface errors or timeouts.

~~~text
group = (2 × row + floor(pair/16)) × 4 + plane
~~~

[diagnose_tb.v](diagnose_tb.v) uses the actual comparator on one
port. For each of 11,648 groups flip a bit on beat zero and, on
a different read, on beat 31. Change the wire with the group ID.
Follow each faulty page with a clean one. The test checks all
23,296 alarms and 23,296 clean reads, including check wires.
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
| 66-register controller | 82.070820 |
| Largest of 16 lanes | 1,031.199660 |
| Actual sum with controller | 16,137.493920 |
| Controller and 16 largest lanes | 16,581.265380 |

Use the [40% utilization setting for ASAP7 ibex](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts/blob/3dd5892cd1d7559b1c9a1efadd25adde5b6c2820/flow/designs/asap7/ibex/config.mk)
as a placement allowance. Start with 0.04145316345 mm². With the
three kinds of monitor below this fits in 0.05 mm². Charge 0.36 mm²
instead to cover the [selected controller](paired/README.md#implementation-boundary).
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
One uses four different physical groups and an off-chip comparison
to test the wires. The other uses a local comparator and covers
every group that can serve the workload, including replacements.
Run both before loading the model. Neither needs to preserve other
DRAM data. Each trip writes and reads one group of 16 pages per
port, 1 MiB in all. The checks are destructive.
Raw storage and service addresses differ. [layout.py](../layout.py)
checks the correspondence across 66 physical groups, 32 pairs
and 32 beats. For group g the physical pair of a service
transfer to pair b is b XOR (g mod 16). The raw test names it
directly. Both modes reverse the beat halves on the same groups.
The [selector](../columns/README.md#prefetch-and-drain) enforces
that distinction. The check includes 547,008 end-row examples
over all skip codes and both directions of the address map.
The raw test covers storage on the programmed map even though
an individual raw transfer generally mixes service words.
For this reason use the field path for the ECC tests.
### Four interface bursts

1. Load one 1 MiB pattern and 50 command words. Start with empty
   queues and no replacements. Use the word order in [speed.cpp](speed.cpp),
   with the standard C++ mt19937 engine seeded with 3417. Reuse
   the data across all four planes. The normal encoder generates
   different checks for their addresses.
2. Select rows 0, 727, 728 and 1,381 respectively. On even
   planes use pairs 0–15 and on odd planes use pairs 16–31. Use
   logical stack ID 3 in test mode on each stack. Each direction
   transfers 512 beats without a gap. Issue one group open at
   tick 0, then 16 writes starting at tick 120 spaced by 32 ticks.
   Repeat at 800 and 920 for reads. There are 34 commands and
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
  held bit per port per beat. Test all four planes. Every one of
  the 265,216 substituted bits was corrected and flagged. A
  payload-only comparison would miss those faults. This is an
  isolated one-beat delay model. Multiple concurrent failures,
  defects inside a strobe and persistent timing shifts can behave
  differently.
* Both simulations give 1,126,400 clocks for 704 runs, with
  360,448 beats in each direction. These include ten injected
  runs per port and plane as well as a clean run. A separate
  check applies each single flag on each of 512 beats and every
  port of one monitor, 4,096 cases. It also checks four partial
  masks, a missing final transfer and an extra transfer.

### All usable groups

Visit both halves of four planes on rows 0–1,381 and all 16
[replacement rows](../control/README.md#replacing-damaged-groups)
1,440–1,455. The 464 groups on rows 1,382–1,439 cannot be used by this
controller. They still get the raw tests. For a replacement at
row 1,440+j, temporarily program slot j with source row j on that
plane and half. Form the codeword from the original address.
Restore a verified table before service. Test mode needs permission
to reset and reload the table independently of field operation.
The enumeration in C++ visits the halves of a plane consecutively.
The group number for reports is still 8 × row + 4 × half + plane.

For each of 11,184 groups make four destructive trips. Load two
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

[The simulation](speed.cpp) drives all 44,736 trips through one
of four identical command blocks. It checks 91,619,328 clocks
and 22,904,832 full-width beat times per direction. The full
program would move 46,909,095,936 payload bytes **each way** per
stack. It targets 94,917,623,808 assigned physical bit positions
including checks. Direct requests to all 592 reserved groups
instead raised an issue error at cycle 48.

Simulate payloads on a sample, using one port at a time and
behavioral storage. Take rows 0, 1, 727, 728, 1,380, 1,381 and the
sixteen replacement targets, all eight plane and half choices
and all four passes. Select port (row index + 7 × (2 × plane +
half)) mod 16. With one clean and fourteen injected conditions
per case this gives 10,560 trials on both RTL and routed blocks.

| Condition | Trials |
| --- | ---: |
| Clean | 704 |
| Single, double, triple, quartet, three check bits, two other data bits or eight data bits | 4,928 |
| Queue corruption, beat swap or other port's data | 2,112 |
| One lane missing, entire beat missing, extra beat or late sequence | 2,816 |

All 9,856 injections produced an alarm. There were 2,112
correction and 1,408 rejection indications and 7,744 payload
mismatches, with overlap. In **3,520** trials only the payload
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
0.04979292345 mm². Worst vectorless reports of 0.0979809,
0.0480217 and 0.0301012 mW per block add 4.437 mW per stack.
This omits inter-block extraction and test-mode power sign-off.

### Tester time

Production runs the clean programs only. Allow a continuous
local clock, a separate millisecond of setup per plane for
each program and **512 MB/s** effective tester payload.
The interface program sends two 1 MiB images plus 512 bytes
of commands and status per plane, 8,390,656 bytes total.
At 1,600 ns per local run, the four runs, setup and transfers
add 20.3944 ms to 153.39872 ms raw. The 188.116992 ms
allowance covers this single walk at 320 MB/s. At 256 MB/s
the work takes 190.18112 ms, above the allowance.

The array program uses two images plus 8,192 bytes for commands
and tables and 64 bytes per trip. Fit 128 slice flags and
the two monitors' per-port and group results into a 32-byte
status, with another 32 bytes for control and acknowledgement.
Use table and command templates already resident on chip.
Allow 4 µs of local control overhead per trip. In total,

~~~text
2 × 1,048,576 + 8,192 + 44,736 × 64 = 4,968,448 bytes
4,968,448 / (512 × 10⁶) = 9.704 ms
44,736 × (2,048 + 4,000) ns + 4 ms + 9.704 ms = 284.267328 ms
~~~

At 20 MB/s the standard controller consumes 4.530533 s on arrays
and 0.576938 s on interfaces. This costs $0.39 per stack or
**$39.77 per card**. See [paired timing](paired/README.md#timing)
for the corresponding sensitivity on the selected controller.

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

The lane test expects 44,448 vectors and 27,626 injected data
mismatches. The controller test compares every command and
expects 16,665,616 transfers and 308 refresh requests in standard
mode, then 22,629,392 and 388 in extended mode. Add two sweeps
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
compares both reports. The outputs include four lines with
137,373,600 pairs and 2,197,977,600 combinations per plane,
followed by

~~~text
wire test 1126400 ticks 704 runs 360448 beats each way 265216 corrections
PASS 91619328 control ticks, 44736 trips, 22904832 full-width beats each way
trips 10560 payload 7744 corrected 2112 rejected 1408 only-local 3520
~~~
