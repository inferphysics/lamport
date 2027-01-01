# Shared memory command issue

[Machine study](../README.md) · [Compiler](image.py) · [Sequencer](stream_issue.v) · [Group controller](row_group.v) · [Timing script](issue.tcl)

The workload has a fixed shape. Within a stripe, all 16 ports get
the same address, timing and direction. Give one group of four ports
a common row counter, bank selection, burst counter and strobes.
Each still has 1,024 data and 12 check pins. Four copies of this group
receive the same instructions. Hardware test uses its own
[order generator](../screen/paired/README.md) and per-port enables.

This study implements the command paths for the 80 transformer layers
and the vocabulary projection. It checks command timing, mapping of
each command word into two SRAM banks, distribution delay and burst order.
It leaves the DRAM devices and analog I/O, SRAM macros, arbitration
with the test path, vector operations, collectives and signal routing
between blocks as requirements. It assumes **no unplanned stalls**.
A late transfer, reset, invalid request or lost clock invalidates the
step. A production part would need detection, containment and restart.

## Program

Use one layer template and one vocabulary template. For a layer,
start at group `135 × layer`. A group covers 16 consecutive
stripes, so this puts both the 2,145 scheduled stripes and the
first two KV writes at fixed relative addresses. There are eight
groups per row. A layer advances sixteen rows and seven groups.
To start layer i (80 for the vocabulary), divide 135 × i by eight.
The quotient is the base row. Encode the remainder as one half bit,
a reserved zero and a two-bit plane. Register this phase on prepare.

Add the template plane and the starting plane. Use the two low
bits for the plane. Add the carry to the two half bits. The low
bit selects pairs 0–15 or 16–31. Carry out adds a row. Parallel
adders form both possible rows. At the vocabulary boundary,
10,800 = 1,350 × 8, so the first read is on plane 0 of row 1,350.
Weight reads pause through the 18 gathers (17 for 15 panels). A first
position write fills unused offsets with zeros. Repeating the
program in simulation exercises refresh rollover using the same
test addresses. It does not append two positions to one prompt.

Use a 64-bit word per event. Bit 63 stops the stream, bits 62:45
are the scheduled nanosecond. Times range from zero to 262,142.
Pack fields least significant first. Zero unused bits.

| Stream | Low fields, in bits | Highest used payload bit |
| --- | --- | ---: |
| Writer | op 3, plane code 3, relative row 11, pair 5, slot 5, port mask 16 | 42 |
| Reader | first page modulo 256 in 9, count 7, unit 4, packet 12, duration 7 | 38 |

| Program | Span ns | Writer words | Reader words | SRAM start words |
| --- | ---: | ---: | ---: | ---: |
| 14, layer | 108,022 | 2,359 | 2,257 | 0 and 2,359 |
| 14, vocabulary | 137,986 | 2,134 | 2,304 | 4,616 and 6,750 |
| 15, layer | 106,434 | 2,359 | 2,185 | 0 and 2,359 |
| 15, vocabulary | 137,514 | 2,144 | 2,176 | 4,544 and 6,688 |

Load one image at a time. The 9,054 or 8,864 words use 72,432 or
70,912 bytes respectively. Reserve two banks of 8,192
64-bit words (128 KiB total) in local SRAM. Use low 13 address bits,
one bank per stream. No two words in the same bank alias. Peak
request rate is two words in a clock. Consecutive requests on the
same stream are at least 16 clocks apart. Load once at initialization.

`prepare` resets the issue time and requests both first words.
Request and address are registered. Capture a 64-bit return seven
clocks after the SRAM accepts the request. Increment the next
address on capture. This keeps the adder off the path from
prepare to the two address cursors. Wait eight clocks after
prepare and then pulse `start`. The first event at zero appears
two edges later. Count 11 clocks before tick zero including prepare.
Keep row base and phase stable throughout the run. Wait through
the programmed span, even if both streams have sent their last
commands. Clear the refresh cursor only at initialization. An
uninterrupted period of two steps refreshes all 11,648 groups
with 192 more visits in the default program. For idle time, prefill or longer gaps a
separate refresh service is needed.

Use the same 16 clocks of distribution for both paths. Test 15
retiming stages and a local output register on the writer, 16 on
the reader. The upper bound in the price file charges each of 16
ports 192 bits of state at each stage. One branch in this model
has 31 bits of writer input, eleven extra bits for the physical
row and 40 bits of reader packet. The
extra width is a routing and sideband allowance. No long wires
have been extracted. The schedule pays 27 ns at each of 81 starts
and allows 24 ns on incoming data, 16 for transport plus eight
for the [codec](../ecc/README.md). Pay eight clocks for encoding
each appended stripe. The selector can start before data arrives.
The command test does not instantiate a memory device or codec.

## Refresh interval

Start a refresh train 88 ns after the last burst launch.
This covers 32 beats, 24 ns on the receive path and 32 ns
quiet. At 14 panels that puts the starts at ticks 40,216 and
100,838. They lead the ends of the two dense drains by 770 and
718 ns. A train has 37 commands spaced by 120 ns, or 49 in the
[alternate program](image.py). The two waits finish before the
next use of memory. After the second train, start two
writes during the exchange. A 192 ns slot covers row setup,
32 beats, 16 ns each way and eight clocks of encoding. The
second slot ends at 105,662 ns or 107,102 ns, both within the
108,022 ns layer. [The replay](../README.md#timing-limits)
checks space on the local path and bills any overrun. The
hardware trace checks commands, without implementing ring
operations, the local datapath or rereads for later positions.

Refresh continues in circular order through successive steps
without resetting the cursor.

Use the [IS43/46LQ16512A LPDDR4 data sheet, Table 4.21](https://www.issi.com/WW/pdf/43-46LQ16512A.pdf#page=104)
for comparison only. It gives 32 ms through 85 °C and 16 ms above
85 through 105 °C, with further guidance from the device. The
custom memory has no retention specification. Its command order
is not the LPDDR4 protocol. Neither schedule authorizes running
the proposed stack above the 85 °C thermal limit.

| Panels | Visits at each barrier | Visits per step | Longest gap, ms |
| ---: | ---: | ---: | ---: |
| 14 | 37 | 5,920 | 19.735635 |
| 15 | 37 | 5,920 | 19.739665 |
| 14 | 49 | 7,840 | 15.568311 |
| 15 | 49 | 7,840 | 15.633419 |

Make each step take 10 ms. Run 80 identical layer schedules
back to back with 27 ns startup on each, and put all remaining
time in one gap across the step boundary. For a visit on a given
layer, advance 11,648 command positions including wraps and take
the difference in timestamps. Maximize over the layer within
the step and the slot within the layer. The [test](../../../tests/python/test_split_rows.py)
checks the formula against explicit timestamps. The command
simulation checks actual row order and pulse counts for two
steps without the extra gap.

For the 49-visit program add 24 writer instructions. The start
words for layer and vocabulary are 0 and 2,383 then 4,640 and
6,774 at 14 panels, or 0 and 2,383 then 4,568 and 6,712 at
15 panels. Total sizes are 9,078 words (72,624 bytes) and 8,888
words (71,104 bytes). Pick one program at initialization. A
changing retention requirement, switching images during a run,
backpressure or a late step needs separate refresh control.
See [row power](../ARRAY.md#row-energy) for the cost of the
extra activity.

## Replacing damaged groups

[repair.py](repair.py) takes a set of faulty physical groups from
diagnostics. Only isolated, stable faults confirmed to stay within
a group are candidates. Reject a part with a bad interface, a fault
that can interfere with other rows or an uncertain diagnosis. The
[raw test](../screen/README.md#locating-an-error) can report a
failing read. It cannot establish the root cause by itself.

A group of 16 pairs on each of 16 ports contains 256 pages, or
1 MiB. Round the logical high-water mark up to 11,052 groups.
Keep the last 16 rows, 1,440–1,455, entirely outside that range.
Their 128 groups occupy 32,768 pages, within the existing
149,095-page reserve. [redirect.v](redirect.v) has 16 slots
shared across all planes and halves. Slot j changes the row of a
matching group to 1,440 + j. Keep its plane, half, bank, port, mat
column and beat. At most 16 MiB can be substituted per stack.
The other reserved capacity remains uncredited. Both members of a
pair use the same beat order. Changing the row can change column
selector, level and side. The [physical map](../ARRAY.md#open-bitlines)
preserves the bank, sense pair and shared steering for the mat.

Exclude every bad target. Find a maximum bipartite matching between
damaged live groups and allowable slots. The destination rows of
occupied slots are distinct even if the sources use different
planes. The loader must check the diagnostic set, table and readback
before permitting access. An entry has even parity in bit 14,
plane in 13–12, half in 11 and row in 10–0. The all-ones
14-bit key disables a slot. Shift in 16 entries, then shift a second
copy in the same order while checking the first. Pulse lock and
wait a cycle. The table is then immutable until reset. Reject any
latched error, including odd parity. This does not protect against
arbitrary corruption or an incorrect diagnostic list.

One shared three-stage lookup consumes the first three clocks of
the existing distribution delay. Forward the physical row to the
four group controllers. Carry the original address separately for
the [location checks](../ecc/README.md). An open and all transfers
use the same table. Refresh still visits **every** physical row on
its original schedule. The test path bypasses the table. An entry
must be loaded before data placement. Live migration is unsupported.

* The [software tests](../../../tests/python/test_split_rows.py)
  try each live group separately. They also check all 240 possible
  single-bit changes to one test table, malformed or incomplete
  tables, a case requiring reassignment and exhaustion of spares.
* [The hardware test](stream_test.cpp) retires groups 0–11, 134,
  10,799, 10,800 and 10,925 together. These include KV appends
  for the first and last layers and both ends of the output table.
  Over two steps each active port redirects 14,208 beats, including
  256 write beats. The oracle checks every original and replacement
  address, all 16 slots, all refreshes and all 11,121,152 beats.
  The 16 slots substitute 16 MiB, even though the program touches
  only part of some groups.

These tests start with known faults. Production would require saved
configuration, diagnosis, certification of spares, post-repair tests
and a recovery procedure. The [cost calculation](../PROCESS.md#test-time)
gives **no** credit for recovering parts and prices a separate retest
case.

## Destinations and checks

The group controller opens or refreshes 32 banks at once. Allow
120 ns for that operation before a column transfer. For each page,
send sixteen logical beats for bank b and sixteen for b + 32.
The low four bits identify a column within a half. In memory
the [physical selection](../ARRAY.md#open-bitlines) applies
a different permutation to each wire group. The slot selects
the FIFO entry or the outgoing KV block. The same-plane,
same-row and same-group checks reject a wrong selection. A
collision flag catches missing activation, invalid address,
unexpected mask or overlapping commands. The flag is sticky until
reset. An external halt and recovery path is outside this block.

The [test top](quadrant_test.v) fans the 31-bit command out to
four logical planes. Bit 0 of the plane selects the deck and
bit 1 selects the sense arm. Form u = r + 1456 × bank[4]
after row repair. Ten threshold comparisons select one column.
Give the mat floor(u/266) in four bits and u mod 266 in nine
bits. The local subtractors need only the low nine bits because
the correct remainder is less than 266. Word[8:1] selects the
level in the logical order. Compute word[0] XOR word[1] XOR
mat[0] for the side. The C++ check independently reconstructs
the map using integer division. The shared column serves rows
1330–1455 of the first half and 0–139 of the second.
The level and side switches are requirements on memory. Only
the issue, redirect and row group have local layout checks here.
The [column timing model](../columns/schedule.py) accounts for
a four-clock fetch, four clocks of alignment and the remaining
eight of the 16-clock transport path. The local write tail is
20 ns, leaving 20 ns before the next opening in service.

The reader starts a packet lasting 32 or 64 clocks. Its unit
selects metadata, QKV, attention, output, gate/up, down or head.
The packet and page count let downstream logic derive the active
panel set and data layout. The reader consumes at most 2,048 B/ns.
It issues the cached K packet and the older V packet 64 clocks
apart. Each takes all 16 ports for two successive 32-clock reads.
No routing of operands, actual multiply or SRAM data is simulated
in this test. The separate [terminal check](../ARRAY.md#queue-banks)
replays every slice in its two single-port banks, including
periods when an incoming burst overlaps a packet. The
[delivery check](../dot/README.md#operand-delivery) verifies the
permutation and delay of the top input. It treats global wires
as ideal delays.

1. [image.py](image.py) rebuilds the program from the schedule and
   checks all physical pages for **every** layer base. Test FIFO
   overwrite against the last read, wraparound, timing, refresh
   barriers, issue spacing and field widths before simulation.
2. [stream_test.cpp](stream_test.cpp) presents valid SRAM data
   only at the specified cycle. Check absolute addresses against
   a linear counter, including writes and the refresh cursor.
   Check both commands every cycle, the delayed reader packet and
   every column, bank, slot and enable on a representative group.
   Its three replicas are identical because all 16 bits of the
   incoming mask are set. The four data buses are external.
3. Map, place, route and extract each of the three local blocks.
   [match.py](../dot/match.py) compares the mapped and routed
   next states, clock pins and outputs for arbitrary two-state
   inputs and register contents. Simulate them together with
   the routed cells and the same distribution harness.

RTL and routed gates gave the same counts. Each line covers two
80-layer sequences. For 14 and then 15 panels, run 37 visits
per barrier followed by 49 in a separate run.

~~~text
PASS setup 36 clocks 17563866 writes 381708 reads 365728 refresh 11840 groups 11648 beats 11121152 redirected 14208
PASS setup 36 clocks 17563866 writes 385548 reads 365728 refresh 15680 groups 11648 beats 11121152 redirected 14208
PASS setup 36 clocks 17308842 writes 381728 reads 353952 refresh 11840 groups 11648 beats 11121152 redirected 14208
PASS setup 36 clocks 17308842 writes 385568 reads 353952 refresh 15680 groups 11648 beats 11121152 redirected 14208
~~~

Setup counts two resets and 34 table clocks. The remaining count
includes the 162 launches and spans above. The test drives programs back to back. Host, input
lookup and engine overheads are charged separately by replay.
The write count includes opens, refresh commands and both transfer
directions. Beat count applies to each enabled port.

## Local implementation

Each block gets a 35.424 × 35.64 µm outline, including whitespace.
Map with TT sequential, simple and buffer cells and a 500 ps ABC
target. Run OpenROAD with a 1,000 ps clock, 50 ps setup and 25 ps
hold uncertainty. Allow 140–400 ps input delays with 5–100 ps slew,
−75 and 400 ps output delays with 0.1–5 fF loads. Use two threads,
clock tree synthesis, setup and hold repair, detailed routing and
one SPEF for three library corners. The local DRC reports are
empty. The power grid check excludes pad terminals.

| Block | Registers | Mapped µm² | Final cells µm² | Charged outline µm² |
| --- | ---: | ---: | ---: | ---: |
| Issue | 450 | 223.205 | 303 | 1,262.511 |
| Four-port group | 54 | 33.009 | 52 | 1,262.511 |
| Redirect | 302 | 216.571 | 240 | 1,262.511 |
| Test monitor | 42 | 19.202 | 29 | 99.261 |
| Return timer | 14 | 9.462 | 14 | 74.650 |
| 128-bit comparison | 9 | 15.090 | 17 | 59.720 |

| Corner | Issue setup / hold ps | Group setup / hold ps | Redirect setup / hold ps |
| --- | ---: | ---: | ---: |
| SS | 17.657 / 22.406 | 24.270 / 37.099 | 56.239 / 41.196 |
| TT | 181.903 / 43.535 | 197.358 / 53.535 | 226.707 / 53.470 |
| FF | 284.218 / 22.232 | 294.654 / 29.603 | 318.036 / 28.866 |

The last three blocks are [service-rate monitors](../screen/README.md#service-rate-burst).
Four flag latches, four return timers and 128 comparisons
count under built-in test. The six command outlines comprise
one issue block, one redirect and four groups.
Charge all six local outlines separately. Grouping the four
destinations into two control domains leaves 0.625 mm² for
higher-level programming and shared DRAM control. One setup core
per half is additional. These are area targets. The route covers
the issue engine, lookup and one repeated four-port block, excluding
supervisors and the network between blocks. The initial estimates
of setup slack before clocking and repair were negative. Use
post-route checks with extracted local wires in the table.

OpenROAD warns about LEF rounding, empty macro grids and timing
groups on outputs. Keep the full ATLAS control power and both fabric allowances.
For the new lookup add the worst of three diagnostic vectorless
estimates, 1.02562 mW at FF. Charge distribution separately using
the dot switching traces. None measures actual card power.

## Reproduce

Activate the Lamport environment described in the [main study](../README.md#reproduce)
and run from this directory. Use paths with no whitespace. The
second argument to `bash` names a **new** build directory.

~~~sh
python image.py
python image.py --panels 15
python image.py --frequent
python image.py --panels 15 --frequent
python repair.py
work=$(mktemp -d)
env -u PDK7 bash run.sh "$work/rtl"
~~~

For the physical flow, point `PDK7` at the pinned ASAP7 platform
directory, ensure Yosys, yosys-abc, Verilator and OpenROAD are on
the path and run `bash run.sh "$work/physical"`. This run includes
the RTL test. Use [speed.sh](../screen/speed.sh) for the joint
monitor, queue and codec simulation. Each block directory contains map.log, layout.log,
lane.drc, lane.spef and match.log. Library versions and placement
choices can change the timing result.
