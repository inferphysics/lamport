# Shared memory command issue

[Machine study](../README.md) · [Compiler](image.py) · [Sequencer](stream_issue.v) · [Group controller](row_group.v) · [Timing script](issue.tcl)

The workload has a fixed shape. Within a stripe, all 16 ports get
the same address, timing and direction. Give one group of four ports
a common row counter, bank selection, burst counter and strobes.
Each still has 1,024 data and 12 check pins. Four copies of this group
receive the same instructions. Hardware test uses its own
[order generator](../screen/README.md) and per-port enables.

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
first two KV writes at fixed relative addresses. There are 12 groups per
row. A layer advances eleven rows and three groups. To start layer
`i` (80 for the vocabulary), divide `135 × i` by 12. The quotient
is the base row. Encode the remainder as a half selector and a
three-bit plane within that half. Register this phase on prepare.

Add the template plane and the starting plane. For sums 6–10,
add two modulo eight to obtain the plane and carry one into the
half selector. Add the two half selectors and that carry. The low
bit selects pairs 0–15 or 16–31. Carry out adds a row. A pair of
parallel adders forms both possible rows. At the vocabulary
boundary, `10,800 = 900 × 12`, so the first read is on plane
0 of row 900. Weight reads pause through the 18 gathers
(17 for fifteen panels). A first
position write fills unused offsets with zeros. Repeating the
program in simulation exercises refresh rollover using the same
test addresses. It does not append two positions to one prompt.

Use a 64-bit word per event. Bit 63 stops the stream, bits 62:45
are the scheduled nanosecond. Times range from zero to 262,142.
Pack fields least significant first. Zero unused bits.

| Stream | Low fields, in bits | Highest used payload bit |
| --- | --- | ---: |
| Writer | op 3, plane code 3, relative row 11, pair 5, slot 5, port mask 16 | 42 |
| Reader | first page modulo 384 in 9, count 7, unit 4, packet 12, duration 7 | 38 |

| Program | Span ns | Writer words | Reader words | SRAM start words |
| --- | ---: | ---: | ---: | ---: |
| 14, layer | 109,236 | 2,359 | 2,257 | 0 and 2,359 |
| 14, vocabulary | 135,558 | 2,134 | 2,304 | 4,616 and 6,750 |
| 15, layer | 106,696 | 2,359 | 2,185 | 0 and 2,359 |
| 15, vocabulary | 134,794 | 2,144 | 2,176 | 4,544 and 6,688 |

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
uninterrupted period of two steps refreshes all 11,712 groups
with 128 more visits. For idle time, prefill or longer gaps a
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

Both programs overlap refresh with ring exchanges. The normal
one visits 37 groups per barrier. An [alternative](image.py)
visits 48. The first set of extra commands delays some prefetches.
In the two programs it does not delay the first use of their data.
The second set fits inside the last exchange. Refresh continues
in circular order through successive steps without resetting the
cursor. No change in clean step time was needed in the replay.

Use the [IS43/46LQ16512A LPDDR4 data sheet, Table 4.21](https://www.issi.com/WW/pdf/43-46LQ16512A.pdf#page=104)
for comparison only. It gives 32 ms through 85 °C and 16 ms above
85 through 105 °C, with further guidance from the device. The
custom memory has no retention specification. Its command order
is not the LPDDR4 protocol. Neither schedule authorizes running
the proposed stack above the 85 °C thermal limit.

| Panels | Visits at each barrier | Visits per step | Longest gap, ms |
| ---: | ---: | ---: | ---: |
| 14 | 37 | 5,920 | 19.840062 |
| 15 | 37 | 5,920 | 19.843232 |
| 14 | 48 | 7,680 | 15.848006 |
| 15 | 48 | 7,680 | 15.944526 |

Make each step take 10 ms. Run 80 identical layer schedules
back to back with 27 ns startup on each, and put all remaining
time in one gap across the step boundary. For a visit on a given
layer, advance 11,712 command positions including wraps and take
the difference in timestamps. Maximize over the layer within
the step and the slot within the layer. The [test](../../../tests/python/test_split_rows.py)
checks the formula against explicit timestamps. The command
simulation checks actual row order and pulse counts for two
steps without the extra gap.

For the 48-visit program add 22 writer instructions. The start
words for layer and vocabulary are 0 and 2,381 then 4,638 and
6,772 at 14 panels, or 0 and 2,381 then 4,566 and 6,710 at
15 panels. Total sizes are 9,076 words (72,608 bytes) and 8,886
words (71,088 bytes). Pick one program at initialization. A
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
Keep the last 16 rows, 960–975, entirely outside that range.
Their 192 groups occupy 49,152 pages, within the existing
149,914-page reserve. [redirect.v](redirect.v) has 16 slots
shared across all planes and halves. Slot j changes the row of a
matching group to 960 + j. Keep its plane, half, bank, port, mat
column and beat. At most 16 MiB can be substituted per stack.
The other reserved capacity remains uncredited. Both mat halves
have the same beat order. Moving to a different mat row can change
which sense strips are used, preserving the modulo-four spacing.

Exclude every bad target. Find a maximum bipartite matching between
damaged live groups and allowable slots. The destination rows of
occupied slots are distinct even if the sources use different
planes. The loader must check the diagnostic set, table and readback
before permitting access. An entry has even parity in bit 14,
plane in 13–11, half in 10 and row in 9–0. Plane seven and zero
below it disables a slot. Shift in 16 entries, then shift a second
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

The group controller opens or refreshes 32 banks at once. Do
not overlap a new request with the 100 ns turnaround. On each
transfer, spend 16 cycles on the lower numbered bank and 16 on
the bank 32 higher. Each has sixteen 128-byte columns. The slot
selects the FIFO entry or the outgoing KV block. The same-plane,
same-row and same-group checks reject a wrong selection. A
collision flag catches missing activation, invalid address,
unexpected mask or overlapping commands. The flag is sticky until
reset. An external halt and recovery path is outside this block.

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
per barrier followed by 48 in a separate run.

~~~text
PASS setup 36 clocks 17753250 writes 381708 reads 365728 refresh 11840 groups 11712 beats 11121152 redirected 14208
PASS setup 36 clocks 17753250 writes 385228 reads 365728 refresh 15360 groups 11712 beats 11121152 redirected 14208
PASS setup 36 clocks 17345322 writes 381728 reads 353952 refresh 11840 groups 11712 beats 11121152 redirected 14208
PASS setup 36 clocks 17345322 writes 385248 reads 353952 refresh 15360 groups 11712 beats 11121152 redirected 14208
~~~

Setup counts two resets and 34 table clocks. The remaining count
includes the 162 launches and spans above. The test drives programs back to back. Host, input
lookup and engine overheads are charged separately by replay.
The write count includes opens, refresh commands and both transfer
directions. Beat count applies to each enabled port.

## Local implementation

The three command blocks use 35.424 × 35.64 µm each, including whitespace.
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
| Issue | 450 | 222.899 | 297 | 1,262.511 |
| Four-port group | 54 | 33.796 | 52 | 1,262.511 |
| Redirect | 303 | 216.892 | 240 | 1,262.511 |
| Test monitor | 42 | 19.202 | 29 | 99.261 |
| Return timer | 14 | 9.462 | 14 | 74.650 |
| 128-bit comparison | 9 | 15.090 | 17 | 59.720 |

| Corner | Issue setup / hold ps | Group setup / hold ps | Redirect setup / hold ps |
| --- | ---: | ---: | ---: |
| SS | 19.973 / 13.996 | 32.662 / 35.719 | 39.232 / 41.057 |
| TT | 190.966 / 42.618 | 199.900 / 52.876 | 212.048 / 53.214 |
| FF | 284.744 / 23.235 | 298.046 / 29.984 | 306.395 / 28.585 |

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
estimates, 1.01505 mW at FF. Charge distribution separately using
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
