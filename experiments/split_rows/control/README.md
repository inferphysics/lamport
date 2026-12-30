# Shared memory command issue

[Machine study](../README.md) · [Compiler](image.py) · [Sequencer](stream_issue.v) · [Group controller](row_group.v) · [Timing script](issue.tcl)

The workload has a fixed shape. Within a stripe, all 16 ports get
the same address, timing and direction. Give one group of four ports
a common row counter, bank selection, burst counter and strobes.
Each still has its own 1,024 data pins. Four copies of this group
receive the same instructions. Hardware test uses its own
[order generator](../screen/README.md) and per-port enables.

This study implements the command paths for the 80 transformer layers
and the vocabulary projection. It checks command timing, mapping of
each word into two SRAM banks, distribution delay and burst order.
It leaves the DRAM devices and analog I/O, SRAM macros, arbitration
with the test path, vector operations, collectives and signal routing
between blocks as requirements. It assumes **no unplanned stalls**.
A late transfer, reset, invalid request or lost clock invalidates the
step. A production part would need detection, containment and restart.

## Program

Use one layer template and one vocabulary template. For a layer,
start at group `135 × layer`. A group covers 16 consecutive
stripes, so this puts both the 2,145 scheduled stripes and the
first two KV writes at fixed relative addresses. There are 14 groups per
row. A layer advances nine rows and nine groups. To start layer
`i` (80 for the vocabulary), divide `135 × i` by 14. The quotient
is the base row. Encode the remainder as a half selector and a
three-bit plane within that half. Register this phase on prepare.

Add the template plane and the starting plane. For sums 7–12,
add one modulo eight to obtain the plane and carry one into the
half selector. Add the two half selectors and that carry. The low
bit selects pairs 0–15 or 16–31. Carry out adds a row. A pair of
parallel adders forms both possible rows. At the vocabulary
boundary, `10,800 = 771 × 14 + 6`, so the first read is on plane
6 of row 771. Weight reads pause through the 18 gathers. A first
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
| Layer | 109,204 | 2,359 | 2,257 | 0 and 2,359 |
| Vocabulary | 135,414 | 2,134 | 2,304 | 4,616 and 6,750 |

The 9,054 words use 72,432 bytes. Reserve two banks of 8,192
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
with 192 more visits. For idle time, prefill or longer gaps a
separate refresh service is needed.

Use the same 16 clocks of distribution for both paths. Test 15
retiming stages and a local output register on the writer, 16 on
the reader. The upper bound in the price file charges each of 16
ports 192 bits of state at each stage. One branch in this model
has 31 bits of writer input plus 40 bits of reader packet. The
extra width is a routing and sideband allowance. No long wires
have been extracted. The schedule pays 27 ns at each of 81 starts
and allows 16 ns beyond the burst for data to reach the FIFO.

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
replays each page at both single-port banks, including periods
when an incoming burst overlaps the outgoing packet.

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
3. Map, place, route and extract each of the two local blocks.
   [match.py](../dot/match.py) compares the mapped and routed
   next states, clock pins and outputs for arbitrary two-state
   inputs and register contents. Simulate the pair again with
   the routed cells and the same distribution harness.

Both passes gave the same counts over two 80-layer sequences.

~~~text
PASS clocks 17747844 writes 381708 reads 365728 refresh 11840 groups 11648 beats 11121152
~~~

The clock count includes two reset edges, the 162 launches and the
spans above. The test drives programs back to back. Host, input
lookup and engine overheads are charged separately by replay.
The write count includes opens, refresh commands and both transfer
directions. Beat count applies to each enabled port.

## Local implementation

Use the [same tools and platform as the dot study](../dot/README.md#reproduction).
Each block gets a 35.424 × 35.64 µm outline, including whitespace.
Map with TT sequential, simple and buffer cells and a 500 ps ABC
target. Run OpenROAD with a 1,000 ps clock, 50 ps setup and 25 ps
hold uncertainty. Allow 140–400 ps input delays with 5–100 ps slew,
−75 and 400 ps output delays with 0.1–5 fF loads. Use two threads,
clock tree synthesis, setup and hold repair, detailed routing and
one SPEF for three library corners. Both local DRC reports are
empty. The power grid check excludes pad terminals.

| Block | Registers | Mapped µm² | Final cells µm² | Charged outline µm² |
| --- | ---: | ---: | ---: | ---: |
| Issue | 450 | 225.392 | 299 | 1,262.511 |
| Four-port group | 54 | 32.703 | 52 | 1,262.511 |

| Corner | Issue setup / hold ps | Group setup / hold ps |
| --- | ---: | ---: |
| SS | 23.592 / 4.947 | 38.744 / 32.910 |
| TT | 189.187 / 37.602 | 209.291 / 53.197 |
| FF | 285.795 / 22.988 | 307.251 / 28.507 |

Charge all five local outlines separately. Grouping the four
destinations into two control domains leaves 0.625 mm² for
higher-level programming and shared DRAM control. One setup core
per half is additional. These are area targets. The route covers
the issue engine and one repeated four-port block, excluding
supervisors and the network between blocks. The initial estimates
of setup slack before clocking and repair were negative. Use
post-route checks with extracted local wires in the table.

OpenROAD warns about LEF rounding, empty macro grids and timing
groups on outputs. The power model omits the diagnostic vectorless
power estimates. It keeps the full ATLAS
control power and both fabric allowances. It charges command
distribution separately using the dot switching traces.

## Reproduce

Activate the Lamport environment described in the [main study](../README.md#reproduce)
and run from this directory. Use paths with no whitespace. The
second argument to `bash` names a **new** build directory.

~~~sh
python image.py
work=$(mktemp -d)
env -u PDK7 bash run.sh "$work/rtl"
~~~

For the physical flow, point `PDK7` at the pinned ASAP7 platform
directory, ensure Yosys, yosys-abc, Verilator and OpenROAD are on
the path and run `bash run.sh "$work/physical"`. This run includes
the RTL test. Each block directory contains map.log, layout.log,
lane.drc, lane.spef and match.log. Library versions and placement
choices can change the timing result.
