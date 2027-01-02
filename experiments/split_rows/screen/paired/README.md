# Checking idle neighbors across all four planes

[Controller](order.v) · [Timing and bank decoder](timing.v) · [Fault model](coverage.py) · [Time and cost](budget.py) · [Logic](gates.py)

The [card](../../README.md) uses two raw link sweeps and a full
bank-selective test. Both memory decks use the same column
steering. Only one logical plane drives a port at a time.
The **$38.48** estimate needs a 120 ns opening and independent
bank enables, 1 GHz lanes and partial overlap with logic test.
Using the same tests without overlap gives **$38.91**. A fresh
opening on every page gives **$40.54**. No change in yield or
shipped defect rate is claimed.

Keep the [raw lane](../lane.v), both [32 ms holds](../README.md#holding-both-values)
and the two [service-rate checks](../README.md#service-rate-burst).
Use the controller here in place of the standard sequencer.

## Covering spares

Let n be 65 logical streams in a mat with checks and 64 elsewhere.
There are n+1 selectable physical columns, numbered 0 through n.
At n = 64, pin 65 on the 66-pin cell is a dummy. Start with
`links_only` asserted on the start pulse. On a clean device set
all skips to zero so the walk and signature programs use columns
1 through n. Then reset and run the full test with shipping maps,
normally skip 65 for unshifted traffic. Static steering remains
enabled in raw mode. The SECDED circuit and row redirects are off.

On a device with a requested interior skip below n, run the first
wire program unshifted on that mat. The final map will use the
spare. Thus the union always includes 0 through n. Check every
steering setting in [the tests](../../../../tests/python/test_split_rows.py).
A faulty lane can fail the first program, as intended. Never
use the timing or passing result on one map to certify a repair.
The base estimate charges both programs on clean stacks, with no
repair yield credit. Stop on any alarm. Diagnosis, provisioning
and a complete new test on any repaired stack are additional.

This sequence exercises every selectable wire. It checks storage
at every address **on the final map**. It cannot rule out a weak
cell on a disconnected column. Price two complete endpoint maps
for $0.47 per stack ($40.46/card), or three full passes including
an arbitrary final map at $0.70 ($42.44). Another option repeats
both link tests and the full test at a second condition, $0.48
($40.54). Temperature stabilization and fixture costs are extra.

## Why change the order?

Consider A and B in different banks at the same port. Writing A
might disturb B only when B's row is **closed**. Opening all sixteen
pairs and leaving B's column idle misses that case. Similarly,
if the controller finishes all tests on one logical plane before starting
another, a later write can erase evidence of an earlier error.

Use a seven-bit word for each position, in physical row-major order.

~~~text
 7  49  75 120
106 92  38  21
37  83  41  90
58  78  52  69
~~~

For each bit from low to high, take the ports with a one followed
by the ports with a zero. The first masks in hex are
`8787 3a55 e1e1 3c3c 5aaa 555a aa3c`. Each has eight bits.
No word contains another, so for any A and B each gets a turn
before the other with its neighbor idle. For any A with two
different neighbors within one grid step horizontally, vertically
or diagonally, A gets a turn by itself in both orders. Only these
three positions matter to that statement. Seven other
ports are active at the same time. The same masks divide the sixteen
bank pairs of a half. A group is one plane, half and row, including
all ports. Use **physical** pairs in the raw program. At a
partial bank mask the service pair XOR could select an idle
tile. [The address check](../../layout.py) verifies this
bypass for all 14 masks, 66 groups and eight selected tiles
per mask, and checks that the raw and service maps reach
the same cells. For example mask 8787 hex enables tile zero.
The service XOR for group 3 would send pair zero to the
disabled tile 3. The bypass selects tile zero.

1. Fill all addresses with zero. Each command uses all ports.
2. For each mask, visit all groups twice in the same direction.
   Alternate increasing and decreasing global order between masks,
   including the plane index. On the first pass the initial bit b
   is zero, on the second it is one. Visit the first eight ports
   and then their complement. For each port set, visit the first
   eight bank pairs and then the complement.
3. Within that product of two sets run **read b, write b, read b,
   read b, write the opposite**. Each of these five operations
   goes through all eight selected pages in increasing order.
   Close after every eight pages. This forces a fresh activation
   before another operation on any one cell, even for two reads.
4. Verify zero everywhere. Run a conventional ten-access
   [March C−](https://ocw.tudelft.nl/wp-content/uploads/Module_8_Memory_Testing.pdf#page=46)
   with a physical checkerboard and its inverse across all ports.
   The start-time `swap` pin exchanges the two background roles.
   One setting per run. Address tags, wire walks and simultaneous
   signatures follow unchanged.

Each cell receives 2 + 14 × 5 + 10 = **82** accesses before tags.
The probe reads can reveal a bad same-value rewrite before the
next write overwrites it, and a read which returns the correct
value but silently damages the cell.

## What the fault counts mean

The [model](coverage.py) applies one deterministic fault at a time.
It compares the reference and extended orders from [screen.py](../screen.py)
with the new order, both with and without the selective bank
enables. For coupling cases B must be closed where the rule
requires it. These are unweighted misses, summed over the locations
represented by each distinct trace.

| Escapes | Cases | Standard | Extended | New order, all banks open | New order, selected banks |
| --- | ---: | ---: | ---: | ---: | ---: |
| One cell | 24,576 | 6,656 | 6,656 | 0 | 0 |
| Two different pages | 150,798,336 | 40,412,704 | 24,444,480 | 2,703,360 | 0 |
| Different planes, one location per plane | 1,536 | 1,256 | 1,256 | 0 | 0 |
| A active, nearby B and C quiet | 156,672 | 80,480 | 58,368 | 0 | 0 |

* One cell covers stuck values, blocked transitions, damaging
  rewrites and three bad reads. In the old extended order a bad
  rewrite can be masked by the next write. The earlier 5,760
  same-address rewrite cases test a **different** failure in which
  the rewrite damages a second port.
* Two pages use one 16-pair group for all 256 × 255 ordered pairs,
  plus two different groups for 2 × 256 × 256 ordered pairs.
  Each has four parity combinations and four starting states.
  There are 24 rules in which reading, changing or writing A
  forces or flips B, plus 24 conditional rules. The latter
  include a prohibited joint state, a blocked write, a corrupt
  rewrite and three read failures. Track all effects through
  subsequent overwrites and cancellations. All 2,703,360 misses
  with all banks open are on the same port. They
  disappear if merely leaving the column idle is sufficient.
* Two planes test both relative plane orders, using the same
  parity, state and fault combinations. This is a separate
  illustration of how the plane traversal changes.
* In the last row A can disturb B only if C is also quiet. C
  does not store another simulated data value. The 408 directed
  placements each use four parity pairs, four starting states and
  24 rules. Opening all banks gives the same result as selecting
  banks because these are different ports at the same address.
  Only 1,456 of 1,680 arbitrary placements of a driver and an
  unordered pair of quiet ports get even the necessary stimulus.
  All 204 adjacent placements get it. The result is local.
* On a separate 256-word tag projection, all 437,760 directed
  collision trials raise an alarm. They model writes, reads and
  both, including simultaneous AND, OR or one winner. An ordinary
  consistent two-way permutation remains invisible in 130,560
  checks. Neither this nor the pair count enumerates all cells
  in a complete device.

These experiments exclude analog coupling, arbitrary pattern
sensitivity, multiple interacting faults, weak retention,
long disturbance sequences, remapped adjacency and errors inside
the comparator or test control. A hit fraction in this table
cannot be converted to defective shipments per million. A process
engineer would need actual fault frequencies and characterization
of the memory and tester.

## Timing

[raw.v](raw.v) joins the command generator, 500 MHz timer and one
sample decoder. Hold `force_cold`, `short_chain` and `full_open`
constant through a run. Reset before starting and clear all lane
flags with reads disabled. At each 2 ns tick send two of the
same 32 beats through [the pad unit](shift.v) at 1 GHz. An open
takes 120 ns. Always leave 36 ns after a terminal page, including
before every row or direction change. With `short_chain` leave
12 ns between reads and 24 ns between writes inside a group.
Both use the same plane and port mask and touch different pairs.
The shorter spacing never crosses a refresh.

The main map needs 29,338,640 transfers. The 26,091,520 partial
ones have 3,261,440 groups of eight. Three fifths are reads. In
every group the first page pays for opening and the last pays
the full recovery. Count seven internal gaps per group.

~~~text
New opening every time, in ns
    29,338,640 × 188 + 518 × 1,397,760 + 64,000,000 = 6,303,704,000
Reuse within each opening
    29,338,640 × 188 − 22,830,080 × 120
    + 332 × 1,397,760 + 64,000,000 = 3,304,111,040
Shorter internal gaps
    3,304,111,040 − 13,698,048 × 24 − 9,132,032 × 12 = 2,865,773,504
Alternate-map link test
    265,232 × 188 + 68 × 1,397,760 = 144,911,296
~~~

A full group interval at 122,880 × (120 + 8 × 68) / 8 ns
plus refresh fits 11.5968 ms. Elsewhere the maximum is
65,536 × 188 ns plus refresh or 13.718528 ms. Hold each tag
polarity for 32 ms, using the same-order refresh pair. The
[clock test](clock_test.cpp) checks the gaps at each address.
No data must survive between programs. Abort on a missed
transfer, timeout or clock stop. Both raw programs together
take 3.010684800 s in the model.

The [budget](budget.py) uses one 1.741824 s logic interval.
Keep 14/8 intervals on the array, scaling up proportionally for
a transfer span above 16,400,384 × 220 ns. Count both walks
and apply the full 10.8% link minimum. Charge the larger of
each allowance and actual scheduled work including [setup,
configuration and the service path](../README.md#tester-time).
Use 512 MB/s unless indicated. Round up once per stack at
[the common rate](../../PROCESS.md#test-time).

| Timing or test change | Array incl. service, s | Stack test USD | Card USD |
| --- | ---: | ---: | ---: |
| 44 ns read, 56 ns write, 50% overlap | 3.005130 | 0.24 | 38.48 |
| Same, 30% | 3.005130 | 0.26 | 38.65 |
| Same, no overlap | 3.005130 | 0.29 | 38.91 |
| 54 ns read | 3.142110 | 0.25 | 38.57 |
| All page slots 68 ns | 3.443467 | 0.27 | 38.74 |
| No reuse and no overlap | 6.443060 | 0.48 | 40.54 |
| Selected, 20 MB/s tester | 3.243848 | 0.28 | 38.82 |

### Concurrent work

Use the technique in [Combining Scan Test and Built-in Self
Test](https://doi.org/10.1007/s10836-006-8950-7) following
[@Neutize in #460](https://github.com/Neutize/lamport/tree/463e7db29903ef5e77351d48f384916234e84ed6/experiments/parallel_ring/striped).
Here the denominator includes the entire site. The 14 panels
and 1.92 mm² of vector logic occupy 52.84% of it. As an estimate
of their share of logic time, round down to 50%. Assign them
0.870912 s. Isolate the result path and use independent local
patterns and capture, leaving clocks on the raw path continuous.
Use the ordinary operand and result ports for functional
patterns. Keep the crossed paths, alarms and everything shared
with memory in the separate half. Do not count tester bandwidth
for simultaneous off-chip pattern streaming. This requires local
pattern generation and signature checks or local scan compression.

Give credit only during partial eight-page tests. A read group
costs 496 ns, a write group 580 ns. The clock trace leaves
1.726832624 s across 213 windows after subtracting 1 µs from
each end for entry and exit. It excludes every refresh, retention
hold, wire and tag program, setup and service check. The controller
does not drive a production logic test. Area need not predict
scan time. ATPG, local sequencers, isolation, clocks, mode
switching and fault coverage still need implementation. The
routed panels have functional registers without scan insertion.
Use the no-overlap row if this partition cannot be isolated.

Charge 4,358,619,136 row activations and 8,223,145,984 port-beats.
At 1,056 physical bits, 1.1264 pJ/bit and [1.8 or 6 nJ per
row times 1.28](../../ARRAY.md#row-energy) this gives 6.58 or
14.37 W averaged over raw time. Row energy can be counted twice
here. A full cold pattern needs 24.16 W sustained, refresh 32.768 W.
The partial reads are at most 6.894 W over a repeated group.
[rails.py](../../rails.py) includes a concurrent sensitivity with
7 W on memory and 10 W additional on arithmetic. Peak activation,
fixture limits and transitions between tests require measurement.

## Implementation boundary

Use 31 command wires per port shared across the planes. Allow
eleven row bits, two plane bits, six bank bits, four beat
bits, four mask bits and four strobes (open, restore, read,
write). Reserve five other wires for close, two clocks, reset
and control. Gate the strobes at the selected plane and port.
Decode 0–13 to complementary sets of eight, 15 to all sixteen,
and 14 to none. During a restore use the indicated half across
all ports. Use identical fixed latency for each command path.
Delay the comparison descriptor and read strobe to match the
memory return. Drain the final compare before sampling all
32 sticky error bits, two per port. Reject a timeout, missed transfer
or clock failure even if the data flags are clear.

[Partial activation](https://arxiv.org/pdf/2207.13795#page=5)
provides a precedent. This design instead gates existing bank
pairs on each port. Their independent enables, local decode
and precharge, wire delays, read return alignment, clocking,
sense timing and write recovery are device requirements. The
simulation observes launch signals. It does not simulate the
analog arrays or a routed command tree.

### Two beats per tick

The low word launches on the even edge. Store its mate for the
odd edge. On reads shift two samples into a local register at
the next even edge, then compare them with the corresponding
address four ns after the first sample. The sticky alarm is
valid at six ns. The [data test](shift_tb.v) uses 16 clean and
2,584 damaged returns. It covers all 1,036 positions on both
phases and injects at every beat. It changes the launch index
on the odd edge and checks when each alarm appears.

Use fixed latencies. For a read at t at the root, deliver the
command at t+16, start returning beats at the memory pads at t+20
and deliver data at the logic checker at t+32. The return path
includes a further 4 ns of alignment and 8 ns of transport.
Bypass the ECC pipeline. Compare the 16 beat pairs at t+36,
t+38, …, t+66. The last alarm is valid at t+68. For a write
at t, present pairs at t through t+30 so beats reach the memory
at t+16 through t+47. Test descriptors must follow the data.
Use separate 18-cycle descriptor delays at 500 MHz for reads.
They fit the shared command storage at 18 × 64 bits per port
versus 16 × 192. Budget the valid strobes in that width.
The clock test checks both the pad interval and the shared
pattern input on every command, including retirement before
refresh. The [column simulation](../../columns/schedule.py)
checks pulses, bus turnaround, last write recovery and restore.
External return skew, clock trees and descriptor retiming across
the die are still design requirements.

[gates.py](gates.py) maps the joined controller with one decoder
and also maps a standalone decoder. Check reset and next-step
equivalence after inserting the same three HB4 buffers per
register as in [the base flow](../synth.py). Prove the standalone
decode for all 16 codes. Use the same delays and a 4 fF load
at the boundary. Local ideal-wire setup and hold slack in ps are

| Logic | TT | SS | FF |
| --- | ---: | ---: | ---: |
| Controller | 790.209 / 50.503 | 341.934 / 71.084 | 1022.228 / 37.880 |
| Decoder | 1,130.480 / 36.159 | 1,039.689 / 52.109 | 1,175.748 / 25.659 |
| 16-bit phase unit | 482.915 / 49.355 | 328.982 / 43.019 | 566.206 / 49.494 |

For the phase unit use a 1 ns period, 60/25 ps uncertainties,
80–180 ps input delay, −25 to 180 ps output delay and 4 fF.
Prove mapped next-state equivalence with matching arbitrary state
and check convergence after four even edges. The 500 MHz
controller has 166 registers and uses 206.846460 µm² after
buffering. Add 64 standalone decoders at 4.446900 µm² each,
32 [lane units](../lane.v) at the largest 1,031.199660 µm²
and 16 × 65 phase units at 73.949760 µm² each. Round the last
slice to 16 bits per port. At 40% placement plus the three
[routed monitor outlines](../README.md#service-test-hardware)
this gives **0.284334 mm²**. Round up to 0.29. Add 0.07 mm²
for enables, local sequencing and clock distribution. This
extra allowance is comparable to 16 × 1,056 data bits times
five 0.2916 µm² register equivalents at 40%. Disable the raw
clocks and clamp inactive inputs in service. This leaves
0.191729 mm² active margin at 14 panels. A 15th panel would
exceed the footprint by 0.219023 mm².

## Reproduce

From this directory with Python 3.11, Verilator 5.032, GNU Make
and a C++ compiler, run the optional studies independently of
the stock scorer. The clock-level tests execute billions of cycles.
For synthesis use the same libraries as [the earlier flow](../README.md#reproduce).

~~~sh
python budget.py
python coverage.py
out=$(mktemp -d)
verilator --cc --exe --build -j 1 --top-module screen_order --Mdir "$out/order" order.v "$PWD/order_test.cpp"
"$out/order/Vscreen_order"
verilator --cc --exe --build -j 1 --top-module raw_test --Mdir "$out/time" -O3 -CFLAGS "-O3" order.v timing.v raw.v "$PWD/clock_test.cpp"
"$out/time/Vraw_test" links
"$out/time/Vraw_test" short
"$out/time/Vraw_test" swap
"$out/time/Vraw_test" cold
"$out/time/Vraw_test" all short
iverilog -g2012 -s check_pairs -o "$out/phase" ../lane.v shift.v shift_tb.v
vvp "$out/phase"
python gates.py "$LIB"
~~~
