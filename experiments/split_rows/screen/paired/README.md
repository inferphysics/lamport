# Checking idle neighbors across all four planes

[Controller](order.v) · [Timing and bank decoder](timing.v) · [Fault model](coverage.py) · [Time and cost](budget.py) · [Logic](gates.py)

The [card](../../README.md) uses two raw link sweeps and a full
bank-selective test. Both memory decks use the same column
steering. Only one logical plane drives a port at a time.
The **$43.60** estimate needs a 120 ns opening and independent
bank enables. The same sequences with 100 ns page hits cost
**$43.78** per card. A fresh opening on every page gives
**$45.24**. No change in yield or shipped defect rate is claimed.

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
for $0.70 per stack ($46.53/card), or three full passes including
an arbitrary final map at $1.05 ($49.55). Another option repeats
both link tests and the full test at a second condition, $0.72
($46.71). Temperature stabilization and fixture costs are extra.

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
flags with reads disabled. The timer issues a 120 ns opening and
32 beats of 2 ns. Keep a further 36 ns after every write, last
read and direction change. With `short_chain` the seven internal
read-to-read gaps per eight-page opening can use 16 ns each.
They stay on the same plane and port mask with a different
bank pair. No gap before closing is shortened. The command
stream does not await a remote reply per page.

The full program has 29,338,640 page transfers, including 265,232 wire tests.
Of 26,091,520 transfers on partial masks, 13,698,048 reads and
9,132,032 writes can skip the opening. Use all 16 ports for
full patterns. The group never crosses a refresh.

~~~text
New opening every time
    29,338,640 × 220 + 518 × 1,397,760 + 64,000,000 = 7,242,540,480 ns
Reuse within each opening
    29,338,640 × 220 − 22,830,080 × 120
    + 332 × 1,397,760 + 64,000,000 = 4,242,947,520 ns
Shorter read gaps
    4,242,947,520 − 13,698,048 × 20 = 3,968,986,560 ns
~~~

For partial groups with reuse, 122,880 transfers at up to
(120 + 8 × 100) / 8 ns each plus a full sweep take at most
15.52896 ms. Elsewhere 65,536 × 220 ns plus a sweep gives
15.81568 ms. A full sweep restores all 11,648 groups at 120 ns
each. During the two deliberate holds the second sweep starts
exactly 32 ms after the first. The 332 requests therefore cause
334 sweeps. The interface work consumes 153.39872 ms raw.

Before that program, `links_only` issues 265,232 transfers,
68 sweeps and no holds in 153.39872 ms. Both programs together
use **29,603,872** page transfers, 400 refresh requests (402 sweeps)
and **4.12238528 s** of raw time. The [clock test](clock_test.cpp)
counts every cycle in the second mode separately. Between programs
no data must survive. Reset flags and treat an aborted or incomplete
test as a failure. The unit test does not drive a physical fixture.

The [budget](budget.py) keeps the logic, link and 14/8 array
allowances and both service checks. Increase the array floor
in proportion to page time above 16,400,384 × 220 ns. Pay for
the longer of that floor and the measured command count at the
chosen clock plus overhead. Apply the [same tester rate](../../PROCESS.md#test-time)
throughout. Charge another five 1 ms setup slots for the extra link
program and return to the shipping map. Transfer 1,536 bytes for
the two 256-byte map writes and readbacks plus
512 bytes of status. The final setup fits the ordinary command
budget. With the extra link work, charge 332.19484 ms for interfaces.

| Time per internal read, ns | Array incl. service, s | Stack test USD | Card USD |
| ---: | ---: | ---: | ---: |
| 80 | 4.099855 | 0.36 | 43.60 |
| 81 | 4.113553 | 0.36 | 43.60 |
| 90 | 4.236836 | 0.37 | 43.69 |
| 100 | 4.373816 | 0.38 | 43.78 |
| 220, all cold | 7.373409 | 0.55 | 45.24 |
| 80, 20 MB/s tester | 4.338574 | 0.40 | 43.95 |

81 and 90 ns are sensitivities. The RTL supports 80, 100 and
all cold. The first row has 64.02 ms to the next cent per
stack. Use 512 MB/s except in the last row, a continuous test
clock within each program and [these setup times](../README.md#tester-time).
Reserve setup for pipeline fill and drain.

Count 4,358,619,136 bank rows including refresh and 8,223,145,984
port beats across the two runs. Charging 1.1264 pJ on all
1,056 physical wires and [1.8 or 6 nJ per row times 1.28](../../ARRAY.md#row-energy)
gives 4.81 or 10.49 W averaged over raw time. A full refresh
requires 32.768 W for the rows alone. The bit charge may already
include some of this work. [The stress calculation](../../columns/schedule.py)
checks sustained transfer cases as well.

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
sixteen sticky error bits. Reject a timeout, missed transfer
or clock failure even if the data flags are clear.

[Partial activation](https://arxiv.org/pdf/2207.13795#page=5)
provides a precedent. This design instead gates existing bank
pairs on each port. Their independent enables, local decode
and precharge, wire delays, read return alignment, clocking,
sense timing and write recovery are device requirements. The
simulation observes launch signals. It does not simulate the
analog arrays or a routed command tree.

[gates.py](gates.py) maps the joined controller with one decoder
and also maps a standalone decoder. Check reset and next-step
equivalence after inserting the same three HB4 buffers per
register as in [the base flow](../synth.py). Prove the standalone
decode for all 16 codes. Use the same delays and a 4 fF load
at the boundary. Local ideal-wire setup and hold slack in ps are

| Logic | TT | SS | FF |
| --- | ---: | ---: | ---: |
| Controller | 783.846 / 69.879 | 350.176 / 75.186 | 1010.999 / 52.520 |
| Decoder | 1,130.480 / 36.159 | 1,039.689 / 52.109 | 1,175.748 / 25.659 |

The 166-register controller uses 206.438220 µm² after buffering.
Charge another 64 × 4.446900 µm² for one standalone decoder
per port and plane, even counting the sample again. Use 16 ×
1,031.199660 µm² for the lanes. At 40% placement with the
three [routed monitor outlines](../README.md#service-test-hardware),
allocate 0.050815346 mm² rounded up to **0.06 mm²**. This
leaves 0.386553 mm² in the active region at 14 panels.
A 15th would exceed the selected footprint by 0.105895 mm².
Local circuits on the memory wafer and global distribution
still need physical sign-off.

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
python gates.py "$LIB"
~~~
