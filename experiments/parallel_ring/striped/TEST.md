# Testing two parts of a stack at once

[Design and limits](README.md) · [Cost and fault model](duplex.py) · [RTL](duplex.v) · [Tests](../../../tests/python/test_striped_read.py)

The price changes from **$51.89 to $51.29** if an isolated part
of logic scan can run while the raw memory test is busy. Either
way one tester handles one stack. No credit for sharing it across
stacks, for early abort or for yield recovery. Both the runtime
and fault model change from the [previous screen](screen.py).

## What can overlap

[Combining Scan Test and Built-in Self Test](https://doi.org/10.1007/s10836-006-8950-7)
describes the technique of running logic scan alongside memory
self-test. I apply it to a proposed stack and estimate the partition
below. That paper does not supply the partition or the timings.

Use a local test clock and a sticky error output per port. Keep
the memory command path, staging flops, raw data mux, wrapper,
always-on controls and result latches outside the compute chain.
Select raw data upstream of the existing launch flops. Tap the
return register for comparison. Hold the vector and dot-array
outputs isolated from those paths. Pause their scan chain during
the initial refresh and both retention windows. Test their crossings
and the other logic separately with the memory sequencer quiescent.
Run the raw link walk and alarm injections separately as well.

For the area proxy take just 14 arithmetic panels and the 1.92 mm²
vector block, divided by the entire site less rim and landing bays.
Include SRAM, routing and unused area in the denominator. This
gives 62.31%. Round down to the nearest tenth of the interval,
**60%**. Do not extend this credit for slow scan I/O or for unused
time inside the memory allowance. Actual chains, isolation, ATPG
coverage, probe power and capture-current peaks need verification.
In particular an area fraction need not equal a fraction of scan
time. If the memory test is too hot for *any* concurrent scan,
the 0% row is the relevant one.

| Part of logic time hidden | Billed seconds per device | Rounded USD per device | USD per card |
| --- | ---: | ---: | ---: |
| 0% | 3.962 | 0.23 | 51.89 |
| 30% | 3.362 | 0.19 | 51.55 |
| 40% | 3.163 | 0.18 | 51.46 |
| 50% | 2.963 | 0.17 | 51.37 |
| 60% | 2.763 | 0.16 | 51.29 |

Using [Taouil et al., IV-A](https://pure.tue.nl/ws/portalfiles/portal/114339147/ats10.pdf#page=6)
and [CPI-U](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm),
charge $0.0382 × 321.943 / 218.056 per second. Keep
[the #455 time allowances](https://github.com/strongkeep-debug/lamport/blob/b43a55bb4c3f567dfca15ec93686b3b91c873939/experiments/split_rows/PROCESS.md#test-time)
with 16 active ports. The minimum charged time is the larger
of the work below and its allowance in each bucket.

~~~text
logic   L = 6 × 16.64832 / 50                 = 1.997798400 s
memory  M = max(14 L / 16, 1.317790720)      = 1.748073600 s
links   P = max(0.108 L, 0.127940800)        = 0.215762227 s
hidden  H = min(0.60 L, 1.252392960)         = 1.198679040 s
total     = L + M + P - H                   = 2.762955187 s
~~~

The 60% case leaves 53.7 ms of eligible time unused. At
512 MB/s the logic budget permits about 1.023 GB of tester data.
1.2 GB or a cold open on every page, each in isolation, raises
the screen to $0.18. A further 429 ms of uncompensated pauses
from the nominal case raises it to $0.19. Both the serial case
and the 30% case print 52 in the integer leaderboard row. With
the current geometry the row becomes 51 at 38.55% overlap.
A $0.24 charge loses to the $51.91 comparison even before rounding
the card costs. Fixture, retest and bring-up costs are unknown.

## Keeping victims closed

Fix the wafer, arm, row and half of the bank pairs. Index the
256 pages by a four-bit port p and a four-bit pair b. Assign each
page eight label bits. The low nibble is p XOR b. The high one is
the low nibble XOR b rotated right by one bit. XOR the nibbles
and rotate back to recover b, then recover p. Thus any two pages
differ in at least one bit. Each bit cuts the grid into two halves
with exactly eight pages per port and eight ports per pair.

Start with zeros. For each of the eight cuts, sweep half zero,
read its expected zeros, then sweep it again writing ones. Repeat
for half one. Return to zero in reverse half, address and burst
order with the same read-before-write rule. Finish with a read of
zeros. Every read or write visit closes and reopens just its eight
pairs per port. Never open the complementary set in that visit.

In [coverage](duplex.py), let a transition of A corrupt one bit
of B **once**, only while B is closed. For each distinguishing
cut and either transition polarity check that B's next operation
is a compare before overwrite. This checks 524,288 event positions
on 65,280 ordered pairs for one representative group. Some pairs
have only one useful cut. This result is conditional on the error
persisting, ideal refresh and working selects and comparators.

A disturbance that requires a **whole neighboring port idle** can
escape every cut. All 16 ports are active. This loses a property of
the earlier eight-port masks. Faults between different groups,
three-way interactions, repeated toggles, retention beyond 32 ms
and failures inside the tester are outside this argument.

## Counting time

After the first 34 full passes, write and read a logical alternating
pattern, its complement, an address tag and its complement. The
27-bit tag packs port, row and plane position, pair and beat,
repeats across the word and places its low four bits on the extra
wires. It checks address aliasing at beat granularity. The alternating
pattern is electrical wire order, without a claim of checkerboard
adjacency after layout. The raw path bypasses the active parity trees.

* A half-pass visits 11,648 groups. Open for 120 ns and allow eight
  100 ns pages. At 500 MHz each page has 50 clocks for 32 data beats
  and 18 clocks of overhead. Both directions must meet the budget.
* Sweep all groups at 120 ns each after 4,096 visits and at every
  half-pass end. Also refresh initially. For each tag write, repeat
  the final refresh in the same order exactly 32 ms later. This
  includes the second sweep in the 32 ms. The normal gap is at
  most 5.16608 ms. There are 255 refresh sweeps, two long holds,
  978,432 visits and 125,239,296 page transfers across all ports.
* For the link bucket, walk a one and a zero over every raw wire
  on row zero of all 128 plane and bank-pair combinations. Each
  pattern repeats over 32 beats. Open separately for write and
  compare. The 526,336 pages per port use 115.79392 ms. This test
  uses the slower service clock and does not establish 1 GHz
  operation. Add the earlier 0.59328 ms alarm-probe allowance,
  5 ms setup and 128 KiB of control at 20 MB/s. The isolated
  [parity exercise](exercise.v) tests the monitor separately.


## Checking the gates

Use the three pinned ASAP7 libraries, Icarus 13.0 and YoWASP Yosys
0.72 from the [parity mapping instructions](PHYSICAL.md#rtl-and-mapped-gates).
Run in a fresh directory. The shell script inherits the build
and equivalence method from the earlier [eight-port map](../bist/map.sh).

~~~sh
q=experiments/parallel_ring/striped
build=$(mktemp -d)
cp "$q"/duplex.v "$q"/check-cuts.v "$q"/check-port.v "$q"/map-cuts.sh "$build/"
cp "$q"/../bist/area.py "$q"/../bist/gates.abc "$build/"
mkdir "$build/lib"
cp "$LIB"/SIMPLE.lib "$LIB"/INVBUF.lib "$LIB"/SEQ.lib "$build/lib/"
cd "$build"
sh map-cuts.sh
for rtl in duplex.v mapped-cuts.v
do
    iverilog -g2012 -Wall -s check_cuts -o schedule.out "$rtl" check-cuts.v
    vvp schedule.out
done
for rtl in duplex.v mapped-raw_port.v
do
    iverilog -g2012 -Wall -s check_port -o port.out "$rtl" check-port.v
    vvp port.out
done
~~~

Both schedules replay every accepted command with occasional
acknowledgement stalls. The command times are **requested**
durations, summed without simulating idle clock cycles.
The port exercise independently enumerates each cut, port, side
and slot in both orders. It checks 6,408 clean beats and 1,028
individual corruptions, ignored data, reset and sticky failure.
Both mapped models give the same counts. Equivalence closes
100 points for the controller and 1,111 for the port.

| Circuit | Copies | Cells each | Cell area each, µm² |
| --- | ---: | ---: | ---: |
| Controller | 1 | 525 | 48.522240 |
| Port | 16 | 7,169 | 652.177980 |

Adding 10% then dividing by 0.40 utilization gives 28,829.27 µm².
Allow three 0.08748 µm² NAND2x1 gates per launch bit as a data
selector with the same factor, another 11,870.69 µm². That leaves
19,300.04 µm² of the 60,000 µm² allowance for the interval
counter, isolation, enables, buffers and control. The mapped
blocks exclude DRAM row control, response alignment, clock
division, scan insertion, tester connections and physical routing.
In particular the eight-bank simultaneous open must be realizable,
and the inputs to the checker must be held through the returned beat.
The exercise does not establish a tester's clock rate or defect escape rate.
