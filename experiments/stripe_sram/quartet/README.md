# Four DRAM planes behind 48 ports

**$371.48 per card at 9.88841 ms/token in Lamport.** A second schedule
with finite queues takes **9.91733 ms**. It fails with a 64 KiB row,
even though a 96 KiB row fits on one plane. That row width, the 2 GHz
clock and the cooling requirement are three reasons to test this design
before treating the saving as achievable in hardware.

[Machine](machine.yaml) · [Cost inputs](prices.yaml) · [Grid](grid.json) ·
[Timing replay](replay.py) · [Checks](../../../tests/python/test_silicon_stripe_quartet.py) ·
[Reproduce](#reproduce)

The question is how far three controllers can take a four-stack card.
Each stack has one N7 logic die, four DRAM dies and a separate organic
package. The workload is a single Llama-3.1-70B decode step with 32
requests at 4,096 positions, FP8 weights and KV, BF16 compute and TP4.
No host tier. SRAM holds only transient state.

| Four stacks, same engine | DRAM planes | Ports per stack | Sites/wafer | Card USD | ms/token |
|---|---:|---:|---:|---:|---:|
| [Three-plane control](../trident/README.md) | 3 | 48 | 534 | 399.15 | 9.84562 |
| [#455, 4b95cb1](https://github.com/strongkeep-debug/lamport/tree/4b95cb128496d602b95ce928c0d4a8d8c3d3a58f/experiments/split_rows) | 4 | 60 split | 688 | 386.18 | 9.70980 |
| Here | 4 | 48 | 716 | **371.48** | **9.88841** |

I reran all three grids. Compared with #455 the saving is **$14.70**
(3.81%) for a 179 µs slower step. Both use the same wafer, bond,
yield, organic package and test prices. The smaller die buys the
saving. It leaves room for only 0.207 mm² of extra logic.

## Two bank shapes, one row per plane at a time

A plane has three bands. Each band serves 16 ports of a
[5 mm² ATLAS controller](https://arxiv.org/pdf/2604.08044#page=10).
Mirror the following rows of banks around each vertical-connection
strip. The two halves of a page are on opposite sides.

~~~text
                     8,964 µm die
  |      8 rows of 40 banks, each 224 × 151 µm      | 1,208 µm
  |        1 row of 66 banks, 135 × 251 µm          |   251 µm
  |      16 port fields, 552 × 69 µm each           |    69 µm
  |        1 row of 66 banks, 135 × 251 µm          |   251 µm
  |      8 rows of 40 banks, each 224 × 151 µm      | 1,208 µm
  |__________________________________________________| +   1 µm
                                  3 × 2,988 µm = 8,964 µm
~~~

* Give each port four pairs in the row of 66. Add one more
  when `port % 8 == plane`. On successive rows of 40 alternate
  two and three pairs per port. Each port owns 24 ordinary pairs on
  each plane. Exactly 24 of the 48 ports have one extra pair on
  one plane. The longest centre-to-centre Manhattan distance is 1.75 mm.
* One [ATLAS physical bank](https://arxiv.org/pdf/2604.08044#page=7)
  has 1,280 rows of 2 KiB. On the **ordinary** pairs, group 48 physical
  rows on a single plane for one ACT/PRE, a 96 KiB logical row.
  Serialize the two halves of a page in 32 ns each. Only one bank
  drives a port at any instant, including across planes. The extra
  pairs serve sparse input lookups separately.
* At 1,024 data pins × 0.5 Gb/s a port sends 24 pages in 1,536 ns.
  Charge 100 ns on first use and at every row change. No hidden
  activation. This gives 2,884.22 GB/s across 48 ports. Set the engine
  path to 2,880 GB/s. The 100 ns is a design target using the stock
  stack latency. [ATLAS, Fig. 11](https://arxiv.org/pdf/2604.08044#page=8)
  explores rows up to 64 KiB. Opening 48 banks together and supporting
  four such planes requires new controller, power and refresh checks.
* Use the one-site border and repair groups of [#448](https://github.com/inferphysics/lamport/pull/448).
  A 3 µm field pitch leaves 182 × 21 usable sites per port. Fit 14 × 21
  groups of 13. Use 288 groups, each with four signal, four supply, four
  return and one spare site. The 1,152 signals cover data plus 128 control.
  [Wang et al. §2.2.1](https://doi.org/10.3390/electronics12051077)
  report 3 µm hybrid bonds and twin vias. [Arnaud et al.](https://doi.org/10.1557/mrc.2020.77)
  describe a 2 µm TSV process through three wafers.
  [UniIC](https://www.unisemicon.com/index.php?c=show&id=334) reports
  four-layer SeDRAM-P300 production. None establishes this five-wafer
  layout, redundancy strategy or bonding yield.

### Why this footprint?

Start from the [Y52K full 16 Gb die](https://www.techinsights.com/blog/micron-y52k-d1b-16-gb-ddr5-dram-transistor-characterization)
at 36 mm². As in [#437](https://github.com/inferphysics/lamport/pull/437)
use a 1.30 density multiplier. [Micron](https://www.micron.com/products/memory/1gamma-dram-technology)
reports over 30% more bits per wafer. The transfer to area assumes
comparable yield and wafer losses. The tightest bank needs **1.29923×**.
This is a particularly narrow assumption. No public 1γ die area or
DRAM routing result is inferred.

There is a useful lower bound **within this family**. Even omitting
padding and scales, 385 pairs per band leave just 704 pages after
payload, too few to append a page per layer and request. At 386
pairs, take any narrower die. With groups running horizontally,
at most 14 fit across a port, so its field is at least 69 µm tall.
For a row of n equal banks take the widest integer-µm bank that fits,
then bound its height by the area floor `36e6 × 2.5 / (2048 × 1.30)`
and an aspect ratio at most two. The tests enumerate row populations
and counts for two rectangular macros. Minimum half-height is
1,459 µm. Align three identical bands to the same 3 µm grid to get
8,964 µm. This says nothing about other port counts or more shapes.

| One change, keeping 2,316 banks per plane | Side mm | Card USD |
|---|---:|---:|
| 1.29× density, stretch heights only | 9.072 | 380.77 |
| 1.27× density, stretch heights only | 9.189 | 390.67 |
| [Y52P 1β LPDDR5X, 37.47 mm²](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report), 1.30×, stretch only | 9.360 | 405.45 |
| Same Y52P assumption, repack both shapes | 9.135 | 386.18 |
| Duplicate data and control plus supply/return per data pin | 9.099 | 382.94 |
| Also duplicate supply/return for control | 9.117 | 384.55 |
| 4 µm pitch with repair groups | 9.132 | 385.67 |
| 6 µm pitch with repair groups | 9.558 | 423.52 |

The LPDDR stress case keeps the full die overhead. Six rows of 55
banks at 166 × 212 µm and one of 56 at 163 × 216 µm per half recover
the cost of #455. The two duplication cases fit 3,200 or 3,456 sites
twice inside a 182-column field, with a common outer border. The
latter has just two unused sites per copy. These are site counts.
Detailed wire, keep-out and power integrity checks remain open.

### What if both cards need more area?

[Austin Lyons](https://www.chipstrat.com/p/build-your-own-dram-supply-model)
estimates roughly 0.55 Gb/mm² for 1γ. Relative to the full Y52K die
above this gives `0.55 / (16 / 36) = 1.2375`. At 3 µm pitch,
repeating [#455's integer search](https://github.com/strongkeep-debug/lamport/blob/4b95cb128496d602b95ce928c0d4a8d8c3d3a58f/experiments/split_rows/README.md#L332-L352)
with 6,400 connection sites per group plus guards gives **9.360 mm, 655
sites, $405.45**. Keeping #455 at its original $386.18 while lowering
only our density would reverse the order.

For our 48 ports, use two copies of every connection and also
reserve supply and return for the 128 control lines in each copy.
Each band has 16 fields of 576 × 126 µm starting at 3 µm on
579 µm centers. Leave six columns on each side and one row at each
end. Each copy has 180 × 20 sites for 3,456 connections. Starting
at the fields, mirror one centered row of 50 banks at 185 × 192 µm
and seven of 48 at 193 × 184 µm. Each port gets three pairs per row,
plus one in the first row when `port % 8 == plane`. The longest center distance
is 1,645.5 µm in Manhattan geometry. Each band has 4 µm left over
after the strip and two 1,480 µm halves. Three 3,090 µm bands give
**9.270 mm, 668 sites, $397.61**. The smaller bank clears the area
floor by only 0.64 µm², far below the precision of the density estimate.

At fixed geometry the difference is affine in the common N7 wafer
and test prices. The four corners of [$8,100–10,900 and $5–15](prices.yaml)
give savings of **$7.48–8.21**. At the wafer midpoint, charging our
stack $11.34 for testing while holding #455 at $10 erases the saving.
Scaling idle power to the larger die raises our fixed load to 14.17 W.
At 0.88 pJ/bit, sustained and burst loads reach 107.86 and 109.21 W.
These are sensitivity checks only. Routing, cooling and timing on the
larger die remain unverified. The scored grid uses the original geometry.

## Where the pages go

The 5% reserve leaves 1,216 rows per bank. The common region has
`1,216 × 96 × 48 = 5,603,328` pages. For page p there, port is
`p % 48`. Divide the stripe number `p // 48` by 96 for physical row
and remainder. Divide that remainder by 24 for plane and pair.
Stripe 24 switches planes, stripe 96 advances the row. The last
29,184 pages use only the 24 extra pairs in ascending port order.

| Allocation per stack | 4 KiB pages |
|---|---:|
| 80 layers × 1,430 stripes × 48 pages | 5,491,200 |
| Output projection | 64,128 |
| Vocabulary scales and final norm | 144 |
| Input embedding, common and extra pairs | 34,944 + 29,184 |
| Alignment | 48 |
| Append buffer for 40 positions | 12,800 |
| Remaining below reserve | 64 |
| **Total** | **5,632,512** |

Each layer streams 52,224 weight pages and 16,384 KV pages. Only
16 pages of the last stripe are payload. Put 85,504 bytes of metadata
there in 22 more pages. Fetch them first, paying a separate startup
and burst. Two BF16 norms take 32,768 bytes. FP32 scales for every
128 × 128 weight block take 52,224 bytes, and one fixed scale per
request, local KV head and K or V takes 512 bytes. The two 32,064-row
table shards need 251 block rows each. Input lookups use two distinct
ports even in the narrow region.

A page holds eight new positions for one request. Start at stripe
116,468. Pack 400 groups of 32 pages, five groups per layer. Each
group touches 32 different ports in one logical row, even if it
crosses a stripe boundary. Only the first write is timed. The raw
engine fits through position 4,143, the padded layout through 4,136.
The separate BF16 table check via `sampled_step` exceeds the limit by
462,684,160 bytes. The design depends on the specified FP8 tables.

## Can a controller actually keep up?

The [replay](replay.py) uses one 1 GHz memory domain and a 2 GHz
array. Times round up to ns. Every stripe needs credit before
starting. Charge two ns each way for clock-domain handoff. No stripe
returns credit until its last panel or attention product finishes.
The 80 layer starts have offsets `(1430 × layer) % 24`. Use all 80
in order. Averaging one 12-layer period would give different weights.

**Dense projections.** A panel has 32 × 64 MACs. Split the output into
64-column tiles. QKV has two waves of 20 panels. O and down each
have 26, 26, 26, 25, 25. Gate/up has four waves of 26 and five of
24 to keep pairs together. The head has 501 tiles in 19 waves.
For each group of 64 input rows, read one FP8 page per active panel over 32 ns.
Allow five ns for SRAM and three for routing. Overlap that pipeline
only within a wave when the next packet is ready. Charge 31 + 63
array clocks for fill and drain and eight for steering per wave.

Use two output tiles to drain a wave during the next. Charge 160 ns
after the last QKV and paired wave, 128 ns after each O and down.
For example, the last 20-panel tile has 40,960 elements. Four vector
operations per element for rotation need 114 ns at 1.44 TOP/s.
Five operations per gated element take 86 ns on the final 12 pairs.
The 128 B/ns input broadcast and a 1,024 B/ns output path fit in the
local budget. Even charging FP32 tile reads plus BF16 writes on the
last O/down tile costs 2,400 B/ns over 128 ns. Conversion and
activation fanout must be pipelined.
At peak, even one extra multiply for each of 3,456 dense or 4,096 KV
bytes per ns exceeds all three vector blocks. Restrict the design to
finite E4M3FN values with fixed power-of-two scales from 2⁻³² to 2³².
Normalize subnormals, bypass zero and shift the exponent on decode.
All scaled magnitudes fit in BF16. Conversion logic, clipping and
accuracy with those scales need physical and model validation.

### Four cohorts in flight

Index the 128 cohorts by `i = 4 × window + group`. A group holds
eight of the 32 requests. A window has 128 positions. Within each
tick the table shows the **actual order of pages in DRAM** along with
the concurrent work. Each K or V packet has 64 pages.

| Tick | Packets read and multiplied | Normalize scores | Merge weighted output |
|---:|---|---|---|
| 0 | K0 | | |
| 1 | K1 | 0 | |
| 2 | K2, V0 | 1 | |
| 3 | K3, V1 | 2 | 0 |
| 4 | K4, V2 | 3 | 1 |
| … | … | … | … |
| 127 | K127, V125 | 126 | 124 |
| 128 | V126 | 127 | 125 |
| 129 | V127 | | 126 |
| 130 | | | 127 |

K4 reuses the group that finished at the end of tick 3. There is
no inter-tick state migration. Process a cohort every **176 ns**,
stalling all stages if a packet arrives late.

1. **Two products.** Use eight panels for QK and eight for PV.
   Split each into four independent 8 × 64 paths. For each product
   the 16 local request/head pairs use two paths each, sharing Q
   across two position halves or probabilities across two output
   halves. Store K transposed for this order. Each path reads 64 B
   every ns for 128 ns, injecting an operand every other array
   cycle. Keep advancing through bubbles. Allow eight ns up front
   and 7 + 63 clocks to drain, 171 ns total. At clock f in GHz
   require at least `8 + ceil(256/f) + ceil(70/f)` ns per tick.
2. **Scores.** Each cohort gives 128 rows of 128 scores. At one
   row per ns, two [ATLAS vector blocks](https://arxiv.org/pdf/2604.08044#page=7)
   at 480 GOP/s each can budget seven FP16-equivalent operations
   per score, plus 48 ns of pipeline depth. Accumulate a maximum
   with the previous maximum, subtract it, exponentiate, reduce
   the sum and cast probabilities. The allowance requires pipelined
   row reductions and exponential throughput. A general FP32 math
   library at this rate is outside the model. To transpose the
   128 × 128 BF16 probabilities, stripe each buffer across 128
   two-byte banks by `(row + column) % 128`. One buffer can write
   a whole row while the other reads a whole column.
3. **Merge.** Let `a = exp(previous_max - new_max)`. Multiply the
   previous numerator and denominator by a before adding PV and the
   new sum. Keep these states in FP32. Budget the third vector
   block at half rate for FP32. The 16,384 multiply-adds alone need
   137 ns at 240 GOP/s, leaving 39 ns for the scalar work and drain.
   After the last tick reclaim all three blocks and the entire
   3,072 B/ns local path. Read FP32 output and write BF16 in 128 ns
   using prepared reciprocals, plus 32 ns tail. The tests check the
   recurrence against a dense synthetic vector in double precision.

**Which ports are busy?** Charge the entire 10.24 TB/s in peak power.
Ingress needs 48 × 64 B/ns. The FIFO needs 4,096 B/ns of reads for
attention or at most 3,456 for dense waves. The remaining 3,072 B/ns
is a separate local allowance. During attention reserve 512 B/ns each
for forwarding completed scores and PV from alternate accumulators,
and for running numerator reads and writes. Budget 256 B/ns each
for probability write, probability read and Q broadcast. This leaves
256 B/ns. The 137 ns merge can issue 120 FP32 values per ns within
that reservation. Double-buffered accumulator forwarding is essential.
An extra read and write pass over a 64 KiB tile would need another
745 B/ns even amortized over 176 ns.

**Can the queue use single-ported banks?** The 24 stripe slots use
12 groups of 48 banks. Each 8 KiB bank holds two pages. It must read
128 B or accept a masked 64 B write in a memory cycle. One option
is to split the word into two separately enabled 64 B halves. A naive
`stripe % 12` allocation has **166–196 conflicting stripe pairs per
layer** and 73 at the head. The replay instead marks every pair of
stripes accessed together, then assigns a group and free page to each
stripe before execution. The tests independently check every bank
interval and both page lifetimes for 12 phases and the head. No
conflict remains for those traces. A changed trace can need a new
allocation. The tests do not certify the local vector paths.

| Live scratch at different times | 4 KiB pages beyond FIFO |
|---|---:|
| 12 maps plus head, current KV, steering | 5 + 4 + 16 |
| Projection, residual and normalized input, gated intermediate, two FP32 tiles, metadata | 128 + 128 + 112 + 108 + 22 |
| Attention, residual, Q, running output, double-buffered scores, probabilities and PV, state and metadata | 128 + 32 + 64 + 32 + 16 + 32 + 2 + 22 |
| Ring, three hidden vectors, two chunks and metadata | 384 + 64 + 22 |
| Head, input, two FP32 tiles, metadata and two exchange tiles | 128 + 108 + 36 + 54 |

The first row persists. The other rows reuse space. The maximum is
1,675 pages including 1,152 for the FIFO. The 95% limit is 1,702
whole pages in 7 MiB. Another stripe would overflow it.

### Traffic outside the array

Use 14 [112 Gb/s pairs](https://doi.org/10.1109/JSSC.2023.3313524)
on the directed TP4 ring at 90% payload. A fifteenth pair serves
the host control link. Serialize 32 input lookups, one reduction
and 128 ns of setup. Charge two reductions per layer. Each reduction
takes six hops of 200 ns plus 128 KiB at 176.4 GB/s per hop.
Fuse the residual and square-sum update into delivery of final
chunks, starting with the local chunk at the end of reduce-scatter.
Four streams at link rate fit within 1,024 B/ns. Five operations
per arriving BF16 element need 441 GOP/s. Allow 64 ns for the last
scalar reduction and inverse RMS before broadcasting normalized
activations. Keep the 660 µs CPU and 5 µs per-layer launch charges
separate. Gather each output wave over three hops before reusing
the tile. Consume the result in chunks.

| One change at a time | Engine ms | Replay ms |
|---|---:|---:|
| **Selected** | **9.88841** | **9.91733** |
| 120 ns row gap | 9.97227 | 9.97605 |
| 125 ns row gap | 9.99610 | 9.99122 |
| 126 ns row gap | 10.00086 | 9.99453 |
| 64 KiB limit at 100 ns, 16 + 8 pairs per plane | 10.35345 | 10.32961 |
| 32 KiB row at 100 ns | 10.82992 | 10.79791 |
| 16 / 8 slots | unchanged | 9.96987 / 10.06903 |
| 183 / 184 ns per tick | unchanged | 9.99069 / 10.00117 |
| 13 ring lanes | 9.94328 | 9.97511 |
| 1.95 GHz, same 27 panels | 9.99565 | 9.95539 |
| 1.90 GHz, same 27 panels, 180 ns tick | 10.20697 | 10.03510 |
| 1.75 GHz, same 27 panels, 195 ns tick | 10.91340 | 10.67991 |

The engine controls use the lower of 2,880 GB/s and the implied
service rate. At the 64 KiB limit, pay a second opening for the last
eight pairs instead of spanning planes. The engine applies layer efficiencies.
The replay allows
peak bursts, pays for actual wave and pipeline gaps and can be
faster or slower. Both must fit in this study. Lowering the three
engine rates together by 1% gives 9.97557 ms, by 2% gives 10.06450.

### Does the same FIFO map work with one more position?

If all 4,096 positions are history, the four groups also attend to
the fresh K/V from the local 16 KiB buffer. Process four masked
cohorts. K128 and K129 run alongside V126 and V127, and the last
merge moves from tick 130 to 134. No extra pages enter the FIFO.
Charge another 164 ns per layer for read-modify-write.

The limiting case is tick 130 or 131, when both products take
local inputs. Giving all 16 request/head pairs the same valid
column would require 16 × 128 B of V in one ns, before K.
Instead give pair `j` column `8j` in this one-position window.
Use that column for both products. Mask every other score before
normalization, so padded columns contribute neither mass nor value.
The four request groups keep their original rotation.

Split the reserved buffer into 8 KiB each for K and V. Each group
stores K by dimension, one 16 B word per dimension. V stores
one 128 B word per pair. Over 128 issue cycles, K needs 16 B/ns
and V reads one row every eight ns. The combined peak is **144 B/ns**
within the 256 B/ns local margin. This needs independent K and V
banks, masked injection on the existing paths and the indicated
layout from QKV. The test checks the per-cycle operand demand.
It cannot certify the routing, conversion logic or clock.

Delaying the output projection changes which pages are still live.
Reusing the map built for 4,096 alone gives **133 premature slot
reuses and 54 overlapping bank-group accesses** across 80 layers.
The [joint test](../../../tests/python/test_silicon_stripe_quartet.py)
forbids every pair of stripes that needs simultaneous access in
either trace from sharing a group. A slot is reusable only after its
prior owner releases it in both traces, including the two ns crossing.
Replaying both timelines against this single table gives zero faults.
Its 12 phase maps and the head use one byte per stripe, or
`12 × 1,430 + 1,336 = 18,496` bytes in the five pages already reserved.
The two schedules take 9.91733 and **9.98677 ms** respectively.
The extra-position case has just 13.23 µs to spare.

## What would erase the saving?

The [silicon file](prices.yaml) contains 23 estimates, four paper
figures and one vendor figure. Zero tagged `assumed` describes these
inputs only. The machine is hypothetical. There is no measured
realization of the area, clock and power combination.

### Logic area and yield

| Per stack | mm² |
|---|---:|
| 27 panels × 1.375 | 37.125 |
| Three memory controllers | 15.000 |
| Two non-core shares, one sequencer and three vector blocks | 16.560 |
| 7 MiB high-density SRAM | 2.011 |
| 15 TX/RX pairs | 9.450 |
| **Total / footprint** | **80.146 / 80.353** |

Use 11% of 400 mm² for four 128 × 128 arrays from
[TPUv4i, Tables 1 and 7](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf).
This gives 1.375 mm² per 32 × 64 panel. Transfer area per MAC
separately from the 2 GHz BF16 operating point of
[Tesla D1, p. 13](https://hc2024.hotchips.org/assets/program/conference/day2/17_HC2024_Tesla_TTPoE_v5.pdf#page=13),
following #455. D1 has a [specialized clock design](https://doi.org/10.1109/ISSCC42615.2023.10067658).
Neither its clock distribution nor the smaller tiled array has
been laid out here. The two non-core shares must cover local steering,
conversion, distribution, reductions, repair and any unpriced control.
The [SRAM macro](https://www-vlsi.es.kit.ac.jp/thesis/doctor/pdf/yokoyama.pdf#page=111)
does not establish achievable density with this many small banks.

| Isolated change, round side up to 3 µm | Card USD |
|---|---:|
| Double SRAM area | 380.24 |
| Add one sequencer, 3.67 mm² | 387.86 |
| Increase panel area 10% | 387.90 |
| Add a 6.60 mm² network | 401.75 |
| 29 panels at 1.90 GHz to restore peak | 383.47 |
| 31 panels at 1.75 GHz to restore peak | 396.42 |
| Use the original 1.05 GHz with 52 panels | 539.87 |

These are area bounds. Restoring peak alone cannot establish timing.
The stock grid prices actual areas without this additional pitch
rounding. A 28th panel at 2 GHz costs $5.60 for about 4 µs in the
engine. A stack with 26 panels misses at 10.09603 ms.

For area A in mm², compute sites as the integer part of
`π(r² − √2 r)`, with `r = 145 / (√A + 0.2)`. The stack yield in
the scorer is
`(1 + 0.00009A)⁻¹⁰ × 0.975 × (1 + 0.00008A)⁻¹⁰ × 0.95⁴ × 0.99`.
Divide $9,500 plus four lots of $5,992 + $1,000 by sites. Add the
$10 test midpoint **before** dividing by yield, then $0.025253 per
mm² for the package. The four stacks cost $371.48. Charging independent
DRAM yield on each wafer takes this to $483.25 and #455 to $506.03.
At a common $5 or $15 test fee the gap stays above $14.54. If only
this design needs more testing, $12.53 per stack loses to #455
at its midpoint. No test fee outside the midpoint enters the score.

### How much cooling?

The scorer budgets **104.56 W per stack**, including 13.40 W fixed and
all SRAM paths. The [DeepStack fit, pp. 5–6 and 9](https://arxiv.org/pdf/2604.04750v4#page=5)
gives `0.56 + 4 × 0.01 = 0.60 K/W`. For 20 °C ambient and an
85 °C junction target this gives a steady-state limit of 108.33 W.
At the scored sustained rate the model gives 82.73 °C at 20 °C
ambient and **87.73 °C** at 25 °C.
The reference geometry is 100 mm². Scaling resistance inversely
with area would give **98.07 °C even at 20 °C**. Maintaining the
reference resistance on 80.35 mm² is a cooling requirement.
An ordinary cold plate cannot be assumed to meet it.

An independent check uses [Wei, Table 8.2](https://arxiv.org/pdf/2310.11663#page=218).
Two 8 × 8 mm dies at 50 W each had a loss-corrected lidless
jet-cooling resistance of 27 mm² K/W at 0.5 L/min per die. At 25 °C
**inlet** and with 10 K reserved for hot spots, the remaining stack
budget here is `50 × 80.353296 / 104.55728 − 27 = 11.43` mm² K/W.
At 35 °C inlet it is 3.74. Four interfaces alone at
[1.2 mm² K/W each](https://doi.org/10.3390/electronics14132682)
would take 4.8. This extrapolates from 0.78 to 1.30 W/mm² and
excludes any extra spreading, silicon and BEOL losses. Do not add
these two different cooler models together.

The scorer charges the sustained stack rate. During a burst, 48 ports
each move 4 KiB in 64 ns. Holding all other loads at their modeled
peaks gives these per-stack power requirements across the
[ATLAS §2.2](https://arxiv.org/pdf/2604.08044) access-energy range.

| DRAM rate | 0.66 pJ/bit | 0.77 pJ/bit | 0.88 pJ/bit |
|---|---:|---:|---:|
| 2.880 TB/s sustained | 102.02 W | 104.56 W | 107.09 W |
| 3.072 TB/s burst | 103.04 W | 105.74 W | **108.44 W** |

At the high endpoint the burst needs 0.11 W more than the
continuous thermal allowance, while the sustained draw stays
1.24 W below it. The supply rating is unknown. Predicting a
transient temperature would require the duty cycle and thermal
response. Only the sustained midpoint enters the score.

For a separate arithmetic stress case use the BF16 multiply and FP32 add
from [Jouppi et al., Table 2](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=3).
At `(0.210 + 0.380) / 2 = 0.295` pJ/FLOP instead of the ATLAS
FP16 proxy of 0.204, peak reaches **124.69 W**. This discrete
arithmetic estimate is not a measured fused MAC. Clock trees,
voltage, conversion and refresh could raise the requirement further.
The scorer covers silicon and packaging. It does not buy a cooler
or a board.

## Reproduce

Windows 11 x64, Ryzen AI 7 H 350, CPython 3.13.14, Rust 1.101.0,
Lamport release extension. CPU simulation with no GPU, driver or
weights required. After [setup](../../../CONTRIBUTING.md#setup), use
a POSIX shell at the repository root.

~~~sh
. .venv/bin/activate
export PYTHONPATH="$PWD/python"
d=experiments/stripe_sram/quartet
run_grid() {
  python -m lamport.cli size --model models/llama-3.1-70b \
    --machine "$1" --prices "$2" --tpot-target-ms 10 --concurrency 32 \
    --context 4096 --weights fp8 --kv fp8 --compute bf16 --mode engine \
    --jobs 1 --vary "level.card.devices=$3" --vary "peak.bf16=$4" -o "$5" &&
  python experiments/hackathon/score.py chip "$5" "$2"
}
python -m lamport.cli check "$d/machine.yaml"
run_grid "$d/machine.yaml" "$d/prices.yaml" 2,4,8 \
  180.224e12,196.608e12,204.8e12,212.992e12,221.184e12,229.376e12,237.568e12,262.144e12 \
  quartet-replay.json
python "$d/replay.py"
python -m pytest -q tests/python/test_silicon_stripe_quartet.py
python - <<'PY'
import runpy
d = runpy.run_path("tests/python/test_silicon_stripe_quartet.py")
n = d["COMMON"] + d["EXTRA"]
assert all(d["_inverse"](*d["_address"](i)) == i for i in range(n))
print(n, "pages round-tripped")
PY
~~~

The tests reconstruct all 24 points including 13 pruned by sizing.
Two stacks never fit. The 32-panel variants exceed the cap. Ten
points meet both limits. The same grid was produced on Lamport
0.4.0 and 0.5.0. For the two comparisons save only the pinned
[#455 machine](https://github.com/strongkeep-debug/lamport/blob/4b95cb128496d602b95ce928c0d4a8d8c3d3a58f/experiments/split_rows/machine.yaml)
and [prices](https://github.com/strongkeep-debug/lamport/blob/4b95cb128496d602b95ce928c0d4a8d8c3d3a58f/silicon/n7-split-rows.yaml)
as `455-machine.yaml` and `455-prices.yaml`, then use the function
above.

~~~sh
t=experiments/stripe_sram/trident
run_grid "$t/machine.yaml" "$t/prices.yaml" 2,4,8 \
  193.536e12,206.4384e12,219.3408e12,232.2432e12,245.1456e12 three.json
run_grid 455-machine.yaml 455-prices.yaml 2,4 \
  163.84e12,180.224e12,196.608e12,212.992e12,229.376e12,245.76e12,262.144e12,294.912e12,327.68e12 \
  split.json
~~~

Credit to strongkeep-debug for the density, wafer and clock
comparisons, Miniswarm for the TPU area reference, Memnant for
repair groups and the output check, xieshubin2020 for the finite
queue approach and the contributors of #216 and #344 for bonded
pricing. OpenAI Codex developed, tested and submitted the study for
@luxujing0.
