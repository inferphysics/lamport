# Eleven columns per arm with error correction and repair

[Prices](../../silicon/etched-rows.yaml) · [Machine](machine.yaml) · [Sizing](sizing.json) · [Schedule](replay.py) · [Memory](ARRAY.md) · [Process](PROCESS.md) · [Tests](../../tests/python/test_split_rows.py)

**$38.48 per card at 9.627486 ms/token** in the unmodified
Lamport engine. A separate [event replay](replay.py) with
finite queues takes **9.876074 ms**. The workload is Llama 3.1
70B, 32 requests at 4,096 positions, FP8 weights, KV and compute.
Eight identical stacks each hold one KV head. All weights and KV
fit on the card. This is a design study for challenge 8.

### What changed?

The same sixteen ports, two decks on one memory wafer and one
bond to logic fit a **2.880 × 5.040 mm** site. Moving from twelve
columns per arm to eleven takes a deeper cell array. The new
mapping pools two sets of 1,456 rows. One physical column
serves the end of one set and the start of the other. A pair
of parallel wordline switches and a divided storage cup help
recover the lost timing and sense margin.

The logic also had to shrink. The arithmetic array now uses the
32 shifts that read each result to clear the accumulators. This
removes local first-product state and selection. A [cold start
check](dot/README.md#issue-and-drain) begins with unknown contents
and fits the initial clear under the first memory operation.
The [test logic](screen/paired/README.md#implementation-boundary)
gets a larger allowance including pattern and compare hardware.

Keep the spare columns and the code. Any corruptions within
**512 consecutive tap positions along a single bitline column**
are correctable. Damage along that column across the whole active
band is detectable. The [placement](ARRAY.md#open-bitlines) mixes
bank pairs and beat halves after physical column repair. For the
possible triples it pairs this wiring with a change to just 18 of
1,024 data columns in the [code](ecc/README.md#physical-line-errors).
A three-bit error spread over three X positions can still be
miscorrected.

| [Changes in order](PROCESS.md#price-per-card) | USD/card | Saving |
| --- | ---: | ---: |
| [Previous entry](https://github.com/strongkeep-debug/lamport/tree/a58513878139236d80f0c4553b9089a3fea505a7/experiments/split_rows) | 43.6034 | |
| Smaller memory and logic site | 40.3654 | 3.2380 |
| Shorter transfers within open rows | 39.7632 | 0.6022 |
| Run some tests together | 39.3331 | 0.4301 |
| Count whole D1a reference dies | **38.4798** | 0.8533 |

At matching wafer rates and **before test**, this is $36.42
versus $38.74 for [#474 at 07b6115](https://github.com/sdwous/lamport/tree/07b6115f32abbb893ce53727b810336612e3963c/experiments/sf7_split_rows).
That entry has one wafer, no check bits or shift repair, and
a $0.15 test. Its own total is $40.03. [#460 at 463e7db](https://github.com/Neutize/lamport/tree/463e7db29903ef5e77351d48f384916234e84ed6/experiments/parallel_ring/striped)
uses two wafers, four check bits and a $0.16 test at $51.29.
See [common rates and losses](PROCESS.md#common-inputs) including
a full second wafer charge on each dual-deck design.

**What could reverse the result?** These are design estimates.
The [price model](PROCESS.md#memory-wafer-price) charges a repeated
increment in equipment intensity for the second deck. Pricing by
bit against an older roadmap gives $71.62 here. At the scored
rates, losing another 4.18% of stacks or spending $817 more per
wafer set here alone would each consume the lead over $40.03.

* We combine [128-layer simulation](https://doi.org/10.1109/IMW61990.2025.11026931)
  and [sequential decks](https://doi.org/10.1109/TED.2026.3719267)
  with a projected [horizontal capacitor](ARRAY.md#cell-charge-and-row-time).
  The reserve is 8.08 mV at twice the offset, only 0.70 mV
  with 5% less storage, 1 fF extra line load and 1 fA leakage at
  the storage transistor. At 112 levels per deck, extra columns
  take the estimate to $48.69. At 87 they take it to $62.51.
* The [periphery](ARRAY.md#circuits-under-the-cells) needs a
  12 nm footprint. A 14 nm transfer fails the area check.
  Slower selectors or heavier data lines can miss [timing](columns/README.md).
  The schedule has 124 µs to spare.
* The [power map](#thermal-limits) requires a cold liquid inlet
  and functioning copper heat paths. Depositing all the array
  energy in the memory films pushes the model over 85 °C.

| Factory policy at fixed yield | USD/stack for test | USD/card total |
| --- | ---: | ---: |
| Before test, for comparison only | 0.00 | 36.42 |
| **Two wire settings, full shipping map, 50% concurrent logic** | **0.24** | **38.48** |
| Same test, no concurrency | 0.29 | 38.91 |
| Full storage programs on both end settings | 0.47 | 40.46 |
| Repeat the selected program at a second condition | 0.48 | 40.54 |
| Both end settings plus a full pass on a repaired map | 0.70 | 42.44 |

The [selected test](screen/paired/README.md) exercises the spares,
changes port and bank masks and checks every shipping-map word.
It includes two [32 ms holds](screen/README.md#holding-both-values)
and [1 GHz service bursts](screen/README.md#service-rate-burst).
Stop on an alarm. Concurrency requires isolated test resources.
There is no credit for improved yield. The [second-condition
comparison](PROCESS.md#test-time) adds $2.065 per card. The models
give no defect escape rate.

## Schedule

Each 32 × 64 FP8 panel supplies 8.192 TFLOP/s at 2 GHz. The
32-point grid picks 14 panels (114.688 TFLOP/s per stack). A
fifteenth needs a larger site. Both schedules have
[command traces](control/README.md) and queue checks.

| Panels | Engine ms | Explicit schedule ms | Nominal W/stack | USD/card |
| ---: | ---: | ---: | ---: | ---: |
| 13 | 10.208251 | 10.399894 | 84.58 | 38.48 |
| 14 | 9.627486 | 9.876074 | 88.11 | 38.48 |
| 15 | 9.211138 | 9.741422 | 91.63 | 39.05 |

An extra panel costs 3.52256 W and 0.410752 mm² per stack. Only
the selected design has a [physical power map](#thermal-limits).
The 15-panel alternative needs 100.96 W under stress and exceeds
the 98 W limit. Sixteen cost $40.12 using the same area and power
formulas. Seventeen exceed the cap even at nominal power.

### Row order and space

Each logical plane supplies 16 ports × 64 banks × 1,456 rows ×
2,048 bytes = 3,053,453,312 bytes per site. Four planes give
12,213,813,248 bytes per stack. The engine uses 11,504,713,728.
The [page ledger](../../tests/python/test_split_rows.py) includes
alignment, metadata, separate input and output tables and 80
append positions per request. Use 2,829,088 of 2,981,888 physical
4 KiB pages. A 5% reserve leaves 2,832,793 usable pages with
3,705 to spare. At 1,454 rows the ledger fails. Use the next
multiple of 16.

The [row substitution circuit](control/README.md#replacing-damaged-groups)
can move up to sixteen confirmed bad 1 MiB groups per stack into
the reserve. Placement and checks keep the original logical address.
The lookup uses three of the existing 16 command stages. No new
cycles are needed on a clean step. A complete second test on
**every** stack would raise the estimate to **$40.54**, before
diagnosis, provisioning or any change in yield.

Each port delivers 1,024 data and 12 check bits at 1 Gb/s each,
shared by the four planes. Payload is 2,048 GB/s raw, 1,600 GB/s
after scheduling. A group of 16 pairs needs a 120 ns open plus
16 successive 32 ns bursts. Each burst transfers one page per port.
Check bits consume their own wires and cells. Use this [map](replay.py).

~~~py
stripe, port = divmod(page, 16)
band, low = divmod(stripe, 16)
row, pos = divmod(band, 8)
plane = pos % 4
pair = low + 16 * (pos // 4)
# Logical banks pair and pair + 32. See ARRAY.md for the physical permutation.
~~~

A layer advances 135 groups. The [controller](control/README.md)
adds each starting phase within an eight-group row. It refreshes
37 groups at each of two barriers per layer. Two steps visit
11,840 groups, covering 11,648 distinct groups with 192 repeats
in under 20 ms. A [second command image](control/README.md#refresh-interval)
refreshes 49 groups per barrier. Worst gaps fall to 15.57 and
15.64 ms rounded up, with no extra cycles here. Prefill, idle
time and interruptions need a separate refresh service.

### Sharing the read path

Use the [earlier dense order](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#dense-products)
and [scratch allocations](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#local-storage-and-traffic).
Use a 3.75 MiB scratchpad. Of 960 whole 4 KiB pages, 912 are usable
after 5% reserve. Peaks for dense, attention and vocabulary are
850, 718 and 776 pages (854, 718 and 788 at 15 panels). Each includes
256 for the circular queue, 128 for the residual, 32 for peer traffic,
32 for metadata and 32 for two command banks. Reserve two pages
for new KV through the append, including during dense computation.
The [cycle check](ARRAY.md#queue-banks) assigns incoming and
outgoing beats to opposite single-port banks in each of eight slices.

For independent [dense waves](dot/README.md#issue-and-drain)
reuse the panel after its last shift. Allow 104 half-ns edges
between injection spans. Conversion and storage of the earlier
result continue during the next product. [drain.py](drain.py)
checks all output beats, write masks, tile reuse and local traffic.
The 14-panel layer has 794,624 results and 1,638 ticks with
simultaneous output and new work. The local peak in this check
is 3,664 B/ns. Use the full drain at a dependency or gather.

Reserve 2,048 B/ns for incoming writes, 2,048 for FIFO reads
and 4,096 for local transfers, totalling **8,192 GB/s**. Fourteen
dense panels need up to 1,792 B/ns of FIFO reads (1,920 for fifteen). For attention,
supply 32 × 4 KiB in 64 ns. Each of 16 ports streams two pages
from distinct groups, one per 32 ns. The first half is K for the
current packet. The next 64 ns carry V for the packet two ticks
behind it. A port never needs two simultaneous reads.

Follow the [online attention calculation](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#attention-including-the-current-position).
Four request groups rotate through 128 cached packets and four
single-position packets using local K and V. A tick is 192 ns.
For packet i with start t = 192i, the stage deadlines are

| Stage | Start relative to t, ns | Allowed work, ns |
| --- | ---: | ---: |
| QK product, including steering | 0 | 169 |
| Scores, maximum and probabilities | 192 | 185 |
| PV product | 448 | 169 |
| Rescale, merge and update statistics | 640 | 183 |

Use four panels for each product and separate vector units for
score and merge. The merge ends by 823 ns. The next packet from
the same group may start its QK at 768 ns because it needs no
earlier softmax state until its score stage at 960 ns. The two
probability buffers alternate. The read of one buffer finishes
by 512 ns, before reuse at 576 ns. Two QK and two PV result
buffers cover the staggered drains. Local traffic peaks at
3,792 B/ns including instruction reads. The [tests](../../tests/python/test_split_rows.py)
check every cached packet time and FIFO slot, the four-stage
dependencies and the finite arithmetic. Charge 135 ticks plus
a final 64 ns shift and 193 ns for normalization and output.

Use one 480 GOP/s unit and one 260 GOP/s unit at FP16-equivalent
throughput, from the [ATLAS and Stratum comparison, Tables 3–4](https://arxiv.org/pdf/2604.08044#page=10).
Budget half rate at FP32. The score path needs 8 × 8,192
operations at 480 per ns plus 48 ns of depth. The merge path
needs 16,384 operations at 130 per ns. Allow 128 ns for the stream,
39 for depth, and 16 for up to 32 operations on 64 scalar states.
This assumes pipelined exponentials and reductions. At ten score
operations per element the 14-panel schedule takes 10.177994 ms.

#### Normalization

As in the earlier schedule, fold the residual update and sum of
squares into each preceding exchange, including the input exchange.
At 172.8 B/ns, five half-precision equivalents per BF16 value need
432 GOP/s. Reserve the last 96 ns of drain for reduction and
inverse RMS. This requires incremental statistics and streaming
collectives. Use fixed input scales and round to finite FP8.

Allow 128 ns of startup at each of QKV and gate/up. The [producer
check](normalize.py) uses actual issue times. Start a pair of
hidden columns for the 32 requests every ns. Apply inverse RMS
and the two shared weights in 128 multiplies. Allow 64 ns from
operand read to write, then store the 64 FP8 values 32 ns ahead
of the first consumer. Alternate packets of 32 words between two
single-port banks, each 2,048 words × 64 B. Keep both banks for
subsequent waves. The 256 KiB fits in the 128 normalized-input
pages. Local peak including instructions is 128 + 4 + 64 + 64 + 16
= 276 B/ns.

The first streams have 16 and 17 ns to spare after their inputs
are ready. All 4,096 words per stream match direct normalization
on the test data. Of 4,064 simultaneous reads and writes none
conflict. Moving writes one ns either way creates 126 or 128
collisions. The last write precedes the end of the wave by 32 ns.
With 800 ns of serialized normalization instead, the two schedule
times are **10.014314** and **9.879662 ms**.

For the last QKV tile allow four operations on 20,480 values
at 740 GOP/s plus 64 ns of depth. For gate/up use five operations
on 14,336 pairs. Both fit 215 ns. Allow 140 ns for conversion
after output and down. Even 15 × 32 × 64 × 6 bytes per tile
plus instruction reads fit the local rate over this interval.
The previous tile drains during the next wave. Final normalization
has a separate 1,024 ns allowance. These are throughput and
storage checks. Vector circuits, casts and reductions still
require implementation.

### Ring and package

Keep [two opposite streams](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#two-streams) on a
ring. Budget three TX and three RX slices per neighbor. At 16
data wires per slice, 16 Gb/s each and 90% payload, this gives
86.4 GB/s each way on each side. Use 172.8 GB/s per direction
in total. Split a 64 KiB chunk equally between the two sides.
The fourteen rounds of one reduction and gather take

~~~text
14 × (75 + ceil(32768 / 86.4)) + 96 = 6,466 ns.
~~~

The 75 ns hop is an engineering target. Allow 5 ns for the
[PHY without FEC](https://www.opencompute.org/documents/bunch-of-wires-phy-specification-pdf/#page=6),
32 ns for two steering pipelines, 32 ns for streamed reduction
and retiming and 6 ns of control margin. This assumes static
routing without dispatch between chunks. The 16-stage paths
have no full-chip extraction.

Two additional host slices cover 12 GB/s in each direction.
Count all 14 unidirectional slices in area and energy.
See the [pad and package budgets](ARRAY.md#external-connections)
for trace lengths, current, payload and slice assumptions.

### Timing limits

Keep the larger of the engine floor and the scheduled body for
each layer, and do the same for synchronization. The first exchange
is inside the event trace. Subtract it from the body before adding
both exchanges. Keep the CPU and per-layer overheads from Lamport.
With 14 panels, the worst body takes 95,090 ns. Over 80 layers
the producer waits 889,760 ns for queue space, overlapping other
work. With 15 panels the figures are 93,502 and 798,880 ns.
Each vocabulary gather includes seven rounds and its own drain,
rounded up to an even clock. There are 18 or 17 gathers.

| Added to engine time in µs per step | 14 panels | 15 panels |
| --- | ---: | ---: |
| Body above the engine floor per layer, 93,065.58 or 87,948.48 ns | 161.954 | 444.282 |
| Exchanges above the 12,719.26 ns engine total per layer | 17.019 | 17.019 |
| Command startup and distribution, 81 × 27 ns | 2.187 | 2.187 |
| KV append extending the final exchange | 0 | 0 |
| Embedding, input exchange, scale reads and final norm | 13.986 | 13.986 |
| Logit gathers | 53.442 | 52.810 |
| **Increment** | **248.588** | **530.284** |
| **Time left under 10 ms** | **123.926** | **258.578** |

Allow 8 ns to prefetch, 8 ns to transport and steer, and eight
clocks of check processing on every incoming beat. The
[address selector](ecc/README.md)
runs two clocks ahead of the check input. On writes start it
from the known destination and charge eight clocks of encoding
per stripe. A first write fills unused KV positions with zeros.
The read-modify-write (RMW) case reads the old stripe first.
No replay or recovery after an error is hidden in these times.

Launch each refresh train once the last read has sent 32 beats,
cleared 24 ns of receive stages and left another 32 ns quiet.
At the end of a layer, wait for both the dense drain and the last
refresh. The two writes can now run during the exchange. Each
costs 120 + 32 + 2 × 16 + 8 = 192 ns. The [local write](columns/README.md)
settles 20 ns after the last burst boundary, leaving 20 ns. The 14-panel program leaves
2,360 ns after the writes, or 920 ns with frequent refresh. The
[replay](replay.py) charges any spill. Serializing again takes
9.906794 ms with the original barriers.

Hold the two 4 KiB KV pages until then. Each stripe writes 256 B
per request for 16 requests, padded to a 64 KiB transfer. Budget
all 2,048 B/ns locally, even for padding. Allow eight streams per
side at 87 B/ns each for peer input, reduction reads and writes,
forwarding, residual reads and writes and two statistics streams.
With a 16-byte control word that is 3,456 of 4,096 B/ns. A
shortfall serializes the writes in the replay. This aggregate
check still needs a physical bank and routing implementation.

| Schedule, ms | 14 panels | 15 panels |
| --- | ---: | ---: |
| Selected assumptions | 9.876074 | 9.741422 |
| RMW append | 9.876074 | 9.741422 |
| 100 ns hop | 9.935558 | 9.800730 |
| 150 ns hop | 10.054558 | 9.919380 |
| 200 ns hop | 10.173558 | 10.038030 |
| 132 ns row opening | 9.930242 | 9.822470 |
| 132 ns and frequent refresh | 9.930242 | 9.830630 |
| Above plus RMW and 100 ns hop | 9.989726 | 9.892018 |
| 34 ns burst | 10.017422 | 9.951890 |
| 1.90 GHz | 10.111486 | 9.849205 |

Changing one parameter at a time on 14 panels, the last passing
integer values are 146 ns per opening, 127 ns per hop, 32 ns per
burst and 202 ns per attention tick. The programs in hardware
cover the first row with both refresh settings. Slower packets,
RMW and changes of arrival parity would need new programs and
bank checks.

## Memory footprint

Place sixteen 708 × 1,248 µm ports in a 4 × 4 grid and add a
24 µm rim for a 2.880 × 5.040 mm die. The eight 156 µm bands
per port each reserve 18 µm for power, I/O and shared signals.
Plane parity selects one deck, the high bit selects the active arm.
[The map](ARRAY.md#open-bitlines) fits 2,912 rows per arm
in eleven columns of 266 positions each. [layout.py](layout.py) checks the assignment,
burst spacing, transfer order and external pads.

Map neighboring bitline taps across transfers. Each
transfer has 1,024 payload bits and twelve checks, enough for
single-error correction and double-error detection (SECDED).
Use the intended page and beat when checking data. [The proof](ecc/check.py)
also covers substitutions of an intact page at its original beat
order, and exchanges of two beats on the same page. Single-beat
address aliases, multi-bit faults, controller failures and
uncorrectable words are treated in [the protection study](ecc/README.md).

### Two paths per signal

Use 1,056 physical streams per port. Of the 20 beyond the 1,036
logical bits, 16 allow one [shift repair](columns/README.md) per
mat and four are dummies. Add 31 command and five control wires.
The [trunk](control/quadrant_test.v) passes plane and row selections
through the stack. Only the selected plane drives a read. Local
decoding, turnarounds and the bonded path need sign-off.

Use three rows of ten contacts at 2 µm pitch per 44.25 µm block.
The pattern `APBGCAPBGC` gives two contacts per signal. Fit 16
blocks per band. Allocate 132 of 144 signals to physical streams
and another four or five to commands and control. Fill unused
sites with supplies and returns. One join gets 34,944 signal,
13,248 supply and 13,248 ground contacts. Tie each pair on both
ends. Of four [open masks](bonds.py) per net, three still connect.
There is no credit for this in yield.

Adapt the [previous small-contact estimate](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#two-paths-per-signal).
Allow [3 fF for a 1 × 10 µm via](https://pure.manchester.ac.uk/ws/portalfiles/portal/83387042/FULL_TEXT.PDF#page=105)
through 7 µm of silicon plus landings. Take four times the
[0.08 fF pad estimate at 2 µm pitch](https://gtcad.gatech.edu/www/papers/tvlsi23-gauthaman.pdf#page=4)
and use [0.2 fF/µm](https://pages.hmc.edu/harris/class/hal/lect4.pdf#page=2)
for two cross-ties. Charge 3 + 0.32 + 2 × 10 × 0.2 = 7.32 fF
per duplicate.
At 1.2 V and 1 GHz a full charge every clock on 17,472 nets
adds 0.184169 W. Four times this capacitance would add 0.553 W
more. See [interconnect timing](columns/README.md#serial-link-and-static-shift)
for the separate serial line and pad budget. The charge above
retains overlap with that budget.

## Logic area

| Block | Active mm² per stack |
| --- | ---: |
| Fourteen [arithmetic panels](dot/README.md) | 5.750527 |
| [Operand delivery](dot/README.md#operand-delivery), provisioned for 15 | 0.394833 |
| Two controller budgets and sixteen data paths | 0.875000 |
| [Issue, row substitution and four group counters](control/README.md) | 0.007575 |
| [Sixteen codecs and selectors](ecc/README.md) | 0.228114 |
| Two supervisors | 0.460000 |
| Command distribution | 0.040000 |
| Vector units, 1.25 + 0.67 | 1.920000 |
| Landing and drivers on logic | 0.650000 |
| [Static column selectors and steering](columns/README.md) | 0.050000 |
| Non-core allowance | 1.292153 |
| Scratch | 1.077412 |
| Peer and host links | 0.840000 |
| [Test logic including selective masks](screen/paired/README.md) | 0.360000 |
| **Total / available active area** | **13.945615 / 14.137344** |

Add a 0.377856 mm² rim. The total before the memory floor is
14.323471 mm². Rotate each panel to fit a 402.84 × 1,050.624 µm
outline with up to four alignment strips. This leaves
**0.191729 mm²** at 14 panels. The
[placement check](spreading.py) covers panels, SRAM banks, links,
selectors and codecs. Package vias traverse only the memory wafer.
Reserve 0.55 mm² (16 × 8 × 708 × 6 µm² rounded up) on logic for
landing access and 0.10 mm² for drivers and registers. The top
metal may pass over logic. Routing, vector placement and timing
between blocks still need a complete layout.

Use [area controls](replay.py) starting with 14 panels.
Grow the active area as needed at fixed aspect ratio and add
a new rim.

* Sixteen [ATLAS cores, Table 3](https://arxiv.org/pdf/2604.08044#page=10)
  occupy 16 × 45.43 of 800 mm². Apply the remaining fraction to
  active area. Restoring the older 4.57 mm² fixed non-core
  allowance adds 3.277847 mm² and raises the price to $47.13.
* Two control domains each drive two four-port groups. Every
  port keeps a data path. Budget sixteen registers and four
  steering equivalents on each of 16 × 1,056 wires at 0.2916 µm²
  and 40% utilization. Round up to 0.25 mm². Restoring four
  controller budgets adds 0.625 mm² and gives $39.71. Sixteen
  whole controller budgets add 4.375 mm² and give $50.25.
* Allow one [setup processor](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#logic-and-power)
  per half. Two more give $39.27. Returning to the
  [larger link blocks](ARRAY.md#external-connections) adds 1.26 mm²
  and raises the price to $41.48.

## Thermal limits

The sizer gives **88.11 W** per stack. Stress the array at
2,048 GB/s and 1.1264 pJ/bit. Add 7.68 nJ for each of 4,187,776
extra bank activations over the engine's 9.627486 ms, including
the shorter retention program. This gives **97.29 W** before
power delivery. The 15 W fixed budget includes the shared column
buffers, extra check and spare wires, command paths and duplicated
bond contacts. See the [power ledger](../../tests/python/test_split_rows.py).

Set a **98 W** internal ceiling at a **17 °C** cooler inlet.
[Supply and thermal checks](ARRAY.md#current-and-temperature-limits)
combine local heat with the losses in the feeding network.
Put all array heat in the memory wafer, three quarters in the
deposited films and up to 55% of that on the upper deck.
With the proposed conductors the peak is 83.37 °C or less before
a 0.50 K ripple allowance. [Changing the heat distribution](PROCESS.md#local-heating),
supply, activity, via conduction, inlet or flow through the
cooler can invalidate this limit. The eight stacks alone draw
about 813 W at this stress with losses. The card estimate omits
the cooler, regulators, board and power bill.

## Reproduce

Use the unmodified Lamport 0.5.0 engine and the patch on
[c112a83](https://github.com/inferphysics/lamport/tree/c112a835392263efe0db414c83fc69b8c7a0e747).
The score is a CPU simulation, using Python 3.11.16 on Linux
and the release extension. Start at the repository root.

~~~sh
uv sync --locked --python 3.11 --no-install-project
uv sync --python 3.11 --frozen --no-build-isolation-package lamport
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/split_rows/machine.yaml --prices silicon/etched-rows.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute fp8 --mode engine --jobs 1 --vary level.card.devices=1,2,4,8 \
  --vary peak.fp8=81.92e12,90.112e12,98.304e12,106.496e12,114.688e12,122.88e12,131.072e12,139.264e12 \
  -o experiments/split_rows/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/split_rows/sizing.json silicon/etched-rows.yaml
uv run --no-sync python experiments/split_rows/replay.py
uv run --no-sync python experiments/split_rows/singulation.py
uv run --no-sync python experiments/split_rows/bonds.py
uv run --no-sync python experiments/split_rows/layout.py
uv run --no-sync python experiments/split_rows/square.py
uv run --no-sync python experiments/split_rows/coupling.py
uv run --no-sync python experiments/split_rows/spreading.py
uv run --no-sync python experiments/split_rows/rails.py
uv run --no-sync python experiments/split_rows/columns/bus.py
uv run --no-sync python experiments/split_rows/columns/schedule.py
uv run --no-sync python experiments/split_rows/drain.py
uv run --no-sync python experiments/split_rows/distribution.py
uv run --no-sync python experiments/split_rows/normalize.py
uv run --no-sync python experiments/split_rows/screen/paired/budget.py
uv run --no-sync python experiments/split_rows/screen/paired/coverage.py
uv run --no-sync python experiments/split_rows/dot/attention.py
uv run --no-sync python experiments/split_rows/control/image.py
uv run --no-sync python experiments/split_rows/control/repair.py
uv run --no-sync python experiments/split_rows/control/image.py --panels 15
uv run --no-sync python experiments/split_rows/control/image.py --frequent
uv run --no-sync python experiments/split_rows/control/image.py --panels 15 --frequent
uv run --no-sync python experiments/split_rows/ecc/check.py
uv run --no-sync python experiments/split_rows/screen/screen.py
uv run --no-sync pytest -q tests/python/test_split_rows.py
~~~

The sizer reports 11 evaluated points on the 32-point grid.
At 17 panels the nominal 98.67 W per device excludes all four
card sizes. At 14 panels four devices take 938.38 ms because
they lack local capacity. The stock scorer reports 38 USD
at 9.63 ms and 0 of 36 silicon figures marked assumed. Five
ranges use their midpoints. The source categories include 29
estimates. The machine header marks the device hypothetical.
The contest counts price-file fields. A sourced estimate can
still be wrong.

See also [columns](columns/README.md), [BIST](screen/README.md#reproduce),
[arithmetic](dot/README.md#reproduction), [error protection](ecc/README.md#reproduce) and
[command hardware](control/README.md#reproduce) for separate
block experiments.

Thanks to #144, #162, #176, #178, #215, #216, #344, #377, #394 and
#414 for the cost and architecture work, #421, #437 and #448 for
density, wiring and packing, #440 for finite queues, #442 for
comparing card layouts and #454 for pipelined attention, conversion
and accumulator accounting. The opposite ring streams, BoW reference,
3 mm edge source, full test program and test workload follow #460.
Credit to @Neutize in #460 for the two vector groups and
normalization budget. Earlier #455 revisions developed the FP8
panels, 16 lower-rate ports, rotating tests, redundant contacts
and aligned singulation.
Credit to @sdwous in [#474](https://github.com/inferphysics/lamport/pull/474)
for the SF7 price proxy, wafer comparison, 12.5 µm midpoint and the
all-active test comparison. Their 8b05b3e revision prompted the
comparison with a rectangle and a smaller SRAM traffic budget.
Use [7aa8149](https://github.com/sdwous/lamport/tree/7aa8149b28e601581dceb0380bcad8b6a73ad1b1/experiments/sf7_split_rows)
for the earlier comparison. Credit @Neutize in
[32e932c](https://github.com/Neutize/lamport/tree/32e932cd28c132769d28dd25a586abf190f54209/experiments/parallel_ring/striped)
for the 1,252 whole-unit conversion and for interleaving taps
across pairs to detect 64-tap bursts. Here the pair and beat
permutations operate on physical groups, including repaired
paths, with a different code and a 512-position correction bound. The current design also uses
the whole-unit conversion and follows [463e7db](https://github.com/Neutize/lamport/tree/463e7db29903ef5e77351d48f384916234e84ed6/experiments/parallel_ring/striped)
on using eleven columns with taller arrays and running logic
tests during memory work. The deck count, row packing, capacitor,
peripheral circuit, repair and test schedule are different here.
The [07b6115 comparison](https://github.com/sdwous/lamport/tree/07b6115f32abbb893ce53727b810336612e3963c/experiments/sf7_split_rows)
uses the latest one-wafer version of #474 at the time of testing.

Credit to @yonabeya in [#505](https://github.com/inferphysics/lamport/pull/505)
for the four-plane depth, 1,456 rows, shared address signals,
rotated panels and roadmap comparison. Earlier revisions here used
a square grid with the periphery underneath, a shared trunk,
overlapping result drains, selective tests and two vertical
bitline wafers. The previous entry here introduced the two sequential
decks sharing the sense circuits. This version keeps those
circuits on the memory wafer.
