# Four memory planes with checked transfers and shared controls

[Prices](../../silicon/etched-rows.yaml) · [Machine](machine.yaml) · [Sizing](sizing.json) · [Schedule](replay.py) · [Memory](ARRAY.md) · [Process](PROCESS.md) · [Tests](../../tests/python/test_split_rows.py)

**$101.53 per card and 9.627486 ms/token** in the unmodified
Lamport engine. A separate [event replay](replay.py) with
finite queues takes **9.906794 ms**. The workload is Llama 3.1
70B, 32 requests at 4,096 positions, FP8 weights, KV and compute.
Eight identical stacks each hold one KV head. All weights and KV
fit on the card. This is a design study for challenge 8.

The [previous revision](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows)
cost $128.84. Go from six memory wafers to four, increase the
row count from 976 to 1,456 and put the drivers and sensing
circuits under the array. Shared command wires narrow the
contact strips. More sites fit per wafer, 3,921 versus 3,607.
The [field map](PROCESS.md#field-and-cut-checks) fits 3,932.
Keep error correction, row and column spares and the 5% service
reserve. Pay $7,190.40 per memory wafer instead of $5,992,
and add $1,716 per wafer set for vias and redistribution.

**The biggest risk is achieving 24 nm spacing in both directions.**
The design extrapolates from a [vertical-channel roadmap](https://www.tel.com/ir/library/investors-guide/hq95qj0000000734-att/InvestorsGuide_E20261109_rev02.pdf#page=65)
and [a single-wafer demonstration](https://doi.org/10.1109/IEDM45741.2023.10413772).
At **25 nm** the [estimate](ARRAY.md#how-sensitive-is-the-area)
rises to **$110.12**, above the $109.34 comparison. The
[charge model](ARRAY.md#cell-charge-and-row-time) leaves
3.11 mV at twice the reference offset with the proposed
bitline load. One extra fF makes that margin negative. A
separate peripheral wafer per plane would push this design
to $169.93 before correcting for added heat or device losses.

| Scenario | USD per card |
| --- | ---: |
| Before test | 98.38 |
| All 16 ports together | 100.66 |
| Selected bank and port masks, 80 ns internal reads | **101.53** |
| Same screen with 100 ns internal reads | 101.71 |
| Same screen reopening every page | 103.20 |
| Selected with doubled wiring charges | 105.37 |
| Selected with independent DRAM yield per plane | 116.25 |
| Selected with 95% yield per join | 121.49 |

The [matched comparisons](PROCESS.md#common-inputs) separate
geometry from process prices, yield and test time for the four
planes here and in [#505](https://github.com/inferphysics/lamport/pull/505)
and [#474](https://github.com/inferphysics/lamport/pull/474).
For the same rates and test policy their areas would give
$119.08 and $115.81. Their own estimates were $112.62 and
$109.34 respectively at the linked snapshots. No additional
yield from repair enters this score.

The [selected test](screen/paired/README.md) separates pairs
of ports and bank pairs across a sequence of masks. This can
reveal faults triggered when a neighbor is idle. Among
150,798,336 synthetic two-cell cases, the earlier rotating
test misses 40,412,704. With the new order but all banks open
2,703,360 escape. With the bank enables none of these cases
escape. The program includes two [32 ms holds](screen/README.md#holding-both-values)
and separate [1 GHz tests](screen/README.md#service-rate-burst)
of service data and its checks. Reject on any alarm. The case
counts cannot predict field failure rates.

## Schedule

Each 32 × 64 FP8 panel supplies 8.192 TFLOP/s at 2 GHz. The
32-point grid picks 14 panels (114.688 TFLOP/s per stack). The
next grid point fits inside the memory footprint at the same
price. The search visits the lower peak first. Both schedules
have [command traces](control/README.md) and queue checks.

| Panels | Engine ms | Explicit schedule ms | Nominal W/stack | USD/card |
| ---: | ---: | ---: | ---: | ---: |
| 13 | 10.208251 | 10.430614 | 93.43 | 101.53 |
| 14 | 9.627486 | 9.906794 | 97.85 | 101.53 |
| 15 | 9.211138 | 9.772142 | 102.28 | 101.53 |

Fifteen panels cost an extra 4.42 W and 0.574 mm² of spare
logic area per stack. The [stress check](#thermal-limits)
favors 14. Sixteen panels require a larger die and cost
$105.04. Seventeen exceed the 109 W cap in the engine.

### Row order and space

Each memory wafer supplies 16 ports × 64 banks × 1,456 rows ×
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
**every** stack would raise the estimate to **$104.69**, before
diagnosis, provisioning or any change in yield.

Each port has 1,024 data and 12 check wires at 1 Gb/s each,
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
# Use banks pair and pair + 32.
~~~

A layer advances 135 groups. The [controller](control/README.md)
adds each starting phase within an eight-group row. It refreshes
37 groups at each of two barriers per layer. Two steps visit
11,840 groups, covering 11,648 distinct groups with 192 repeats
in under 20 ms. A [second command image](control/README.md#refresh-interval)
refreshes 49 groups per barrier. Worst gaps fall to 15.56 and
15.62 ms rounded up, with no extra cycles here. Prefill, idle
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
operations per element the 14-panel schedule takes 10.208714 ms.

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
the producer waits 828,160 ns for queue space, overlapping other
work. With 15 panels the figures are 93,502 and 746,880 ns.
Each vocabulary gather includes seven rounds and its own drain,
rounded up to an even clock. There are 18 or 17 gathers.

| Added to engine time in µs per step | 14 panels | 15 panels |
| --- | ---: | ---: |
| Body above the engine floor per layer, 93,065.58 or 87,948.48 ns | 161.954 | 444.282 |
| Exchanges above the 12,719.26 ns engine total per layer | 17.019 | 17.019 |
| Command startup and distribution, 81 × 27 ns | 2.187 | 2.187 |
| KV append, two writes per layer | 30.720 | 30.720 |
| Embedding, input exchange, scale reads and final norm | 13.986 | 13.986 |
| Logit gathers | 53.442 | 52.810 |
| **Increment** | **279.308** | **561.004** |
| **Time left under 10 ms** | **93.206** | **227.858** |

Allow 16 ns of distribution plus eight clocks of check processing
on every incoming beat. The [address selector](ecc/README.md)
runs two clocks ahead of the check input. On writes start it
from the known destination and charge eight clocks of encoding
per stripe. A first write fills unused KV positions with zeros.
The read-modify-write (RMW) case reads the old stripe first.
No replay or recovery after an error is hidden in these times.

| Schedule, ms | 14 panels | 15 panels |
| --- | ---: | ---: |
| Selected assumptions | 9.906794 | 9.772142 |
| RMW append | 9.934954 | 9.800302 |
| 100 ns hop | 9.966278 | 9.831450 |
| 150 ns hop | 10.085278 | 9.950100 |
| 200 ns hop | 10.204278 | 10.068750 |
| 132 ns row opening | 9.962882 | 9.855110 |
| 132 ns and frequent refresh | 10.004482 | 9.896710 |
| 34 ns burst | 10.048462 | 9.982930 |
| 1.90 GHz | 10.142206 | 9.879925 |

Change one parameter at a time on 14 panels. A 138 ns row
opening passes but 139 ns misses. So do a 115 ns hop, 33 ns
per burst or a 201 ns attention tick. A 132 ns opening, 100 ns
hop and RMW together take 10.052446 ms at 14 panels and
9.944498 ms at 15. Both would miss with a 34 ns burst too.
These are schedule sensitivities. The hardware programs
cover the first row with both refresh settings. Slower
packets and changes of arrival parity would need new
programs and bank checks.

## Memory footprint

Place sixteen 852 × 1,200 µm ports in a 4 × 4 grid. Add a
24 µm rim for a 3.456 × 4.848 mm die. Each port includes an
18 × 1,200 µm electrical strip. The remaining 834 × 1,200 µm
holds 32 columns and 65 rows of mats. Paired ends and a four-mat
activation stride let sixteen bank pairs share sense amplifiers.
See [array](ARRAY.md) for spares and geometry. [layout.py](layout.py)
checks both ends, all concurrently used strips, burst spacing,
FIFO timing and external pads.

Map sixteen neighboring bitlines onto distinct transfers. Each
transfer has 1,024 payload bits and twelve checks, enough for
single-error correction and double-error detection (SECDED).
Use the intended page and beat when checking data. [The proof](ecc/check.py)
also covers substitutions of an intact page at its original beat
order, and exchanges of two beats on the same page. Single-beat
address aliases, multi-bit faults, controller failures and
uncorrectable words are treated in [the protection study](ecc/README.md).

### Two paths per signal

Each port has 1,036 data and check nets, 31 command wires
and five clock and control wires. The [command trunk](control/quadrant_test.v)
passes plane and row selections through the stack. Only
the selected plane drives read data. Separate selects and
bank enables still need local decoding.

In an 18 × 1,200 µm strip at 2 µm pitch, place 268 repeating
`APBGCPDAGBPCGD` tiles in seven columns of at most 39. A tile
has two contacts for each of four signals plus three supply and
three ground contacts. Each interface uses 34,304 signal, 12,864
supply and 12,864 ground sites. Tie each pair at every level.
[Enumerating opens](bonds.py) leaves 81 of 256 masks connected
for one net, versus 31 when tied only at the ends. The masks
are unweighted. No yield credit is taken.

The [extra-path estimate](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#two-paths-per-signal)
is 4 × (3 + 0.08) + 5 × 14 × 0.2 = 26.32 fF per net. At 1.2 V
and 1 GHz, a full charge every clock adds 0.650075 W across
17,152 nets. This does not bound shorts or establish signal
integrity. At four times the capacitance that cost is 2.60 W.

## Logic area

| Block | Active mm² per stack |
| --- | ---: |
| Fourteen [arithmetic panels](dot/README.md) | 8.038030 |
| [Operand delivery](dot/README.md#operand-delivery), provisioned for 15 | 0.394833 |
| Two controller budgets and sixteen data paths | 0.875000 |
| [Issue, row substitution and four group counters](control/README.md) | 0.007575 |
| [Sixteen codecs and selectors](ecc/README.md) | 0.228114 |
| Two supervisors | 0.460000 |
| Command distribution | 0.040000 |
| Vector units, 1.25 + 0.67 | 1.920000 |
| Landing strips on logic | 0.345600 |
| Non-core allowance | 1.495158 |
| Scratch | 1.077412 |
| Peer and host links | 0.840000 |
| [Test logic including selective masks](screen/paired/README.md) | 0.060000 |
| **Total / available active area** | **15.781722 / 16.358400** |

Add a 0.396288 mm² rim. The total before the memory floor is
16.178010 mm². Rotate each panel to fit its 558.36 × 1,050.624 µm
outline with up to four rows of alignment blocks within an
834 × 1,200 µm region. Fifteen panels use 16.355867 mm² of
active area, leaving just **0.002533 mm²**. The selected
fourteen leave 0.576678 mm². Distribution, vector placement,
routing and cross-block timing still need a full layout.
Use the [area controls](replay.py) starting with 14 panels.
Grow the active area as needed at fixed aspect ratio and add
a new rim.

* Sixteen [ATLAS cores, Table 3](https://arxiv.org/pdf/2604.08044#page=10)
  occupy 16 × 45.43 of 800 mm². Apply the remaining fraction to
  active area. Restoring the older 4.57 mm² fixed non-core
  allowance adds 3.074842 mm² and raises the price to $117.32.
* Two control domains each drive two four-port groups. Every
  port keeps a data path. Budget sixteen registers and four
  steering equivalents on each of 16 × 1,036 wires at 0.2916 µm²
  and 40% utilization. Round up to 0.25 mm². Restoring four
  controller budgets adds 0.625 mm² and gives $101.82. Sixteen
  whole controller budgets add 4.375 mm² and give $125.71.
* Allow one [setup processor](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#logic-and-power)
  per half. Two more would fit. Returning to the [larger link
  blocks](ARRAY.md#external-connections) adds 1.26 mm² and
  raises the price to $105.88.

## Thermal limits

Use 4.58 W for idle and ancillary work, 4.444335 W for registers,
1.027139 W for rotation and alignment, 0.650075 W for duplicate
paths and 0.216269 W for extra check bits. The [codec](ecc/README.md)
and page selectors cost 0.623096 W, row substitution 0.001026 W
and service monitors 0.004437 W. Keep the previous 12.13 W
allowance, leaving 0.584 W above these estimates. Use the
[price file](../../silicon/etched-rows.yaml) for sources and
the [row energy study](ARRAY.md#row-energy) for the 1.28×
memory energy factor and overheads.

~~~text
W = 12.13 + 114.688 × 0.54 + 8 × (1.6 × 0.9856 + 8.192 × 0.143 + 0.1848 × 1.22)
  = 97.852496 W
~~~

**The submitted cap is 109 W of internal loads.** The
[current and temperature checks](ARRAY.md#current-and-temperature-limits)
include delivery losses on top of those loads. At 14 panels
and the nominal load the coupled model reaches 75.72 °C.
With full bandwidth, the high row charge, more frequent
refresh and local SRAM the load rises to 107.03 W. Even
putting all heat on logic gives 82.19 °C at the assumed
17 °C coolant temperature. At 25 °C that case exceeds 85 °C.
The [cooler and bond requirements](PROCESS.md#cooler) need
verification. At 15 panels the stressed 111.61 W internal
load already exceeds the cap. Neither the DC model nor the
steady temperature test covers transients or yield.

## Reproduce

Use the unmodified Lamport 0.5.0 engine and the patch on
[6cfd077](https://github.com/inferphysics/lamport/tree/6cfd0770dfc9e1bd0dffc0bd10cce108084fd3c5).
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
uv run --no-sync python experiments/split_rows/spreading.py
uv run --no-sync python experiments/split_rows/rails.py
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

The sizer evaluated 11 of 32 combinations, including four power
exclusions. One device is pruned, two and four lack local
capacity at this per-stack size. The stock scorer reports 102 USD
at 9.63 ms and 0 of 36 silicon figures marked assumed. Four
ranges use their midpoints. The source categories include 29
estimates. A sourced estimate can still be wrong.

See also [BIST](screen/README.md#reproduce),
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

Credit to @yonabeya in [#505](https://github.com/inferphysics/lamport/pull/505)
for the four-plane depth, 1,456 rows, shared address signals,
rotated panels and roadmap comparison. This revision uses a
square cell with circuits underneath, a shared trunk, a
different via and power network, overlapping result drains
and a selective screen. It retains the checked transfers,
retirement, interleaved memory, finite queues and streamed
normalization developed in earlier #455 revisions.
