# Seven memory planes with paired edge mats

[Prices](../../silicon/etched-rows.yaml) · [Machine](machine.yaml) · [Sizing grid](sizing.json) · [Schedule](replay.py) · [Memory layout](ARRAY.md) · [Process](PROCESS.md) · [Tests](../../tests/python/test_split_rows.py)

**$147.29 per card at 9.627486 ms/token** in the stock Lamport
engine. The separate finite-queue schedule takes **9.969682 ms**.
The workload is Llama 3.1 70B with 32 concurrent requests at
4,096 positions, FP8 weights, KV and compute. TP8 puts one KV head
on each stack. Both schedules fit the full model and KV on the card.

The [previous version](https://github.com/strongkeep-debug/lamport/blob/61be8811d6608088028532d4e647d96c4028cea3/experiments/split_rows/README.md) used the same
seven wafers, 16 ports, 832 rows, wafer prices, yields and rotating
test. This revision sizes a port from the cells up. Two half-used
edge mats open together. Spacing active rows four mats apart
allows the rows to share the strips that sense stored bits.
The port is narrower in one dimension and wider in the other.
Smaller link and scratch budgets let the logic fit underneath.
The gross count rises from 3,404 to 3,591 sites per wafer set.

The main risk is density. The new [memory estimate](ARRAY.md)
has 0.28% spare area. Keeping the old density calculation and
growing the rectangle gives **$154.12**, above the **$153.20**
from [#474 at 8b05b3e](https://github.com/sdwous/lamport/blob/8b05b3e434afe819e4ac1a5bfdd100085acb7176/experiments/sf7_split_rows/README.md).
That entry retains the earlier density estimate, shortens the
bank and activates all ports in test. This is a design comparison.
There is no supplier quote or measured full-chip timing.

| USD per card | Paired ends | Previous #455 | #474 |
| --- | ---: | ---: | ---: |
| Before test | 144.10 | 152.26 | 150.89 |
| All ports at once | 146.31 | 154.66 | **153.20** |
| Eight ports, rotating masks | **147.29** | **155.63** | 154.26 |
| Four ports | 149.24 | 157.67 | 156.21 |
| Full serial allowance | 160.57 | 169.65 | 168.09 |
| Independent DRAM loss per plane, submitted test widths | 186.15 | 197.61 | 194.36 |

The [eight-port program](screen/README.md) keeps two passes
and exercises idle neighbors. The all-active estimate saves
$0.97 but loses that check. No shipped defect rate is inferred.
At common rates the comparison holds down to 95% yield per bond.
About $5.91 in extra cooling or other costs per card would erase
the advantage. [Process limits](PROCESS.md) gives the wafer map,
test budgets, price and yield sensitivities.

## Schedule

Use 14 panels of 32 × 64 FP8 lanes per stack. Two operations per
multiply-add at 2 GHz give 114.688 TFLOP/s per stack. The grid
includes slower and faster devices.

| Panels | Engine ms | Explicit schedule ms | Nominal W per stack | USD per card |
| ---: | ---: | ---: | ---: | ---: |
| 13 | 10.208251 | 10.652702 | 92.52 | 147.29 |
| 14 | 9.627486 | 9.969682 | 96.94 | 147.29 |
| 15 | 9.209538 | 9.758870 | 101.37 | 150.85 |

Thirteen panels leave the price unchanged because the memory
sets the area. Fifteen require a different layout and exceed the
selected power ceiling under the raw memory stress. Sixteen and
seventeen exceed the cap at nominal bandwidth.

### Row order and space

Each memory wafer contains 16 ports × 64 banks × 832 rows ×
2,048 bytes = 1,744,830,464 bytes per site. Seven planes provide
12,213,813,248 bytes. The engine places 11,504,713,728 bytes
per stack on memory with zero host allocation. The independent
[page ledger](../../tests/python/test_split_rows.py) includes
alignment, metadata, a separate input table and append space.
It needs 2,829,088 pages of 4 KiB. Reserve 5% of the 2,981,888
physical pages for repair, leaving 2,832,793. Only 3,705 remain.
At 830 rows the ledger would fail. Use 832 for a multiple of 32.

Each port has a 1,024-bit path at 1 Gb/s per wire, shared by all
seven planes. Together they move 2,048 GB/s raw. A group of
16 pairs needs a 100 ns open plus 16 successive 32 ns bursts.
Each burst transfers one page per port. Allow 1,600 GB/s useful
bandwidth. The page permutation in [replay.py](replay.py) is

~~~py
stripe, port = divmod(page, 16)
band, low = divmod(stripe, 16)
row, pos = divmod(band, 14)
plane = pos % 7
pair = low + 16 * (pos // 7)
# Use banks pair and pair + 32.
~~~

A layer advances 135 groups. The [controller](control/README.md)
handles arbitrary starting phases within each 14-group row. It
refreshes 37 groups in each of two barriers per layer, across all
ports at once. Two steps visit 11,840 groups including 192 repeats.
They cover 11,648 distinct groups in under 20 ms. There is no
prefill traffic in this check. After an interruption the controller
needs a separate refresh path.

### Sharing the read path

Use the [earlier dense order](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#dense-products)
and [scratch allocations](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#local-storage-and-traffic).
A 4.25 MiB scratchpad yields 1,033 whole usable pages after reserving
5%. The peaks for dense, attention and vocabulary are 976, 846
and 904 pages, including 384 for a circular input queue and 32
for the two command banks. The [cycle check](ARRAY.md#queue-banks)
assigns fills and reads to opposite single-port banks.

Reserve 2,048 B/ns for incoming writes, 2,048 for FIFO reads
and 4,096 for local transfers, totalling **8,192 GB/s**. Fourteen
dense panels need up to 1,792 B/ns of FIFO reads. For attention,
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
| Rescale, merge and update statistics | 640 | 176 |

Use four panels for each product and separate vector units for
score and merge. The merge ends by 816 ns. The next packet from
the same group may start its QK at 768 ns because it needs no
earlier softmax state until its score stage at 960 ns. The two
probability buffers alternate. The read of one buffer finishes
by 512 ns, before reuse at 576 ns. Two QK and two PV result
buffers cover the staggered drains. Local traffic peaks at
3,792 B/ns including instruction reads. The [tests](../../tests/python/test_split_rows.py)
check every cached packet time and FIFO slot, the four-stage
dependencies and the finite arithmetic. Charge 135 ticks plus
a final 64 ns shift and 193 ns for normalization and output.

These timings require a pipelined score unit at 480 GOP/s
and a 240 GOP/s merge path. They also depend on the earlier
banked SRAM and local bandwidth estimates. Only the dot product,
command issue and test blocks have RTL studies.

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
At the selected point, the worst body takes 95,944 ns. The producer
waits 1,098,240 ns for space across 80 layers, partly concurrent
with useful work. The final head has 18 gathers. Each includes
seven rounds and its own drain, rounded up to an even clock.

| Added to engine time | µs per step |
| --- | ---: |
| Layer body above the 93,065.58 ns floor | 230.274 |
| Exchanges above the 12,719.26 ns engine total per layer | 17.019 |
| Command startup and distribution, 81 × 27 ns | 2.187 |
| KV append | 26.240 |
| Input embedding, exchange, scale reads and final norm | 13.034 |
| Logit gathers | 53.442 |
| **Total increment** | **342.196** |

Only **30.318 µs** remain below 10 ms. The controls below vary
one input at a time. The engine alone can miss these limits.

| Schedule | ms |
| --- | ---: |
| Selected | 9.969682 |
| Read-modify-write append | 9.990802 |
| 85 ns hop | 9.993482 |
| 90 ns hop | 10.005366 |
| 100 ns hop | 10.029166 |
| 194 ns attention tick | 9.991282 |
| 196 ns attention tick | 10.012882 |
| Two slices per neighbor | 10.416520 |
| Separate refresh | 10.561682 |
| 36 ns bursts | 10.247578 |
| 95% active issue | 10.289042 |

## Memory footprint

Place sixteen 1,200 × 930 µm ports in a 4 × 4 grid. Add a
24 µm rim to make a 4.848 × 3.768 mm die. Each port includes a
24 × 930 µm vertical connection strip. The remaining 1,176 × 930 µm
holds 64 columns and 65 rows of mats. A mat is a small rectangular
array of cells with local sensing and selection. See the
[geometry calculation](ARRAY.md) for spare lines, edge utilization,
yield risks and alternatives. [layout.py](layout.py) checks the
address permutation, shared sensing, port timing and external pads.
Using a 2.5% larger cell raises the area-based cost to $150.63.
At 5% larger it is $154.44.

### Two paths per signal

Each port has 1,024 data and seven sets of 32 control nets.
At 2 µm pitch a 465 × 12 site strip contains 312 repeating
`APBGCPDAGBPCGD` tiles in ten columns of at most 32 tiles.
Each tile carries two contacts per signal, three supply and
three ground contacts. Per interface that gives 39,936 signal,
14,976 power and 14,976 ground sites. Join each pair at every
level. [Enumerating contact opens](bonds.py) leaves 2,187 of
16,384 masks connected, versus 255 with only the ends tied.
No additional yield credit is taken.

The [extra-path estimate](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#two-paths-per-signal)
is 7 × (3 + 0.08) + 8 × 14 × 0.2 = 43.96 fF per net. At 1.2 V
and 1 GHz, a full charge every clock adds 1.264 W to the
19,968 nets. Electrical load, common failures and crosstalk
need extraction and test.

## Logic area

| Block | Active mm² per stack |
| --- | ---: |
| Fourteen [arithmetic panels](dot/README.md) | 8.038030 |
| Operand alignment | 0.435021 |
| Two controller budgets and sixteen data paths | 0.875000 |
| [Command issue and four group counters](control/README.md) | 0.006313 |
| Two supervisors | 0.460000 |
| Command distribution | 0.040000 |
| Two vector groups | 2.500000 |
| Landing strips on logic | 0.357120 |
| Non-core allowance | 1.632038 |
| Scratch | 1.221067 |
| Peer and host links | 2.100000 |
| [Test logic](screen/README.md) | 0.050000 |
| **Total / available** | **17.714588 / 17.856000** |

The rim adds 0.411264 mm². The total is 18.125852 mm² on an
18.267264 mm² site. Each 1,050.624 × 546.48 µm panel fits
in one 1,176 × 930 µm region. That leaves 0.141412 mm²
overall, under one percent of active area. This is a block
area budget. Routes, usable whitespace, vector placement,
power distribution and full-chip timing are open.

1. Apply the non-core fraction of [ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=10)
   to the active area. Sixteen cores of 45.43 mm² occupy 726.88
   of 800 mm². Restoring the earlier 4.57 mm² allowance adds
   2.938 mm² and raises the area-based price to **$171.38**.
2. Each of two control domains issues to two groups of four
   ports. Each port retains its data path. Restoring four full
   controller budgets adds 0.625 mm² and raises cost to $151.41.
3. Use one [setup processor](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#logic-and-power) per
   half. Restoring two more gives $150.03. Restoring both pairs
   of controllers and processors gives $155.36.

The sensitivities grow the active rectangle at fixed aspect
ratio, keep the other active blocks fixed, then add a new rim.
They do not establish complete floorplans.

## Thermal limits

Fixed power includes 7.7365 W for steering and registers, 4.97 W
for [idle and ancillary work](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#peak-estimate-and-cooling)
and 1.2641 W for duplicate paths. Round the sum up to 13.98 W.
The fast-library switching estimate gives 0.531 pJ/FLOP before
rounding. Count transmit and receive on all 14 slices.
Use per-stack power and a one-dimensional thermal resistance.

~~~text
W = 13.98 + 114.688 × 0.54 + 8 × (1.6 × 0.77 + 8.192 × 0.143 + 0.1848 × 1.22)
  = 96.942816 W
T = 17 + 10 + W × (3.60 + 0.20 + 7 × 0.82 + 80/130) / 18.267264
~~~

Use an 85 °C limit, 17 °C water at the plate and 10 K local
allowance. The cap is 104.32 W rounded down. At 2.048 TB/s and
0.88 pJ/bit for memory, power becomes 101.504736 W. The
[cooler and Cu fill targets](PROCESS.md#cooler) are aggressive.
See [row overhead](ARRAY.md#row-energy) for an additional
0.58–1.93 W averaged over the token.

| Condition | Nominal °C | Raw memory °C |
| --- | ---: | ---: |
| Selected | 80.89 | 83.43 |
| 18 °C inlet | 81.89 | 84.43 |
| 25 °C inlet | 88.89 | 91.43 |
| 4.0 mm² K/W cooler including joint | 81.96 | 84.54 |
| 100 µm silicon | 81.71 | 84.28 |
| 0.90 mm² K/W per interface | 83.87 | 86.54 |
| 1.20 mm² K/W per interface | 95.01 | 98.21 |

## Reproduce

Use the unmodified Lamport 0.5.0 engine and the patch on
[0d25d9a](https://github.com/inferphysics/lamport/tree/0d25d9a).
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
uv run --no-sync python experiments/split_rows/dot/attention.py
uv run --no-sync python experiments/split_rows/control/image.py
uv run --no-sync pytest -q tests/python/test_split_rows.py
~~~

The sizer planned 11 of 32 combinations. One device is pruned,
two and four lack local capacity. The stock scorer reports 147 USD
at 9.63 ms and 0 of 36 silicon figures marked assumed. Four
ranges use their midpoints. The source categories include 28
estimates. A sourced estimate can still be wrong.

See also [BIST](screen/README.md#reproduce),
[arithmetic](dot/README.md#reproduction) and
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
for the SF7 quote, wafer comparison, 12.5 µm midpoint and the
all-active test comparison. Their 8b05b3e revision prompted the
comparison with a rectangle and a smaller SRAM traffic budget.
This version keeps the simultaneous FIFO traffic and the
eight-port test. It changes the mat organization, link and SRAM
estimates, package contacts and the timing of page transfers.
