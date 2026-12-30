# Seven memory planes and a narrower FP8 datapath

[Prices](../../silicon/etched-rows.yaml) · [Machine](machine.yaml) · [Sizing grid](sizing.json) · [Schedule](replay.py) · [Process](PROCESS.md) · [Tests](../../tests/python/test_split_rows.py)

**$155.63 per card at 9.627486 ms/token** in the stock Lamport
sizer. A separate schedule with finite queues takes **9.967745 ms**.
The workload is Llama 3.1 70B with 32 concurrent requests at
4,096 positions, FP8 weights, KV and compute. TP8 puts one KV head
on each stack. Both the engine and the schedule fit the full model
and cache on the accelerator.

The [prior five-plane layout](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md) costs $165.53. Here
the wafer set costs 32.6% more but provides 39.4% more sites.
There are two changes on the logic side. Smaller routed arithmetic
blocks free about 2.06 mm² per stack. Moving the second attention
read by 64 ns halves the peak FIFO read rate, which saves power.
That allows more memory planes over a smaller die. The price also
depends on narrower links, shared control and a better thermal
path. This is a design study. There is no fabrication quote.

| USD per card | Seven planes | Prior five | [#474 at a0abbaff](https://github.com/sdwous/lamport/blob/a0abbaff51e5c2f4c405992fc610ed71b7c1be41/experiments/sf7_split_rows/README.md) |
| --- | ---: | ---: | ---: |
| Before test | 152.26 | 161.80 | 158.76 |
| All ports at once | 154.66 | 164.55 | **161.43** |
| Eight ports, rotating masks | **155.63** | **165.53** | 162.40 |
| Four ports | 157.67 | 167.58 | 164.45 |
| Full serial allowance | 169.65 | 179.49 | 176.09 |
| Independent DRAM yield per plane, submitted test widths | 197.61 | 198.34 | 193.15 |

The [eight-port program](screen/README.md) keeps both passes and
can exercise an idle neighbor. The all-active estimate saves
$0.98 but loses that check. No shipped defect rate is inferred.
On the stock yield model, the $5.80 advantage over #474 disappears
below **97.69% yield per join** or with about $5.80 in additional
cooling expense per card. The independent loss calculation also
reverses the comparison. [Process limits](PROCESS.md) give the
equations, wafer map and sensitivities.

## Schedule

Use 14 panels of 32 × 64 FP8 lanes per stack. Two operations per
multiply-add at 2 GHz give 114.688 TFLOP/s per stack. The grid
includes slower and faster devices.

| Panels | Engine ms | Explicit schedule ms | Nominal W per stack | USD per card |
| ---: | ---: | ---: | ---: | ---: |
| 13 | 10.208251 | 10.650222 | 98.34 | 155.63 |
| 14 | 9.627486 | 9.967745 | 102.76 | 155.63 |
| 15 | 9.209538 | 9.757093 | 107.19 | 159.32 |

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
A 4.5 MiB scratchpad yields 1,094 whole usable pages after reserving
5%. The peaks for dense, attention and vocabulary are 976, 846
and 904 pages, including 384 for a circular input queue and 32
for the two command banks.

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
ring. Use three simultaneous bidirectional
[BoW Turbo slices](https://146a55aca6f00848c565-a7635525d40ac1c70300198708936b4e.ssl.cf1.rackcdn.com/images/19c496c4b550cc30f4bed90fe2f7163ecd8dae0e.pdf#page=6) per neighbor. Each offers
16 × 16 Gb/s per direction. At 90% payload that gives 86.4 GB/s
each way on each side. Use 172.8 GB/s per direction in total.
Split a 64 KiB chunk between the two sides. The fourteen rounds
of one reduction and gather, with 96 ns of drain, take

~~~text
14 × (75 + ceil(32768 / 86.4)) + 96 = 6,466 ns.
~~~

The 75 ns hop is an engineering target. Allow 5 ns for the
[PHY without FEC](https://www.opencompute.org/documents/bunch-of-wires-phy-specification-pdf/#page=6),
32 ns for two steering pipelines, 32 ns for streamed reduction
and retiming and 6 ns of control margin. This assumes static
routing without dispatch between chunks. The 16-stage paths
have no full-chip extraction.

A 33 × 33 grid at 130 µm pitch fits inside 4,340 µm. The
[placement test](../../tests/python/test_split_rows.py) puts
three 9 × 3 slices along each peer edge plus a 4 × 3 auxiliary
block behind them. The seventh slice and its auxiliary pads
use a perpendicular edge for the 12 GB/s host path. This needs
225 distinct sites and 145 signal positions, billed at 0.02 mm²
each. At 1 mm gaps, a two-by-four array spans 20.552 × 9.776 mm.
The 4× substrate area proxy gives 616.145 mm², enough for a
30 × 20 mm envelope with room at the ends to turn the ring.
Actual escape routing, power delivery and return paths remain open.

### Timing limits

Keep the larger of the engine floor and the scheduled body for
each layer, and do the same for synchronization. The first exchange
is inside the event trace. Subtract it from the body before adding
both exchanges. Keep the CPU and per-layer overheads from Lamport.
At the selected point, the worst body takes 95,920 ns. The producer
waits 1,113,440 ns for space across 80 layers, partly concurrent
with useful work. The final head has 18 gathers. Each includes
seven rounds and its own drain.

| Added to engine time | µs per step |
| --- | ---: |
| Layer body above the 93,065.58 ns floor | 228.354 |
| Exchanges above the 12,719.26 ns engine total per layer | 17.019 |
| Command startup and distribution, 81 × 27 ns | 2.187 |
| KV append | 26.240 |
| Input embedding, exchange, scale reads and final norm | 13.034 |
| Logit gathers | 53.425 |
| **Total increment** | **340.259** |

Only **32.255 µs** remain below 10 ms. The controls below vary
one input at a time. The engine alone can miss these limits.

| Schedule | ms |
| --- | ---: |
| Selected | 9.967745 |
| Read-modify-write append | 9.988865 |
| 85 ns hop | 9.991545 |
| 90 ns hop | 10.003445 |
| 100 ns hop | 10.027245 |
| 194 ns attention tick | 9.989345 |
| 196 ns attention tick | 10.010945 |
| Two slices per neighbor | 10.414583 |
| Separate refresh | 10.559745 |
| 36 ns bursts | 10.245641 |
| 95% active issue | 10.286705 |

## Memory footprint

Use sixteen 1,085 µm square ports in a 4 × 4 grid. The 24 µm
rim gives 4.388 mm overall. Fit 8 × 5 banks above a 22 µm strip
and 8 × 3 below. The bank is 135.625 × 132.875 µm, or
18,021.17 µm². Apply the [earlier density estimate](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#fitting-the-memory)
of 0.59 Gb/mm² with binary gigabits. Use the [83% fraction](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis)
for banks including local peripherals. A bank needs
832 × 2,048 × 8 × 0.83 × 10⁶ / (0.59 × 2³⁰) = 17,859.51 µm².
The resulting 0.91% margin is sensitive to subarray granularity.
The minimum effective density is 0.58471 Gb/mm².

| Geometry change | Side, mm | USD |
| --- | ---: | ---: |
| Bank area limit only | 4.372 | 154.49 |
| Selected geometry | 4.388 | 155.63 |
| Bank fraction 86% | 4.444 | 159.84 |
| 4 µm electrical pitch | 4.480 | 162.60 |
| 16 × 1.30 / 37.47 Gb/mm² | 4.500 | 164.13 |

Only the chosen point has both the memory and logic floorplan
calculations. Other rows change the cost equation.

### Two paths per signal

Each port has 1,024 data and seven sets of 32 control nets.
At 2 µm pitch a 542 × 11 site strip contains 312 repeating
`APBGCPDAGBPCGD` tiles in nine rows of at most 35 tiles.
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
| Landing strips on logic | 0.381920 |
| Non-core allowance | 1.721574 |
| Scratch | 1.292894 |
| Peer and host links | 2.900000 |
| [Test logic](screen/README.md) | 0.050000 |
| **Total / available** | **18.700751 / 18.835600** |

The rim adds 0.418944 mm². The total is 19.119695 mm² on a
19.254544 mm² site. Each 1,050.624 × 546.48 µm panel fits over
five rows of banks in one port. The remaining 0.134849 mm² is
less than one percent of the active region. There is no full-chip
place and route.

1. Apply the non-core fraction of [ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=10)
   to the active area. Sixteen cores of 45.43 mm² occupy 726.88
   of 800 mm². Retaining the prior fixed 4.57 mm² allowance
   instead raises this card to **$179.13**.
2. Each of two control domains issues to two groups of four
   ports. Each port retains its data path. Restoring four full
   controller budgets adds 0.625 mm² and raises cost to $159.94.
3. Use one [setup processor](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#logic-and-power) per
   half. Restoring two more costs $158.54 in total. Restoring
   both pairs raises the price to $163.87.

Those are square area bounds with the original active components
held fixed. Whole-chip timing, density, network routing and actual
support circuitry remain to be verified.

## Thermal limits

Fixed power includes 7.7365 W for steering and registers, 5.10 W
for [idle and ancillary work](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#peak-estimate-and-cooling)
and 1.2641 W for duplicate paths. Round the sum up to 14.11 W.
The fast-library switching estimate gives 0.531 pJ/FLOP before
rounding. Count transmit and receive on all seven slices.
Use per-stack power and a one-dimensional thermal resistance.

~~~text
W = 14.11 + 114.688 × 0.54 + 8 × (1.6 × 0.77 + 8.192 × 0.219 + 0.1848 × 1.70)
  = 102.763184 W
T = 17 + 10 + W × (3.60 + 0.20 + 7 × 0.82 + 80/130) / 19.254544
~~~

Use an 85 °C limit, 17 °C water at the plate and 10 K local
allowance. The cap is 109.96 W rounded down. At 2.048 TB/s and
0.88 pJ/bit for memory, power becomes 107.325104 W. The
[cooler and Cu fill targets](PROCESS.md#cooler) are aggressive.

| Condition | Nominal °C | Raw memory °C |
| --- | ---: | ---: |
| Selected | 81.20 | 83.61 |
| 18 °C inlet | 82.20 | 84.61 |
| 25 °C inlet | 89.20 | 91.61 |
| 4.0 mm² K/W cooler including joint | 82.27 | 84.72 |
| 100 µm silicon | 82.02 | 84.46 |
| 0.90 mm² K/W per interface | 84.19 | 86.73 |
| 1.20 mm² K/W per interface | 95.40 | 98.43 |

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
uv run --no-sync python experiments/split_rows/dot/attention.py
uv run --no-sync python experiments/split_rows/control/image.py
uv run --no-sync pytest -q tests/python/test_split_rows.py
~~~

The sizer planned 11 of 32 combinations. One device is pruned,
two and four lack local capacity. The stock scorer reports 156 USD
at 9.63 ms and 0 of 36 silicon figures marked assumed. Four
ranges use their midpoints. The source categories include 27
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
all-active test comparison. This update changes the panel
layout, schedule, row addressing, control implementation,
thermal path and process model.
