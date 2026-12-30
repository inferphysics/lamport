# Six memory planes with checked transfers

[Prices](../../silicon/etched-rows.yaml) · [Machine](machine.yaml) · [Sizing](sizing.json) · [Schedule](replay.py) · [Memory](ARRAY.md) · [Process](PROCESS.md) · [Tests](../../tests/python/test_split_rows.py)

**$137.19 per card at 9.627486 ms/token** in the stock Lamport
engine. A separate schedule with finite queues takes **9.972514 ms**.
The workload is Llama 3.1 70B, 32 requests at 4,096 positions, FP8
weights, KV and compute. TP8 keeps one KV head per stack and all
weights and KV on the card.

The [previous version](https://github.com/strongkeep-debug/lamport/blob/5706156a48456f6d888a2c3bcc55b27bc9456d55/experiments/split_rows/README.md)
used seven memory wafers. Deeper banks let one wafer and one
bond go. Gross sites fall from 3,591 to 3,393 as each die grows
by 5.7%. One wafer set costs $49,952, down from $56,944. The
$10.10 saving survives a more expensive [raw test](screen/README.md)
and the addition of [error correction](ecc/README.md) on all 16 ports.

**The main uncertainty is the process change.** This estimate uses
a projected 800 nm² 1d cell with the 10 nm price proxy already
used for 1c. [Micron expects a 2027 ramp](https://s25.q4cdn.com/621799436/files/doc_financials/2027/q1/Q1FY27-Prepared-Remarks.pdf#page=2).
There is no custom wafer quote. A [whole-die comparison](ARRAY.md#how-sensitive-is-the-area)
leaves only 0.27% spare array area. Keeping the 1,000 nm² cell
of the prior proposal and growing this layout gives **$158.68**.
At a 10% premium on 1d wafers and 1% extra loss the new design
costs **$147.98**, above the previous entry. Both the price and
the physical design are conditional.

| USD per card | Six planes | Prior #455 | [#474](https://github.com/sdwous/lamport/blob/8b05b3e434afe819e4ac1a5bfdd100085acb7176/experiments/sf7_split_rows/README.md) |
| --- | ---: | ---: | ---: |
| Before test | 133.84 | 144.10 | 150.89 |
| All 16 ports together | 136.13 | 146.31 | **153.20** |
| Eight ports, rotating masks | **137.19** | **147.29** | 154.26 |
| Four ports | 139.22 | 149.24 | 156.21 |
| Full serial allowance | 148.84 | 160.57 | 168.09 |
| Independent DRAM loss per plane at submitted test widths | 167.32 | 186.15 | 194.36 |

All-active would save $1.06. It misses an injected idle-neighbor
disturbance at equal local addresses. Eight ports per command
let all 120 pairs separate at least once. Only the eight-port
program has a supplied sequencer here. Two [32 ms holds](screen/README.md#holding-both-values)
check both values in all 11,712 addressable groups within the
same tester budget. A [full-rate burst](screen/README.md#service-rate-burst)
also checks one group per plane with normal error correction
on. Every corrected bit raises an alarm during this test.
At 20 MB/s of effective tester traffic per stack the estimate rises to $137.46.
For the test controls,
yield assumptions and sensitivity to wafer prices, see
[Process](PROCESS.md). No shipped defect rate or repair benefit
has been assumed.

## Schedule

Each 32 × 64 FP8 panel supplies 8.192 TFLOP/s at 2 GHz. The
32-point grid picks 14 panels (114.688 TFLOP/s per stack). The
next grid point fits inside the memory footprint at the same
price. The search visits the lower peak first. Both schedules
have [command traces](control/README.md) and queue checks.

| Panels | Engine ms | Explicit schedule ms | Nominal W/stack | USD/card |
| ---: | ---: | ---: | ---: | ---: |
| 13 | 10.208251 | 10.654894 | 93.33 | 137.19 |
| 14 | 9.627486 | 9.972514 | 97.75 | 137.19 |
| 15 | 9.209538 | 9.761702 | 102.18 | 137.19 |

Fifteen panels buy timing margin at the expense of 4.42 W and
0.574 mm² of spare logic area per stack. The 16- and 17-panel
points pass the stock timing test at $139.55 and $143.76. They
exceed the proposed layout. Keep them as grid sensitivities only.

### Row order and space

Each memory wafer supplies 16 ports × 64 banks × 976 rows ×
2,048 bytes = 2,046,820,352 bytes per site. Six planes provide
12,280,922,112 bytes per stack. The engine uses 11,504,713,728.
The [page ledger](../../tests/python/test_split_rows.py) includes
alignment, metadata, separate input and output tables and append
space. Use 2,829,088 of 2,998,272 physical 4 KiB pages. A 5%
repair reserve leaves 2,848,358 usable pages, with 19,270 to spare.
At 969 rows the ledger fails. Use the next multiple of 16.

The [row substitution circuit](control/README.md#replacing-damaged-groups)
can move up to sixteen confirmed bad 1 MiB groups per stack into
the reserve. Placement and checks keep the original logical address.
The lookup uses three of the existing 16 command stages. No new
cycles are needed on a clean step. A complete second test on
**every** stack would raise the estimate to **$140.54**, before
diagnosis, provisioning or any change in yield.

Each port has 1,024 data and 12 check wires at 1 Gb/s each,
shared by the six planes. Payload is 2,048 GB/s raw, 1,600 GB/s
after scheduling. A group of 16 pairs needs a 100 ns open plus
16 successive 32 ns bursts. Each burst transfers one page per port.
Check bits consume their own wires and cells. The [permutation](replay.py) is

~~~py
stripe, port = divmod(page, 16)
band, low = divmod(stripe, 16)
row, pos = divmod(band, 12)
plane = pos % 6
pair = low + 16 * (pos // 6)
# Use banks pair and pair + 32.
~~~

A layer advances 135 groups. The [controller](control/README.md)
adds each starting phase within a 12-group row. It refreshes
37 groups at each of two barriers per layer. Two steps visit
11,840 groups, covering 11,712 distinct groups with 128 repeats
in under 20 ms. A [second command image](control/README.md#refresh-interval)
refreshes 48 groups per barrier. Worst gaps fall to 15.85 and
15.95 ms rounded up, with no extra cycles in this replay. Prefill,
idle time and interruptions need a separate refresh service.

### Sharing the read path

Use the [earlier dense order](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#dense-products)
and [scratch allocations](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#local-storage-and-traffic).
A 4.25 MiB scratchpad yields 1,033 whole usable pages after reserving
5%. The peaks for dense, attention and vocabulary are 976, 846
and 904 pages (980, 846 and 916 for fifteen panels), including 384 for a circular input queue and 32
for the two command banks. The [cycle check](ARRAY.md#queue-banks)
assigns fills and reads to opposite single-port banks.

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
banked SRAM and local bandwidth estimates. The dot product,
command issue, memory protection and test blocks have RTL studies.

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
With 14 panels, the worst body takes 95,960 ns and the producer
waits 1,099,520 ns for space over 80 layers, overlapping useful
work. At 15 panels these become 93,420 ns and 962,720 ns.
Each head gather includes seven rounds and its own drain, rounded
up to an even clock. There are 18 or 17 gathers respectively.

| Added to engine time in µs per step | 14 panels | 15 panels |
| --- | ---: | ---: |
| Body above the engine floor per layer, 93,065.58 or 87,928.48 ns | 231.554 | 439.322 |
| Exchanges above the 12,719.26 ns engine total per layer | 17.019 | 17.019 |
| Command startup and distribution, 81 × 27 ns | 2.187 | 2.187 |
| KV append, two writes per layer | 27.520 | 27.520 |
| Embedding, input exchange, scale reads and final norm | 13.306 | 13.306 |
| Logit gathers | 53.442 | 52.810 |
| **Increment** | **345.028** | **552.164** |
| **Time left under 10 ms** | **27.486** | **238.298** |

Allow 16 ns of distribution plus eight clocks of check processing
on every incoming beat. The [address selector](ecc/README.md)
runs two clocks ahead of the check input. On writes start it
from the known destination and charge eight clocks of encoding
per stripe. A first write fills unused KV positions with zeros.
The read-modify-write (RMW) case reads the old stripe first.
No replay or recovery after an error is hidden in these times.

| Schedule, ms | 14 panels | 15 panels |
| --- | ---: | ---: |
| Selected assumptions | 9.972514 | 9.761702 |
| RMW append | 9.997474 | 9.786662 |
| 100 ns hop | 10.031998 | 9.821010 |
| 150 ns hop | 10.150998 | 9.939660 |
| 200 ns hop | 10.269998 | 10.058310 |
| 120 ns row opening | 10.065994 | 9.878542 |
| 34 ns burst | 10.111462 | 9.950890 |
| 1.90 GHz | 10.302264 | 10.079245 |

At 15 panels, a 120 ns opening, 100 ns hop and RMW together
take **9.966010 ms**. Adding 34 ns bursts raises that to
**10.176958 ms**. These use the event replay with changed
parameters. The two RTL command programs cover only the first
row. Slowing a dense packet or changing its arrival parity
would require a new command trace and new bank checks.

## Memory footprint

Place sixteen 1,176 × 1,004 µm ports in a 4 × 4 grid. Add a
24 µm rim for a 4.752 × 4.064 mm die. Each port includes a
24 × 1,004 µm electrical strip. The remaining 1,152 × 1,004 µm
holds 64 columns and 65 rows of mats. Paired ends and a four-mat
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

Each port has 1,036 data and check nets plus six sets of 32 control
nets. A 502 × 12 site strip at 2 µm pitch holds 307 repeating
`APBGCPDAGBPCGD` tiles in ten columns of at most 31 tiles. A tile
has two contacts for each of four signals plus three supply and
three ground contacts. Each interface uses 39,296 signal, 14,736
power and 14,736 ground sites. Tie each pair at every level.
[Enumerating opens](bonds.py) leaves 729 of 4,096 masks connected
for one net, versus 127 when tied only at the ends. The masks
are unweighted. No yield credit is taken.

The [extra-path estimate](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#two-paths-per-signal)
is 6 × (3 + 0.08) + 7 × 14 × 0.2 = 38.08 fF per net. At 1.2 V
and 1 GHz, a full charge every clock adds 1.0774 W across 19,648
nets. This does not bound shorts or establish signal integrity.

## Logic area

| Block | Active mm² per stack |
| --- | ---: |
| Fourteen [arithmetic panels](dot/README.md) | 8.038030 |
| Operand alignment, provisioned for 15 | 0.439220 |
| Two controller budgets and sixteen data paths | 0.875000 |
| [Issue, row substitution and four group counters](control/README.md) | 0.007575 |
| [Sixteen codecs and selectors](ecc/README.md) | 0.228114 |
| Two supervisors | 0.460000 |
| Command distribution | 0.040000 |
| Two vector groups | 2.500000 |
| Landing strips on logic | 0.385536 |
| Non-core allowance | 1.726662 |
| Scratch | 1.221067 |
| Peer and host links | 2.100000 |
| [Test logic](screen/README.md) | 0.050000 |
| **Total / available** | **18.071203 / 18.891264** |

Add a 0.420864 mm² rim. The total before the memory floor is
18.492067 mm². A panel occupies 1,050.624 × 546.48 µm, within
a 1,152 × 1,004 µm region. A fifteenth raises active area to
18.645348 mm², leaving 0.245916 mm². Count 32 × sum(0…63) × 8
activation stages and 15 × sum(i + floor(i/8) + 1, i = 0…31) × 10
weight stages, 602,496 in total (596,736 needed at 14). These
are block budgets. Full routing, power distribution, vector
placement, whitespace and cross-block timing remain open.

[Area controls](replay.py) start at 15 panels, retain other
active blocks and grow the rectangle at fixed aspect ratio with
a new rim. They do not establish complete floorplans.

1. Sixteen [ATLAS cores, Table 3](https://arxiv.org/pdf/2604.08044#page=10)
   occupy 16 × 45.43 of 800 mm². Apply the remaining fraction to
   active area. Restoring the older 4.57 mm² fixed non-core
   allowance adds 2.843338 mm² and raises price to **$156.85**.
2. Two domains each drive two four-port groups. Every port keeps
   its own data path. Restoring four controller budgets adds
   0.625 mm² and raises price to $140.06.
3. Use one [setup processor](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#logic-and-power)
   per half. Adding two more raises price to $138.76. Restoring
   both pairs of controllers and processors gives $143.45.

## Thermal limits

Charge 5.11 W for [idle and ancillary work](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#peak-estimate-and-cooling),
7.809131 W for steering and registers, 1.077402 W for duplicate
paths, 0.16896 W for extra check bits, 0.62309608 W for
[protection logic](ecc/README.md), 0.00101505 W for row
substitution and 0.00039375 W for four burst monitors.
Using unrounded products gives 14.789998 W. Round up to 14.79 W. These
fixed charges include switching estimates at full duty. Count
transmit and receive on all fourteen slices.

~~~text
W = 14.79 + 114.688 × 0.54 + 8 × (1.6 × 0.77 + 8.192 × 0.143 + 0.1848 × 1.22)
  = 97.752816 W
T = 17 + 10 + W × (3.60 + 0.20 + 6 × 0.82 + 70/130) / 19.312128
~~~

At 85 °C, 17 °C at the plate and 10 K local allowance, the cap
is 120.98 W rounded down. Using 2.048 TB/s of payload at 0.88
pJ/bit raises power to 102.314736 W. At 15 panels the corresponding
numbers are 102.176496 and 106.738416 W. The [cooler and Cu fill
requirements](PROCESS.md#cooler) are aggressive. See [row energy](ARRAY.md#row-energy)
for another 0.58–1.98 W averaged over the step.

| Condition | 14 nominal °C | 14 raw °C | 15 raw °C |
| --- | ---: | ---: | ---: |
| Selected | 73.86 | 76.05 | 78.17 |
| 25 °C inlet | 81.86 | 84.05 | 86.17 |
| 4.0 mm² K/W cooler with joint | 74.88 | 77.11 | 79.28 |
| 100 µm silicon | 75.03 | 77.27 | 79.45 |
| 0.90 mm² K/W per interface | 76.29 | 78.59 | 80.82 |
| 1.20 mm² K/W per interface | 85.40 | 88.13 | 90.77 |

The table excludes excess row energy. With 6 nJ per extra row,
25 °C inlet and raw memory traffic together, even the fourteen-panel
point is at 84.98 °C. The fifteen-panel point reaches 87.12 °C.
At 48 refreshes per barrier, these rise to 85.24 and 87.38 °C.
The selected cold plate inlet is 17 °C.

## Reproduce

Use the unmodified Lamport 0.5.0 engine and the patch on
[b5588f6](https://github.com/inferphysics/lamport/tree/b5588f6eb93169f44bcab37b9de9966d210ad444).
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
uv run --no-sync python experiments/split_rows/control/repair.py
uv run --no-sync python experiments/split_rows/control/image.py --panels 15
uv run --no-sync python experiments/split_rows/control/image.py --frequent
uv run --no-sync python experiments/split_rows/control/image.py --panels 15 --frequent
uv run --no-sync python experiments/split_rows/ecc/check.py
uv run --no-sync python experiments/split_rows/screen/screen.py
uv run --no-sync pytest -q tests/python/test_split_rows.py
~~~

The sizer planned 11 of 32 combinations. One device is pruned,
two and four lack local capacity. The stock scorer reports 137 USD
at 9.63 ms and 0 of 36 silicon figures marked assumed. Four
ranges use their midpoints. The source categories include 28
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
for the SF7 quote, wafer comparison, 12.5 µm midpoint and the
all-active test comparison. Their 8b05b3e revision prompted the
comparison with a rectangle and a smaller SRAM traffic budget.
This version keeps the simultaneous FIFO traffic and the
eight-port test. The six-plane bank organization, interleaving,
address checks, row substitution and both issue schedules are new here.
