# Six DRAM planes with wide mats and checked transfers

[Prices](../../silicon/etched-rows.yaml) · [Machine](machine.yaml) · [Sizing](sizing.json) · [Schedule](replay.py) · [Memory](ARRAY.md) · [Process](PROCESS.md) · [Tests](../../tests/python/test_split_rows.py)

**$128.84 per card at 9.627486 ms/token** in the unmodified Lamport
engine. A separate event replay with finite queues takes **9.913634 ms**.
The workload is Llama 3.1 70B, 32 requests at 4,096 positions, FP8
weights, KV and compute. TP8 keeps one KV head per stack and all
weights and KV on the card.

The [previous design](https://github.com/strongkeep-debug/lamport/blob/1a5672d99ac7f8924b38e347de4685278e9bbdfd/experiments/split_rows/README.md)
cost $134.82. Doubling the width of a memory mat removes 32 driver
bands per port. A tighter contact strip saves another 2 µm. The same
wafer now gives **3,607 gross sites** instead of 3,450. The
[independent field map](PROCESS.md#field-and-cut-checks) fits 3,612.
On the logic side a smaller queue and unequal vector units keep a
15-panel option within the memory footprint. Normalization now
streams into the first wave of two products.

**The biggest uncertainty is the memory process.** The calculation
uses a projected 800 nm² 1d cell with a 10 nm price proxy.
[Micron expects a 2027 ramp](https://s25.q4cdn.com/621799436/files/doc_financials/2027/q1/Q1FY27-Prepared-Remarks.pdf#page=2).
There is no custom wafer quote. A [DDR5 die comparison](ARRAY.md#how-sensitive-is-the-area)
ignoring redundant columns on the reference die needs 3.10% more
array area and gives **$132.93**. At 1,000 nm² per cell the estimate
is **$154.92**. At the selected area, a 10% memory wafer premium
and 1% additional stack loss give **$138.97**.

| USD per card | Six planes | Seven-plane #455 | [#474](https://github.com/sdwous/lamport/blob/8b05b3e434afe819e4ac1a5bfdd100085acb7176/experiments/sf7_split_rows/README.md) |
| --- | ---: | ---: | ---: |
| Before test | 125.67 | 144.10 | 150.89 |
| All 16 ports together | 127.96 | 146.31 | **153.20** |
| Eight ports, rotating masks | **128.84** | **147.29** | 154.26 |
| Four ports | 130.69 | 149.24 | 156.21 |
| Full serial allowance | 139.85 | 160.57 | 168.09 |
| Independent DRAM loss per plane at submitted test widths | 156.44 | 186.15 | 194.36 |

**Factory test.** The scored price pays for [eight active ports](screen/README.md),
a fresh opening on every raw access, two 32 ms holds and the 1 GHz
return path on every live and replacement group. Any correction
or wrong payload raises an alarm. All-active saves $0.88 but can
miss a disturbance requiring an idle neighbor. The eight-port masks
separate every pair.

The [optional bank-selective test](screen/paired/README.md) also
exercises same-value rewrites and neighbors in closed banks across
planes. Among 150,798,336 modeled two-cell cases, 40,412,704 escape
the standard program and none escape the selective one. These
counts describe an injected fault set, not field failure rates.
The selective test costs **$128.84** only if the controller can
reuse a row with 80 ns between successive reads. It costs **$129.02**
at 100 ns, **$130.25** with no reuse. No yield credit is taken.
See [process and test costs](PROCESS.md) for other cases.

## Schedule

Each 32 × 64 FP8 panel supplies 8.192 TFLOP/s at 2 GHz. The
32-point grid picks 14 panels (114.688 TFLOP/s per stack). The
next grid point fits inside the memory footprint at the same
price. The search visits the lower peak first. Both schedules
have [command traces](control/README.md) and queue checks.

| Panels | Engine ms | Explicit schedule ms | Nominal W/stack | USD/card |
| ---: | ---: | ---: | ---: | ---: |
| 13 | 10.208251 | 10.572974 | 90.67 | 128.84 |
| 14 | 9.627486 | 9.913634 | 95.09 | 128.84 |
| 15 | 9.209538 | 9.702822 | 99.52 | 128.84 |

Fifteen panels buy timing margin at the expense of 4.42 W and
0.574 mm² of spare logic area per stack. The 16- and 17-panel
points exceed both the available layout and the new power screen.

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
**every** stack would raise the estimate to **$132.01**, before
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
refreshes 48 groups per barrier. Worst gaps fall to 15.88 and
15.98 ms rounded up, with no extra cycles in this replay. Prefill,
idle time and interruptions need a separate refresh service.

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
operations per element the 14-panel schedule takes 10.215554 ms.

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
times are **10.021154** and **9.810342 ms**.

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
With 14 panels, the worst body takes 95,224 ns and the producer
waits 1,105,520 ns for space over 80 layers, overlapping useful
work. At 15 panels these become 92,684 ns and 927,360 ns.
Each head gather includes seven rounds and its own drain, rounded
up to an even clock. There are 18 or 17 gathers respectively.

| Added to engine time in µs per step | 14 panels | 15 panels |
| --- | ---: | ---: |
| Body above the engine floor per layer, 93,065.58 or 87,928.48 ns | 172.674 | 380.442 |
| Exchanges above the 12,719.26 ns engine total per layer | 17.019 | 17.019 |
| Command startup and distribution, 81 × 27 ns | 2.187 | 2.187 |
| KV append, two writes per layer | 27.520 | 27.520 |
| Embedding, input exchange, scale reads and final norm | 13.306 | 13.306 |
| Logit gathers | 53.442 | 52.810 |
| **Increment** | **286.148** | **493.284** |
| **Time left under 10 ms** | **86.366** | **297.178** |

Allow 16 ns of distribution plus eight clocks of check processing
on every incoming beat. The [address selector](ecc/README.md)
runs two clocks ahead of the check input. On writes start it
from the known destination and charge eight clocks of encoding
per stripe. A first write fills unused KV positions with zeros.
The read-modify-write (RMW) case reads the old stripe first.
No replay or recovery after an error is hidden in these times.

| Schedule, ms | 14 panels | 15 panels |
| --- | ---: | ---: |
| Selected assumptions | 9.913634 | 9.702822 |
| RMW append | 9.938594 | 9.727782 |
| 100 ns hop | 9.973118 | 9.762130 |
| 150 ns hop | 10.092118 | 9.880780 |
| 200 ns hop | 10.211118 | 9.999430 |
| 120 ns row opening | 10.007114 | 9.819662 |
| 34 ns burst | 10.052742 | 9.892170 |
| 1.90 GHz | 10.220344 | 9.997325 |

At 15 panels, a 120 ns opening, 100 ns hop and RMW together
take **9.907130 ms**. Adding 34 ns bursts raises that to
**10.118238 ms**. These use the event replay with changed
parameters. The two RTL command programs cover only the first
row. Slowing a dense packet or changing its arrival parity
would require a new command trace and new bank checks.

## Memory footprint

Place sixteen 1,107 × 1,004 µm ports in a 4 × 4 grid. Add a
24 µm rim for a 4.476 × 4.064 mm die. Each port includes a
22 × 1,004 µm electrical strip. The remaining 1,085 × 1,004 µm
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

Each port has 1,036 data and check nets plus six sets of 32 control
nets. A 502 × 11 site strip at 2 µm pitch holds 307 repeating
`APBGCPDAGBPCGD` tiles in nine columns of at most 35 tiles. A tile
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
| [Operand delivery](dot/README.md#operand-delivery), provisioned for 15 | 0.394833 |
| Two controller budgets and sixteen data paths | 0.875000 |
| [Issue, row substitution and four group counters](control/README.md) | 0.007575 |
| [Sixteen codecs and selectors](ecc/README.md) | 0.228114 |
| Two supervisors | 0.460000 |
| Command distribution | 0.040000 |
| Vector units, 1.25 + 0.67 | 1.920000 |
| Landing strips on logic | 0.353408 |
| Non-core allowance | 1.625352 |
| Scratch | 1.077412 |
| Peer and host links | 2.100000 |
| [Test logic including selective option](screen/paired/README.md) | 0.060000 |
| **Total / available** | **17.179724 / 17.782848** |

Add a 0.407616 mm² rim. The total before the memory floor is
17.587340 mm². A panel with four rows of alignment blocks
occupies 1,050.624 × 558.36 µm within a 1,085 × 1,004 µm
region. Fifteen panels use 17.753869 mm², leaving just
**0.028979 mm²**. The selected fourteen leave 0.603124 mm².
Count 15 × sum(i + floor(i/8) + 1, i = 0…31) × 10 left input
stages, 178,176 register equivalents for delivery, 128 rotators
and 312 alignment blocks. These are area budgets. Whole-die
routing, power distribution, vector placement, whitespace and
cross-block timing remain open.

[Area controls](replay.py) start at 15 panels, retain other
active blocks and grow the rectangle at fixed aspect ratio with
a new rim. They do not establish complete floorplans.

1. Sixteen [ATLAS cores, Table 3](https://arxiv.org/pdf/2604.08044#page=10)
   occupy 16 × 45.43 of 800 mm². Apply the remaining fraction to
   active area. Restoring the older 4.57 mm² fixed non-core
   allowance adds 2.944648 mm² and raises price to **$150.79**.
2. Two domains each drive two four-port groups. Every port keeps
   its own data path. Restoring four controller budgets adds
   0.625 mm² and raises price to $133.31.
3. Use one [setup processor](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#logic-and-power)
   per half. Adding two more raises price to $132.09. Restoring
   both pairs of controllers and processors gives $136.79.

## Thermal limits

Charge 4.78 W for [idle and ancillary work](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#peak-estimate-and-cooling),
4.444335 W for registers, 1.027139 W for rotation and alignment,
1.077402 W for duplicate paths, 0.16896 W for extra check bits,
0.62309608 W for [protection logic](ecc/README.md), 0.00101505 W
for row substitution and 0.004437 W for the service monitors.
Round the 12.126384 W total up to 12.13 W. These
fixed charges include switching estimates at full duty. Count
transmit and receive on all fourteen slices.

~~~text
W = 12.13 + 114.688 × 0.54 + 8 × (1.6 × 0.77 + 8.192 × 0.143 + 0.1848 × 1.22)
  = 95.092816 W
T = 17 + 10 + W × (3.60 + 0.20 + 6 × 0.82 + 75/130) / 18.190464
~~~

**The submitted cap is 100.54 W.** The simple T formula above
would allow 113.48 W with 10 K of local heating. The [spatial
check](PROCESS.md#local-heating) reaches 81.31 °C at nominal load
using 120 W/m K for silicon. The next grid point draws 99.52 W
and reaches 81.37 °C. Moving the inlet from 17 °C to 25 °C takes
**both** past 85 °C. The 14-panel stress case at full bandwidth
and frequent refresh draws 102.14 W and reaches 84.36 °C at the
cold inlet. Increasing contact resistance over the arrays from
0.80 to 0.88 mm² K/W raises that to **87.62 °C**. The stress
draw exceeds the cap.

### Comparison with a uniform power density

For comparison, use the simpler T formula, with the same 17 °C
inlet. Using 2.048 TB/s of payload at 0.88
pJ/bit raises power to 99.654736 W. At 15 panels the corresponding
numbers are 99.516496 and 104.078416 W. The [cooler and Cu fill
requirements](PROCESS.md#cooler) are aggressive. See [row energy](ARRAY.md#row-energy)
for another 0.58–1.99 W averaged over the step.

| Condition | 14 nominal °C | 14 raw °C | 15 raw °C |
| --- | ---: | ---: | ---: |
| 10 K allowance | 75.60 | 77.93 | 80.19 |
| 25 °C inlet | 83.60 | 85.93 | 88.19 |
| 4.0 mm² K/W cooler with joint | 76.65 | 79.03 | 81.34 |
| 100 µm silicon | 76.61 | 78.99 | 81.29 |
| 0.90 mm² K/W per interface | 78.11 | 80.56 | 82.94 |
| 1.20 mm² K/W per interface | 87.52 | 90.42 | 93.24 |

The table excludes excess row energy. At 6 nJ per extra row,
48 refreshes per barrier, 25 °C inlet and raw memory traffic,
the fourteen-panel point reaches 87.20 °C and fifteen reaches
89.49 °C. The selected inlet is 17 °C.

## Reproduce

Use the unmodified Lamport 0.5.0 engine and the patch on
[153335d](https://github.com/inferphysics/lamport/tree/153335dd0830558141e8385bdacc376d9d995eee).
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
uv run --no-sync python experiments/split_rows/spreading.py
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
capacity at this per-stack size. The stock scorer reports 129 USD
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
for the SF7 price proxy, wafer comparison, 12.5 µm midpoint and the
all-active test comparison. Their 8b05b3e revision prompted the
comparison with a rectangle and a smaller SRAM traffic budget.
This version keeps simultaneous queue traffic and the eight-port
test. The six-plane bank organization, interleaving, address checks,
row substitution, issue schedules, sliced reads and protection
checks were developed here. This revision adds wider mats with
tap-preserving repair, streamed normalization, the smaller queue
and the bank-selective test.
