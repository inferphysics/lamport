# Two stacks with 96 ports and staggered row openings

**$347.55 per card, 9.85768 ms/token in Lamport.** A separate schedule
with finite banks, refresh and output traffic gives **9.927785 ms**.
Both are projections for Llama-3.1-70B with 32 requests, 4,096 cached
positions, FP8 weights and KV, BF16 compute and no host spill. Neither
is a physical measurement. The schedule has about 72 µs to spare.

| Design | Devices | Ports per device | USD/card | Engine ms |
| --- | ---: | ---: | ---: | ---: |
| [Previous split rows](https://github.com/strongkeep-debug/lamport/tree/4b95cb128496d602b95ce928c0d4a8d8c3d3a58f/experiments/split_rows) | 4 | 60 pairs of half ports | 386.18 | 9.70980 |
| [#454 quartet](https://github.com/luxujing0/lamport/tree/ebb5e85f8abb2fe15dd355c0041cd35b7d74c94a/experiments/stripe_sram/quartet) | 4 | 48 | 371.48 | 9.88841 |
| [This grid](sizing.json) | 2 | 96 | 347.55 | 9.85768 |

All three use four DRAM planes. I reran both controls on the same
release build. Price hashes, grids and winning rows reproduced exactly.
The main saving comes from paying for two tests. Simply removing
two of the smaller stacks would run out of memory. This design moves
peripheral circuitry, doubles the ports per stack relative to #454,
and overlaps the start of one row with the end of another.

The first things I would measure are the rate of issuing dense tiles,
the latency of the row change and the cost of moving the periphery.
Four extra clocks per 64-cycle panel step, serial row openings, or a full
peripheral budget on every memory die can change the conclusion.
See [timing failures](#timing-failures) and [cost risks](#cost-risks).

## What fits on a plane

One plane has 16 columns and six rows of ports. Each port covers
747 × 1,992 µm. With 50 banks per port, 1,240 rows per bank and
2 KiB per row, four planes hold **48,758,784,000 B** per stack.
Start with the 1,280-row bank, four layers and 0.5 Gb/s pins in
[Li et al., ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7).
The 96 ports share their vertical wires across layers.

* [TechInsights](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report)
  gives 37.47 mm² for a 16 Gb Y52P die. Its
  [floorplan](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis)
  gives 83% for arrays **including array peripherals**. Keep that entire
  fraction. Using only the 71% subarray area would omit local circuitry.
* [Wang et al., sections 2.1–2.2](https://www.mdpi.com/2079-9292/12/5/1077)
  describe moving I/O, test and control onto logic, with repeated memory
  blocks and on-die power. Here, common functions must fit the controllers,
  sequencers and fixed area below. The old 17% includes items that
  need replacing, sharing or relocating. Leaving routine functions
  on every die, or simply adding their old areas to logic, costs more.
* [Micron, p. 1](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1)
  reports over 30% more bits per wafer for 16 Gb DDR5 on 1γ versus 1β.
  Take 1.30 as a proxy for the LPDDR array density gain. Yield, scribe
  and edge loss also affect bits per wafer. There is no measurement
  here of a 1γ stack with these peripherals.
* A 16 Gb die has 2²⁰ rows of 2 KiB. One bank needs
  `37.47e6 × 0.83 × 1240 / (2²⁰ × 1.30) = 28,290.47 µm²`.
  Give it 149 × 193 = 28,757 µm². This particular rectangle needs a
  gain of at least 1.279×. The dimensions allow repartitioning the
  subarrays. Place 5 × 5 banks on each side of a 747 × 54 µm via
  field. That leaves 2 µm across and 8 µm down. Wiring, power,
  mechanical clearance, seals and repair must fit this layout.

Use the guard and repair idea from [#448](https://github.com/inferphysics/lamport/pull/448).
At 3 µm pitch there are 249 × 18 sites. Remove an outer site on
each side. This fits `floor(247 / 13) × 16 = 304` groups. Use 288,
each with four signals, four supply, four return and one spare.
That allows 1,024 data pins and 128 command, clock and control pins.
One possible division uses 32 bits per plane including 11 row bits,
six bank bits, one group selector and opcodes. These are site and bit
counts. Current density, direction control, long wires, skew, yield
and repair routing are still open. Wang reports 3 µm bonds, and
[Arnaud et al.](https://doi.org/10.1557/mrc.2020.77) report a three-wafer
integration. Neither establishes this entire vertical path.

## Where a page lives

Use one 4 KiB page per port in each stripe. For a page number `p`,
[locate and inverse](replay.py) implement the following map.

~~~text
port    = p % 96
stripe  = p // 96
pair    = stripe % 25
band    = (stripe // 25) % 4
plane   = band if pair < 12 else (band + 2) % 4
row     = stripe // 100
banks   = pair, pair + 25
~~~

Read one bank for 32 ns, then the other one for 32 ns on the same
1,024 wires. A row opening covers either 12 pairs (48 KiB) or 13
pairs (52 KiB). Successive groups visit planes 0, 2, 1, 3, 2, 0, 3, 1
and then repeat on the next row. Both groups are below the 32-bank
logical row in ATLAS. Section 2 describes parallel activation within
a logical row and one physical bank on the data bus at a time.
`walk()` checks both banks of all 11,904,000 pages.

**Timing requirement.** Give each port an independent command path to
the next plane. Allow a complete 100 ns for precharge and activation
on first use and after a barrier. This budget comes from the stock
path latency. Begin the next opening at most 64 ns before the current
data ends, only on a different plane and with a free queue slot. No
data overlap on a port. This requires concurrent command and data,
independent plane selection and adequate activation current. The
budget for 100 pages is `100 × 64 + 8 × (100 − 64) = 6,688 ns`.
That gives 5,879 GB/s across 96 ports. The machine uses 5,760 GB/s,
15/16 of raw. The replay pays for the individual commands including
cold starts, truncated rows and bank conflicts.

**Refresh.** Use both 3,269 ns peer exchanges in each layer. Stop
read traffic, make 31 successive 100 ns row visits per port in
parallel across ports, then reopen the stream cold. Keep the unread
suffix of the last stripe in SRAM. The first exchange can overlap
the restart once refresh completes. The second ends the layer.
Rotate through `4 × 2 × 1240 = 9,920` groups in
`2 steps × 80 layers × 2 exchanges × 31` slots including the reserve.
These are custom row operations. The reference
[32 ms refresh window, p. 8](https://assets.eyeknowhow.de/media/downloads/2023/12/20/NewFeatures_in_LPDDR5_20231224.pdf#page=8)
is a retention target. One full rotation takes under 20 ms at the
selected point. Even if a slot shifts within a step, three 10 ms
steps fit. Idle, hot and slow modes would need independent refresh.
The same source notes that temperature can change the required rate.

## Capacity after rounding

The engine places 10,957,608.24 B in SRAM and the rest in the stack.
For the schedule I moved **all** persistent data to DRAM and reran
the engine with TP2. It still gives 9.85768 ms. Each layer takes
104,448 pages of dense weights, 32,768 of KV and four pages for the
two norms in the stock count. With both vocabulary tables that is
46,014,922,752 B per stack. The physical packing below grows the
norms to BF16, includes scales and keeps queue space separate.

| Per device | 4 KiB pages |
| --- | ---: |
| 80 layers × 1,431 stripes × 96 | 10,990,080 |
| Output and input tables, 128,256 each | 256,512 |
| Table scales and final norm, two stripes | 192 |
| 96 more positions per request in a separate tail | 61,440 |
| Total | 11,308,224 |
| Available at 95%, physical rows 0 through 1,177 | 11,308,800 |
| Free after the tail | 576 |

In the first stripe of each layer put two BF16 norms (32,768 B),
FP32 scales per 128 × 128 weight and KV block
(`(26,112 + 8,192) × 4` B), rotary data (16,384 B) and 1,024 B
of tail scales. This fits 48 pages. The layer ends with 64 pages
of stripe padding. Each vocabulary matrix has 8,192 rows by 64,128
local outputs, or the transpose for input. Its scale grid is 64 × 501.
The final BF16 norm needs four pages. Expanding even one vocabulary
table to BF16 would exhaust the spare capacity.

Each append page holds four positions from a single request, with
four local K and four local V heads of 128 bytes per position. Scatter
one page per request to 32 distinct ports in one stripe. The first
write at position 4,096 starts a clean page. The extra 96 positions
are a capacity check only. The timing below applies to this step,
including the current position. Later steps need longer reads and
possibly a read-modify-write.

## How the schedule runs

The replay builds a static trace per layer. The input order is one
stripe of metadata, QKV, interleaved K and V, output projection, paired
gate and up, then down. The writer streams stripes ahead of the
consumer subject to credit and bank access. The magnitudes below are
requirements on the implementation. The trace checks time, capacity
and access order. It cannot establish timing closure or model quality.

### Single-ported queues

The 11 MiB SRAM has 2,675 whole usable pages after the 5% reserve.
Organize the stream into eight groups of 96 banks, two pages per
bank. Stripe `k` goes to group `k % 8`, page `(k // 8) % 2`.
All accesses are local to one port and one group before steering.

1. A write of stripe k needs the slot of k − 16. Hold that slot
   through the last product that reads it and a two ns return delay.
   No credit means no new opening. All the reads touching k − 8 are
   known by this point because one packet touches at most four stripes.
2. Block writes during reads of the opposite page in the same bank.
   Use a one ns turnaround guard in both directions. A delay leaves
   the new row open. All 96 ports move together. The writer loses
   229,336 ns to bank conflicts across all 80 layers. The replay
   overlaps this with useful work where possible.
3. Allow two ns after filling a stripe, then five ns SRAM latency and
   seven ns for steering, decode and fanout. Each reader holds all
   involved groups through the packet. Consecutive packets can use
   the pipeline back to back. [The tests](../../tests/python/test_split_rows.py)
   sweep the read and write intervals independently for all 25 start
   phases and the head, including all wave restarts.

The busiest bank must deliver a 4 KiB page in 32 ns, or 64 B per 2 GHz
cycle. One option is to gang eight single-port 64-bit slices with
128 rows each. Writes need half this rate. For scale,
[Clinton et al., ISSCC 2018, 11.3](https://doi.org/10.1109/ISSCC.2018.8310253)
report 4.4 GHz on a 72 kb 7 nm high-current macro at 1.115 V and
−40 °C. This does **not** validate our width, density, voltage or
hot corner. The area uses a separate high-density macro.

| Phase | Pages in addition to 1,776 common | Total |
| --- | --- | ---: |
| Dense | 128 partials, 224 gate result, 204 FP32 tiles, 64 exchange, 128 normalized | 2,524 |
| Attention | 64 Q, 128 running output, 4 statistics, 64 scores, 32 probabilities, 64 PV, 8 current KV, 64 result | 2,204 |
| Head | 128 normalized, 204 FP32 tiles, 102 BF16 logits, 64 exchange | 2,274 |

Common storage is 1,536 queue pages, 128 residual, 64 steering and
48 metadata. Nine groups would break the limit. Reuse phase storage
for transfers. In particular, a wave of 51 panels produces 102 FP32
pages or 51 BF16 pages. Retain only the row fragments needed for
reduction and consume logits incrementally.

### Dense products

Each panel has 32 × 64 BF16 MACs, one row per request. Hold the output
tile in FP32. For a 64-wide step along the reduction dimension read
one 64 × 64 page per active panel. Place pages in wave, reduction
step, panel order. The same input row can broadcast to every panel.
At 2 GHz continuous issue within a step takes 32 ns. Add 31 + 63
clocks of fill and drain and another 12 ns per wave. Empty or
partially filled panels receive no throughput credit.

| Local matrix | K × N | Panel counts in successive waves |
| --- | --- | --- |
| QKV | 8,192 × 5,120 | 40, 40 |
| O | 4,096 × 8,192 | 43, 43, 42 |
| Gate and up | 8,192 × 28,672 | 8 × 50, then 48 |
| Down | 14,336 × 8,192 | 43, 43, 42 |
| Head | 8,192 × 64,128 | 2 × 51, then 18 × 50 |

Use adjacent panels for gate/up pairs and ping-pong the output
tiles. Allow 224 ns after QKV and the gate pair waves, 208 ns after
O and down. For example the last QKV tile has 81,920 elements.
Reading FP32 and writing BF16 needs 2,195 B/ns over 224 ns. Four
operations per element for rotation need 98 ns on seven 480 GOP/s
vector blocks. The last gate tile has 49,152 pairs. Five operations
per SiLU and multiply need 74 ns. Even casting 86,016 elements in
208 ns after O takes under 2,500 B/ns of read and write traffic.
These are pipelined limits including forwarding from the accumulators.

Keep both norms. Move the first 48 metadata pages in 96 ns. Use
192 ns for normalization before QKV and again before gate/up.
During the preceding peer exchange, fold residual addition, squares
and a running row reduction into the receive path. That stream
handles at most 89 BF16 values/ns. Allow 96 ns of drain including
reciprocal square roots. Then two multiplies per hidden element
take 157 ns. Reading 512 KiB and writing 512 KiB plus a 16 KiB
weight broadcast fits the local path. Use the same scheme at input
and charge 512 ns separately for final normalization.

Following [#454](https://github.com/inferphysics/lamport/pull/454),
restrict stored FP8 to finite E4M3FN and scales to powers of two
from 2⁻³² through 2³². Normalize subnormals, bypass zero and shift the
exponent on expansion to BF16. Reserve one fixed scale per request,
KV head and K or V for the tail. The conversion has to be wired
into the data paths. A general multiply per FP8 value would exceed
the vector budget. Accuracy, clipping and calibration remain untested.

### Attention with the current position

A group has eight requests and four KV heads each. Eight query heads
share one KV head. For each 128-position window, visit groups 0, 1,
2 and 3 in order. This gives 128 cohorts of 32 request and KV-head
pairs. Add four masked cohorts for the fresh K and V in SRAM.

At tick i start QK for i, transform the scores of i − 1, multiply
probabilities by V for i − 2, and merge i − 3. Omit out-of-range
stages. Reusing the group every fourth tick leaves the running state
ready for the next visit. Store K for i followed by V for i − 2 in
**consumption order**, omitting the local packets. Each K or V
packet has 128 pages. The sequence starts K0, K1, K2, V0, K3, V1
and ends K127, V125, V126, V127. Stall all stages on late data.

* **Products.** Assign 16 panels to each of QK and PV. Split a panel
  into four 8 × 64 paths. Each pair gets two paths sharing the same
  input. Store transposed K and row-major V as four 64 × 64 pages
  per pair. Issue the first two pages of all pairs over 64 ns, then
  the other two over 64 ns. Each path consumes 64 B/ns on alternate
  MAC cycles. With 12 ns of SRAM and steering and 7 + 63 clocks of drain the
  requirement is 175 ns. For the tail, broadcast just one valid
  position and mask or zero-fill the rest.
* **Scores.** There are 256 rows of 128 scores. Budget seven
  FP16-equivalent operations per score for scaling, max against the
  running state, shifting, exponential, sum and conversion. Four
  vector blocks give 1,920 GOP/s. Two rows per ns require 1,792.
  Allow 128 ns and 48 ns of pipeline depth. This calls for pipelined
  reductions and exponentials at that rate. Use two independent
  128 × 128 BF16 tiles, each striped over 128 banks by
  `(row + column) % 128`. Double buffering allows row writes and
  column reads from different buffers.
* **Output.** Rescale the old numerator and denominator by
  `exp(old_max − new_max)` before adding PV and the new sum.
  Use FP32 state. At 480 GOP/s on two half-rate blocks the 32,768
  multiply-adds need 137 ns. Allow 39 ns for overhead and use the
  seventh block for scalar work. At the end multiply by prepared
  reciprocals and cast. Processing 131,072 elements takes 79 ns at
  1,680 GOP/s. Moving six bytes each at 8,192 B/ns needs 96 ns.
  Use 96 plus 64 ns for this final pass. The test compares the
  recurrence to a dense 4,097-position example in double precision.

This makes 135 ticks at 176 ns each before stalls, plus the final
pass. In particular there is a full last merge. Longer ticks and
more score operations are separate controls.

### Simultaneous traffic

Charge 22,528 B/ns in the power model even though the buses peak at
different times. Reserve 6,144 for the writer, 8,192 for queue reads
and 8,192 for local traffic. Dense reads need at most 51 × 128 B/ns
plus 128 B/ns of local input broadcast. Attention can use all 8,192
queue bytes per ns. In each 64 ns half the K and V runs start 128
pages apart. Up to two pages per port go through **different** stripe
groups. Peak per active group bank is 64 B/ns in this phase.

For local attention traffic reserve 1,024 B/ns each for scores, PV,
running numerator read and running numerator write. Q and probability
read and probability write take 512 each, leaving 2,560 for scalar
state, the local tail and other traffic. This requires alternate
accumulators to feed consumers directly. The timing check reserves
7,680 B/ns over 128 ns plus 48 ns per tick. The trace models the
queue banks explicitly. The remaining local paths, data forwarding
and operation budgets are engineering constraints.

## Step time and interconnect

Fourteen [112 Gb/s RX/TX pairs](https://doi.org/10.1109/JSSC.2023.3313524)
at 90% payload give 176.4 GB/s in each direction. Reserve a fifteenth
for the 12 GB/s host path. Use a direct full-duplex exchange of the two
partials. Both devices can reduce locally on receipt. Each exchange takes
`200 + ceil(32 × 8192 × 2 / 176.4) + 96 = 3,269 ns`. The 200 ns comes
from the base machine. Consume the receive stream in chunks so that
the last 96 ns need only cover drain. For example two 128 KiB buffers
can alternate without holding the whole peer result.

At each layer retain the larger of the trace body and Lamport's
compute/read floor. Also retain the larger of the two exchanges
and Lamport's sync. The first exchange is inside the trace to
enforce the refresh and reuse dependencies. Subtract its duration
once before taking the body maximum. Keep the second exchange after
the body. Retain 660 µs on the host and all 80 × 5 µs overheads.

* The body ranges from 101,557 to 101,669 ns over starting phases.
  The engine budgets 102,189.65 ns, with 97,678.67 ns of reads at
  the all-stack point. Sync grows from 6,344.31 to 6,538 ns per
  layer, adding 15.495 µs per step.
* Charge 100 + 64 + 24 ns for the append after every layer, adding
  15.040 µs. Do not borrow this time for refresh.
* Store adjacent halves of a vocabulary input on different ports.
  Serialize 32 random two-page reads at 176 ns each, one exchange,
  two stripes of table metadata at 164 ns each and the 512 ns final
  norm, 9.741 µs combined.
* The local head needs 93,688 ns with cold starts between waves.
  Retain the engine's 114,963.36 ns. After each wave, with the reader
  and producer stopped, send all local BF16 logits to the peer.
  For n panels pay `200 + ceil(32 × n × 64 × 2 / 176.4) + 128` ns.
  Across 20 waves this moves 4,104,192 B per direction and adds
  29.828 µs. Allow 128 ns for casting and drain on each wave.
  Further on-host sampling or a full logits transfer to the host
  is outside the workload.

### Timing failures

Each row varies only the named inputs to the separate schedule.
When clock, lanes, bandwidth or panel count change, so does the
engine floor. These sensitivity runs are not additional priced cards.

| Change | Time in ms |
| --- | ---: |
| Selected | 9.927785 |
| 50 panels / 52 panels | 10.093924 / 9.880270 |
| 13 lanes / 12 lanes | 9.966295 / 10.011366 |
| 6 groups / 5 groups | 9.927785 / 10.119595 |
| Opening hidden by 48 ns / 32 ns / none | 9.973684 / 10.067936 / 10.256352 |
| 110 ns / 120 ns opening, also applied to refresh | 9.978700 / 10.089796 |
| 150 ns refresh / no refresh overlap at 100 ns | 10.116960 / 10.423785 |
| Tail read-modify-write | 9.940905 |
| Tail reread, 48 ns lookahead, 15 ns SRAM and steering | 9.994712 |
| 8 / 9 operations per score | 9.974192 / 10.157792 |
| 66 ns page instead of 64 ns | 10.026340 |
| 33 ns / 34 ns dense issue | 9.973278 / 10.073262 |
| 1.90 GHz | 10.364108 |
| Limit each active dense panel to 70% issue | 12.242073 |

The last row is important. The engine's 70% decode efficiency applies
to the whole product. The replay uses peak issue on **active** panels
and accounts separately for empty panels, drains, attention, stalls
and bandwidth. It needs a near-continuous inner loop. Applying 70%
again inside that loop misses badly. A 52nd panel makes the stock
planner faster but does little for the separate schedule because it
does not remove a wave.

## Why two are cheaper than four

The [price file](../../silicon/n7-split-rows.yaml) has 26 estimates,
nine paper values and one vendor value. Four published ranges use their
midpoints. The scorer counts zero assumed figures. That count covers
priced inputs only. The machine, density transfer, clock and controller
schedule are hypotheses.

| Per stack | mm² | Basis |
| --- | ---: | --- |
| 51 panels | 70.125 | 44 × 51 × 32 × 64 / (4 × 128 × 128) |
| Six memory controllers | 30.000 | 16 channels each |
| Two sequencers and seven vector blocks | 16.090 | 2 × 3.67 + 7 × 1.25 |
| Three non-core shares | 13.710 | 3 × (800 / 16 − 45.43) |
| 11 MiB SRAM | 3.160 | 11.534336 MB at 0.274 mm²/MB |
| Fifteen RX/TX pairs | 9.450 | 15 × 0.63 |
| Logic / site | **142.535 / 142.850** | 11.952 mm square |

Transfer MAC area from
[TPUv4i, Tables 1 and 7](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf)
at 11% of a die under 400 mm². The 2 GHz BF16 operating point is
from [Tesla D1, slide 13](https://hc2024.hotchips.org/assets/program/conference/day2/17_HC2024_Tesla_TTPoE_v5.pdf#page=13).
TPUv4i runs at 1.05 GHz. The faster clock, smaller panels, precision,
pipelining and distribution network have not been demonstrated
together. Scaling the throughput without separating clock and area
would hide this risk.

Use [ATLAS, Tables 3 and 4](https://arxiv.org/pdf/2604.08044#page=10)
for the 5 mm² controllers, vectors, sequencers and the gap between
core and die areas. Group two controllers per 32 ports, the channel
count of one Stratum core. The two sequencers broadcast a fixed
schedule to the local engines. There is no inter-core mesh in this
layout. Steering, FP8 conversion, distribution, reductions, test,
repair and the functions transferred off DRAM must fit in the fixed
shares and the six controllers. In particular the 13.71 mm² is a
budget for unmeasured layout costs. Any extra 0.315 mm² exhausts logic
slack. The 16-column layout on a 3 µm pitch advances the square side
in 48 µm steps. The next smaller side, 11.904 mm, fails on logic.

Use the [bonded model](../../docs/design/silicon-cost.md) and
`card()` in the replay. For area A and `r = 145 / (√A + 0.2)`,
the integer part of `π × (r² − √2 r)` gives 394 wafer sites.
Logic yield is 88.01%. Multiply by the DRAM term
`0.975 × (1 + 0.00008A)⁻¹⁰`, four bond yields of 0.95 and one
attach yield of 0.99. Combined yield is 61.76%. Per site divide
`9500 + 4 × (5992 + 1000)` by 394. Add the $10 test charge **before**
dividing by combined yield. Packaging adds $0.025253 per mm².

| Whole card | Bonded wafers after yield | Tests after yield | Package | Total USD |
| --- | ---: | ---: | ---: | ---: |
| #454, 4 × 8.964 mm square | 305.07 | 58.30 | 8.12 | 371.48 |
| Here, 2 × 11.952 mm square | 307.96 | 32.38 | 7.21 | 347.55 |

Components round separately. The larger dies actually **increase**
the first column. Eliminating two tests saves $25.91 after yield. At
a common $5 test price the totals would be $342.33 and $331.36
respectively. At $15 they would be $400.63 and $363.75. The test
price comes from a [KGD estimate](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026).
A bonded part may need a different test flow. The result excludes
the host, board, cooling, development and operation.

### Cost risks

These are repricings, holding the other inputs fixed. Larger devices
would need new power and timing checks. In `footprint()` search
integer bank widths and the smallest integer heights that cover the
required area at an aspect ratio up to two. Round both port
dimensions to the via pitch. Keep the guard and 13-site groups.
Use the selected side or the resulting enclosure, whichever is
larger. This permits repacking. In the logic cases, round up to the
next 48 µm side step and keep at least the selected site.

| One change | Side in mm | USD/card |
| --- | ---: | ---: |
| Gain 1.25× | 12.096 | 357.78 |
| Gain 1.20× | 12.336 | 375.50 |
| Keep all of the 1β die area before applying 1.30× | 12.978 | 424.95 |
| Pitch 4 µm | 11.968 | 348.58 |
| Double all via groups | 12.000 | 351.44 |
| Double SRAM area | 12.096 | 357.78 |
| Add 10% to the MAC area | 12.240 | 367.70 |
| Add a full 6.60 mm² ATLAS network | 12.240 | 367.70 |
| Add two sequencers | 12.288 | 372.01 |
| Double the 13.71 mm² fixed shares | 12.528 | 389.10 |
| 54 panels at 1.90 GHz to restore peak | 12.144 | 361.03 |

Why four planes? At the same byte count, the bank area alone is
`135.79427 × 4 / planes` mm². Even omitting the via fields, taking
the larger of this and the logic area and rounding to 48 µm gives
$482.82 for two planes and $370.25 for three. Five already cost
$425.96 at the logic floor. These are bounds for this layout and
wafer law, not alternative machine bids.

The scorer charges the DRAM yield term once. Applying that term
independently to all four planes gives **$523.57** here versus
**$483.25** for #454. That change reverses the ranking. The model
also uses a 10 nm class wafer proxy for 1γ. At $7,000 per DRAM
wafer this card costs $380.69. At 94% bond yield and the original
$5,992 wafer it costs $362.27.

### Can it be cooled?

Peak modeled power is **197.18 W per device**, about 138 W/cm².
Include 26.65 W of idle, sequencing, vector and fabric load, even
where the allowances may overlap. Charge all 15 transceivers, the
entire SRAM rate and the modeled DRAM path. This transfers energy
per operation across different designs. The memory-controller,
refresh and idle estimates need validation. For example billing
the raw 6,144 GB/s rather than 5,760 adds 2.37 W at 0.77 pJ/bit.

Use a lidless liquid jet cooler. [Wei et al., Table 3](https://doi.org/10.1016/j.applthermaleng.2019.114535)
give an area-normalized cooler resistance of 0.27 cm² K/W at
1 L/min across two 8 mm × 8 mm test chips at 50 W each. Transferring
that value requires roughly 1.12 L/min **per stack** at the same
flow per area, a suitable manifold and extrapolation to higher flux.
Add four [hybrid interfaces](https://doi.org/10.3390/electronics14132682)
at 1.2 mm² K/W each and the resistance of
[100 µm logic and four 50 µm dies at 130 W/(m K)](https://arxiv.org/pdf/2612.32492#page=3).
Treat the full power as crossing all five dies.

At a specified 25 °C inlet with a 10 K allowance for hot spots and
other drops, the [85 °C retention limit](https://arxiv.org/pdf/2604.08044#page=9)
gives `50 × 142.850304 / (27 + 4 × 1.2 + 300 / 130)`, rounded down
to 209.41 W. The selected device reaches **82.08 °C** in this
one-dimensional estimate. Using the same paper's 600 ml/min cooler
resistance of 34 mm² K/W instead gives **91.74 °C**. Even an extra
3 K of hot-spot rise would fail at the chosen flow. The design
depends on the cooling service and on keeping refresh traffic within
the timing and power budgets.

## Reproduce

I ran the sizing and replay on a Ryzen 7 7800X3D under Ubuntu on WSL2,
Python 3.11.16, Rust 1.101.0, a release build of Lamport 0.5.0 on
[0dde64e](https://github.com/inferphysics/lamport/tree/0dde64e14a047a09db50c14a8dd5f6b3499b442a)
with these six files. This is a CPU simulation. No weights, GPU
driver or external inference server are needed.

~~~sh
uv sync --locked --python 3.11 --no-install-project
uv sync --python 3.11 --frozen --no-build-isolation-package lamport
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/split_rows/machine.yaml --prices silicon/n7-split-rows.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --jobs 1 --vary level.card.devices=1,2,4,8 \
  --vary peak.bf16=360.448e12,376.832e12,393.216e12,409.6e12,417.792e12,425.984e12,434.176e12,442.368e12,458.752e12,491.52e12,524.288e12 \
  -o experiments/split_rows/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/split_rows/sizing.json silicon/n7-split-rows.yaml
uv run --no-sync python experiments/split_rows/replay.py
uv run --no-sync pytest -q tests/python/test_split_rows.py
~~~

The grid tries one, two, four and eight devices and 44, 46, 48, 50,
51, 52, 53, 54, 56, 60 and 64 panels. The sizer planned 12 points.
The test independently examines all 44, dropping designs that violate
a silicon rule before asking for a plan. One device spills. Two at
50 panels miss 10 ms. At 51 panels the planner selects TP2 with
zero host storage. Four devices pass but cost twice as much. Only
the selected machine has the full physical accounting here.

To repeat the controls, use the same sizing command with each original
machine and prices, substitute its two lists from `grids` for the two
`--vary` values, write to another file and score with those prices.
Compare `prices_sha256`, `grids` and `results[0].best`.

* [Earlier entry](https://github.com/strongkeep-debug/lamport/tree/4b95cb128496d602b95ce928c0d4a8d8c3d3a58f/experiments/split_rows)
  uses the same three paths at `4b95cb1`, including
  [the earlier silicon file](https://github.com/strongkeep-debug/lamport/blob/4b95cb128496d602b95ce928c0d4a8d8c3d3a58f/silicon/n7-split-rows.yaml).
* [Quartet](https://github.com/luxujing0/lamport/tree/ebb5e85f8abb2fe15dd355c0041cd35b7d74c94a/experiments/stripe_sram/quartet)
  uses its own `machine.yaml` and `prices.yaml` at `ebb5e85`.

Credit to #178 for array area, #216, #344, #377, #394 and #414 for
the wafer and cost models, #421, #437 and #448 for vertical interconnect
and packing checks, #440 for finite queues, #442 for cross-stack
comparisons, and #454 for the four-stage attention schedule, conversion
and accumulator, power and output accounting.
