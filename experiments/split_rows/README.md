# Two stacks, one shared schedule per stack

**$315.93 per card at 9.86759 ms/token** in Lamport. The separate
[replay](replay.py) takes **9.938265 ms** with finite queues, refresh,
the current KV position, a serialized append and the full logits
exchange. Both results are projections for Llama-3.1-70B, 32 requests,
4,096 cached positions, FP8 weights and KV, BF16 compute and no host
spill. The schedule has 61.7 µs to spare.

I kept the two 96-port stacks and their staggered row openings. Each
now has a single sequencer, a short parallel link and smaller memory
banks. The key question is whether the logic **and** the arrays fit
inside the same 11.52 mm square before adding the seal. The logic has
0.475 mm² to spare there. The array needs about 0.58633 Gb/mm²
on the source die. The published **estimate** is 0.59. This assembled design has only been simulated.

| Grid | Stacks | Scribe width | USD/card | Engine ms |
| --- | ---: | ---: | ---: | ---: |
| [Previous TP2](https://github.com/strongkeep-debug/lamport/tree/ac1f6f2d0ea810a92c6352b06fecbcc184312a82/experiments/split_rows) | 2 | 200 µm | 347.55 | 9.85768 |
| [#460 ring](https://github.com/Neutize/lamport/tree/97f9977d6e661ff626035e82ef6ea68add164d0c/experiments/parallel_ring) | 4 | 200 µm | 326.34 | 9.92884 |
| This layout at the previous width | 2 | 200 µm | 321.85 | 9.86759 |
| #460 with only the street changed | 4 | 80 µm | 318.60 | 9.92884 |
| [This grid](sizing.json) | 2 | 80 µm | **315.93** | 9.86759 |

I reran all five grids on one release build. The two original controls
reproduced their price hashes and best rows exactly. Comparing the
published ring with this grid gives a $10.41 difference. Giving both
designs the same cut leaves **$4.50** at 200 µm or **$2.66** at 80 µm
before rounding the totals. The [cost comparison](#why-two-are-cheaper-than-four)
also shows when the four-stack option costs less.

## What fits on a plane

Sixteen columns by six rows of ports occupy 11,520 × 11,520 µm. A port
is 720 × 1,920 µm. With 50 banks per port, 1,240 rows per bank and
2 KiB per row, four planes hold **48,758,784,000 B** per stack.
Start with the 1,280-row bank, four layers and 0.5 Gb/s pins in
[Li et al., ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7).
The 96 ports share their vertical wires across layers.

* [SK hynix](https://news.skhynix.com/en/1c-lpddr6-development-2026/)
  describes a 16 Gb LPDDR6 device on 1c. The LPDDR6 section of
  [SemiAnalysis at ISSCC 2026](https://newsletter.semianalysis.com/p/isscc-2026-nvidia-and-broadcom-cpo)
  projects **0.59 Gb/mm²** using the GDDR7 density change. The
  vendor did not give the die area. I use nominal DRAM Gb as 2³⁰
  bits, so a 16 Gb part holds 2²⁰ rows of 2 KiB. This is a density
  transfer to a custom plane, not an LPDDR link or timing model.
* Use the 83% area fraction including local peripherals from the
  [TechInsights Y52P floorplan](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis).
  The 71% subarray fraction alone would omit local circuitry. The
  transfer across vendors, generations and row organizations is a risk.
* [Wang et al., sections 2.1–2.2](https://www.mdpi.com/2079-9292/12/5/1077)
  describe moving I/O, test and control onto logic, with repeated memory
  blocks and on-die power. Here, common functions must fit the controllers,
  sequencers and fixed area below. The other 17% includes items that
  need replacing, sharing or relocating. Leaving routine functions
  on every die, or simply adding their old areas to logic, costs more.
* A bank needs
  `1240 × 2048 × 8 × 0.83 × 10⁶ / (2³⁰ × 0.59) = 26,617.54 µm²`.
  Give it 144 × 186 = 26,784 µm². Place 5 × 5 banks on either side
  of a 720 × 54 µm bond field. This takes 720 × 1,914 µm, leaving
  6 µm in height. Local wiring must fit the area already counted.
* Reserve a 24 µm rim outside the ports on every edge and include
  it in the logic price. [Dialog, US20200185337A1, Background](https://www.freepatentsonline.com/y2020/0185337.html)
  describes a seal structure of around 20 µm including isolation.
  This leaves 4 µm of allowance per edge. The wafer street is
  separate. The die side is 11,568 µm.

Use the guard and repair idea from [#448](https://github.com/inferphysics/lamport/pull/448).
At 3 µm pitch there are 240 × 18 sites. Discard the outer row
and column on each edge. This fits `floor(238 / 13) × 16 = 288` groups,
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

**Refresh.** Use both 3,331 ns peer exchanges in each layer. Stop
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
the engine with TP2. It still gives 9.86759 ms. Each layer takes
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
handles at most 87 BF16 values/ns. Allow 96 ns of drain including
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

### Shared control

All 96 ports advance together. One fixed program drives the packet
reader and a stripe writer with its own local address and credit
counters. A reader command starts a packet, including its panel
mask. A writer command carries independent enables for the row
command and data burst, so an opening can coincide with a burst on
another plane. At refresh the same address goes to all 96 ports.
There is no general dispatch to independent cores.

`control()` bins the read starts, openings, refresh visits at the
first barrier and burst starts at 1 ns resolution. Over the 25
starting phases the layer body has 2,403 reader ticks and 1,469
to 1,473 writer ticks. No tick needs two read starts, two openings
or two burst starts. In the selected trace no reader tick coincides
with a writer tick either. The 31 refresh visits at the final
exchange are separate, with the reader idle. The head has 2,560
reader and 1,356 writer ticks before gathers. The endpoint counters
expand the regular loops. These checks bound command demand. Clock
distribution, instruction storage, stall propagation and the local
control logic still have to fit the area and pipelining budgets.

## Step time and interconnect

Thanks to [#460](https://github.com/inferphysics/lamport/pull/460)
for the lead on the [ODSA BoW concept, slides 3–6, 12 and 15](https://146a55aca6f00848c565-a7635525d40ac1c70300198708936b4e.ssl.cf1.rackcdn.com/images/19c496c4b550cc30f4bed90fe2f7163ecd8dae0e.pdf).
Use the proposed simultaneous bidirectional Turbo mode on a shared
organic substrate. Each of six slices sends 16 bits in parallel at
16 Gb/s per wire in each direction. Take 90% payload for 172.8 GB/s
each way. A seventh slice goes to a 12 GB/s host bridge. Keep the
traces below 50 mm. The area and energy estimates depend on the
bidirectional proposal. Two unidirectional interfaces would need new
wiring and area checks.

Use an 88 × 88 C4 grid at 130 µm pitch inside the rim. Six 9 × 3
slices plus a 4 × 3 auxiliary block take 58 columns along the facing
edge. The host uses 13 columns on the far edge. Each slice gets 16
data, two clock, one mode, four supply and four return bumps. Allow
four signals and eight supply/return per auxiliary block. This takes
213 positions, 141 signals. The tests check placement and separation.
The remaining positions must handle power and other services.
Trace escape, substrate losses, error rate and power integrity need
layout and electrical validation.

Use a direct full-duplex exchange of the two
partials. Both devices can reduce locally on receipt. Each exchange takes
`200 + ceil(32 × 8192 × 2 / 172.8) + 96 = 3,331 ns`. The 200 ns comes
from the base machine. Consume the receive stream in chunks so that
the last 96 ns need only cover drain. For example two 128 KiB buffers
can alternate without holding the whole peer result.

At each layer retain the larger of the trace body and Lamport's
compute/read floor. Also retain the larger of the two exchanges
and Lamport's sync. The first exchange is inside the trace to
enforce the refresh and reuse dependencies. Subtract its duration
once before taking the body maximum. Keep the second exchange after
the body. Retain 660 µs on the host and all 80 × 5 µs overheads.

* The body ranges from 101,495 to 101,607 ns over starting phases.
  The engine budgets 102,189.65 ns, with 97,678.67 ns of reads at
  the all-stack point. Sync grows from 6,468.15 to 6,662 ns per
  layer, adding 15.508 µs per step.
* Charge 100 + 64 + 24 ns for the append after every layer, adding
  15.040 µs. Do not borrow this time for refresh.
* Store adjacent halves of a vocabulary input on different ports.
  Serialize 32 random two-page reads at 176 ns each, one exchange,
  two stripes of table metadata at 164 ns each and the 512 ns final
  norm, 9.803 µs combined.
* The local head needs 93,688 ns with cold starts between waves.
  Retain the engine's 114,963.36 ns. After each wave, with the reader
  and producer stopped, send all local BF16 logits to the peer.
  For n panels pay `200 + ceil(32 × n × 64 × 2 / 172.8) + 128` ns.
  Across 20 waves this moves 4,104,192 B per direction and adds
  30.326 µs. Allow 128 ns for casting and drain on each wave.
  Further on-host sampling or a full logits transfer to the host
  is outside the workload.

### Timing failures

Each row changes the named inputs in the separate schedule. Changing
the clock, link, bandwidth or panel count also updates the engine
floor. These are timing controls. Only the selected point is priced
with the full layout.

| Change | Time in ms |
| --- | ---: |
| Selected | 9.938265 |
| 50 panels / 52 panels | 10.104389 / 9.885790 |
| 5 peer slices / 7 peer slices | 10.040581 / 9.881227 |
| 6 groups / 5 groups | 9.938265 / 10.130075 |
| Opening hidden by 48 ns / 32 ns / none | 9.979204 / 10.073456 / 10.261872 |
| 110 ns / 120 ns opening, also applied to refresh | 9.979260 / 10.090356 |
| 150 ns refresh / no refresh overlap at 100 ns | 10.117520 / 10.434265 |
| Tail read-modify-write | 9.951385 |
| Tail reread, 48 ns lookahead, 15 ns SRAM and steering | 10.000232 |
| 8 / 9 operations per score | 9.979712 / 10.163312 |
| 66 ns page instead of 64 ns | 10.031860 |
| 33 ns / 34 ns dense issue | 9.978798 / 10.078782 |
| 1.90 GHz | 10.374588 |
| Limit each active dense panel to 70% issue | 12.252553 |

The last row is important. The engine's 70% decode efficiency applies
to the whole product. The replay uses peak issue on **active** panels
and accounts separately for empty panels, drains, attention, stalls
and bandwidth. It needs a near-continuous inner loop. Applying 70%
again inside that loop misses badly. A 52nd panel makes the stock
planner faster but does little for the separate schedule because it
does not remove a wave.

The five-slice engine result alone would pass at 9.96468 ms. Charging
for the full transfers and finite buffers rules it out. A seventh
peer slice could improve the schedule, but spends another 0.38 mm²
of the 0.475 mm² logic headroom. The selected six leave 231 ns
between the end of the refresh sequence and the end of each exchange.

## Why two are cheaper than four

The [price file](../../silicon/n7-split-rows.yaml) has 27 estimates,
eight paper values and one vendor value. Five published ranges use
their midpoints. The scorer counts zero assumed figures. This covers
the priced inputs only. The machine, layout, density transfer and
schedule remain hypotheses.

| Per stack | mm² | Basis |
| --- | ---: | --- |
| 51 panels | 70.125 | 44 × 51 × 32 × 64 / (4 × 128 × 128) |
| Six memory controllers | 30.000 | 16 channels each |
| One sequencer and seven vector blocks | 12.420 | 3.67 + 7 × 1.25 |
| Three non-core shares | 13.710 | 3 × (800 / 16 − 45.43) |
| 11 MiB SRAM | 3.160 | 11.534336 MB at 0.274 mm²/MB |
| Seven slices and two auxiliary blocks | 2.820 | 141 × 0.02 |
| Logic before rim / active area | **132.235 / 132.710** | 11.520 mm square |
| Rim | 1.108 | 11.568² − 11.520² |
| Total / bonded site | **133.344 / 133.819** | 11.568 mm square |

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
count of one Stratum core. The sequencer broadcasts a common
schedule to the local engines. There is no inter-core mesh. Steering,
FP8 conversion, distribution, reductions, test, repair and the
functions transferred off DRAM have to fit the fixed budgets and
the six memory controllers. The next smaller active side in this
layout, 11.472 mm, fails on logic. Charging the seal on the logic
side matters too. Omitting it would let a 52nd panel fit at the
same nominal site cost even though it crosses the active boundary.

Use the [bonded model](../../docs/design/silicon-cost.md) and
`card()` in the replay. The
[ITRS assembly roadmap, wafer singulation](https://www.semiconductors.org/wp-content/uploads/2018/08/2011AP.pdf#page=77)
gives 60–100 µm for a conventional scribe region. I take the midpoint
and assume one aligned street on all five wafers. Alignment, process
monitors, chipping and kerf control may require a wider one. For
area A and `r = 145 / (√A + 0.08)` the integer part of
`π × (r² − √2 r)` gives 431 wafer sites. Keep 5 mm of edge loss.

Logic yield is 88.72%. Multiply by the DRAM term
`0.975 × (1 + 0.00008A)⁻¹⁰`, four bond yields of 0.95 and one
attach yield of 0.99. Combined yield is 62.70%. Divide
`9500 + 4 × (5992 + 1000)` by 431. Add the $10 test charge before
dividing by combined yield. Packaging adds $0.025253 per mm².

| Whole card | Bonded wafers after yield | Tests after yield | Package | Total USD |
| --- | ---: | ---: | ---: | ---: |
| Earlier TP2 at 200 µm | 307.96 | 32.38 | 7.21 | 347.55 |
| #460 at 200 µm | 261.92 | 57.32 | 7.11 | 326.34 |
| This layout at 200 µm | 283.19 | 31.90 | 6.76 | 321.85 |
| #460 at 80 µm | 254.17 | 57.32 | 7.11 | 318.60 |
| This layout at 80 µm | 277.28 | 31.90 | 6.76 | 315.93 |

Numbers round independently. The two larger stacks spend **$23.11
more** on wafers at 80 µm. Avoiding two tests saves $25.43 after
yield. The [KGD proxy](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026)
ranges from $5 to $15 per stack. At $5 the ring wins $289.94 to
$299.99. At $15 the two-stack card wins $331.88 to $347.26. The
crossover is about $8.95. Actual stack test pricing may depend on
area, coverage and retest. The comparison excludes the host, board,
cooling equipment, development and operation.

### Cost risks

The table changes one assumption at a time. These are repricings.
A larger site would need a new timing and power check. In
`footprint()`, enumerate integer bank widths with aspect ratio at
most two. Use the smallest fitting integer height, round both port
dimensions to the bond pitch, keep the guards, then add the seal.
For logic changes round the required active side up to 48 µm steps
and add 48 µm. Never shrink below the selected site.

| Change | Side in mm | USD/card |
| --- | ---: | ---: |
| Density 0.58 Gb/mm² | 11.664 | 321.80 |
| Density 0.57 Gb/mm² | 11.760 | 328.57 |
| Previous 1.30× proxy, 0.5551 Gb/mm² | 11.904 | 337.76 |
| Keep all peripherals on each source die | 12.666 | 392.49 |
| Bond pitch 4 µm | 11.696 | 324.25 |
| Double the number of vertical groups | 11.712 | 325.15 |
| 50 µm seal per edge | 11.620 | 319.23 |
| Restore a second sequencer | 11.712 | 325.15 |
| Restore the earlier 9.45 mm² serial PHY budget | 11.856 | 334.88 |
| Three extra panels for a 1.90 GHz peak target | 11.760 | 328.57 |

The previous proxy used [37.47 mm² per 16 Gb](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report)
and [1.30× bits per wafer](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1).
Taking that same density here loses to the ring. So does applying
the DRAM yield term independently to all four planes at a common
80 µm street, **$465.88 versus $404.81**. The scorer applies it once.
The 1c manufacturing cost is a 10 nm class proxy. A $7,000 wafer
gives $345.77 for this card. At the original price but 94% bond yield
it costs $329.30.

### Can it be cooled?

Peak modeled power is **187.37 W per device**, about 140 W/cm².
This includes 24.68 W of idle, sequencing, vector and fabric load
even where those overlap. Charge all seven slices at the full
512 Gb/s each, both directions at each end. The 0.7 pJ/bit proxy
becomes 1.70 pJ/bit on 184.8 GB/s of modeled traffic, rounded up.
Charge full SRAM bandwidth. If all 6,144 GB/s of raw DRAM traffic
cost 0.88 pJ/bit instead of billing 5,760 at 0.77, that adds 7.77 W
and drives the temperature estimate to 84.74 °C. Refresh, idle,
controller and distribution power all need validation.

Use a lidless liquid jet cooler. [Wei et al., Table 3](https://doi.org/10.1016/j.applthermaleng.2019.114535)
give an area-normalized cooler resistance of 0.27 cm² K/W at
1 L/min across two 8 mm × 8 mm test chips at 50 W each. Transferring
that value requires roughly 1.05 L/min **per stack** at the same
flow per area, a suitable manifold and extrapolation to higher flux.
Add four [hybrid interfaces](https://doi.org/10.3390/electronics14132682)
at 1.2 mm² K/W each and the resistance of
[100 µm logic and four 50 µm dies at 130 W/(m K)](https://arxiv.org/pdf/2612.32492#page=3).
Treat the full power as crossing all five dies.

At a specified 25 °C inlet with a 10 K allowance for hot spots and
other drops, the [85 °C retention limit](https://arxiv.org/pdf/2604.08044#page=9)
gives `50 × 133.818624 / (27 + 4 × 1.2 + 300 / 130)`, rounded down
to 196.17 W. The selected device reaches **82.76 °C** in this
one-dimensional estimate. Using the same paper's 600 ml/min cooler
resistance of 34 mm² K/W instead gives **92.56 °C**. Even an extra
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

To reproduce the controls, use each machine, grid and price file
in its own directory. Substitute the two lists from `grids` for
the `--vary` values and compare `prices_sha256` and `results[0].best`.

* [Earlier TP2](https://github.com/strongkeep-debug/lamport/tree/ac1f6f2d0ea810a92c6352b06fecbcc184312a82)
  uses the same three paths at `ac1f6f2`.
* [Parallel ring](https://github.com/Neutize/lamport/tree/97f9977d6e661ff626035e82ef6ea68add164d0c/experiments/parallel_ring)
  uses `machine.yaml`, `prices.yaml` and `grid.json` at `97f9977`.
* For the two common-width controls copy only the
  `wafer_bonded.scribe_mm` block, including range where present
  and source, from the opposite price file. Keep each original
  machine and grid. Run sizing again before scoring.

Credit to #178 for array area, #216, #344, #377, #394 and #414 for
the wafer and cost models, #421, #437 and #448 for vertical interconnect
and packing checks, #440 for finite queues, #442 for cross-stack
comparisons, and #454 for the four-stage attention schedule, conversion
and accumulator, power and output accounting. Thanks to #460 for the BoW source and
for the new comparison at 48 ports.
