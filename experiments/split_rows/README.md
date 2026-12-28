# Four stacks with four memory planes and 60 pairs of channels

[Machine](machine.yaml) · [Prices](../../silicon/n7-split-rows.yaml) · [Search result](sizing.json) · [Replay](replay.py) · [Tests](../../tests/python/test_split_rows.py)

**$386.18 for the four packaged stacks and 9.70980 ms/token** on the
[Challenge 8 workload](../../HACKATHON.md#8-design-the-cheapest-chip).
The engine serves 32 concurrent Llama-3.1-70B requests at context 4,096
with TP4, DP1, PP1, FP8 weights and KV, and BF16 compute. That gives
3,296 tokens/s in aggregate. A separate schedule with finite buffers
takes **9.78905 ms**. Both are predictions for a hypothetical design.

The question after [#437](https://github.com/inferphysics/lamport/pull/437)
was whether buying a fourth memory wafer could save money. At the old
footprint the fourth plane takes cost from $423.60 to $530.71. To make the extra wafer
pay for itself, both the memory and the logic have to shrink. I kept
the same total storage and paired channel width, changed the bank geometry
and moved from wide arrays to paired 32 × 64 panels. The smaller
footprint gives **688 sites per wafer, up from 504**.

The largest uncertainty is how much arithmetic fits in the
logic area at 2 GHz. At 1.75 GHz a redesign restoring the same peak
already costs $410.46. The schedule also needs a dedicated path for
weights, fast local vector operations and buffering across requests.

## Comparisons

| Entry | Devices | DRAM planes | USD | ms/token |
| --- | ---: | ---: | ---: | ---: |
| [#437](https://github.com/inferphysics/lamport/pull/437) | 4 | 3 | 423.60 | 9.86008 |
| [#442](https://github.com/inferphysics/lamport/pull/442) | 4 | 3 | 420.21 | 9.79560 |
| [#440](https://github.com/inferphysics/lamport/pull/440) | 4 | 3 | 413.40 | 9.82774 |
| [#448](https://github.com/inferphysics/lamport/pull/448) | 4 | 3 | 409.32 | 9.91555 |
| [#454](https://github.com/inferphysics/lamport/pull/454) | 4 | 3 | 399.15 | 9.84562 |
| Here | 4 | 4 | 386.18 | 9.70980 |

I reran the first four controls on `1c042c7`. The winning point, grid
and price file hash matched in each case. I used each entry's own
machine, prices and grid. For #437
use [the original files](https://github.com/inferphysics/lamport/tree/922206fbbe4b0ccab9afa8d0aa060a33f3dd4f59/experiments/split_rows).
The other three base grids are in [paired_planes](../paired_planes/folded.json),
[kv_stripes](../kv_stripes/sizing.json) and [cold_rows](../cold_rows/sizing.json).
I also reran the [#454 inputs](https://github.com/luxujing0/lamport/tree/e65c94e97e735d5d2bc92725e479685e1b0444b0/experiments/stripe_sram/trident)
on that build. The savings relative to #437, #448 and #454 are
$37.42, $23.14 and $12.97.

### Isolate the wafer trade

Hold the prices, bonding, packaging and yield parameters fixed. Each
wafer site must contain the larger of the logic floor and the memory
footprint. The [bonded model](../../docs/design/silicon-cost.md)
gives this comparison. The middle rows are cost bounds only.

| Logic floor mm² | Memory mm² | Planes | Site area before scribe mm² | Card USD |
| ---: | ---: | ---: | ---: | ---: |
| 112.0518 | 112.7844 | 3 | 112.7844 | 423.60 |
| 83.1739 | 112.7844 | 3 | 112.7844 | 423.60 |
| 112.0518 | 83.4482 | 4 | 112.0846 | 527.33 |
| 83.1739 | 83.4482 | 4 | 83.4482 | 386.18 |

Round the side up to 3 µm. On the last row, a 9.135 mm die plus the
0.2 mm scribe gives 688 sites within the 145 mm usable radius.
The combined yield is 68.2563%. In [replay.py](replay.py), each
stack costs `((9500 + 4 × (5992 + 1000)) / 688 + 10) / yield` plus
`83.448225 × 0.025253` for packaging. The $10 test charge is the
midpoint of the [KGD range](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026).
The CLI also prints the standalone logic yield, about 93%.

Holding the logic and cost terms fixed, even an ideal memory layout
cannot reduce the side below `ceil(sqrt(83.173858944) / 0.003) × 0.003`
= 9.120 mm. That would give 691 sites and $384.59 at four planes.
Saving the last $1.59 would leave less than 0.001 mm² of logic slack.
I kept the wider corridor and two rows of banks on each side.

The scorer applies the combined DRAM wafer and defect yield once.
Charging 0.912238 independently on each of the other three planes too
raises this result to $506.03. The other entries would also need
repricing under that rule. Costs exclude the host, board, cooling
and development.

## Memory layout and data paths

Start from [ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7)
for four planes, a 2 KiB physical row, 1,280 rows per bank and 0.5 Gb/s
per pin. Use 1,232 rows and 2,400 banks per plane here. Stacking shares
the same vertical wires across all four planes.

1. [TechInsights](https://www.techinsights.com/blog/micron-y52k-d1b-16-gb-ddr5-dram-transistor-characterization)
   reports a 36 mm² die for a 16 Gb Y52K device, including peripheral
   area. [Micron, page 1](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1)
   compares 16 Gb DDR5 on 1γ and 1β and reports over 30% more bits per
   wafer. I use 1.30 as a density proxy. Yield and edge losses also
   affect bits per wafer.
2. Allow `36 × 1232 / (2^20 × 1.30) = 0.0325364 mm²` per bank. Round
   up to 48 × 76 sites on a 3 µm grid, or 0.032832 mm². A pair has
   two rows of ten banks on either side of the wiring corridor.

~~~text
             480 pitches           55             480 pitches
      0  1  2  3  4  5  6  7  8  9 |  vias  |  0  1  2  3  4  5  6  7  8  9
     10 11 12 13 14 15 16 17 18 19 |        | 10 11 12 13 14 15 16 17 18 19
       half A, 512 data pins                  half B, 512 data pins
                   1,015 × 152 sites, three across and twenty down
~~~

3. Use 3 µm hybrid bonds and twin vias following
   [Wang et al. §§2.2–2.2.1](https://www.mdpi.com/2079-9292/12/5/1077).
   Via spacing through silicon needs its own justification.
   [Arnaud et al.](https://doi.org/10.1557/mrc.2020.77) describe a
   2 µm thin-TSV process on a three-wafer test stack. I estimate 3 µm
   for both via and bond spacing here. The five-wafer process, routing
   and yield at this pitch are unproven.
4. Keep six sites clear on each side and one at each end. This leaves
   `43 × 150 = 6,450` sites. Following [#421](https://github.com/inferphysics/lamport/pull/421),
   budget supply and return per data pin. Add 64 control connections
   per side and duplicate each connection. That needs
   `2 × (3 × 1024 + 128) = 6,400` sites. Only 50 remain. Equal halves
   can each use 43 × 75 sites. A site count alone cannot show current
   capacity or routing feasibility.
5. The plane spans 3,045 × 3,040 sites. Square up on the longer side.
   Banks occupy 78.7968 of 83.448225 mm². The stack has
   `120 × 20 × 4 × 1232 × 2048 = 24,222,105,600` bytes (23,100 MiB).

Two [Stratum controllers, Table 4](https://arxiv.org/pdf/2604.08044#page=10)
serve 30 pairs each out of 32 wide ports. I keep the paired command from
#437, with bank selectors and enables for the two sides. Allow one side
to issue by itself or both to issue at once. Each side opens 20 banks
(40 KiB) and serializes 2 KiB per bank at 32 GB/s. Even with staggered
issues a pair needs at most two bank transfers per 64 ns on average.
Area scaling by port count assumes this command rate is available.

Ten 4 KiB pages at 128 ns each plus a 100 ns opening gap give 29.68 GB/s
per side. Budget 28.8 GB/s (90% of raw), 3,456 GB/s total. The gap
is a trial value from the stock path latency. A full row can tolerate
142.22 ns at that budget. Partial rows have less room.

## Where all the pages go

The optimizer uses 5.977 MB of SRAM for payload. For the schedule I move
all weights and KV to the stack and reserve SRAM for scratch. A second
`CostModel.step` for this placement also gives 9.70980 ms. Both use
zero host bytes.

For a 4 KiB page p use `pair = p % 60`, `side = (p // 60) % 2` and
`slot = (p // 120) % 10`. Divide `p // 1200` by four to get row and die.
A page joins banks `slot` and `slot + 10`. The replay inverts all
5,913,600 addresses from both banks. The first unavailable page under
the engine's 5% reserve is on row 1170 of die 1, slot 6 (zero based).

| Region in order | Pages | Derivation per stack |
| --- | ---: | --- |
| KV | 80 × 16,384 | 32 requests × 4,096 positions × 2 local heads × 128 × 2 B per layer |
| Weights | 80 × 52,228 | 2 for a norm, 5,120 QKV, 4,096 O, 2 for a norm, 28,672 gate/up and 14,336 down |
| Untied tables | 2 × 64,128 | 128,256 × 8,192 B per table divided four ways |
| Scaling check | 686 | 1,404,448 BF16 scales packed consecutively |
| Unassigned | 18 | 5,617,920 pages inside the limit |

The first three rows match the engine's 23,008,116,736 bytes.
For a capacity check beyond the score, store a BF16 scale per 128 × 128
matrix block and one per norm. This gives 1,280 + 1,024 + 7,168 + 3,584 + 2
per layer. Use 128 positions × 128 elements per scale for KV, separately
for K and V on each local head and request. This adds 4,096 per layer.
The two vocabulary shards each take 64 × 251 including the partial
block. Pack all scales together. Each layer or table occupies at most
ten consecutive pages including a boundary page.

The remaining space is only **72 KiB per stack**. The check covers a
fixed 4,096-position step with a write into that storage. A longer
context, finer scaling or extra metadata can break the fit. This says
nothing about the model's accuracy under block scaling.

### Why reorder KV?

Each page holds K and V for one head of one request for 16 positions.
Assigning 512 consecutive pages to each request repeats the starting
port every 15 requests, since `gcd(512, 120) = 8`. Three requests
can wait for one side on the same write.

Instead, split 32 requests into four groups of eight. Stream one group
at a time for 128 positions. Within the group rotate the eight 16-token
rows by `1 + group`, then order by request and head. For the last
position, group g starts at port `(128g + 16g) % 120 = 24g` relative
to the window, and uses the next 16 ports including that one. Each
row advances by 16 ports. A wrap subtracts 128 from a group offset.
This can narrow a gap from 24 to 16, still enough for both groups.
The test checks all eight rows, 80 layers and both heads. Each new
128-position window adds the same 512-page offset to all requests.

The table varies only the port width and page order. Merge writes to
the same open row. Charge 100 ns per opening and 57.6 or 28.8 GB/s per
port. Take the worst case in each column across all layers and all 256
page positions. Each position writes 64 pages.

| Order | Ports | Busiest port, pages | KiB opened | Write ns | Full layer read ns |
| --- | ---: | ---: | ---: | ---: | ---: |
| By request | 60 | 3 | 5,120 | 513.33 | 20,984.44 |
| By request | 120 | 3 | 2,560 | 726.67 | 20,984.44 |
| Rotated | 60 | 2 | 5,120 | 342.22 | 20,984.44 |
| Rotated | 120 | 1 | 2,560 | 242.22 | 20,984.44 |

The original ordering actually favors the wide port. The split saves
100 ns on the worst rotated write. In a full scan, 274 transfers at
the busiest wide port cost the same as 137 at a half port. I assign
no scan speedup or engine credit to this layout.

## Scheduling a step

Use 14 pairs of 32 × 64 panels at 2 GHz, two operations per multiply
and add, for 229.376 BF16 TFLOP/s. One pair spans a 128-column block.
I adapted the finite queues from [#440](https://github.com/inferphysics/lamport/pull/440)
and used [#448](https://github.com/inferphysics/lamport/pull/448) to
check for omitted attention, vocabulary, and ring traffic.

**Dense products.** Store FP8 weights as 64 × 64 pages, ordered by
output tile, 64-row group, then panel. Tile at 1,792 columns including
partial final tiles. The K × N shapes are 8192 × 2560, 2048 × 8192,
8192 × 14336, 7168 × 8192 and 8192 × 32064. Read the two norms
separately. Each side has three slots and can start the next transfer
when the bus and its slot are both free. Include the first opening on
each side and every subsequent change of stripe. Retain each page
through 64 cycles of consumption. Add 5 ns SRAM latency, seven routing
stages and 31 + 63 drain cycles per tile.

At most 28 slots feed 64 B each per 2 GHz cycle, 3.584 TB/s. At the
same time all 120 ports may be writing 16 B each per cycle, 3.84 TB/s.
Use separate slot banks, with writes only to released slots. The
activation port sees at least `64 × (K + tile width)` bytes per tile
at 6 TB/s. The shared case adds the weight write and read to that
port. The dedicated design depends on the banking, pipelined FP8
conversion, activation fanout and a seven-stage rotation network.

**Attention.** A 512 KiB cohort covers eight requests, two KV heads per
request, eight query heads per KV head and 128 positions. Issue 128
cohorts per layer. A port waits for its previous transfer and the SRAM
slice assigned to this cohort. The last transfer gates issue. Retire
the slice after four ticks. The four groups return in the same order
each window, so a request sees its prior output before the next update.

1. Compute QK on eight panels. Split each panel into four independent
   eight-row blocks, with two blocks across the 128 output columns of
   each KV head. Allow 128 inner cycles, 7 + 63 fill and drain cycles,
   seven routing cycles and 5 ns.
2. Budget eight vector operations per score for the maximum, exponent,
   sum and scaling work. At 0.96 TFLOP/s for two [ATLAS vector blocks](https://arxiv.org/pdf/2604.08044#page=7),
   16,384 scores take 136.53 ns. This is an operation allowance.
   Special-function throughput and reduction latency could dominate.
3. Run PV on another eight panels concurrently with a later QK. Two
   groups of 16 heads each consuming 128 FP8 values per cycle would
   need 8.192 TB/s in a burst. Stage half of each operand locally.
   That leaves 4.096 TB/s during the 64 ns inner loop. Refill the two
   128 KiB staging tiles between products at 6 TB/s plus 10 ns for
   latency and routing (53.69 ns total).
4. Combine with the running maximum, sum and weighted output. Keep
   scores, query, reduction state and partial outputs local. These
   updates need local reduction and rescale paths on the remaining
   panels while the vector blocks serve the next cohort. Their
   throughput and control are design requirements. One 137 ns tick
   is the largest of the panel, vector and transfer budgets rounded
   up to a half ns. Keep the last four cohorts for the 64 tail writes.

**Other costs.** Use [112 Gb/s RX/TX pairs](https://doi.org/10.1109/JSSC.2023.3313524).
Eleven transmit to the next device and receive from the previous one
at 90% payload, 138.6 GB/s. A twelfth gives the host 12 GB/s. Each
32 × 8192 BF16 reduction takes six 200 ns hops plus 1.5 payloads,
6.8741 µs. Keep both reductions every layer. Serialize 32 two-page
input lookups and add an input reduction. Charge the entire output
gather after the local head, three hops plus 6,156,288 B (45.018 µs).
Consume incoming chunks through two ring buffers.

Keep the engine's 660 µs host cost and 5 µs layer overheads. Serialize
the products, attention, normalization and pointwise work. Allow five
operations per element for each norm with residual and for SiLU with
gating, four per local QKV element for rotation. The replay keeps the
engine's larger of compute and read as a floor in each layer and
charges any excess. It also checks the output projection separately.

### Buffer and timing limits

With three slots per side, scratch use is **4,813,312 B** during the
dense layers, **5,943,296 B** in attention and **5,390,848 B** in the
output head. The engine allows 5,976,883 whole bytes. These are separate
lifetimes in the same 6 MiB.

- Keep a 512 KiB residual, two 128 KiB ring buffers and ten scale pages
  throughout. Projection also needs a second residual, 1,474,560 B in
  queues, 53,760 B in steering registers and two FP32 output tiles.
  Allow QKV, O, both MLP branches and a partial output in the layer
  workspace. Reuse it for a 32 × 32064 BF16 logits buffer at the head.
- In attention reuse projection storage for eight 512 KiB slices,
  a BF16 query, four FP32 score tiles, FP32 output, running maxima and
  sums, and two 128 KiB staging tiles. This leaves only 33,587 B.
  Six slices give the same nominal time, four miss the target.
  Dynamic storage reuse and multi-bank routing need a physical design.

| Change to schedule | ms/token |
| --- | ---: |
| Three slots, dedicated queues, 32 GB/s bursts, 100 ns opening | 9.78905 |
| Two slots | 9.78905 |
| One slot | 11.22509 |
| 150 ns opening | 9.83560 |
| 200 ns opening | 10.08689 |
| Shared weight and activation port | 10.43358 |
| 31.25 GB/s bursts | 9.78940 |
| 28.8 GB/s including openings | 9.77927 |
| 28.8 GB/s plus 100 ns openings | 10.18650 |
| Four KV slices | 10.35826 |
| Read the tail pages again before writing | 9.78905 |
| Ten vector operations per score | 9.87100 |
| Twelve vector operations per score | 10.22693 |
| Cap every dense tile at 70% | 11.62582 |

The stored machine uses an effective bandwidth and a 70% layer compute
efficiency. The replay permits bursts above those rates while preserving
the engine time floor. Enforcing either figure as a hard local limit
can change the outcome. Compared with eight operations per score, the
ten-operation case spends two more on local reductions or rescaling.
The estimates do not establish that FP32 state updates can run at the
FP16 vector rate. The tail reread fits inside the layer floor.

## What would change the ranking?

### Density, pitch and yield

[EE Times](https://www.eetimes.com/micron-drives-down-dram-power/)
identifies 1γ as a sixth-generation 10 nm-class DRAM node.
Use the [AccelStack process table](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
at 10 nm for wafer cost and defects and the nearest available 0.975
wafer yield at 16 nm. The $5,992 is a process proxy. At this geometry
the price crosses a fixed $399.15 between $6,372 and $6,373 per memory
wafer and $409.32 between $6,671 and $6,672. Changing the bond yield from 95% to 92.5% raises the result
to $428.70.

For the following table, keep the 3 × 20 group grid, two rows of ten
banks per half and all connection and guard counts. For each integer
bank height h, round the bank width up and choose the corridor width
`12 + ceil(6400 / (2h − 2))`. Use the smallest enclosing square.
The search stops when height alone exceeds the current upper bound.

| Density gain | Pitch µm | Die side mm | USD at $5,992 |
| ---: | ---: | ---: | ---: |
| 1.3000 | 3 | 9.135 | 386.18 |
| 1.2750 | 3 | 9.240 | 395.23 |
| 1.2500 | 3 | 9.315 | 401.75 |
| 1.2375 | 3 | 9.360 | 405.45 |
| 1.2250 | 3 | 9.480 | 416.23 |
| 1.2000 | 3 | 9.486 | 416.86 |
| 1.0000 | 3 | 10.350 | 501.35 |
| 1.3000 | 4 | 9.440 | 412.93 |
| 1.3000 | 6 | 9.936 | 459.23 |

[Austin Lyons](https://www.chipstrat.com/p/build-your-own-dram-supply-model)
estimates 0.55 Gb/mm² for 1γ. Relative to 16 Gb / 36 mm² this is
1.2375×. A density or pitch revision would affect other entries too.

### How fast must the panels run?

[Jouppi et al., Tables 1 and 7 and Fig. 6](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf)
give a 7 nm TPUv4i with four 128 × 128 arrays, 11% of a die under
400 mm² and a 1.05 GHz clock. I take 44 mm² as an upper estimate for
those arrays and transfer the **area per MAC** to 57,344 MACs.
The clock comes from a separate 7 nm design,
[Tesla D1, Hot Chips 2024 p. 13](https://hc2024.hotchips.org/assets/program/conference/day2/17_HC2024_Tesla_TTPoE_v5.pdf#page=13),
which reports BF16 at 2 GHz. The combined area, frequency and smaller
array geometry here have not been demonstrated together.

Logic area is 38.50 mm² for arrays, 20.08 for two controllers, 7.56
for twelve links and 1.7239 for SRAM. The remaining 15.31 covers two
vector blocks, one shared sequencer and twice the ATLAS fixed area
per core. The [price file](../../silicon/n7-split-rows.yaml) gives
the sources. Only **0.2744 mm²** separates logic from memory. The
SRAM area is based on a high-density macro. It does not establish
the access paths or wiring at this clock.

Here are area-only bounds. For a slower clock f in GHz use
`2 × ceil(28 / f)` panels to regain at least the same compute peak.
At fixed frequency each additional panel costs 1.375 mm². Use the
larger of logic and memory, round the side up to 3 µm and reprice
with `card(side**2)`. The wider designs need their own timing checks.

| Change | Side mm | USD |
| --- | ---: | ---: |
| 1.90 GHz, 30 panels | 9.270 | 397.61 |
| 1.75 GHz, 32 panels | 9.417 | 410.46 |
| 1.60 GHz, 36 panels | 9.705 | 436.93 |
| 1.05 GHz, 54 panels | 10.908 | 562.97 |
| Double the SRAM area | 9.216 | 392.96 |
| Add 10% to the array area | 9.330 | 402.97 |
| Add a second 3.67 mm² sequencer | 9.321 | 402.34 |
| Add a 6.60 mm² network | 9.477 | 416.18 |
| Fully independent controllers, two more 32-port blocks and fixed shares | 10.602 | 528.53 |

The silicon file counts 25 estimates and
zero figures tagged assumed. The selected static power scales with
area, and the scorer reports about 98 W per device. The logic would
dissipate about 1.17 W/mm² if all that power were on the logic die.
Power supply, heat removal through four memory planes, redundancy and
refresh still need validation.

The stock planner stays at 9.70980 ms when stack bandwidth drops 10%.
Dropping only ring bandwidth by 10% gives 9.81068 ms. Dropping only
compute by 10% gives 10.54869 ms. Joint 3% and 4% drops give 9.97139
and 10.06221 ms respectively.

## Reproduce

Use a release build of Lamport 0.4.0 on
[1c042c7](https://github.com/inferphysics/lamport/tree/1c042c745931b460b6595d71275816eb29025e6c)
with this change. I ran the sizing on a Ryzen 7 7800X3D, Ubuntu on
WSL2, Python 3.11.16. This is CPU simulation. No GPU driver or model
weights are needed. I used a separate Cargo target directory for the
clean build and a single sizing job.

The grid combines two or four devices with 10, 11, 12, 13, 14, 15, 16,
18 or 20 panel pairs. The larger sizes test cost growth. The sizing
grid search evaluated nine points and the test tries all 18. Two
devices need the host. The replay also checks 27 and 29 panels off
the paired grid. Panel count affects partial tiles and queue timing. Twenty-seven would pass the stock
planner but fail the separate schedule.

| Panels | All-stack engine ms | Schedule ms |
| ---: | ---: | ---: |
| 26 | 10.29057 | 10.36982 |
| 27 | 9.98943 | 10.06868 |
| 28 | 9.70980 | 9.78905 |
| 29 | 9.44946 | 9.72294 |
| 30 | 9.20647 | 9.85210 |

```sh
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/split_rows/machine.yaml --prices silicon/n7-split-rows.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --jobs 1 --vary level.card.devices=2,4 \
  --vary peak.bf16=163.84e12,180.224e12,196.608e12,212.992e12,229.376e12,245.76e12,262.144e12,294.912e12,327.68e12 \
  -o experiments/split_rows/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/split_rows/sizing.json silicon/n7-split-rows.yaml
uv run --no-sync python experiments/split_rows/replay.py
uv run --no-sync pytest -q tests/python/test_split_rows.py
```

To rerun the first four comparison rows, use the unmodified
base. Substitute each row's machine and silicon file below, and use
the two lists in its JSON `grids` for the two `--vary` arguments.
Write the results to a separate file. Compare `results[0].best`,
`grids` and `prices_sha256`. The number of explored points can
change with job count and pruning.

| Entry | Machine and grid under experiments | Price file under silicon |
| --- | --- | --- |
| #437 | split_rows/machine.yaml and sizing.json | n7-split-rows.yaml |
| #442 | paired_planes/folded.yaml and folded.json | n7-folded-pairs.yaml |
| #440 | kv_stripes/machine.yaml and sizing.json | n7-kv-stripes.yaml |
| #448 | cold_rows/machine.yaml and sizing.json | n7-cold-rows.yaml |

For #454 use `machine.yaml` and `prices.yaml` from the linked directory
at `e65c94e`, with `level.card.devices=2,4,8` and
`peak.bf16=193.536e12,206.4384e12,219.3408e12,232.2432e12,245.1456e12`.

Thanks to #178 for the TPUv4i area method, #216, #344, #377, #394
and #414 for silicon and ring models, #421 for the via check, #433
and #435 for layer comparisons, #436 for port and vocabulary checks,
#440 for the finite queues, #442 for comparisons across stack counts
and #448 for the attention, tail and output traffic checks.
