# Four stacks, 55 pairs of DRAM channels per stack

[Machine](machine.yaml) · [Prices](../../silicon/n7-split-rows.yaml) · [Search result](sizing.json) · [Replay](replay.py) · [Tests](../../tests/python/test_split_rows.py)

**$531.39 for one card at 9.565898 ms/token** in the Challenge 8 engine.
This is a hypothetical design for the specified decode step. The important
saving comes from building and testing four larger stacks. Splitting a
1,024-pin channel into two independent 512-pin channels helps some short
reads, but buys no extra bandwidth. I get the same price and engine time
for an equal-footprint full-width control.

## Where the saving comes from

| Entry | Stacks | DRAM layers | USD/card | ms/token | Silicon figures tagged assumed |
| --- | ---: | ---: | ---: | ---: | ---: |
| [#216](https://github.com/inferphysics/lamport/pull/216) | 8 | 7 | 599.91 | 9.8982 | 1 |
| [#414](https://github.com/inferphysics/lamport/pull/414) | 8 | 5 | 662.00 | 9.2102 | 0 |
| [#433](https://github.com/inferphysics/lamport/pull/433) | 8 | 4 | 603.74 | 9.2102 | 0 |
| [#435](https://github.com/inferphysics/lamport/pull/435) | 8 | 3 | 545.53 | 9.2102 | 0 |
| Here | 4 | 3 | 531.39 | 9.5659 | 0 |

The first three rows are published controls with different cost inputs.
The last two use the same wafer prices, defect rates, test and bond
costs. At 8.91 mm a side, #435 has 725 complete stack sites per wafer
and 72.34% combined yield. Here 12.21 mm gives 376 and 64.33%. The
yield-adjusted test bill falls from $110.58 to $62.18 per card. The
other costs absorb most of the difference. The result depends strongly
on the [published $5 to $15 test range](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026).
At $5 per stack, this card costs $500.30 and #435 costs $490.24.
At $15 the totals are $562.47 and $600.82. The order flips between
$7.07 and $7.08. To reproduce, add `(test - 10) × stacks / yield`
to each unrounded total ($531.386502 and $545.531943) using yields
0.643333 and 0.723429 respectively. The scored runs use $10.
Neither total includes a board, cooling system or host.

## Geometry

* [ATLAS, §§2.2, 3.1 and Table 3](https://arxiv.org/pdf/2604.08044)
  gives the 3 µm pitch, 1,280 rows of 2 KiB per physical bank and
  0.5 Gb/s per pin. Change the number of banks in a logical row and
  the interface width. As in Fig. 3, banks in the same channel share
  a bus. One physical bank supplies data at a time.
* TechInsights measures [37.47 mm² including seals](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report)
  for the Micron Y52P. Use the [16 Gb capacity](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis)
  and the entire planar die, including periphery. That gives
  `37.47 × 2.5 / 2048 = 0.0457397461 mm²` per 2.5 MiB bank.
  The custom bonded array could need more area.
* Each bank occupies 58 × 88 pitch units. Four strips of seven banks
  make one port on each plane. Give each strip a band of four pitch
  rows. That is 1,624 sites, enough to budget 512 data, 512 supply,
  512 return and 88 for control or clearance. All four bands share
  one data rate across the three dies. One extra column and two extra rows give 407 × 370
  units per port. A 10 × 11 array gives a 4,070 × 4,070 square.
  Pair horizontal neighbors. The full-width control joins two bands
  for 3,248 sites per strip, of which 3,072 go to data, supply and return.
  This counts possible vertical sites. Routing and timing remain open.
* On each die, 110 × 28 = 3,080 banks occupy 140.8784 mm² at planar
  density. Charge 149.0841 mm² for each of the three dies and the
  logic below them. The [three-layer point in DeepStack, Fig. 14](https://arxiv.org/pdf/2604.04750#page=11)
  buys capacity only. There are 23,100 MiB per device.
* Pay for three 32-port controllers and one 16-port controller at
  full width using [ATLAS, Tables 3 and 4](https://arxiv.org/pdf/2604.08044#page=10).
  Allocate 32 + 32 + 32 + 14 ports. Two remain idle. At half width
  each port gets 31.25 GB/s, half the 1 TB/s per 16 channels of
  Table 3. This is below the 32 GB/s pin ceiling. Both organizations
  deliver at most the budgeted 3,437.5 GB/s at once.

## A placement in whole pages

A 4 KiB page consists of two successive 2 KiB transfers. For page
`p`, number the pairs by `p % 55` and the two sides by `(p // 55) % 2`.
In each 770-page stripe each side gets seven pages. Divide
`p // 770` by six to get the row and the index of one of two bank
groups on each of three dies. Within a group use column
`(p // 110) % 7` in both strips. Thus a page stays within one
28 KiB activation. The full-width control activates both sides
as one 56 KiB row. The replay inverts the map from either bank for
all 5,913,600 pages on a device.

The engine uses some SRAM for the first layer's KV. A second call to
`CostModel.step` places everything in stacked DRAM. It has the same
time and leaves all 16 MiB of SRAM available. With tensor parallelism
four, the [model dimensions](../../models/llama-3.1-70b/config.json)
give the following layout per device.

| Region in address order | Pages | Derivation |
| --- | ---: | --- |
| KV | 80 × 16,390 | 32 requests × 4,096 positions × 2 KV heads × 128 × 2 bytes, plus six pages per layer |
| Weights | 80 × 52,228 | two replicated norms of two pages each, then 5,120 QKV, 4,096 O, 28,672 gate and up, 14,336 down |
| Input and output tables | 2 × 64,128 | 128,256 × 8,192 bytes per table divided four ways |
| Left inside the 95% limit | 224 | 5,617,920 allowed pages less 5,617,696 assigned |

K and V take one byte each. The six slack pages align successive
KV layers to a multiple of 110. In each layer each request gets
512 consecutive pages. The weight order in the replay places a norm
before each of attention and the MLP. Before padding the assigned
bytes match the engine's 23,008,116,736 exactly. Host traffic for
weights and KV is zero. This is a tight fit for one workload.
Extra quantization metadata, allocator slack beyond the reserve or
a longer context could change the result.

## When two ports help

Use one queued read of the first *k* pages from each request in a
layer. Group accesses to the same row. Charge each port one opening
gap per distinct stripe plus its serialized page transfers. Take the
slowest port and the maximum across all seven starting phases
(`16390 mod 770 = 220`). At a trial gap of 100 ns, a page takes
65.536 ns to transfer on a full port and 131.072 ns on a half port.

| k | Full / split busiest pages | Full / split KiB activated | Full / split time (ns) |
| ---: | ---: | ---: | ---: |
| 1 | 1 / 1 | 1,792 / 896 | 165.536 / 231.072 |
| 2 | 2 / 1 | 3,584 / 1,792 | 331.072 / 231.072 |
| 8 | 6 / 4 | 14,336 / 7,168 | 993.216 / 924.288 |
| 32 | 20 / 10 | 48,944 / 28,672 | 3,110.72 / 2,310.72 |
| 512 | 298 / 149 | 70,840 / 70,672 | 21,829.728 / 21,829.728 |

At k = 2, the two pages for each request occupy distinct ports in
the split layout, with no collisions across requests. A single page
still finishes faster on the wide port. At k = 512 both hit the
counting lower bound of `ceil(16384 / ports)` transfers on the
busiest port. Activated bytes alone do not determine total energy.

For an additional check beyond the scorer, stream each layer's KV and
six weight regions in separate runs. Sum their busiest-port times.
Keep the [engine's overlap with compute](../../crates/lamport-core/src/cost/step.rs)
and charge any excess over the layer maximum. Do the same for the
head read against 99.713 µs of projection. Serialize all 64 input
pages at one gap each. Include BF16 input all-reduce and logits
all-gather (9 hops at 200 ns plus 1.5 input and 0.75 output volumes
at 112 GB/s, 63.789 µs). The scored ordinary decode step omits
these two collectives. The sampled path has different semantics.

| Gap per open (ns) | Full (ms) | Split (ms) |
| ---: | ---: | ---: |
| 0 | 9.633881 | 9.638075 |
| 50 | 9.637081 | 9.641275 |
| 100 | 9.880956 | 9.906122 |
| 110 | 9.958326 | 9.983492 |
| 115 | 9.997011 | 10.022177 |

The gaps are a sensitivity sweep. The stock 100 ns path latency
provides a scale. Actual row timing is unknown. This check assumes
concurrent ports and streaming reads. Refresh, writeback, queueing,
power delivery and barriers inside runs could cost more time.

## Compute, links and margins

Use eight 128 × 112 BF16 arrays at the [TPUv4i clock](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
of 1.05 GHz. At two operations per MAC this gives 240.8448 TFLOP/s.
Feeding the two edges takes 4.032 TB/s against 6 TB/s of SRAM before
partial sums and other traffic. SRAM bandwidth, utilization and path
latencies are design targets. The machine is tagged `assumed`.
Use eight [112 Gb/s lanes](https://doi.org/10.1109/JSSC.2023.3313524) to
each ring neighbor, five to the host and the stock host path cap of 64 GB/s.

Area in mm² is 76.791 for arrays, 4.597 for SRAM at
[29.2 Mb/mm²](https://doi.org/10.1109/VLSICircuits18222.2020.9162985)
(8 / 29.2 rounded up), 35.12 for memory controllers, 13.23 for
links and 18.28 fixed. Just 1.066 mm² remains beyond those charges.
Using four 32-port controllers would raise the logic floor to
153.058 mm² and the card to $547.73. The matrix cost excludes vector
and control logic. Charging another four ATLAS shares of NoC, core
control and vector area at 6.60 + 3.67 + 1.25 mm² each gives
194.098 mm² and $732.75. The estimate of 115.82 W per device uses
an area-scaled static term for the selected footprint only. Cooling
and achievable SRAM bandwidth warrant separate validation.

## Price and speed sensitivity

[Micron D1b](https://www.techinsights.com/discover-inaugural-analysis-reports-d1b-dram-and-232l-qlc-3d-nand)
is 13 nm. Following #435, take the midpoint of the adjacent
[AccelStack](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
wafer proxies. Both have 0.08 defects/cm². Use the nearest listed
wafer yield, 0.975 at 16 nm. Trying 0.969 from 5 nm gives $534.58.
These are proxies. The scorer counts zero assumed silicon fields,
but 24 of 36 are estimates.

Reduce planar density while holding 58 pitches of bank width and
four wiring rows per strip fixed. Round the bank height up, retain
at least 4,070 pitches per side and grow the square when eleven
ports no longer fit vertically. Leave the bank count and timing fixed.

| Density loss | Side (mm) | $3,984 wafer | $4,988 | $5,992 |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 12.210 | 481.58 | 531.39 | 581.19 |
| 1% | 12.276 | 487.37 | 537.85 | 588.33 |
| 2% | 12.408 | 499.34 | 551.22 | 603.09 |
| 5% | 12.804 | 537.40 | 593.71 | 650.01 |
| 10% | 13.464 | 608.33 | 672.92 | 737.52 |

Hold #435 fixed at $545.53. The cost advantage disappears between
1% and 2% density loss, between $5,273 and $5,274 per custom wafer
at nominal area, or between 94.1% and 94.2% yield per bond instead
of 95%. Use `card(area, wafer, bond, wafer_yield)` in the replay
for each price experiment. A market-wide price change would affect
both designs.

In separate engine runs, reducing only stack bandwidth to 90%, 87%
and 86% gives 9.745197, 9.995611 and 10.082965 ms. Reducing only
compute to 95% gives 9.944341 ms. Cutting only ring bandwidth by 10%
gives 9.690729 ms. Reducing all three together by 2% gives 9.735570 ms
and by 5% gives 10.003472 ms. Keep the physical design fixed for
these timing checks.

## Reproduce

Run in a built checkout. The grid compares two and four devices
and array widths 96 through 128 in steps of eight. Two devices use
the host. On four, 104 columns miss the target at 10.119 ms.
The next width above the winner, 120, adds $18.08. The test checks
all ten points, including the three the optimizer skips.

```sh
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/split_rows/machine.yaml --prices silicon/n7-split-rows.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --vary level.card.devices=2,4 \
  --vary peak.bf16=206.4384e12,223.6416e12,240.8448e12,258.048e12,275.2512e12 \
  -o experiments/split_rows/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/split_rows/sizing.json silicon/n7-split-rows.yaml
uv run --no-sync python experiments/split_rows/replay.py
uv run --no-sync pytest -q tests/python/test_split_rows.py
```

Thanks to #216 for checking binary units, #344 for bonded-stack
pricing, #377 and #394 for the ring and cluster model, #414 for
the wiring budget, #433 and #435 for the layer comparisons and
#436 for the port-balance and vocabulary checks.
