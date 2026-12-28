# Fitting a 32-request decode step on three planes per stack

[Machine](machine.yaml) · [Silicon estimates](../../silicon/n7-kv-stripes.yaml) · [Sizing](sizing.json) · [Replay](replay.py) · [Tests](../../tests/python/test_silicon_kv_stripes.py) · [Reproduce](#reproduce)

**413.40 USD for four packaged stacks at 9.8277 ms/token** in the
[Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip) search. Each
of 32 requests has 4,096 tokens of context on Llama-3.1-70B. FP8 weights
and KV, BF16 compute, TP4, DP1 and PP1 give 3,256 tokens/s in aggregate.
This is a design study. The price excludes the board, host, development
and cooling.

I kept the [original four-plane design's](https://github.com/xieshubin2020/lamport/tree/3264511fc822f227770e5700536ed70350cb3280/experiments/kv_stripes)
58 ports and KV order. Three denser planes now hold **81 pairs of banks
per port** instead of 80. A smaller matrix array and streaming the output
table let me halve SRAM. Short final tiles would waste enough cycles to
miss the target. Splitting their K dimension between two groups of arrays
brings a separate finite-queue replay from **10.4312 to 9.9241 ms**.

Two assumptions matter most. The bank needs at least a **1.285× density
gain** over a measured planar die. The controller must feed the arrays
without routing every weight through the shared SRAM interface. Both
can fail. The scorer counts sources on the silicon inputs. The machine
itself is explicitly marked `assumed`.

## Replayed comparisons

These are the public machine and price inputs on the
[same engine](https://github.com/inferphysics/lamport/commit/f92ef20d72fa60c203ac3567ff930e535e6721d7)
using each entry's published grid. All choose TP4. The revisions change
several variables at once.

| Design | USD | ms/token |
| --- | ---: | ---: |
| [Original #440](https://github.com/xieshubin2020/lamport/tree/3264511fc822f227770e5700536ed70350cb3280/experiments/kv_stripes), 4 × 20 pairs | 498.35 | 9.4411 |
| [#448](https://github.com/Memnant/lamport/tree/555cc158a211dc02cbc5fae04abeff4ec0a7c6de/experiments/cold_rows), variable-length ports | 427.21 | 9.5409 |
| [#437](https://github.com/strongkeep-debug/lamport/tree/1d0a364d4e51c800123d9ae62769e6c796a9cca7/experiments/split_rows), two half-width paths per controller port | 423.60 | 9.8601 |
| [#442](https://github.com/Neutize/lamport/blob/10fd3333a65f6462682f6e2ae9cf002b03b558c2/experiments/paired_planes/FOLD.md), one via band per channel | 420.21 | 9.7956 |
| This revision, 3 × 27 pairs | 413.40 | 9.8277 |

The saving against the original is 84.96 USD (17.05%). Against #442 the
margin is only 6.81 USD (1.62%). An extra 201 USD per custom wafer nearly
exhausts it.

## Trace a page

Each rank holds both untied tables and the full KV shard. Forcing all
persistent bytes onto DRAM, reserving all SRAM for scratch and leaving
host memory idle reproduces the engine time. Count 4 KiB pages from the
[pinned model](../../models/llama-3.1-70b/config.json).

* For each page, divide successively by 58, 27 and 3. The remainders are
  port, bank pair and plane. The quotient is the bank row. Even and odd
  ports use opposite controller columns. The two banks of a pair return
  2 KiB each, serially. The replay inverts all 6,013,440 pages from
  either bank, including the last 64 rows of each bank held in reserve.
* The official FP8 count is 5,617,216 pages, or 23,008,116,736 bytes.
  Below is the more expensive physical map. Use BF16 for all norms,
  FP32 per output row for matrix and table scales, and a BF16 scale
  per K or V head **per position**. [Row scaling](https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.quantization.Float8DynamicActivationFloat8WeightConfig.html)
  and [per-head scales](https://vllm-project.github.io/2026/04/22/fp8-kvcache.html)
  are precedents. The widths and per-position allowance here are design
  choices. The replay checks capacity and traffic. Model quality remains untested.

| Region | First page | Length in pages |
| --- | ---: | ---: |
| 80 layers, norm, QKV, O, norm, gate/up, down | 0 | 80 × (4 + 5120 + 4096 + 4 + 28672 + 14336) |
| Output and input tables | 4,178,560 | 2 × 64,128 |
| KV plus nine growth columns per request | 4,306,816 | 80 × 32 × 521 |
| Layer scales | 5,640,576 | 80 × (33 + 261) |
| Output and input table scales, final norm | 5,664,096 | 32 + 32 + 4 |
| Remaining usable space | 5,664,164 | 48,604 |

QKV, O, gate/up and down need 3, 8, 14 and 8 pages of scales. Two K
and two V scales per token take eight bytes. A scale page spans two
columns for all 32 requests. The tests check each interval boundary
and every column permutation. At 95% usable capacity there are
5,712,768 pages. The fixed stride covers **4,168 positions**. Repacking
the scales and KV together at a new stride would support 539 whole
columns (4,312 positions). The raw engine limit is 4,394.

Two counterexamples show why counting bytes alone is risky.

* Using only 26 pairs per plane on every port leaves a shortfall of
  162,980 pages. Giving an extra pair on all three planes to 45 of the
  ports would cover the **total**. The other 13 could hold only 94,848
  pages each and the uniform mapping needs at least 97,658 on each.
  This design pays for the extra pair on all 58 ports.
* One two-byte scale per 64 matrix or table weights needs 134,568
  pages. Even the scored payload plus those scales alone exceeds the
  usable space by 39,016 pages.

### What stays balanced?

For layer `l`, request `r` and page column `c` (eight consecutive positions),
the address is

~~~text
4306816 + 32 × (521 × l + c) + (r XOR ((c // 29) AND 1))
~~~

All 32 requests reading the same consecutive k columns use a contiguous
run. Its busiest port gets exactly `ceil(32k/58)` pages. For one request,
stride 32 visits all 29 ports of one parity because 16 and 29 are coprime.
The XOR flips parity after each 29 columns. Every consecutive 58 columns
visit every port once. Following [#436](https://github.com/inferphysics/lamport/pull/436),
the replay also counts the distinct rows opened on each port.

Below, each cell gives peak transfers / slowest port in ns, each maximized
over all layer offsets. Read the first columns and requests. Group
same-row reads at raw 64 GB/s and charge 100 ns per opened row. All
four layouts have the same overall allocation.

| Requests × columns | Packed, stride 512 | Padded, stride 521 | Transpose | XOR |
| --- | ---: | ---: | ---: | ---: |
| 32 × 1 | 2 / 328 | 1 / 164 | 1 / 164 | 1 / 164 |
| 32 × 32 | 19 / 3016 | 32 / 4248 | 18 / 1452 | 18 / 1452 |
| 32 × 512 | 283 / 20312 | 288 / 20732 | 283 / 20312 | 283 / 20312 |
| 1 × 58 | 1 / 164 | 1 / 164 | 2 / 328 | 1 / 164 |
| 1 × 512 | 9 / 776 | 9 / 776 | 18 / 2952 | 9 / 1476 |

Packing wins on one long request. The XOR gives no advantage on the
scored full scan. Reading positions 7 and 8 crosses a page boundary.
Disjoint columns 0, 29 and 58 hit the same 32 ports. Prefix lengths
`512 − r` produce 275 pages on one port against a lower bound of 274.
With different starting columns all 32 requests can even hit one port.

## Feeding the short tiles

Each port shares one 1,024-bit bus at 0.5 Gb/s per pin across all
three planes. Open the first 14 bank pairs together and the remaining
13 together. That is 56 or 52 KiB per activation, below the 64 KiB
logical row in [ATLAS §3.1 and Table 3](https://arxiv.org/pdf/2604.08044#page=7).
One physical bank drives the bus at a time. A page takes 64 ns at pin
rate. A long run with two 100 ns gaps per 27 pages delivers
`27 × 4096 / (27 × 64 + 200) = 57.36` GB/s. The machine budgets 56 GB/s
per port, or 3,248 GB/s. Equal gaps above 123.43 ns miss that rate even
on full rows. The [stock path latency](../../machines/fractile-like.yaml)
doesn't establish an actual row timing.

Eight 128 × 104 arrays at the
[TPUv4i clock](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
give 223.6416 TFLOP/s counting two operations per MAC. Partition each
array into four 32 × 104 panels. A full output tile covers 3,328 columns.

| Projection | K × N per rank | Last tile width | K partitions on last tile |
| --- | --- | ---: | ---: |
| QKV | 8192 × 2560 | 2560 | 1 |
| O | 2048 × 8192 | 1536 | 2 |
| Gate/up | 8192 × 14336 | 1024 | 2 |
| Down | 7168 × 8192 | 1536 | 2 |
| Output table | 8192 × 32064 | 2112 | 1 |

When the last tile fits 16 panels, send alternate 64-row stripes of K to
two groups of four arrays. Both groups produce the same output columns.
Reduce their partial sums before releasing the result. This adds 131,072
FP32 additions per layer but avoids running the full K loop on half-empty
arrays. The test enumerates the 64 × 64 FP8 pages of every projection and
checks that each occurs exactly once. Floating-point summation order may
change.

The [timing replay](replay.py) keeps the engine's read/compute time as
a floor per layer and at the head. It then adds the input and output
collectives and appends. The following checks are outside the scorer.

1. Start each tile with closed rows. A port fetches a page only when both
   its bus and its next FIFO slot are available. A group needs one page
   from each of at most 52 consecutive ports. Wait for the last, round
   to the next 1.05 GHz edge and stream 64 B per active port per cycle
   for 64 cycles. Release the slots together. Charge six stages of lane
   rotation and a full 31 + 103 cycle array drain per tile.
2. Serialize tiles. Overlap transmission with SRAM traffic for BF16
   input broadcasts and outputs. The shared alternative charges a write
   and read of each FP8 weight through the same 6 TB/s interface. For a
   split tile, separately serialize two FP32 writes, two FP32 reads and
   one BF16 write (18 B per result), then 128 accumulator lanes at one
   add per cycle and a trial 100 ns hand-off. This assumes accumulator
   reuse and enough internal bandwidth.
3. Read all 33 row-scale pages. In each of four attention segments read
   64 scale pages, then 4,096 data pages. Reopen rows each time. Charge
   the larger of that segment's data time and attention compute at the
   machine's 60% efficiency. The 64-column control uses eight segments.
4. Serialize 32 input rows of two pages plus one scale page each. Append
   a page on each of 32 distinct ports in one round and the shared scale
   page in another, per layer. Add one BF16 input all-reduce and ten
   BF16 logits gathers on the four-way directed ring. Their total in ns
   is `36 × 200 + (1.5 × 32 × 8192 × 2 + 0.75 × 32 × 128256 × 2) / 151.2`.

| Control | GB/s per port | Extra gap per open, ns | ms/token |
| --- | ---: | ---: | ---: |
| Four slots, direct ingress | 64 | 100 | 9.9241 |
| As above | 64 | 110 | 9.9950 |
| As above | 64 | 111 | 10.0033 |
| Three slots | 64 | 100 | 9.9818 |
| Two slots | 64 | 100 | 10.3925 |
| Shared SRAM interface | 64 | 100 | 10.5417 |
| No K split | 64 | 100 | 10.4312 |
| Only 64 columns per segment | 64 | 100 | 9.9940 |
| Four slots, machine rate | 56 | 0 | 9.8996 |
| Machine rate plus a second penalty | 56 | 100 | 10.6786 |

The four-slot replay leaves about 76 µs for any additional overhead at
raw rate and a 100 ns gap. Bandwidth, clock distribution, conversion,
refresh and routing need validation. Reducing compute, stack and ring
rates together by 1% in the stock model gives 9.9144 ms. At 2% it takes
10.0028 ms.

**SRAM peak.** The direct path requires independently banked ingress.
The queue and rotation storage is included in the 4 MiB capacity.

| Live buffers | Bytes |
| --- | ---: |
| Two BF16 residuals | 1,048,576 |
| Two FP32 output tiles | 851,968 |
| Four pages per port and six rotation stages | 972,544 |
| Attention only, QKV, accumulators, row scales and 64 scale pages | 827,392 |
| FFN only, gate/up and row scales | 1,052,672 |
| Head only, two streamed BF16 tiles and table scales | 557,056 |

The first three plus the largest of the last three take **3,925,760 B**
of 3,984,588 usable whole bytes. Holding the entire logits tensor or
keeping the attention and FFN buffers simultaneously would fail.

## What must fit on one wafer site?

Use [ATLAS §2.2 and Table 3](https://arxiv.org/pdf/2604.08044) for the
3 µm hybrid bond pitch and 1,280 rows of 2 KiB per bank.
[DeepStack Fig. 14](https://arxiv.org/pdf/2604.04750#page=11) includes
a three-layer design point. Tile two controller columns, 29 ports each.

~~~text
         One port on a plane. Equal numbers form a mirrored pair.
                2,565 µm            120 µm          2,565 µm
          ┌──────────────────────┬─────────┬──────────────────────┐
          │ 0   1    …    7    8 │         │ 8    7    …    1   0 │
          │ 9  10    …   16   17 │  vias   │17   16    …   10   9 │ 360 µm
          │18  19    …   25   26 │         │26   25    …   19  18 │
          └──────────────────────┴─────────┴──────────────────────┘
~~~

Each bank gets 285 × 120 µm. The two fields and central strip span
5,250 µm. Stack the 29 regions vertically and leave 30 µm at each end.
On the 10.5 mm square, the 3,132 banks take 107.1144 mm², the strips
2.5056 mm² and the remaining strips at the edges 0.6300 mm². Each
plane stores 8,210,350,080 B. Three give 23,490 MiB per stack.

### Density and wafer edges

[TechInsights](https://www.techinsights.com/blog/micron-y52k-d1b-16-gb-ddr5-dram-transistor-characterization)
measures a full 16 Gb Y52K die of 36.00 mm², including the original
periphery. The smaller 35.83 mm² measurement stops at the seals. I found
no corresponding full-die measurement in the public
[Y62E floorplan summary](https://www.techinsights.com/ja/node/61275).
[Micron's brief, page 1](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1)
compares 16 Gb DDR5 at both nodes and gives a **bits-per-wafer** gain
above 30%, with no upper endpoint. Following #437 and #448, the scored
estimate transfers 1.30× to planar density. That is a strong assumption
about yield, edges and the custom DRAM layout.

* A bank then needs `36 × 2.5 / (2048 × 1.30) = 0.0338041 mm²`.
  The allocated rectangle tolerates 1.16% less density. The minimum
  gain is `36 × 2.5 / (2048 × 0.0342) = 1.284951`.
* For an unbonded wafer with 294 mm usable diameter and density gain
  `g`, take `N(g) = π × 147² × g / 36 − π × 294 × sqrt(g/72)`.
  At equal yield, `N(g) = 1.30 × N(1)` implies **1.290534×** density
  and only 0.43% margin. A relative yield gain of just 0.45% can explain
  enough of the output increase to break this inference.
* The replay also enumerates whole rectangles of equal 16 Gib capacity,
  preserving the 6.35 mm by 5.67 mm aspect ratio, using 5 mm edge loss and a 0.2 mm saw
  street, at four center offsets. The corresponding yield thresholds
  are 1.55–1.95% higher than the earlier die. Those are checks on the
  density proxy. The scorer uses the bonded sites below.

### How many connections?

The bond pads and the vias through the silicon are different structures.
Choose a matching 3 µm via grid for one landing per pad.
[Arnaud et al.](https://doi.org/10.1557/mrc.2020.77) developed a 2 µm
thin-TSV flow for three wafers. Transferring fine vias to three DRAM
planes on logic at the specified price and yield is unverified.

At 12 µm clearance on all edges, the strip leaves 32 × 112 = 3,584 sites.
Following [#421](../host_lookup/README.md), allocate 1,024 supply and
1,024 return sites. Duplicate the 128 command and control connections.
For the 1,024 data wires use 64 groups of 16 plus one spare each,
motivated by JEDEC JESD235C §6.8.2, Mode 2
([EP 3830707 B1 §§0098–0100](https://data.epo.org/publication-server/rest/v1.2/publication-dates/2025-04-23/patents/EP3830707NWB1/document.pdf#page=10)).
That totals **3,392**, leaving 192. One failed position per group can
be bypassed on all planes. Two distinct failed positions in a group
defeat that mapping. No yield credit is taken.

[CEA-Leti](https://www.cea.fr/cea-tech/leti/english/Pages/Industrial-Innovation/Demos/3DChipletIntegration.aspx)
lists 100,000 high-density TSVs/mm². Uniform square spacing at that
density is `sqrt(10)` µm. Only 30 × 106 = 3,180 sites fit with 12 µm
clearance. Reducing clearance to 9 µm leaves 3,456 sites. Alternatively,
keep 12 µm clearance and widen the strip to 132 µm. That costs
**415.13 USD**. The midpoint of CEA's wider 3–10 µm process family,
6.5 µm, costs 453.78 USD. These counts don't establish routing, current
capacity or yield.

For the sensitivity below, retain 1% bank margin after the density loss.
Round bank dimensions to the 3 µm grid. Search all integer heights until
the height of the 29 ports alone exceeds a feasible side. Fit the 3,584
sites at each via spacing with the same 12 µm clearance. Round the full
side up to pairs of pitches. For #437 keep its own width of 48 pitches,
44 bank rows and its published corridor. The 6 µm control follows the
TSV reference in [Wang et al. §2.2](https://www.mdpi.com/2079-9292/12/5/1077).

| Density loss | 3 µm TSV, USD | 6 µm TSV, USD | #437, same density loss, USD |
| ---: | ---: | ---: | ---: |
| 0% | 413.40 | 443.78 | 423.60 |
| 1% | 422.70 | 453.67 | 423.60 |
| 2% | 430.75 | 453.78 | 423.60 |
| 5% | 441.05 | 470.77 | 453.67 |
| 10% | 470.77 | 501.34 | 503.85 |

With the original 6,400 twin sites at 3 µm, the cost rises to 426.33 USD.
For a separate fault stress, let each connection position fail independently
on any of three interfaces. At per-site probability `p` the bad-path
probability is `q = 1 − (1 − p)³`. Require at most one bad path per
17-way data group and at least one good path per control pair.
Charging that additional loss on the stack alone gives 420.11 USD at
60 ppm and 420.34 USD at 61 ppm. This excludes rail and correlated faults
and may double-count failures in the bond yield.

## Logic, packaging and heat

| Logic item per stack | mm² | Basis |
| --- | ---: | --- |
| Compute | 71.305888 | [TPUv4i Tables 1 and 7](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf), 11% of 400 mm² per 138 TFLOP/s |
| SRAM | 1.149239 | [29.2 Mb/mm²](https://doi.org/10.1109/VLSICircuits18222.2020.9162985), rounded to 0.274 mm² per decimal MB |
| Two full controllers | 20.08 | [ATLAS Table 4, Stratum panel (a)](https://arxiv.org/pdf/2604.08044#page=10) |
| Links | 8.19 | Thirteen [RX/TX pairs](https://doi.org/10.1109/JSSC.2023.3313524) at 0.63 mm² |
| Fixed | 9.14 | Two shares of `800/16 − 45.43` from ATLAS Table 3, as in [#414](../hackathon/n7_five_plane.md) |

As in [#404](../paired_banks/README.md), each ring lane receives from the
preceding stack and sends to the next one. Twelve 112 Gb/s lanes at 90%
deliver 151.2 GB/s. One more budgets 12 GB/s for the host.

Logic uses 109.865127 mm². That leaves **0.384873 mm²**. Each controller
uses 29 of 32 ports. Stratum's 5 GiB per controller becomes 11,745 MiB
here. Capacity per port rises from 160 to 405 MiB. Page addresses grow
from 16 to 17 bits and bank selectors from four to six. Similar pin
count and line rate motivate the area estimate. Larger queues, steering
and timing closure could erase the saving. Scaling controller area with
capacity costs 521.15 USD.

The fixed allowance has no separate vector, core control or mesh charge.
Adding a 1.25 mm² ATLAS vector unit costs 416.78 USD per card. Adding
a 3.67 mm² control block instead costs 426.33 USD. Charging both plus
a 6.60 mm² network twice costs 508.93 USD. All three sensitivity prices
round the side up to an even number of bond pitches.

For [bonded pricing](../../docs/design/silicon-cost.md#wafer-bonded-stacked-dram-wafer_bonded),
use the [#344](https://github.com/inferphysics/lamport/pull/344) cost model.
[Micron's 2025 release](https://investors.micron.com/news/press-release/2025/Micron-Announces-Shipment-of-1-1-gamma-DRAM-Pioneering-Memory-Technology-Advancements-for-Future-Compute-Needs-02-25-2025/default.aspx) calls 1γ a sixth-generation 10 nm-class process.
[AccelStack](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
gives a single 10 nm wafer price of 5,992 USD. The node label is a proxy.
The process, pricing date and production volume cannot all be matched
across this input, the [N7 market estimate](https://siliconanalysts.com/guide/semiconductor-costs)
and the proposed custom stack. At 6,194 USD for
our wafer alone, #442 at its original inputs is cheaper.

~~~text
A = 110.25 mm²
Y(A,D) = (1 + A × D / 1000)⁻¹⁰
Good fraction = Y(A,0.09) × 0.975 × Y(A,0.08) × 0.95³ × 0.99 = 0.68674153
USD per stack = ((9500 + 3 × (5992 + 1000)) / 516 + 10) / Good fraction
                + 0.025253 × A = 103.348930
~~~

Pay for three wafer bonds, one post-dice stack test and one organic
package per device. The packaging rate includes four times the footprint
at 0.005 USD/mm² plus bumps at 0.005 USD/mm², divided by 0.99.
The official model applies DRAM yield once. Applying the combined
wafer and die factor independently on each plane gives **515.53 USD**,
versus 525.47 USD for #442 and 530.34 USD for #437 under the same rule.

The [power inputs](../../silicon/n7-kv-stripes.yaml) give 100.27 W per
stack against a 175 W electrical cap. The matrix energy proxy comes from
the ATLAS row, 3.13 W at 15.36 tensor TFLOP/s. Stratum's throughput is
8.19 TFLOP/s. The 15.16 W idle term scales TPUv4i's 55 W to the winning
footprint only. Changes in footprint require a new thermal analysis.

At 40 °C coolant and the [ATLAS thermal assumptions](https://arxiv.org/pdf/2604.08044#page=9)
of 85 °C and 10,000 W/(m² K), the full path must stay below 0.449 K/W.
The ideal film alone needs 223 mm², over twice the die. A spreader
covering four times the die area leaves 22.3 K for other drops. Charging
two extra accesses per bit at 0.219 pJ/bit for 58 queues at 64 B/cycle
raises power to 113.93 W and leaves 19.2 K. Hotspots and refresh remain
open questions.

## Reproduce

From the repository root after [setup](../../CONTRIBUTING.md#setup), with
the release extension. The pinned model config is sufficient.

~~~sh
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/kv_stripes/machine.yaml --prices silicon/n7-kv-stripes.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --jobs 1 --vary level.card.devices=2,4,8 \
  --vary peak.bf16=189.2352e12,206.4384e12,223.6416e12,240.8448e12,258.048e12 \
  -o experiments/kv_stripes/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/kv_stripes/sizing.json silicon/n7-kv-stripes.yaml
uv run --no-sync python experiments/kv_stripes/replay.py
uv run --no-sync pytest -q tests/python/test_silicon_kv_stripes.py
~~~

The grid covers two, four and eight stacks and array widths 88 through
120 in steps of eight. Two stacks spill even at the largest width. On
four, width 96 misses at 10.4730 ms and saves nothing. Width 112 costs
20.91 USD extra for 9.2746 ms. The optimizer records nine points. The
tests revisit all 15 separately, including the six pruned points. Three
four-stack and five eight-stack choices meet the target.

The silicon file has 22 estimates, five paper figures, one vendor figure
and three ranges taken at their midpoints. The tests restore #414's eight
unused HBM, LPDDR and chiplet prices, area and energy figures. Every
point uses one logic die per stack. Price, power, split, TPOT, feasible
set and winner agree under both price files.
