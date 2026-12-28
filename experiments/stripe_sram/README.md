# Four DRAM planes, 27 ports and a page order for unequal banks

**$569.37 for eight stacks at 9.47515 ms/token** in the Challenge 8 engine
search. Both vocabulary tables stay on the accelerators. The score uses
FP8 weights and KV, BF16 compute, Llama-3.1-70B, 32 requests and a context
of 4,096. With the two additional vocabulary collectives the estimate is
**9.52220 ms**. This is a design study. No fabricated stack was measured.

[Machine](machine.yaml) · [Price inputs and sources](prices.yaml) ·
[Grid](grid.json) · [Executable checks](../../tests/python/test_silicon_stripe_sram.py) ·
[Reproduce](#reproduce)

## What buys the saving?

Thirty equal ports of 40 banks each need 1,200 banks per plane. With
40 MiB of data SRAM, 1,152 banks suffice. Keeping 32 ports at that
capacity works, but needs more vertical connections. With 24 ports
the buses are too slow for the first design. Grouping 27 ports in threes
fits the smaller footprint. It also creates an uneven load, addressed below.

| Ports | Banks per plane | Data SRAM | Side (mm) | Eight stacks (USD) | Engine + two collectives (ms) |
|---:|---:|---:|---:|---:|---:|
| 24, first design | 1,152 | 32 MiB | 9.072 | 569.37 | 10.00661 |
| 24, two more ring lanes | 1,152 | 32 MiB | 9.072 | 569.37 | 9.96720 |
| **27, submitted** | **1,152** | **40 MiB** | **9.072** | **569.37** | **9.52220** |
| 30 | 1,200 | 8 MiB | 9.300 | 596.19 | 9.52220 |
| 32 | 1,152 | 40 MiB | 9.180 | 581.68 | 9.52220 |

All rows pay for two complete controllers and 4 MiB of scratch.
The first two use 104 compute columns and 24 or 26 ring lanes.
The faster 24-port variant has under 0.16 mm² of logic slack.
The other three use 112 columns and 15 lanes. The workload is
compute-bound at the selected 27-port point. More bandwidth alone
does little here. The packaging and wafer rates are held fixed.
The tests minimize square side within each specified arrangement.
These comparisons do not establish a global minimum.

Credit to Neutize's [D1z reference](https://github.com/inferphysics/lamport/issues/39#issuecomment-8124855016)
and [five-plane design](../hackathon/n7_five_plane.md), and to the earlier
[bank](../hackathon/n7_bank_layout.md), [resident](../hackathon/n7_resident.md)
and [paired](../paired_banks/README.md) studies. The new experiment builds on
[my host lookup](https://github.com/inferphysics/lamport/pull/421). That design
costs $632.39 and stores the input table on the host. Both the planar density
reference and the number of planes change here. The 30-port control above
isolates the smaller bank and port budget at a common density.

## A 9.072 mm square

Use the non-EUV Samsung D1z DDR4 8 Gb figure of 0.299 Gb/mm² in
[TechInsights' comparison](https://www.techinsights.com/blog/memory/micron-1a-dram-technology).
Interpret 8 Gb of memory as 1,024 MiB. One [ATLAS bank](https://arxiv.org/pdf/2604.08044#page=7)
of 1,280 rows × 2 KiB then requires 65,322 µm², scaling the entire
planar die by capacity. A custom bank could need larger peripherals.
The DDR4 bus plays no part in the bandwidth estimate.

* Use 3 µm grid units. One 63 × 116 bank region occupies 65,772 µm².
  A group is 16 banks across and eight down, with an 80-unit strip
  between rows four and five. Both sides are 1,008 units. Three groups
  each way give 1,152 banks per plane and 11,520 MiB across four planes.
* Divide the strip into three 336 × 80 rectangles, aligned through
  all planes. [Wang et al., pp. 5–6 and ref. 16](https://doi.org/10.3390/electronics12051077)
  distinguish 3 µm hybrid bonding from a roughly 6 µm through-via
  reference. On 6 µm centers reserve an edge row and column in each
  rectangle. This leaves 167 × 39 = 6,513 sites for each port.
  Budget two sites for each of 1,024 data, 128 control and spare,
  1,024 supply and 1,024 return connections. That makes 6,400.
  The twin-site budget is a design choice. A physical layout would
  still need keep-out, routing and power integrity checks.
* Combine horizontal neighbors into 64 pairs per group per plane.
  Order them by pair column, then row. Port counts for planes 0 to 3
  are (22,21,21), (21,22,21), (21,21,22), (22,21,21). Give each port
  its consecutive portion. The largest Manhattan distance from a bank
  center to its port rectangle center is 1,999.5 µm. This assumes
  plane-specific in-plane wiring. With identical assignment on all
  planes the busiest port gets 88 pairs instead of 86. At 1,550 GB/s
  that alternative takes 9.66672 ms including the two collectives.

### A page order that handles short reads

A 4 KiB page uses the two banks of one pair at the same row.
Each of nine groups has one port serving 86 pairs and two serving 85.
Simply cycling the local port number from 0 to 2 starts and ends a
256-pair sequence at port 0. Short reads crossing the boundary can
concentrate on that port.

For page `p`, use row `p // 2304` and slot `i = p % 2304`.
Set `z = floor(86 i / 256)`. If this count increases at `i + 1`,
give the slot to the next of the nine larger ports, round-robin,
with pair ordinal `z // 9`. Otherwise cycle the other 18 ports using
`i - z`, with ordinal `(i - z) // 18`. Within a port enumerate its
pairs in plane order. The last slot reaches port 24, pair 85 (zero-based).

For any contiguous read of N pages there are at most
`ceil(86 N / 256)` slots of the first kind. Cycling over nine ports
bounds any one load by `ceil(86 N / 2304)`. The other 18 ports have
the analogous bound with 85. Some starting offset must reach the larger
bound, since the mean on each larger port over all starts is
`86 N / 2304`. The tests check all 2,304 offsets at every span used below.
For 256 pages this lowers the worst load from 11 pages to 10.

[ATLAS Table 3 and p. 10](https://arxiv.org/pdf/2604.08044#page=10)
give 1,024 pins × 0.5 Gb/s, 16 ports per 1 TB/s controller and 5 mm²
per controller. Use 14 ports of one and 13 of the other. Take 95% of
62.5 GB/s per port, or 59.375 GB/s. On the 64 GB/s pin ceiling,
21 pairs × 4 KiB leave only 104.7 ns for non-overlapped work.
All planes share these pins. Uniform stripes give a ceiling of
`9 × 256/86 × 59.375 = 1590.70` GB/s. Use 1,590. This requires
19.32 GB/s/mm². A [different two-layer device](https://doi.org/10.1109/JSSC.2026.3733213)
reports 12.77. At that density the engine takes 13.07644 ms.

## Where the 10 ms budget goes

The standard [step](../../crates/lamport-core/src/cost/step.rs#L1946-L1952)
includes 660 µs of CPU overhead and 1,224.72 µs for the 160 layer reductions.
The directed ring has 15 RX/TX pairs at 90% of 112 Gb/s each, or 189 GB/s.
Receive from the predecessor and transmit to the successor. One more pair
serves the 12 GB/s host control link. Use 200 ns per ring hop.

| Timing check at 4,096 | Engine (ms) | With vocabulary traffic (ms) |
|---|---:|---:|
| Selected | 9.47515 | 9.52220 |
| Stack at 1,475 GB/s | 9.98715 | 10.03420 |
| Decode efficiency 65% instead of 70% | 9.98253 | 10.02959 |
| Compute, ring and stack rates down 5% | 9.89447 | 9.94378 |
| All three down 10% | 10.36038 | 10.41220 |

Following [vocab_sync](../../crates/lamport-core/src/cost/step.rs#L1481),
add 14 hops of 65,536 B for the input reduction and seven of 1,026,048 B
for the BF16 logits gather. The extra time is 47.056 µs. This keeps the
FP8 tables of the contest path. The separate sampled path uses BF16
tables and exceeds device capacity by **251,920,384 bytes**.

**Finite reads.** For a span of N pages, charge the positive part of
the busiest port time minus `N × 4096 / 1590e9`. Sum the worst offsets
separately, assuming no overlap of those penalties. Each layer has two
2-page norms, two 2,048-page projections, two 256-page projections
and three 7,168-page MLP matrices per rank. The output head adds
32,064 pages. Read the DRAM portion of KV either in one contiguous
span per layer or one per request. The latter assumes contiguous pages
within each request. Fragmentation could give worse results.

| Extra time from unequal loads | Simple cycle | Proposed order |
|---|---:|---:|
| KV together by layer | 59.73 µs | 26.75 µs |
| KV separately by request | 304.56 µs | 102.57 µs |

For input lookups, add 32 serial reads of 8,192 B on one port plus
100 ns each, or 7.62 µs. With separate KV reads this gives **9.63239 ms**.
Combining that skew with the 5% slowdown breaks 10 ms. The check prices
byte imbalance. It does not model every bank conflict, refresh stall,
token selection or synchronization with a host. No service percentile
is implied.

## Capacity, logic and cost limits

The selected TP8 plan uses 11,504,713,728 bytes per device. After the
5% reserve, 1,216 DRAM rows give 2,801,664 pages. Rounding the automatic
placement's DRAM demand up leaves 2,623 whole pages. Explicitly keep
the first 256 KV pages per request from layer 0 and 48 from layer 1 in
SRAM. This fills the 9,728 usable data pages exactly, leaves **2,624**
DRAM pages and gives the same time. A page holds 16 KV positions for
one layer and request. The next 16 positions take 2,560 pages, leaving
64. At 4,113 the engine switches to TP4 with two stages at 16.81 ms.
At 4,114 no plan fits. At context 4,096, cutting data SRAM to 30 MiB
works, 29 MiB misses the time target and 28 MiB gives no plan.

Sixteen 32 × 112 BF16 arrays at 1.05 GHz give 120.4224 TFLOP/s.
At 70% utilization a 1,792-byte FP8 weight edge needs 1.317 TB/s.
With a BF16 activation edge and FP32 partial sums amortized over
1,024 inner steps, the local feed estimate is 3.152 TB/s. The two
SRAM regions share one assumed 4 TB/s path. For the 4 MiB scratchpad,
double-buffered 128-step tiles plus a residual, two exchange chunks and
an input packet use 1,867,776 B. During output, two shards plus the
residual take 2,576,384 B. Stream shards and retain a running maximum
for greedy decoding. The full 8,208,384 B logits tensor cannot fit.

The [price inputs](prices.yaml) give 38.395 mm² of arrays, 12.642 mm²
of SRAM macros, 10 mm² of controllers, 10.08 mm² of links and 9.14 mm²
of shared logic. This leaves 2.044 mm² to the 82.301 mm² footprint.
The 63.74 W estimate is below the uniform 82.30 W cooling proxy.
Scaling [DeepStack's four-high case](https://arxiv.org/pdf/2604.04750v4#page=6)
by area is uncertain. Neither the temperature distribution nor the
available control and routing area has been physically validated.

For an overhead check, enlarge the logic without changing rates or
bank capacity. An extra 2 mm² fits the original outline. At 3 mm²
the stack area grows and the bill reaches $575.43. Adding 20% to the
SRAM macro area alone gives $572.39. Across all components, 11 mm²
of additional logic still beats the host design and 12 mm² does not.
This is an area sensitivity, with no credit for extra memory.

There are 698 matched sites per wafer. The [standard cost model](../../docs/design/silicon-cost.md)
charges one systematic DRAM yield factor and four bonding losses.
Applying DRAM yield independently per layer brings the total to $704.57.
Raising only this design's DRAM wafer price from $3,275.23 to $4,233
erases the advantage over the $632.39 host design. At $4,683 it crosses
the $662.00 five-plane design. These are silicon estimates excluding
engineering, masks, the board, cooling and the host.

| One change, repacked at fixed rates | Side (mm) | Eight stacks (USD) |
|---|---:|---:|
| SK hynix D1z DDR4, 0.296 Gb/mm² | 9.144 | 577.73 |
| [Samsung non-EUV D1z LPDDR5, 16 Gb / 61.20 mm²](https://www.techinsights.com/blog/samsung-12gb-d1z-lpddr5-euv-lithography-applied) | 9.648 | 640.42 |
| Micron D1z DDR4, 0.247 Gb/mm² | 9.936 | 678.38 |
| 7 µm via pitch | 9.216 | 586.35 |
| 20% more via sites | 9.198 | 584.00 |

The DDR4 densities are separate products from the same TechInsights
comparison. In steps of 0.001 Gb/mm² the host design becomes cheaper
at 0.267 and the five-plane one at 0.251. Each repack scans bank widths
of 32 to 192 grid units, taking the smallest integral height covering the
planar area, rejecting aspect ratios over 2 and minimizing the enclosing
square after the via budget. Using larger logic or slower DRAM at the
same time could change the comparison.

## Reproduce

After [building Lamport](../../CONTRIBUTING.md#setup), run from the repository
root in the project environment. The search visits 10 of 21 points.
The tests replay all 21. Fourteen do not fit and three meet the timing
target. At eight devices the next narrower array takes 10.02826 ms.
The next wider one takes 9.43120 ms and costs $4.51 more.

### What the source count covers

The [scorer](../hackathon/score.py) counts the entire silicon file,
including the HBM and LPDDR alternatives unused in this design.
It counts 26 estimates, 9 paper figures and 1 vendor figure.
Four of those inputs have published ranges. All four use the midpoint.

| Section in prices.yaml | Estimate | Paper | Vendor | With a range |
|---|---:|---:|---:|---:|
| `wafer` | 1 | 2 | 1 | 1 |
| `wafer_bonded` | 10 | 1 | 0 | 1 |
| `area` | 5 | 2 | 0 | 0 |
| `memory` | 2 | 0 | 0 | 1 |
| `packaging` | 2 | 0 | 0 | 0 |
| `power` | 4 | 4 | 0 | 1 |
| `chiplets` | 2 | 0 | 0 | 0 |

The zero in the score refers to the label `assumed` in prices.yaml.
The machine rates, utilization and topology remain hypothetical.
For example, the stack bandwidth estimate depends on the available
vertical connections and the assumed 95% port utilization above.

### Commands

~~~sh
export PYTHONPATH="$PWD/python"
d=experiments/stripe_sram
python -m lamport.cli check "$d/machine.yaml"
python -m lamport.cli size --model models/llama-3.1-70b --machine "$d/machine.yaml" \
  --prices "$d/prices.yaml" --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --mode engine --weights fp8 --kv fp8 --compute bf16 --jobs 1 \
  --vary level.card.devices=2,4,8 \
  --vary peak.bf16=86.016e12,94.6176e12,103.2192e12,111.8208e12,120.4224e12,129.024e12,137.6256e12 \
  -o stripe-replay.json
python experiments/hackathon/score.py chip stripe-replay.json "$d/prices.yaml"
python -m pytest -q tests/python/test_silicon_stripe_sram.py
~~~

OpenAI Codex researched, implemented and tested the study for @luxujing0.
