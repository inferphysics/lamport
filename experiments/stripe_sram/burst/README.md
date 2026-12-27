# One spare pair per two ports

**Eight stacks cost $496.56 at 9.26742 ms/token in the engine search.**
For 32 Llama-3.1-70B requests at context 4,096, use FP8 weights and KV,
BF16 compute and TP8. Keep both vocabulary tables on device. The
estimated time rises to **9.36028 ms** when charging two vocabulary
collectives, serial lookups and finite reads in groups of seven requests.
These are model results for a hypothetical chip.

[Machine](machine.yaml) · [Prices and sources](prices.yaml) ·
[Search result](grid.json) · [Tests](../../../tests/python/test_silicon_stripe_burst.py) ·
[Reproduction](#reproduce)

| Design | Per stack | USD for eight | Engine ms/token |
|---|---|---:|---:|
| [Four-plane control](../README.md) | 27 ports and 40 MiB data SRAM | 569.37 | 9.47515 |
| [Neutize #435](https://github.com/inferphysics/lamport/pull/435) | 30 ports and 12,000 MiB DRAM | 545.53 | 9.21021 |
| **Three planes here** | **28 ports and 11,550 MiB DRAM** | **496.56** | **9.26742** |

I replayed [#435 at 8230885](https://github.com/Neutize/lamport/tree/82308851fb7de2fcc3a78a9a2f528d6f1f55f892)
with the same Lamport build. The difference is **$48.97 lower cost
(8.98%) and 57.21 µs longer per token**. Both use the same wafer and
bond prices. The geometry, memory, compute and interconnect differ.
No timing credit here depends on reading data from a host.

## Put the imbalance where there are few reads

The [original experiment](../README.md) spreads all pages in proportion
to port capacity. Here the input embedding is read sparsely. Use it to
fill the uneven part of memory, leaving equal stripes for everything
read in bulk.

Each plane holds 28 tiles of 55 banks. Pair vertical neighbors into
14 groups. On one plane each group has 55 pairs of banks. Across three
planes this gives **165 pairs for two ports**. Assign 82 pairs to each
port and reserve the last pair for input embeddings on the even port.
Each pair supplies one 4 KiB page per row. As in [ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7),
a bank has 1,280 rows of 2 KiB. After a 5% reserve use 1,216 rows.

| Region per device | Pages | Use |
|---|---:|---|
| Common, 28 × 82 × 1,216 | 2,791,936 | 655,360 KV, 2,121,344 bulk weights, 15,040 input, 192 free |
| Extra, 14 × 1 × 1,216 | 17,024 | 17,024 input |
| Total | 2,808,960 | 2,808,768 occupied |

Number the common pages from zero in the order in the table. For
page `p`, use port `p % 28`, pair `(p // 28) % 82` and row
`p // (28 * 82)`. For extra page `q` use port `2 * (q % 14)`,
pair 82 and row `q // 14`. The two input regions together hold
16,032 whole 8,192-byte rows per device. An input read still uses
the shared pins. The separate serial lookup charge below allows all
32 requests to hit one port.

Within a 5 × 11 tile, mark row zero at the seam between vertical
neighbors. Pair the outer columns horizontally and pair rows 1–10
of the middle column vertically. This gives 27 pairs per tile.
Two middle banks remain at the seam, one on each side. Pair those
banks on the same plane. Each port takes its 27 local pairs in plane
order, then the seam pair of plane 0 for the even port or plane 1 for
the odd port. Plane 2 supplies the extra pair. The mapping test
covers every bank once. The row coordinate is independent.

## Why seven requests?

Each request reads 256 pages of KV per layer. At 28 ports this is
nine complete sweeps plus four pages. Advance the first port by four
for each successive request. Seven consecutive requests now give
exactly **64 pages to every port**. No pair needs a second row during
those 64 sweeps. If all starts align instead, the same ports see the
four extra pages on every request.

With 32 requests, schedule groups of 7, 7, 7, 7 and 4. The sum of the
largest port loads is `4 × 64 + 37 = 293`, the lower bound
`ceil(8192 / 28)`. A limit of six requests per group needs at least
six groups. Each has at least one partial sweep, so the sum is at
least `32 × 9 + 6 = 294`. The test checks every group size limit
from 1 to 32 by dynamic programming. This describes issue order for
the fixed batch. It requires concurrent reads within each group.

Use two full 16-port controllers at 5 mm² each, with 14 ports active
on each. At 95% of [ATLAS's 1 TB/s per controller](https://arxiv.org/pdf/2604.08044#page=10)
each port supplies 59.375 GB/s. Together this gives 1,662.5 GB/s.
With uniform reads over all 165 pairs the busiest port would take
83 of 165 pages, reducing that ceiling to 1,652.48 GB/s and raising
engine time to 9.30840 ms. The 1,024 pins at 0.5 Gb/s give a raw
64 GB/s per port. Transferring 27 pages leaves just 134.6 ns for
non-overlapped work at the proposed rate. Achieving this with small
banks, refresh and conflicts remains unverified.

For each contiguous span of N pages, charge the excess of
`ceil(N / 28) × 4096 / 59.375e9` over uniform byte time.
Per layer and device, charge the two 2-page norms, two 2,048-page
projections, two 256-page projections, three 7,168-page matrices
and the KV groups. Add the 32,064-page output table once. These
charges assume no overlap of the excess service times.

| Maximum requests issued together | Extra port time | With lookup and collectives |
|---:|---:|---:|
| 1 | 180.60 µs | 9.50929 ms |
| 4 | 48.15 µs | 9.37683 ms |
| 7 | 31.60 µs | 9.36028 ms |
| 32 | 31.60 µs | 9.36028 ms |

The engine step already includes 660 µs of CPU time and 160 layer
reductions. Follow [vocab_sync](../../../crates/lamport-core/src/cost/step.rs)
for another 14 hops of 65,536 bytes and seven of 1,026,048 bytes.
At 163.8 GB/s and 200 ns per hop these add 53.650 µs.
Budget 32 serial 8,192-byte reads plus 100 ns each for the input
lookups, or 7.615 µs. With compute, ring and stack rates down 5%,
the two extremes are 9.77274 and 9.92959 ms. At 10% lower rates
the engine alone takes 10.12869 ms. Fragmentation, bank conflicts
and host synchronization can cost more. These checks give no service
percentile or guarantee of sustained generation.

### What if reads cannot cross compute phases?

The [engine](../../../crates/lamport-core/src/cost/step.rs) overlaps
work at layer granularity. For a sensitivity check, take the slower
of compute and reads **separately** for the projections and attention,
then add those times. Keep one stack latency per layer in both cases.
For the selected chip, the 106,954,752 matrix bytes take 75.790 µs
of computation and 64.344 µs to read including norms. Attention takes
6.935 µs of compute and 20.183 µs of KV reads. The additional 0.916 ms
over 80 layers changes the result.

| Columns | USD | Engine ms | Separate phases, groups of 7 (ms) | Separate phases, single requests (ms) |
|---:|---:|---:|---:|---:|
| 120 | 496.56 | 9.26742 | 10.27599 | 10.42500 |
| 136 | 521.84 | 9.25647 | 9.55172 | 9.70073 |

The last two columns include collectives, lookups and finite reads.
**Use the wider point if cross-phase overlap is unavailable.** Seven
requests balance the ports but do not guarantee prefetch. The wider
grid point pays for a larger, logic-limited 75.732 mm² die. It has
no extra routing margin in this calculation.

## Capacity has a sharp edge

The selected design has only **192 pages free**. At 256 bytes per
request, token and layer, each additional position takes 160 pages
if packed across all 32 requests. That leaves 32 pages at 4,097.
The fixed TP8 plan fails at 4,098. The automatic search then chooses
TP4 across two stages and exceeds 16 ms. Even one new position needs
2,560 pages if the allocator starts a new page for each request and
layer. The separate sampled path uses BF16 tables and exceeds capacity
by 261,881,856 bytes at 4,096. The score uses the engine's FP8 byte
count. For example, storing one FP32 scale per 128 × 128 block of
the 80 layers' dense weights would need 510 more pages. This would
fail unless such metadata could use a separate reserve.

**A same-price alternative for whole pages.** Narrow all 16 arrays
from 120 to 112 columns and spend the area on 10 MiB of additional
data SRAM. Move the final 1,216 input rows from the common region
there, filling 2,432 usable pages and leaving the extra pairs intact.
Place new KV pages at `2789312 + 32 × layer + request` (zero-based).
Logic rises from 70.247 to 70.378 mm² in this trade. Both fit the same 71.741 mm² outline. The fixed
plan now has 2,624 free DRAM pages at 4,096. One more 16-token block
per request per layer leaves 64 pages at 4,112 and gives 9.59696 ms.
This is an alternative price and step check, separate from the sizing
result. At 4,113, byte accounting is short by 96 pages. Allocating
another complete block for each layer and request would be short
by 2,496 pages.

## Combined stress check

As a separate off-grid design, try to cover those risks together.
Use **132 columns and 12 MiB of data SRAM**. Move 1,459 whole rows
of the common input table into SRAM. Preallocate 257 consecutive KV
pages per request and layer. At 4,112 positions this gives 550 free
DRAM pages. Pack the 510 pages of hypothetical FP32 scales end-to-end,
leaving 40 pages. Each layer touches at most eight contiguous scale
pages on distinct ports. Charge one 100 ns startup and one page time
on the busiest port per layer, even at a shared boundary.

| Time at 4,112 positions | ms/token |
|---|---:|
| Engine step with a fixed placement | 9.26526 |
| Extra for separating projections and attention | 0.36451 |
| Two collectives and serial lookups | 0.06126 |
| Separate KV reads and finite weight spans | 0.17430 |
| Scale traffic | 0.01352 |
| **Total including those checks** | **9.87886** |

The model prices the 77.809 mm² logic at $535.33. Add 1 mm² of area
margin and round the side up to the next 10 µm. At **8.88 mm** the
same wafer equation gives **$542.08**. This is a sensitivity calculation,
separate from the $496.56 contest score. The remaining margin is small.
It still assumes the same port rates, scale handling within the stated
compute efficiency, and no extra storage for this workload beyond the
listed tensors, scales and reserve. No simultaneous 5% derating is claimed.

## Geometry and price risks

[TechInsights](https://www.techinsights.com/blog/micron-y52k-d1b-16-gb-ddr5-dram-transistor-characterization)
measures the complete Micron Y52K 16 Gb die at 36.00 mm², including
its seal. Use the fraction `2.5 MiB / 2048 MiB` for one bank. That
requires 43,945.31 µm². A 242 × 182 µm rectangle has only **0.22%**
extra area. The planar DDR5 die provides a density reference. Its interface
and timing play no role here.

Tile the plane seven across and four down. Each tile is 1,210 µm
wide with a 114 µm band after the fifth row from the seam. The
rectangle is 8,470 × 8,464 µm. Price the enclosing square. On 6 µm
centres ([Wang et al., section 2.2](https://doi.org/10.3390/electronics12051077)),
reserving an edge row and column leaves 200 × 18 = 3,600 sites.
Budget 1,024 each for data, supply and return, 128 for control and
384 spare. This is a smaller reserve than in the four-plane control.
Restoring all 6,400 sites raises the bill to $515.65. At 7 µm pitch
and 3,584 sites it is $507.92. The longest Manhattan distance from
a bank centre to its band centre is 1,542 µm. Neither routing, power
delivery nor the vertical interface has been physically validated.

For a direct density check against #435, give each bank that study's
`20 / 446.67` mm² from [Samsung D1b](https://www.techinsights.com/blog/samsung-k4k6e165ye-d1b-16gb-lpddr5x-process-analysis).
Repacking gives 8.552 mm and **$505.57**. This is a separate convention
using the reported nominal density. The selected bill uses the direct
fraction of Micron's full die above.

Hold [#435's process bracket](https://github.com/inferphysics/lamport/pull/435)
fixed to separate layout from wafer prices. The two endpoints are
[AccelStack's 14 and 10 nm proxies](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
The $4,988 midpoint is an estimate. No supplier quoted a DRAM price
for this design. Repack for each density by trying integer bank widths
from 160 to 320 µm, rounding heights up and limiting the aspect ratio
to two. Keep the tile arrangement, site budget and rates fixed.

| Density retained | Side (mm) | $3,984 wafer | $4,988 | $5,992 |
|---:|---:|---:|---:|---:|
| 100% | 8.470 | $455.66 | $496.56 | $537.45 |
| 95% | 8.684 | $476.64 | $519.94 | $563.25 |
| 90% | 8.925 | $501.41 | $547.57 | $593.72 |
| 85% | 9.170 | $527.51 | $576.67 | $625.82 |

With the comparison fixed at $545.53, a 10% density loss reverses
the saving. At the nominal outline the crossover is $6,191 per wafer.
There are 804 matched sites. [Lamport's cost model](../../../docs/design/silicon-cost.md)
uses one systematic DRAM yield term and three bond losses. Applying
DRAM yield independently per plane brings the bill to $583.09.
Both estimates exclude development, boards, cooling and the host.

## Compute and power checks

The 16 arrays each have 32 rows and 120 columns. At two BF16 operations
per MAC and [1.05 GHz](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
they give 129.024 TFLOP/s. At 70% decode efficiency the FP8 weight
edge alone takes 1.411 TB/s. Two BF16 activation streams and FP32
partial sums amortized over 1,024 steps bring two-way SRAM traffic
to an estimated 3.363 TB/s against a 4 TB/s assumption. The 4 MiB
scratchpad can hold 1,933,312 bytes of double-buffered 128-step tiles,
residual, exchange chunks and one input packet. Two output shards plus
the residual take 2,576,384 bytes. Stream the output for greedy
selection. All eight shards together would overflow.

[Price inputs](prices.yaml) charge 41.138 mm² for compute, 1.149 for
scratch, 10 for the controllers, 9.14 for shared logic and 8.82 for
14 transceiver pairs. Use 13 lanes at 90% of 112 Gb/s on a directed
ring and one host control lane. The resulting 1.494 mm² of logic
slack is small. Adding 9 mm² to logic still undercuts the fixed
comparison after resizing, while 10 mm² does not.

The power estimate is 63.10 W against a uniform 71.74 W cooling proxy.
Local hot spots could invalidate this estimate. Bandwidth density
is another risk. This layout requires 23.17 GB/s/mm². At the
12.77 GB/s/mm² of [a different two-layer device](https://doi.org/10.1109/JSSC.2026.3733213),
the engine takes 14.82679 ms. Even at 1,500 GB/s the engine only
just clears 10 ms and the extra collectives put it over.

## Reproduce

Windows 11 x64, AMD Ryzen AI 7 H 350, CPython 3.13.14 and a Lamport
0.4.0 release extension. Tested on the original submission base
`61c837d` and on `98a99b1`. CPU simulation only. No GPU driver or
serving runtime is involved. The commands below use a POSIX shell.

After [setup](../../../CONTRIBUTING.md#setup), run from the checkout
root. The inverse search visits nine of 18 points. The tests replay
all 18. Twelve have no plan and three meet the target. The 104-column
point takes 10.14775 ms. Moving from 120 to 136 columns costs another
$25.28 and saves about 11 µs.

~~~sh
. .venv/bin/activate
export PYTHONPATH="$PWD/python"
d=experiments/stripe_sram/burst
python -m lamport.cli check "$d/machine.yaml"
python -m lamport.cli size --model models/llama-3.1-70b --machine "$d/machine.yaml" \
  --prices "$d/prices.yaml" --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --mode engine --weights fp8 --kv fp8 --compute bf16 --jobs 1 \
  --vary level.card.devices=2,4,8 \
  --vary peak.bf16=77.4144e12,94.6176e12,111.8208e12,129.024e12,146.2272e12,163.4304e12 \
  -o burst-replay.json
python experiments/hackathon/score.py chip burst-replay.json "$d/prices.yaml"
python -m pytest -q tests/python/test_silicon_stripe_burst.py
~~~

For #435, save the [pinned price file](https://github.com/Neutize/lamport/blob/82308851fb7de2fcc3a78a9a2f528d6f1f55f892/silicon/n7-rotating-pairs.yaml)
as `reference-435.yaml` in the checkout root. Keep the same Python
environment and use the interface already on main.

~~~sh
python -m lamport.cli size --model models/llama-3.1-70b --prices reference-435.yaml \
  --machine experiments/hackathon/ch8_n7_five_plane.yaml --tpot-target-ms 10 \
  --concurrency 32 --context 4096 --mode engine --weights fp8 --kv fp8 --compute bf16 \
  --jobs 1 --vary level.card.devices=2,4,8 \
  --vary peak.bf16=96.768e12,116.1216e12,135.4752e12,154.8288e12,174.1824e12 \
  -o replay-435.json
python experiments/hackathon/score.py chip replay-435.json reference-435.yaml
~~~

The [scorer](../../hackathon/score.py) sees 27 estimates, eight paper
values and one vendor value in the silicon file. Five ranges use their
midpoints. Zero fields labelled `assumed` does not establish the
machine rates, link timing, cooling or feasibility of the layout.
The machine explicitly labels its assumptions.

Credit to Neutize for the three-plane comparison and process bracket,
to the [four-plane study](../README.md) for the cost basis and read
controls, and to [#344](https://github.com/inferphysics/lamport/pull/344)
and [#216](https://github.com/inferphysics/lamport/pull/216) for wafer
and packaging methods. OpenAI Codex researched, implemented and
tested this experiment for @luxujing0.
