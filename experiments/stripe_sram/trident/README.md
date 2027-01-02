# Feeding four stacks through 48 ports

**$399.15 per card at 9.84562 ms/token in Lamport.** A separate replay
with finite buffers gives **9.97038 ms**. The difference between passing
and missing 10 ms is one stripe of buffer space. When keys and values
share a reservation through the end of a block, the replay takes 10.78839 ms.

[Machine](machine.yaml) · [Cost inputs](prices.yaml) · [Grid](grid.json) ·
[Timing replay](replay.py) · [Tests](../../../tests/python/test_silicon_stripe_trident.py)
· [Reproduce](#reproduce)

This is a hypothetical card for one Llama-3.1-70B decode step, 32 requests
at 4,096 positions, FP8 weights and KV, BF16 compute and TP4. Both
vocabulary tables and all KV live in stacked DRAM. There is no host
memory tier. The 4 MiB SRAM is scratch space.

| Design | Stacks | Ports per stack | Card USD | Engine ms/token |
|---|---:|---:|---:|---:|
| [Previous three-plane design](../burst/README.md) | 8 | 28 | 496.56 | 9.26742 |
| [#440, c4b8f23](https://github.com/xieshubin2020/lamport/tree/c4b8f231073beb6a6de449fa83e6d3bf6553cb1f/experiments/kv_stripes) | 4 | 58 | 413.40 | 9.82774 |
| [#448, 45f7589](https://github.com/Memnant/lamport/tree/45f75895a2391c93a587b04e44d6f8b94be00d99/experiments/cold_rows) | 4 | 57 | 409.32 | 9.91555 |
| **Three controllers here** | **4** | **48** | **399.15** | **9.84562** |

I reran both four-stack grids with the same engine. Relative to #448
the saving is $10.17 (2.48%) and the engine step is 69.93 µs shorter.
The studies share a density premise and the $5,992 DRAM wafer proxy.
Here, using three 16-port controllers instead of two 32-port blocks
saves 5.08 mm². Four additional ring lanes cost back 2.52 mm².
The smaller plane matters too. Holding the other inputs here fixed
and charging the two larger controllers gives **$418.54**.

## Make every bulk read use all 48 ports

A stack has three DRAM planes sharing 48 vertical buses. A physical
bank has 1,280 rows of 2 KiB, as in [ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7).
Use the same 5% capacity reserve as Lamport, leaving 1,216 rows.
A pair of banks supplies a 4 KiB page. A group of 16 pairs on one
plane supplies a 64 KiB logical row, accessed one bank at a time.

Divide each plane into three bands of 43 columns by 24 banks. In
each column, pair adjacent banks on each side of the central bus
strip. A band has 516 pairs for 16 ports. In increasing column order,
give every port 32 pairs, plus one more if its index modulo four
equals the plane number (0, 1 or 2). Each plane has four such ports
per band. Across the stack, 36 ports have one extra pair and 12 have
none. The longest bank-centre to bus-centre Manhattan distance in
this floorplan is below 2.4 mm.

For common page `p`, take port `p % 48` and stripe `i = p // 48`.
Use row `i // 96`, group `g = (i // 16) % 6`, plane `g % 3` and
local pair `16 * (g // 3) + i % 16`. Extra page `q` uses row
`q // 36` and the `q % 36`-th extra port in ascending order, on its
extra pair. The tests invert every pair assignment for a full row.
The row coordinate repeats the same mapping 1,216 times.

| Per stack, in 4 KiB pages | Pages |
|---|---:|
| Common space, 48 × 96 × 1,216 | 5,603,328 |
| 80 layers, each padded to 1,430 stripes | 5,491,200 |
| Output table | 64,128 |
| Norms and scales, 83 stripes | 3,984 |
| Input table in common space | 20,352 |
| Six stripes per layer for 48 more positions | 23,040 |
| **Common pages still free** | **624** |
| Extra space, all used for the rest of the input table | 43,776 |

Each layer reads 52,224 weight and 16,384 KV pages per rank.
Round the sum up once, leaving 32 unused pages. Use one stripe
for two BF16 norms, one FP32 scale per 128 × 128 weight block and
one per request, KV head and K/V side. Allow three more stripes
for the table scales and last norm. Two consecutive 4 KiB pages
of each input row always fall on different ports.

One extra stripe per layer holds eight new positions, one 4 KiB page
per request, with 16 spare pages. The 624 pages left cannot fit the
next 80 stripes. This is a **space** check only. The engine's compact
accounting fits 4,189 positions and fails at 4,190. Its separate
`sampled_step` path already exceeds the limit by 402,915,328 bytes at
4,096. Only the specified engine search is scored.

## Why the keys must leave early

At 1,024 pins and 0.5 Gb/s per pin, one stripe of 48 pages arrives
every 64 ns while streaming. Charge 100 ns to open each stream and
an uncovered gap at subsequent 16-stripe boundaries. The layer stride
of 1,430 stripes gives eight starting alignments. The 80 layers end
on a boundary. At 95% of three 1 TB/s controllers the engine sees
2,850 GB/s, which allows **79.764 ns** between rows. The replay
rounds this up to 80 ns (2,849.39 GB/s).

One FIFO slot holds a whole stripe. A new transfer waits for the
previous transfer and the release of the slot it needs. No slot
returns while it still holds an unread page. Compute may run while
a future packet is in flight.

* **Projection.** At [1.05 GHz](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2),
  51 panels of 32 × 64 give 219.3408 BF16 TFLOP/s. Read a 64 × 64
  FP8 weight page per active panel per 64 cycles. Each read takes
  six SRAM cycles, overlapped only within a wave when data is ready.
  Charge 31 + 63 cycles for fill and drain and eight for steering.
  Pair the gate and up panels in waves of 46, 46, 44, 44 and 44.
* **Attention.** Traverse the 32 windows of 128 positions in
  window-major order over 32 requests. Each group of 24 blocks
  has distinct requests. The last group has 16. A full group reads
  192 key pages, then 192 value pages. The preceding QKV projection
  ends 32 pages into a stripe. The two halves together touch **nine**
  stripes. In both runs the key product starts when keys arrive. Holding
  them through the value product leaves no room to get ahead. Instead,
  release completed key stripes after the key product, retaining the
  shared boundary stripe. The stream can advance while the online
  softmax switches phases.
* **Array feed.** Split 48 panels into two 8 × 64 paths each. Four
  paths per block handle two KV heads and two 64-wide halves. Clock
  three of four 24-path cohorts each tick, rotating the idle group.
  Each path gets at least 128 active ticks in 172 cycles. Charge six
  more for SRAM access and 7 + 63 for fill and drain on **each**
  product. Allow 32 cycles between products.
* **Communication.** Use 17 links at 12.6 GB/s each on a directed
  four-stack ring. One further pair handles host control. Wait for
  both six-hop reductions per layer, paying 200 ns per hop plus
  payload time. Serialize 32 embedding lookups and one reduction
  up front. Gather the output projection in ten waves of at most
  51 panels, paying three hops per wave. Keep the engine's 660 µs
  CPU charge and 5 µs per layer. Charge a separate stripe with
  startup for metadata and one for KV updates in each layer.

| Replay change, one at a time | ms/token |
|---|---:|
| Nine slots, 80 ns gap, 32-cycle switch | **9.97038** |
| Keep keys through the value product | 10.78839 |
| Eight slots throughout | 10.23471 |
| 85 ns gap | 9.99809 |
| 86 ns gap | 10.00369 |
| 100 ns gap | 10.08383 |
| 64-cycle switch | 10.01036 |

The following storage counts are in 4 KiB pages. Nine slots take
432 pages. Projection uses at most 492 more (128 residual, 128
normalized input, 112 fused intermediate, 102 FP32 partials and 22
metadata). Attention budgets 128 residual, 32 query, 64 running
output, 48 score and 22 metadata pages including running maxima
and sums. The gather uses 128 input, 102 partial, 204 exchange
and 36 scale and norm pages. The maximum combined occupancy is
924 pages against 972 after reserve. A whole gathered vocabulary
would overflow it. Consume the chunks as they arrive.

**The FIFO check has a limit.** At peak, reads and writes alone
take `72 × 64 × 1.05 + 48 × 64 = 7,910.4` GB/s of an assumed
8 TB/s. Cycling all 196,608 bytes of FP32 scores through shared
SRAM twice in the 32-cycle switch would need **12.90 TB/s** on
its own. The schedule requires array-local query reuse, running
accumulators and a pipelined online softmax as scores leave the
array, including during the 70-cycle drain. Reserved SRAM space
does not prove that local path, its timing or its area. Bank
conflicts, softmax accuracy and sustained service need validation.

## When the lower cost disappears

The [price file](prices.yaml) gives the sources and conversions.
Use 2.5/2,048 of a [36 mm² Micron Y52K die](https://www.techinsights.com/blog/micron-y52k-d1b-16-gb-ddr5-dram-transistor-characterization)
per bank, divided by 1.30 following [#437](https://github.com/inferphysics/lamport/pull/437).
[Micron, p. 1](https://assets.micron.com/adobe/assets/urn:aaid:aem:a1133dcd-40d3-49f6-9d56-0d3fbc22527f/renditions/original/as/1-gamma-technology-brief.pdf#page=1)
reports over 30% more **bits per wafer** for 16 Gb DDR5 from 1β to 1γ.
The selected 240 × 141 µm bank needs about 1.29862× the areal density.
The wafer figure alone cannot establish that.

To see why, apply Lamport's square-site formula to both generations.
With a 5 mm edge exclusion and a 0.2 mm scribe lane, 36 mm² gives
1,614 sites. Equal yield would require at least 2,099 sites for
the reported gain. Inverting the formula bounds the new area at
27.650 mm², enough for 1.3020× density. If the reported bits count
good dies and yield rises by 1% relatively, 2,078 sites suffice.
The bound drops to 1.2889×. With equal yield and no scribe lane
it is 1.2906×. These are scenarios. Micron gives neither those
process details nor a die area in the brief.

Budget a 645 × 60 µm field per port with 215 × 20 sites on 3 µm
centres. Leave a one-site border. Inside, 16 × 18 groups each have
four signal, four supply, four return and one spare site. That
allows 1,024 data and 128 other signals. The plane occupies
`43 × 240` by `3 × (24 × 141 + 60)` µm. Price the enclosing
10.332 mm square. [Arnaud et al.](https://doi.org/10.1557/mrc.2020.77)
report 1–4 µm hybrid bonding and a 2 µm via process through three
wafers. The four-wafer stack here needs both at adequate yield.

| Change in isolation | Card USD |
|---|---:|
| 4 µm pitch, repacked to 10.408 mm | 405.38 |
| 6 µm pitch, 8 × 36 repair groups, 10.620 mm | 423.60 |
| Density factor 1.29, 10.404 mm | 405.32 |
| Density factor 1.27, 10.476 mm | 411.02 |
| Density factor 1.25, 10.548 mm | 417.55 |
| Two additional mm² of logic | 406.20 |
| Three additional mm² of logic | 410.22 |
| Independent DRAM yield on each plane | 495.06 |

**How much could testing change the comparison?** [Silicon Analysts](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026)
quotes $5–15 per chiplet. This design and #448 each treat a bonded
stack as one chiplet and charge $10 once, before yield loss. The
source gives no stack-specific price. At either end of the range,
using the same fee in both designs leaves a $10.05–10.29 gap. If only this
design needs extra testing, $1 more per stack gives $404.94 per
card and $1.76 more erases the saving against #448 at its midpoint.
Only the midpoint enters the scored grid.

The tests search integer bank widths of 140–300 µm with aspect
ratio at most two and all 1–288 group counts across the field.
The reference logic uses 69.935 mm² of compute, 15 mm² for controllers,
11.34 for links, 1.149 for SRAM and 9.14 for shared logic.
Only **0.186 mm²** remains. The fixed allowance uses twice the
non-core share from ATLAS. Charging another two full sets of
controller, network and vector logic at the Stratum areas on
[page 10](https://arxiv.org/pdf/2604.08044#page=10) adds 21.88 mm²
and raises cost to $489.01. Physical routing is unresolved.

The uniform cooling bound is 106.75 W per stack against 103.43 W
at modeled peak. Moving DRAM energy from 0.77 to 0.88 pJ/bit
adds 2.51 W. Also charging two sets of ATLAS control, vector and
network power adds 3.18 W and crosses the cap. Local hot spots
may bind sooner. Reducing the engine's compute, DRAM and ring
rates together by 1% gives 9.93234 ms and by 2% gives 10.02084 ms.

### Can it run at 25 °C ambient?

As a separate stress test, use the [DeepStack thermal fit, pp. 5–6](https://arxiv.org/pdf/2604.04750v4#page=6)
without scaling for die area. Its resistance is `0.56 + 0.01 × 3`
°C/W for three DRAM layers. At 103.43 W the 85 °C target requires
ambient at or below **23.98 °C**. At 25 °C the estimate is 86.02 °C.

At the same **$399.15**, redesign the logic with 50 panels, 15 ring
lanes plus one control pair and 7 MiB SRAM. Each peak link pair costs
0.63 mm² and 0.69 W. This leaves 1.96 mm² unused, keeps the same
DRAM floor and takes eleven waves to gather the output. With the
same peak rates per panel and lane, this alternative uses 101.16 W.
It reaches **84.68 °C** at 25 °C. One unbudgeted watt would erase
the margin.

| Unscored 50-panel variant, 24 slots, 64-cycle switch | Engine ms/token | Replay ms/token |
|---|---:|---:|
| 85 ns between rows, 2,836.54 GB/s | 9.97104 | 9.97711 |
| 90 ns between rows, 2,823.81 GB/s | 9.99929 | 10.00728 |

### A more tolerant point outside the scoring grid

Return to 51 panels and 17 ring lanes. Use 4 µm pitch, 7 MiB SRAM
and 24 slots. Allow 1 mm² of additional logic. Round the side up to 10.416 mm on the new pitch. This costs
**$406.15** with all three controllers. At a 100 ns gap the raw
schedule gives 2,798.69 GB/s and the engine takes **9.99025 ms**.
At that gap with a 64-cycle switch the FIFO replay gives **9.97848 ms**.
Twenty slots in 6 MiB miss at 10.00326 ms. These two timing checks
have different overlap assumptions. Both still rely on local reuse.

## Reproduce

Windows 11 x64, Ryzen AI 7 H 350, CPython 3.13.14, Rust 1.101.0
and the Lamport 0.4.0 release extension. CPU simulation only, with
no GPU driver or serving runtime. After [setup](../../../CONTRIBUTING.md#setup)
use a POSIX shell at the checkout root.

~~~sh
. .venv/bin/activate
export PYTHONPATH="$PWD/python"
d=experiments/stripe_sram/trident
grid=193.536e12,206.4384e12,219.3408e12,232.2432e12,245.1456e12
run_grid() {
  python -m lamport.cli size --model models/llama-3.1-70b \
    --machine "$1" --prices "$2" --tpot-target-ms 10 --concurrency 32 \
    --context 4096 --weights fp8 --kv fp8 --compute bf16 --mode engine \
    --jobs 1 --vary level.card.devices=2,4,8 --vary "peak.bf16=$3" -o "$4" &&
  python experiments/hackathon/score.py chip "$4" "$2"
}
python -m lamport.cli check "$d/machine.yaml"
run_grid "$d/machine.yaml" "$d/prices.yaml" "$grid" trident-replay.json
python "$d/replay.py"
python -m pytest -q tests/python/test_silicon_stripe_trident.py
~~~

The inverse search visits nine of 15 points. The tests rebuild all
15. Two stacks never fit, 57 panels exceed the power cap and six
points pass both gates. At TP4, 48 panels need 10.22827 ms. Going
from 51 to 54 costs another $15.92 for about 6 µs. The cost and
timing results match earlier runs on `61c837d` and `6b5c3b4`.
The scorer sees 23 estimates, four paper figures and one vendor
figure in the silicon file, with three ranges at the midpoint.
Machine rates and efficiencies are explicitly marked assumed.

For the two independent comparisons, save each pair of pinned
YAML files locally under the names below. Use the same function
and shell. No third-party programs are needed.

| Reference | Machine | Prices |
|---|---|---|
| #448 | [448-machine.yaml](https://github.com/Memnant/lamport/blob/45f75895a2391c93a587b04e44d6f8b94be00d99/experiments/cold_rows/machine.yaml) | [448-prices.yaml](https://github.com/Memnant/lamport/blob/45f75895a2391c93a587b04e44d6f8b94be00d99/silicon/n7-cold-rows.yaml) |
| #440 | [440-machine.yaml](https://github.com/xieshubin2020/lamport/blob/c4b8f231073beb6a6de449fa83e6d3bf6553cb1f/experiments/kv_stripes/machine.yaml) | [440-prices.yaml](https://github.com/xieshubin2020/lamport/blob/c4b8f231073beb6a6de449fa83e6d3bf6553cb1f/silicon/n7-kv-stripes.yaml) |

~~~sh
run_grid 448-machine.yaml 448-prices.yaml "$grid" 448-replay.json
run_grid 440-machine.yaml 440-prices.yaml \
  189.2352e12,206.4384e12,223.6416e12,240.8448e12,258.048e12 440-replay.json
~~~

Thanks to Memnant for the 51-panel comparison, repair groups and
streamed gather, xieshubin2020 for queue and array checks,
strongkeep-debug for the density and wafer proxies, Neutize for
the plane and pitch comparisons, and the authors of [#344](https://github.com/inferphysics/lamport/pull/344)
and [#216](https://github.com/inferphysics/lamport/pull/216) for bonded
pricing and area methods. OpenAI Codex developed, checked and
submitted the study for @luxujing0.
