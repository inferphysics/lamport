# Keep the vocabulary on card and stream the result

**Challenge 8 · $409.32 per four-device card · 9.91555 ms/token.**
The [first design](https://github.com/Memnant/lamport/tree/555cc158a211dc02cbc5fae04abeff4ec0a7c6de/experiments/cold_rows)
cost $427.21. Shrinking just the logic would save two cents. Shrinking
just the memory would save nothing. The revision changes both and keeps
the original bank assignment. In a separate queue replay the new design
has **13 µs** to spare. Reading the last KV pages twice would use it up.

[Machine](machine.yaml) · [Silicon inputs](../../silicon/n7-cold-rows.yaml) ·
[Sizing](sizing.json) · [Mapping](layout.py) · [Queue replay](timing.py) ·
[Tests](../../tests/python/test_silicon_n7_cold_rows.py)

This is a design study for Llama-3.1-70B, batch 32, context 4,096, FP8
weights and KV, BF16 compute. The [scorer](../hackathon/score.py) counts
zero assumed silicon inputs. Of the 28 inputs, 20 are estimates, six
come from papers and two cite vendors. Three use range midpoints. The
machine itself is hypothetical. Sustained rates, routing and accuracy
remain unverified.

## Reproduce from the repository root

```sh
e=experiments/cold_rows
s=silicon/n7-cold-rows.yaml
lamport size --model models/llama-3.1-70b --machine "$e/machine.yaml" \
  --prices "$s" --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine --jobs 2 \
  --vary level.card.devices=2,4,8 \
  --vary peak.bf16=193.536e12,206.4384e12,219.3408e12,232.2432e12,245.1456e12 \
  -o "$e/sizing.json"
python experiments/hackathon/score.py chip "$e/sizing.json" "$s"
python "$e/layout.py" --all
python "$e/timing.py"
pytest -q tests/python/test_silicon_n7_cold_rows.py
```

The search planned nine of fifteen points. The tests revisit all fifteen.
Each band has 15–19 panels, each a 32 × 64 half-array of MACs. Seventeen
give `3 × 17 × 32 × 64 × 2 × 1.05 GHz = 219.3408 TFLOP/s` per
rank using the [TPUv4i clock](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2).
The four main projections and the output head issue waves up to 40, 43,
45, 43 and 51 panels wide. Removing three of the old 54 panels adds no
waves, though the engine charges for the lower peak. One more ring lane
helps cover that loss.

TP4 wins with one group in flight. The engine places part of layer 0's
KV in SRAM. Forcing all weights and KV into the stack gives the same
time, leaving all usable SRAM for scratch. Neither plan reads host DRAM.
Keeping the hardware fixed and derating stack, compute and ring together
by 0.5% gives 9.95909 ms, by 1% gives **10.00307 ms**. The old card
could absorb 5%.

## How much capacity changes the result?

The [config](../../models/llama-3.1-70b/config.json) has two untied
vocabulary tables. Give each rank 32,064 rows of each. The
[ordinary engine step](../../crates/lamport-core/src/cost/step.rs) uses
5,617,216 pages of 4 KiB each per rank. For a separate storage check,
keep all 161 RMSNorm vectors in BF16, add one FP32 scale per output row
including both tables, and store one K and one V scale per layer.
A page holds a 64 × 64 FP8 weight tile or 16 consecutive positions
of K **and** V for one request and one local KV head.

| Per rank | FP8 pages | Other pages |
| --- | ---: | ---: |
| QKV per layer | 5,120 | 3 including KV scales |
| O per layer | 4,096 | 8 |
| Gate and up per layer | 28,672 | 14 |
| Down per layer | 14,336 | 8 |
| Two RMSNorms per layer | 0 | 8 |
| Two local KV heads per layer | 16,384 | 0 |
| Each vocabulary shard, once | 64,128 | 32 |
| Final norm, once | 0 | 4 |

Thus `80 × 68,649 + 2 × 64,160 + 4 = 5,620,244` pages. Reserve another
2,560 for the next column, one per request and layer, packing both heads
for up to eight new positions. Total **5,622,804**. The extra column is
a capacity check. The timed step still uses 4,096 positions.

Precedents for [row scales](https://docs.vllm.ai/en/v0.35.0/features/quantization/formats/),
[output head](https://docs.vllm.ai/en/v0.35.0/features/quantization/online/#quantizing-the-lm_head),
[KV](https://docs.vllm.ai/en/v0.35.0/features/quantization/quantized_kvcache/)
and [input lookup on another model](https://github.com/1austinanderson/aa-glm53-flash-rtx-pro-6000/blob/825c3f66ac6b8aede167c241bdde26dda5b2257e/README.md#L226-L237)
motivate this combination. It needs its own conversion and accuracy
checks. Switching just the two tables to BF16 costs another 128,192
pages and breaks residency.

## Isolate the narrow region

As in [ATLAS Table 3](https://arxiv.org/pdf/2604.08044#page=7), a bank
has 1,280 rows of 2 KiB. Pair adjacent banks for a page. Keep the last
64 rows unused everywhere for the engine's 5% reserve. One additional
pair repeated down three planes buys 3,648 usable pages.

* **Uniform 27** pairs per port per plane on 57 ports gives 5,614,272
  pages, short by 8,532. Uniform 28 gives 5,822,208.
* **Mixed** gives 5,647,104. In each band divide 516 pairs among 19
  ports at boundaries `floor(516 × i / 19)`. Ports 6, 12 and 18 get
  28 pairs, the other sixteen get 27. Repeat across three bands.
  The remaining 24,300 pages are free after the extra column.

Place the 5,556,084 sequentially read pages first, then the extra column,
input scales and input table. In the common region take successive
remainders by 57, 27 and 3 for channel, pair and plane. The quotient is
the row. For the suffix subtract the common length and use radices 9
and 3 on the long ports' last pair. `layout.py --all` round-trips
every usable page. No indirection table is needed.

Each port gets 97,475 or 97,476 sequential pages. The maximum is optimal
by counting. In every layer order KV by head, 16-position block, then
request. All 32 last pages for a head use distinct ports. The busiest
port in a full layer reads **288 pages**, also the counting bound.
If the last KV layer instead ended at the last occupied page, 8,532 of
its 16,384 pages would fall on just nine ports. Those ports each get
948 extra pages, peaking at **1,086**. Input lookup can tolerate this
imbalance because even 32 distinct local lookups need at most 96 pages.
The stock scorer has no per-port penalty for either order.

## Price the footprint

Use the [full 36 mm² Micron die](https://www.techinsights.com/blog/micron-y52k-d1b-16-gb-ddr5-dram-transistor-characterization)
and transfer 1.30× in density from [Micron's bits per wafer comparison](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1)
as in [#437](https://github.com/inferphysics/lamport/pull/437).
Bits per wafer also depend on yield and edges. A custom stacked bank
could need more periphery. At this proxy, 2.5 MiB takes 33,804.09 µm².
Fix width at 121.25 µm and round height up to 279 µm.

Each band has 86 × 12 banks. Place six rows on each side of a strip
of 19 via fields. Count pairs by column, alternating sides, then take 14
from one side and 13 or 14 from the other on each port. This keeps a
single opening at 28 banks or fewer. At 121.25 × 279 µm per bank the
bank span is 10,427.5 µm.

### What fits in a field?

Give every via **4 × 4 µm**. [Haneda et al., ECTC 2025](https://www.sony.com/en/SonyInfo/technology/publications/study-of-2-x-4-um-pitch-capsule-shaped-tsvs-and-2-um-pitch-tsvs-in-wowow-integration/)
combine 2 × 4 µm capsule vias and 2 µm pitch circular vias. Allow the
capsules for power and returns, the round ones for signals. Separately,
[IRT Nanoelec, p. 28](https://irtnanoelec.fr/wp-content/uploads/2025/05/IRT_RP24-BD.pdf#page=28)
reports a 4 µm hybrid bond option on a three-layer test vehicle. These
are discrete geometries. Neither source verifies this fourth wafer or
this DRAM process. [Wang et al., VLSI 2023, T18-2](https://archive.vlsisymposium.org/23web/files/program/VLSI2023_Advanceprogram0612.pdf#page=53)
report 2,048 I/O at 541 Mb/s in multilayer SeDRAM. That motivates
the per-pin rate but leaves concurrent use of all 57 ports open.

* Each port needs 1,024 data and 128 control lines. Arrange 18 × 16
  groups of 7 × 2 sites, leaving two spare columns in a 128 × 32
  rectangle. Each group has four signals, two spares, four power and
  four return sites. Assign the ith signal to the ith surviving signal
  site. It needs three choices and survives any two local signal losses.
  Three fail. Spare count via [Jiang et al., Fig. 1a](https://past.date-conference.com/proceedings-archive/2017/pyear/PAPERS/2012/DATE12/PDFFILES/07.7_2.PDF#page=2).
* Leave one empty row or column on every edge. Nineteen fields of
  130 × 34 sites span 9,880 µm. Height sets the square side at
  `3 × (12 × 279 + 34 × 4) = 10,452 µm`. Only installed banks count
  as storage. No yield credit for repairs, no rail fault or IR-drop
  guarantee.

The logic bill in mm² is 69.9346 for compute, 1.1492 for SRAM, 20.08
for two full [Stratum controllers](https://arxiv.org/pdf/2604.08044#page=10),
9.14 for the two shares of outside-core area via
[#414](../../silicon/n7-five-plane.yaml) and 8.82 for fourteen
[RX/TX pairs](https://doi.org/10.1109/JSSC.2023.3313524). Alternate ports
between controllers, 29 and 28 of 32 used. Thirteen pairs send to the
next rank and receive from the previous at 163.8 GB/s payload. One pair
gives the host 12 GB/s. Memory at **109.244304 mm²** exceeds logic at
109.123860. There are 521 sites, with 103.12 W per stack at full rate.

| Change from this design | Card USD |
| --- | ---: |
| Selected design | 409.32 |
| Use old logic | 427.21 |
| Use old memory plane | 427.19 |
| 28 pairs everywhere, area lower bound | 420.14 |
| No guard / two-site guard | 408.57 / 411.02 |
| Add two 0.67 mm² vector units | 414.23 |
| Also add 2 × (6.60 NoC + 3.67 control) mm² | 500.04 |
| Transfer 1.25× density, same bank width | 443.78 |
| Double every signal and rail, 6,912 sites | 418.44 |
| Use 6 µm pitch | 429.81 |
| Charge DRAM wafer and defect yield on every plane | 509.65 |

The uniform bound packs 3,192 unrounded banks and 57 guarded fields
perfectly. The last two geometric stresses change the bank aspect
ratio. Dual vias use 17 × 17 groups of 8 × 3 with one group idle,
and 6 µm uses 13 × 23 groups of 7 × 2. Both retain the border.
See `side_um()` for dimensions. These are area budgets, with very
little allowance for changes to the logic.

## Where the time goes outside the scorer

`timing.py` counts ticks of 1/21 ns. At 0.5 Gb/s per pin a port moves
a page in 64 ns. A 100 ns opening per 13 pages would give 57.13 GB/s
on full groups. The engine budgets 56. The replay charges each opening
even on partial groups, both norms, all scales, six cycles for a pipelined
5 ns SRAM read per tile or window, and 200 ns per hop. The opening
uses the stock path latency as a trial value.

1. Read the input scales in one parallel pass. Serialize all 32 lookups
   but fetch both pages of each row together. The tests check all 32,064
   rows for distinct ports. Then reduce the hidden vector on the ring.
2. Issue 64 × 64 FP8 weight pages to 32 × 64 panels, one per active
   panel per 64 cycles. Divide the output columns evenly across the
   minimum number of tiles. For width `3d+r` each band gets d or d+1
   pages. Rotate within a band, then hand at most one surplus page to
   another band. Store pages in this offline order so accumulators stay
   fixed. Budget five shift stages, two handoff stages and 31 + 63
   cycles for systolic fill and drain. A port reuses a FIFO slot only
   after its 64 cycles of reads.
3. Use alternating 256-page KV buffers. Each window covers 128 positions
   for all requests of one KV head. Wait for its last page. Allow at
   least the math time at 60%, both serial inner dimensions and one
   read at 4 TB/s. Add 32 cycles for the switch from QK to PV and
   101 cycles at the end of each head. The last window already includes
   the last 32 pages. Direct these to reserved slots on arrival, keep
   them through the update and charge a full write per head and request.
4. Keep all five phases serial, with a complete six-hop ring reduction
   after O and another after down. Allow at least the engine's compute
   plus collective time on every layer. Add 5 µs per layer and 660 µs
   of host time. Dense tiles may briefly run above 70%.
5. Gather BF16 logits by stripe. Nine stripes have 50 groups of 64
   local columns and the last has 51. Each stripe takes three hops. Across all stripes each rank sends
   6,156,288 B. Even the largest stripe clears in
   under 4.43 µs, before the next tile can finish its 8,192 cycles.
   Charge the last gather after the output compute floor. Consume
   results in flight. A full gathered tensor would exceed SRAM.

| Queue condition | ms/token |
| --- | ---: |
| Four slots per port, 64 GB/s bursts, 100 ns openings | 9.98730 |
| Serialize all 96 input pages | 9.99768 |
| Read the KV tails again | 10.01366 |
| Gather only after all logits are ready, ignoring storage | 10.02106 |
| Both tail reread and late gather | 10.04742 |
| Three FIFO slots | 10.16483 |
| 150 ns openings | 10.11596 |
| Cap each dense tile at 70% | 11.10880 |
| 56 GB/s plus openings | 10.22561 |
| 64 cycles to switch from QK to PV | 10.08578 |
| Spill scores and online state to shared SRAM | 10.32740 |
| KV limited to 3,427 GB/s | 10.13196 |

### What has to be local?

The [scratch test](../../tests/python/test_silicon_n7_cold_rows.py)
budgets 3,929,024 B for projections or 3,708,928 B for attention within
3,984,588 usable bytes. After QKV release the normalized input but keep
the residual. Reserve the tail slots and double buffer the KV. The
projection budget covers the two MLP branches or four logits stripes.
After activation, two 128 KiB reduction buffers fit beside the single
remaining MLP branch. A ring receiver must add 78 BF16 values per cycle.

Target 8 TB/s from 128 banks of 32 KiB each at 64 B/cycle and 1.05 GHz
(8.60 TB/s raw). Ingress plus KV can need 7.648 TB/s. The KV route
must be wider than the dense path of 51 × 64 B/cycle. Each request has
eight query heads per KV head. Independently driven 8-row groups would
let 16 panels cover 64 blocks of 8 × 64 outputs. Q, one window of scores
and online accumulation fit in the footprint of one set of FP32 tile
accumulators. They need local reuse. Sending scores and state back
through shared SRAM every window breaks the budget. The spill row
reserves full ingress and adds both reads and writes. Bank conflicts,
operand routing, FP8 conversion, softmax, control area, timing closure
and cooling still need validation.

## Controls and credit

I replayed these on [f92ef20](https://github.com/inferphysics/lamport/commit/f92ef20d72fa60c203ac3567ff930e535e6721d7)
using the machine, prices and grids at the linked revisions.
Their design notes motivated the controls here. To repeat each run,
use the commands in that revision with its two YAML files as inputs to
this engine. No code from those branches is needed.

| Pinned submission | USD | ms/token | Comparison |
| --- | ---: | ---: | --- |
| [#437](https://github.com/strongkeep-debug/lamport/tree/1d0a364d4e51c800123d9ae62769e6c796a9cca7/experiments/split_rows) | 423.60 | 9.86008 | Split buses, different scales, directed ring |
| [#440](https://github.com/xieshubin2020/lamport/tree/3264511fc822f227770e5700536ed70350cb3280/experiments/kv_stripes) | 498.35 | 9.44107 | KV striping and bounded queues |
| [#442](https://github.com/Neutize/lamport/tree/10fd3333a65f6462682f6e2ae9cf002b03b558c2/experiments/paired_planes) | 420.21 | 9.79560 | Folded stacks and a two-way ring |

See [#436](https://github.com/inferphysics/lamport/pull/436) for unequal
ports and #437 and #442 for tighter via layouts. Here only input rows
reach the narrow suffix. The $10.89 gap to this revision of #442 depends
on process and link assumptions. Holding the other card fixed, reducing
our per-bond yield from 95% to 94.14% would erase it. This is a model
comparison at pinned revisions, with no claim of a global minimum or
measured hardware performance.
