# Four stacks, 55 pairs of DRAM channels per stack

[Machine](machine.yaml) · [Prices](../../silicon/n7-split-rows.yaml) · [Search result](sizing.json) · [Replay](replay.py) · [Tests](../../tests/python/test_split_rows.py)

**$423.60 per four-device card and 9.8601 ms/token** for the
[Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip) workload.
The engine places 32 concurrent Llama-3.1-70B requests at 4,096 tokens
with TP4, DP1 and PP1. Weights and KV are FP8, compute is BF16.
The aggregate rate is about 3,245 tokens/s.

The previous card had enough compute to finish early, but taking away
compute alone saved nothing. The memory layers still set the die size.
I narrowed the vertical wiring, traded 12 array columns for five more
lanes on the ring, and ran the same workload. Both the engine and a
separate queue simulation fit the target. The queue simulation has
about **56 µs** to spare and fails if weights and activations share
the same 6 TB/s port.

## Cost per card

| Design | Devices | Memory planes | USD | ms/token |
| --- | ---: | ---: | ---: | ---: |
| [#435](https://github.com/inferphysics/lamport/pull/435) | 8 | 3 | 545.53 | 9.2102 |
| [First split-row design](https://github.com/strongkeep-debug/lamport/tree/328fd93256c16f0d082ebe0637164b8c0d1617e1/experiments/split_rows) | 4 | 3 | 531.39 | 9.5659 |
| [#440](https://github.com/inferphysics/lamport/pull/440) | 4 | 4 | 498.35 | 9.4411 |
| [#442, two layers](https://github.com/Neutize/lamport/blob/be35d54c1607dfb2190ae3c482c1a48ab52f0739/experiments/paired_planes/README.md) | 8 | 2 | 499.04 | 9.2102 |
| [Previous split rows](https://github.com/strongkeep-debug/lamport/tree/cf62abbb6d34fa050a3eb1a7d8fd6dd3f24ec916/experiments/split_rows) | 4 | 3 | 447.66 | 9.2222 |
| [#442, folded](https://github.com/Neutize/lamport/blob/be35d54c1607dfb2190ae3c482c1a48ab52f0739/experiments/paired_planes/FOLD.md) | 4 | 3 | 438.13 | 9.8322 |
| Here | 4 | 3 | 423.60 | 9.8601 |

Each row uses its own silicon file. For a controlled comparison,
hold the four stacks, three memory layers, density proxy, wafer
prices and yields fixed. Use the larger of the logic floor and the
memory plane in `card(area)` in [replay.py](replay.py).

| Via grid | Array columns | Ring lanes | Minimum memory mm² | Logic mm² | USD |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 6 µm | 112 | 13 | 118.5921 | 117.1294 | 447.66 |
| 6 µm | 100 | 18 | 118.5921 | 112.0518 | 447.66 |
| 3 µm | 112 | 13 | 112.7844 | 117.1294 | 441.02 |
| 3 µm | 100 | 18 | 112.7844 | 112.0518 | 423.60 |

The mixed cases are area bounds. The last row is the card sized here.
The denser grid makes room for guard bands and keeps two sites per
connection, including supplies. The modeled cost falls $24.06, or
5.4%, from the previous card. No reduction in wafer price, test cost
or bond losses is assumed.

At 10.620 mm the [bonded stack model](../../docs/design/silicon-cost.md)
gets 504 whole sites on a 300 mm wafer and a combined yield of 68.3817%.
Each stack costs `((9500 + 3 × (5992 + 1000)) / 504 + 10) / yield`
plus $2.848 packaging. The $10 test charge is the midpoint of
[the KGD range](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026).
The CLI also prints the standalone logic die yield, about 90%.
The scorer applies one common DRAM wafer and defect factor. Applying
0.891241 independently to the other two planes as well raises this
card to $530.34. Other entries would also need recomputing under that
rule. All prices exclude host, board, development and cooling.

## A pair of 512-pin paths

Each logic die sits under three identical DRAM planes. A physical bank
holds 1,280 rows of 2,048 B. Use the bank granularity, 3 µm bonds and
0.5 Gb/s per pin in [ATLAS §§2.2, 3.1 and Table 3](https://arxiv.org/pdf/2604.08044#page=7).
Change the bank count and grouping. The three dies share the same wires.
A bank drives its side of the bus for 64 ns per 2 KiB at raw rate.

1. [TechInsights](https://www.techinsights.com/blog/micron-y52k-d1b-16-gb-ddr5-dram-transistor-characterization)
   reports a 36.00 mm² full die for Y52K, including peripheral area.
   [Micron, page 1](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1)
   compares 16 Gb DDR5 on 1γ and 1β. It reports more than 30% more bits
   per wafer. Use 1.30 as a **density proxy**. Wafer output also depends
   on yield and edge losses. No physical layout has been measured here.
2. A 2.5 MiB bank needs `36 × 2.5 / (2048 × 1.30) = 0.0338041 mm²`.
   Use a 48 × 79 rectangle on a 3 µm grid, or 0.034128 mm².
   Place four strips of seven banks on either side of a common corridor.

~~~text
      336 pitches               36                  336
  0  1  2  3  4  5  6     |              |     0  1  2  3  4  5  6
  7  8  9 10 11 12 13     |   vertical   |     7  8  9 10 11 12 13
 14 15 16 17 18 19 20     |    wiring    |    14 15 16 17 18 19 20
 21 22 23 24 25 26 27     |              |    21 22 23 24 25 26 27

 Side A, 512 data pins                         Side B, 512 data pins
              Total 708 × 316 per pair, five across and eleven down
~~~

3. Use the 3 µm bond pitch and twin vias in
   [Wang et al. §§2.2–2.2.1](https://www.mdpi.com/2079-9292/12/5/1077).
   Bond pitch alone says nothing about the spacing of vias through
   silicon. [Arnaud et al.](https://doi.org/10.1557/mrc.2020.77)
   describe a 2 µm thin-TSV process on a three-wafer stack. Here the
   proposed via spacing is 3 µm to align with the bonds. Transferring
   that process to three DRAM wafers and a fourth logic wafer at this
   yield and cost is an estimate. The 6 µm control uses the conventional
   pitch in Wang and the layout from the preceding revision.
4. Leave six pitches free on both sides of the corridor and one at
   each end. This gives 24 × 314 = 7,536 sites. Following
   [#421](https://github.com/inferphysics/lamport/pull/421), budget a
   supply and return per data pin. Add 64 control connections on each
   side and double every connection. Each half needs
   `2 × (512 + 512 + 512 + 64) = 3200` of its 3,768 sites. That leaves
   568 spare per side. This checks the site count. Current
   capacity, route completion and process yield remain unverified.
5. A plane takes 3,540 × 3,476 pitches. Round up to a square and charge
   112.7844 mm² on every wafer. The 3,080 physical banks occupy
   105.11424 mm². Three planes give 23,100 MiB per device.
   [DeepStack Fig. 14](https://arxiv.org/pdf/2604.04750#page=11)
   includes a three-layer design point.

Two [Stratum controllers, ATLAS Table 4](https://arxiv.org/pdf/2604.08044#page=10)
provide 64 wide command ports. Use 28 and 27, one per pair. The design
issues a vector command with two bank selectors and side enables. A pair
has two data queues. The long contiguous streams use matching slot indices
on both sides, apart from partial stripes at the ends. Allow separate
issue to one side when its mate is busy. The interval between consecutive
2 KiB transfers on a side is at least 64 ns. Even when staggered this
requires at most two commands per 64 ns on average per pair. The replay
allows simultaneous issue. This ability to feed two queues with one
controller port is a design target. Its area is uncertain.

Each side opens one 56 KiB row of 28 banks. At raw rate 14 pages
occupy 1,792 ns. With a 100 ns opening gap that gives 30.31 GB/s per
side. Budget 28.8 GB/s, 90% of raw, or 3,168 GB/s total. A gap of
200 ns would already take a full row slightly below budget. The stock
100 ns path latency gives a trial value for the gap. Actual DRAM row
timing remains unmeasured.

## Whole pages and scaling data

The scored plan fills 7.97 MB of SRAM. For the physical schedule,
keep all weights and KV on the stack and reserve SRAM for scratch.
A second call to `CostModel.step` with that placement still gives
9.8601 ms. Neither path needs a host fetch. Only the second one
holds the explicit buffers described below.

Number pages from zero in units of 4 KiB. For page p, select
`pair = p % 55`, `side = (p // 55) % 2`, and `slot = (p // 110) % 14`.
Divide `p // 1540` by three to get row and die. A slot uses banks
`14 × (slot // 7) + slot % 7` and its neighbor seven places down.
All 5,913,600 pages on a stack invert from either bank. Keep the last
64 rows on every bank unused for the engine's 5% margin.

| Region in order | Pages | Derivation per stack |
| --- | ---: | --- |
| KV | 80 × 16,384 | 32 requests × 4,096 positions × 2 local heads × 128 × 2 B per layer |
| Weights | 80 × 52,228 | 2 for a norm, 5,120 QKV, 4,096 O, 2 for a norm, 28,672 gate/up and 14,336 down |
| Untied tables | 2 × 64,128 | 128,256 × 8,192 B per table divided four ways |
| Scaling check | 686 | 1,404,448 BF16 scales packed consecutively |
| Unassigned | 18 | 5,617,920 pages inside the limit |

The first three rows match the engine's 23,008,116,736 bytes.
Dropping six padding pages per layer frees 480 pages, taking spare
space from 224 to 704. KV starts now rotate across ports. Each
request still gets 512 consecutive pages. Addresses of the last page
of all 32 requests land on distinct sides since `gcd(512,110) = 2`.

For a capacity check beyond the score, store one BF16 scale per 128 × 128
matrix block and one per norm. Count 1,280 + 1,024 + 7,168 + 3,584 + 2
per layer. For KV use 128 tokens × 128 elements, separately for K and V
on each local head and request. That adds 4,096 per layer. The vocabulary
shards each use 64 × 251, including a partial block. The result depends
on scale granularity. One scale per 128 elements would need
87,769 pages. A longer context, extra metadata or a larger reserve could
also break the fit. This is a check of storage and traffic only. It
says nothing about accuracy.

### What the split buys

Compare identical pins and bandwidth. Give the 55 wide channels a
112 KiB opening, the 110 halves 56 KiB each. Read the first k pages
of each request and merge reads by open row. Use 100 ns per distinct
row plus transfers at the budgeted rates. Take the maximum of each
column over all 80 layers.

| k | Busiest pages, wide / split | KiB opened, wide / split | ns, wide / split |
| ---: | ---: | ---: | ---: |
| 1 | 1 / 1 | 3,584 / 1,792 | 171.11 / 242.22 |
| 2 | 2 / 1 | 7,168 / 3,584 | 342.22 / 242.22 |
| 8 | 6 / 4 | 28,672 / 14,336 | 1,026.67 / 968.89 |
| 32 | 20 / 10 | 68,768 / 57,344 | 2,622.22 / 2,422.22 |
| 512 | 298 / 149 | 73,920 / 73,920 | 22,391.11 / 22,391.11 |

At k = 2 all 64 page indices are distinct modulo 110. The even start
indices are distinct and each second page has an odd index.
One page favors the wide port. For an entire KV layer both layouts hit
the lower bound of `ceil(16384 / ports)` transfers at the busiest port.
I assign no engine speedup to splitting the bus.

## Schedule check

Use eight 128 × 100 arrays at the [TPUv4i clock](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
of 1.05 GHz. At two operations per MAC this is 215.04 BF16 TFLOP/s.
Use [112 Gb/s RX/TX pairs](https://doi.org/10.1109/JSSC.2023.3313524)
for a directed ring. Eighteen pairs per device transmit to the next and
receive from the previous one. Budget 90% payload or 226.8 GB/s. The
nineteenth pair gives the host 12 GB/s. The planner uses its ring
collective model. The all-stack check also budgets the omitted BF16
input all-reduce and logits gather at `9 × 200 + 64 × (1.5 × 8192 +
0.75 × 128256) / 226.8` ns, about 32.41 µs.

The following stress test adapts [#440](https://github.com/inferphysics/lamport/pull/440)
to 110 narrower queues and a three-plane address map.

* Partition each array into four 32 × 100 panels and share the activation
  input. Tile N at 3,200 columns. The K × N projections are 8192 × 2560,
  2048 × 8192, 8192 × 14336, 7168 × 8192 and 8192 × 32064. Include tails.
  Store one 64 × 64 FP8 block per page, ordered by tile, K group, column.
* For every 64 steps take up to 50 consecutive pages. A side must wait
  for both its bus and a free queue slot. Charge the first opening per
  side and each stripe change. Round the latest arrival up to a clock edge
  and consume 64 B per active side per cycle for 64 cycles before releasing
  those slots. Allow prefetch across tiles within a projection. Charge
  seven shift stages and 31 + 99 drain cycles per tile. The panels need
  pipelined conversion and a permutation network. Neither is simulated at
  gate level.
* Require at least `64 × (K + tile width)` activation bytes at 6 TB/s per
  tile. For the shared alternative add a write and a read of every FP8
  weight. The dedicated case needs separate queue bandwidth. Serialize
  the projections, the two norm reads and the larger of attention math
  and KV reads. Keep the engine's [compute/read overlap interval](../../crates/lamport-core/src/cost/step.rs)
  as a lower bound. Check the output head separately against its compute
  time. Retain the remaining costs in the engine step.
* The queue outputs cannot feed the arrays through the 6 TB/s
  activation port. At 1.05 GHz, 50 × 64 B of FP8 per cycle needs
  3.36 TB/s from the queues, on top of up to 3.52 TB/s of arriving
  data. A side needs a 64 B read and a 32 B refill path each cycle.
  Give each queue slot its own storage bank and never fill a slot
  before the consumer releases it. That organization and a staged
  rotation of the contiguous run of pages across 110 ports are design
  assumptions. The macro area estimate below does not establish
  bandwidth or port density.
* Add 64 serialized input reads, 80 parallel waves of KV writes and
  82 scale fetches. Place each layer's contiguous scales together and
  each table's separately. Even with a split boundary, each fetch needs
  at most 10 pages, all on different ports. The KV check charges one
  full-page update per request per layer for this step, with the existing
  4,096-token storage. It does not reserve a 4,097th token.

| Slots per side | GB/s per side | Gap (ns) | Weight path | ms |
| ---: | ---: | ---: | --- | ---: |
| 1 | 32 | 100 | dedicated | 12.6850 |
| 2 | 32 | 100 | dedicated | 9.9440 |
| 3 | 32 | 100 | dedicated | 9.9440 |
| 3 | 32 | 150 | dedicated | 9.9553 |
| 3 | 32 | 200 | dedicated | 10.0896 |
| 3 | 32 | 250 | dedicated | 10.2769 |
| 3 | 32 | 100 | shared | 10.1177 |
| 3 | 31.25 | 100 | dedicated | 9.9447 |
| 3 | 28.8 | 0 | dedicated | 9.9246 |
| 3 | 28.8 | 100 | dedicated | 10.2893 |

Two slots hide as much service time as three in the nominal schedule.
Keep three so each side can hold a page in service and two waiting.
The final two rows show why the bandwidth convention matters. At
28.8 GB/s including row openings the check passes. Charging an additional
100 ns on every open misses the target. Individual signal timing,
crossbar timing and simultaneous power delivery remain open.

At three slots the scratch estimate is **7,413,888 B** inside 7,969,177
usable whole SRAM bytes. Charge 1,351,680 B for queues, 49,280 for shifts,
40,960 for scales, 1,048,576 for two residuals and 819,200 for two
FP32 accumulator tiles. Reuse 1,474,560 B of layer temporaries for the
larger two local BF16 logits buffers (4,104,192 B). Stream the gather.
Five queue slots would exceed the limit.

## What would change the ranking?

[EE Times](https://www.eetimes.com/micron-drives-down-dram-power/)
identifies 1γ as a sixth-generation 10 nm-class DRAM node. Use
[AccelStack's 10 nm entry](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
for wafer cost and defects. Keep the nearest available 0.975 wafer
yield at 16 nm. These are process proxies. The $5,992 price comes
from the model's process table. Micron did not quote a price. At
this geometry the cost crosses the $438.13 comparison point between
$6,409 and $6,410 per DRAM wafer. Each extra $100 of bonding cost
per wafer has the same effect as a $100 increase in wafer price.

Keep the 48-pitch width, packing and corridor fixed. Increase bank
height to the next whole pitch as density falls.

| Density relative to Y52K | Bank height | Side (mm) | USD at $5,992 |
| ---: | ---: | ---: | ---: |
| 1.3000 | 79 | 10.620 | 423.60 |
| 1.2750 | 80 | 10.620 | 423.60 |
| 1.2500 | 82 | 10.824 | 441.05 |
| 1.2375 | 83 | 10.956 | 453.67 |
| 1.2250 | 84 | 11.088 | 465.29 |
| 1.2000 | 85 | 11.220 | 477.50 |

As a cross-check, [Austin Lyons](https://www.chipstrat.com/p/build-your-own-dram-supply-model)
estimates roughly 0.55 Gb/mm² for 1γ. In his convention 16 Gb on 36 mm²
is 0.4444 Gb/mm², so the gain would be 1.2375. This reverses the
comparison with a fixed $438.13. A change of density would affect
other designs relying on the same process too.

The 112.0518 mm² logic floor comprises 68.5634 for matrix arrays, 2.2985
for 8 MiB of SRAM, 20.08 for two controllers, 11.97 for links and 9.14
fixed. The [silicon file](../../silicon/n7-split-rows.yaml) gives the
sources and the rates specific to this topology. The 0.7326 mm² slack
is small. A Stratum controller serves 5 GiB. These two serve 23,100 MiB
between them. The area proxy uses pin count and throughput. More address
state or a larger vector path could consume that slack.

| Change from the logic floor | Side rounded up to 3 µm | USD |
| --- | ---: | ---: |
| Add a 16-port controller and fixed share (5 + 4.57 mm²) | 11.031 mm | 460.00 |
| Charge two extra 32-port controllers and fixed shares for 110 full command ports | 11.886 mm | 545.54 |
| Add two ATLAS vector and core control blocks (2 × 4.92 mm²) | 11.043 mm | 461.06 |
| Also add both 6.60 mm² networks | 11.625 mm | 518.28 |

Use `card(side**2)` for each row. For the selected footprint the
model gives 102.53 W per stack, about 0.91 W/mm². The selected static
power term scales with that footprint. The thermal limit of this
particular bonded assembly is unknown. The machine file labels the
design hypothetical. The silicon book has 24 estimates and no figures
tagged assumed.

At fixed geometry a joint 1.5% reduction in memory, compute and ring
rates gives 9.9912 ms in the engine. At 2% it gives 10.0358 ms.
The 10% single-factor checks give 9.8601 ms for memory, 10.7549 ms
for compute and 9.9217 ms for ring bandwidth. The scored bottleneck
has moved from stack reads to arithmetic.

## Reproduce

Use a built checkout, Lamport 0.4.0 with the release engine at
`98a99b1`. I ran on an AMD Ryzen 7 7800X3D under Windows and Ubuntu
on WSL, Python 3.11. The CPU simulation needs no GPU driver or weights.
The grid tries nine even widths on two and four devices. Each pair of
columns adds a full 64-column page across the 32 panels. Two devices
need the host. On four, 98 columns take 10.0244 ms. Moving to 102
gives 9.7022 ms at a $2.63 premium. The test evaluates all 18 points,
including the seven pruned by the search.

```sh
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/split_rows/machine.yaml --prices silicon/n7-split-rows.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --vary level.card.devices=2,4 \
  --vary peak.bf16=206.4384e12,210.7392e12,215.04e12,219.3408e12,223.6416e12,232.2432e12,240.8448e12,258.048e12,275.2512e12 \
  -o experiments/split_rows/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/split_rows/sizing.json silicon/n7-split-rows.yaml
uv run --no-sync python experiments/split_rows/replay.py
uv run --no-sync pytest -q tests/python/test_split_rows.py
```

Thanks to #216, #344, #377, #394 and #414 for the silicon and ring
models, #421 for the via check, #433 and #435 for layer comparisons,
#436 for port and vocabulary checks, #440 for the queue methodology
and #442 for the comparison across stack counts.
