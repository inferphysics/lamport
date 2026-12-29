# How much is a host-side embedding lookup worth?

**$632.39 for eight stacks at 9.53063 ms/token** in the Challenge 8 engine
search. A host table replaces the last row of tiles on each of five DRAM
planes. A 20-row resident control costs $662.00. The 19-row design saves
**$29.60** if host capacity is idle. Against a finer-grained, capacity-only
control it saves just **$7.89**. Neither saving is a server quote.

[Machine](machine.yaml) · [Silicon inputs](prices.yaml) · [Search](grid.json) ·
[Host experiment](host_rows.py) · [Measurements](timings.json) ·
[Tests](../../tests/python/test_silicon_host_lookup.py) · [Reproduce](#reproduce)

The workload is one decode step of Llama-3.1-70B, 32 requests at 4,096
positions, FP8 weights and KV, BF16 compute. The engine picks TP8, DP1,
PP1. This is a hypothetical accelerator. Only a single-GPU host transfer
was measured. The silicon file has 27 estimates, eight paper figures and
one vendor figure. The machine rates are assumptions.

## Two controls for the same step

| Layout on eight devices | Banks per plane | Planes | Host table | Silicon USD |
|---|---:|---:|---|---:|
| [#404](../paired_banks/README.md) | 660 | 7 | No | 717.28 |
| [#411](https://github.com/inferphysics/lamport/pull/411) | 766 | 6 | No | 715.80 |
| Earlier host design at ATLAS density | 760 | 6 | Yes | 710.64 |
| [#414](https://github.com/inferphysics/lamport/pull/414) and the 20-row control | 960 | 5 | No | 662.00 |
| Capacity control with equal banks per port | 924 | 5 | No | 640.28 |
| **19-row design** | **912** | **5** | **Yes** | **632.39** |

The tests read the merged #404 grid and reprice the other footprints at
fixed wafer, bonding, test and package rates. Credit to Neutize's
[planar density comparison in #414](https://github.com/Neutize/lamport/blob/95726927df0580268d760245c501902179440c70/experiments/hackathon/n7_five_plane.md).
Our 20-row control retains our own compute and links. Repacking 12 × 20
tiles at eight tiles per port per plane gives a 9 mm side, the same
footprint and modeled cost as #414. The controls use identical service
rates. Their predicted time stays at 9.53063 ms. The standard engine
does not time the input lookup.

Remove host memory from the 19-row machine. The engine fits 3,899 positions
at 9.502 ms. At 3,900 it falls back to TP4 with two stages at 16.796 ms.
At 3,901 and 4,096 the search finds no plan. Varying only capacity at
the scored density, 922 banks per plane still fail at 4,096. The first
fit is 923 at $639.50. With 924, each port gets 154 banks. These two
lower-cost controls have no tile layout. All retain the host PHY.

The input table takes 128,256 × 8,192 bytes, or 0.978515625 GiB.
Charging only that capacity, the 924-bank control wins above $8.06/GiB,
the 20-row control above $30.25/GiB. At illustrative $8, $9, $30 and
$31 per GiB, chips plus table cost $640.22, $641.20, $661.75 and $662.73.
If an upgrade is required, charge the entire incremental bill. There is
also a 256 KiB pinned buffer. The 128 GB host tier represents available
capacity. Eight private copies, CPU work and power change the comparison.

## Can the rows arrive in time?

All 80 decoder blocks, KV and the untied output projection stay on the
accelerators. The [placement rule](../../crates/lamport-core/src/cost/placement.rs#L452)
forbids host KV here but allows host weights. One shared host table
replaces eight shards of 131,334,144 bytes each. Gather 32 rows once,
send the packet to rank zero, then forward it around the ring. Each rank
expands just those rows locally. This needs a custom input path. An
unmodified vLLM launch will not perform this lookup.

The [standard step](../../crates/lamport-core/src/cost/step.rs#L1939-L1958)
counts the table's storage and charges the output projection. Lowering
the host read rate from 12 GB/s to 0.12 GB/s leaves its time unchanged,
even though sending the packet now takes 2.18 ms and breaks the target.
We therefore check transfers separately.

The ring uses 14 lanes at 112 Gb/s and 90% payload, or 176.4 GB/s, plus
a fifteenth RX/TX pair for the host. As in [#404](../paired_banks/README.md),
receivers face the predecessor and transmitters the successor. Each of
160 reductions moves 14 chunks of 65,536 bytes per device. With 200 ns
per hop, the total is 1.28020 ms, already inside the engine time.

| Outside the standard step | Time | How it enters the estimate |
|---|---:|---|
| First link, 12 GB/s and 1 µs | 22.845 µs | Replaced by the measured host operation below |
| Broadcast of 262,144 B over seven hops | 11.803 µs | Additional, store and forward |
| Seven-hop BF16 logits gather, 1,026,048 B per shard | 42.116 µs | Additional, requires streaming consumption |
| Left for gathering rows, first copy and other costs | **415.454 µs** | 10,000 − 9,530.627 − 11.803 − 42.116 |

### What was measured

The host ran Windows 11 (build 26300), NVIDIA driver 621.24, Python
3.13.14, NumPy 2.5.5 and PyTorch 2.15.0+cu132 with CUDA 13.2. The
single GPU was a GeForce RTX 5060 Laptop GPU. Lamport 0.4.0 at
[1b329a2](https://github.com/inferphysics/lamport/tree/1b329a28265b52b3ed31dff81023f41a93c65198)
reproduces the score.

Fill a host table with random bytes (seed 404). For each batch, start
with 32 uniform row IDs already on the CPU. Time a single-threaded
NumPy gather into pinned memory, the
asynchronous GPU copy and stream synchronization. After timing, copy
back and compare every byte with an independent indexing operation.
The data represent row sizes only. No trained weights are needed.

Each seed has 64 warmups and 256 recorded batches. The pilot informed
a change from 12 ring lanes and 24 MiB of data SRAM to 14 and 20 MiB.
The 4 MiB scratchpad stays separate. Replaying the same pilot against
the two budgets (268.234 and 415.454 µs) changes the number over budget
from 13 to 4.
The transfer path was fixed locally before collecting seeds 186–188.
The later change from six planes to five kept every transfer size, rate
and timing allowance fixed. These samples do not validate the new layout.
A version check rejected one capture with NumPy 2.4.2 before analysis.
The repeat below uses the original 2.5.5 environment. Both retained
blocks include every timed sample. Percentiles use nearest rank.

| Measured gather and first copy | n | Median | p95 | p99 | Max | Over 415.454 µs |
|---|---:|---:|---:|---:|---:|---:|
| Pilot, seeds 183–185 | 768 | 91.9 µs | 178.9 µs | 346.1 µs | 904.5 µs | 4 |
| Fixed design, seeds 186–188 | 768 | 91.4 µs | 180.1 µs | 304.1 µs | 646.4 µs | 3 |

Substituting the second block's p95 for the first link gives **9.76465 ms**.
Three samples miss 10 ms even before any other overhead. Adding a flat
100 or 200 µs raises that count to 6 or 23. With decode efficiency at
67% instead of 70%, the engine still reports 9.826 ms but adding the
two ring transfers and the observed p95 puts it over 10 ms.

This is a sensitivity check on one laptop, without any measured
eight-device latency or service percentile. The timings exclude token
selection, returning IDs to the CPU, conversion, contention during
inference and scheduling. The GPU copy uses a different link from the
hypothetical design. A slower first link or correlated stalls can erase
the margin. The input broadcast replaces a distributed embedding reduction.

## What fits in 8.784 mm?

Start from the 61.20 mm² non-EUV 16 Gb Samsung D1z die in
[TechInsights' first table](https://www.techinsights.com/blog/samsung-12gb-d1z-lpddr5-euv-lithography-applied).
An [ATLAS bank](https://arxiv.org/pdf/2604.08044#page=7) holds
1,280 × 2 KiB. Scaling the entire planar die by capacity gives
61.20 × 2.5 / 2,048 = 0.07470703125 mm² per bank. This imports neither
LPDDR5 bandwidth nor proof that the peripheral circuits scale.

[Wang et al., pp. 5–6](https://mdpi-res.com/d_attachment/electronics/electronics-12-01077/article_deploy/electronics-12-01077-v2.pdf#page=5)
distinguish a 3 µm hybrid bond pitch from about 6 µm for through-silicon
vias. Their design uses twin vias. We use both pitches and budget two
sites per connection. These are geometric checks, without routing rules.

* **Tile.** Four bank regions in two pairs flank a vertical corridor.
  Each region is 108 × 77 pitches of 3 µm, slightly larger than the
  scaled area. The central strip is 28 × 154 pitches. Twelve tiles
  across by nineteen down span 8,784 × 8,778 µm. Pay for the enclosing
  square, 77.158656 mm². There are 912 banks per plane and 746 sites
  per wafer after scribe and edge losses.
* **Wiring.** Each port keeps seven aligned corridors through all planes.
  Each corridor has 4,312 bond positions. At 6 µm it has 14 × 77 via
  positions. Remove one row and one column per corridor for alignment,
  leaving 7 × 13 × 76 = 6,916. Allocate 1,024 data, 128 control and spare,
  1,024 supply and 1,024 return connections twice, or 6,400 sites.
  The 128 and the supply ratios are design choices. Narrowing each strip
  by one 3 µm pitch leaves 6,384. The tests minimize square side over
  even tile heights, charging this clearance throughout.
* **Ports.** Each of six two-column bands has 38 tiles in row-major order.
  Hold tiles 7, 18 and 30 aside. Give consecutive groups of seven of the
  rest to local ports 0–4. In layer `l`, extra tile `j` (0–2 in that
  list) belongs to port `(5*j + l) // 3` by in-plane wiring. Each port
  gets seven or eight tiles per plane and 38 across five. No corridor
  moves between ports. The longest span is five tile rows.
* **Pages.** After 5% reserve, each bank has 1,216 rows. For a 4 KiB
  page `p`, take port `p % 30`, adjacent bank pair `(p // 30) % 76`
  and row `p // 2280`. Enumerate pairs in layer, tile and bank-pair
  order within each port. The busiest port uses 92,395 of 92,416 pages.

Two 16-port controllers each use 15 ports. Each port has one shared
1,024-pin bus at 0.5 Gb/s per pin, or 64 GB/s. At the proposed
59.375 GB/s, transferring a logical row of 28 or 32 physical banks
leaves only 69.8 or 79.8 ns for non-overlapped overhead. Unbalanced
access, refresh or extra multiplexing could break that target.

## Where capacity runs out

The standard search uses 11,504,713,728 bytes per rank. It assigns
131,334,144 to the host and leaves about 19.923 bytes of usable SRAM
empty. Rounding its stacked DRAM demand up to 2,771,841 pages leaves
**639 whole pages**. The explicit page-aligned split below fills all
19,922,944 usable bytes of data SRAM. Its stacked DRAM demand is
11,353,456,640 bytes, or 2,771,840 pages, leaving **640 pages**.
Each additional position across the batch needs 655,360 bytes, or 160 pages.

* The [placement search](../../crates/lamport-core/src/cost/placement.rs#L35-L39)
  keeps a small capacity margin. At 4,099 positions only the embedding
  uses the host. At 4,100 additional weights move out and the step rises
  to 18.358 ms.
* A fixed split putting exactly 152 whole pages per request of layer
  zero's KV in SRAM fills it. The engine's `step` fits 4,100 positions
  exactly and rejects 4,101. A 16-token allocation per request and
  layer would already need 2,560 spare pages for the next block.
  At 918 banks per plane (153 per port), 4,208 fit and 4,224 do not.
* `sampled_step` stores both vocabulary tables in BF16. The host
  requirement doubles and the output projection leaves a **128,712,704 B
  shortfall** per device. Keeping rates and the fixed split unchanged,
  924 banks per plane fit through 4,127 at $640.28. For a 64-position continuation,
  930 fit through 4,241 at $644.30. These are byte limits and scaled
  costs without a tile layout. The host
  lookup timing for an FP8 payload cannot be reused for BF16.

## What could erase the saving?

* **Density.** Use the 68.34 mm² Micron sample in the same comparison
  and re-pack the tiles. The side grows to 9.234 mm and the cost to
  $695.96. Using the original ATLAS area directly gives $725.76.
  The earlier six-plane design at that density was cheaper. At the
  new fixed density, four, five and six planes would cost $663.00,
  $632.39 and $707.30 before repacking.
* **Connections.** Raising the 6,400-site requirement by 20% gives
  $646.83. Using a 7 µm via pitch gives a 9.006 mm side and **$662.86**.
  The power network, sense amplifiers, keep-out regions and timing
  closure have no physical sign-off.
* **Pricing.** If only this design requires a custom wafer, $3,644
  per wafer erases its advantage over the resident 9 mm control.
  Applying DRAM yield independently to every plane gives $831.60.
* **Bandwidth.** The stack needs 23.09 GB/s/mm² at the proposed rate.
  A [different two-layer chip](https://doi.org/10.1109/JSSC.2026.3733213)
  reports 12.77. At that density the engine takes **13.871 ms**.
  At 1.5 TB/s it takes 9.929 ms before host work. At 1.6 TB/s
  it returns to 9.531 ms.
* **Logic and heat.** Two complete controllers, all 15 RX/TX pairs,
  SRAM and 16 arrays of 32 × 112 BF16 MACs at 1.05 GHz bring logic
  to 73.88091 mm². That leaves 3.278 mm². The uniform cooling proxy
  gives 63.51 W against a 75.89 W cap. A 20% rise in thermal resistance
  exceeds 85 °C. See [the price file](prices.yaml) for the assumptions
  inherited from #216, #344, #377, #391 and #404.

The two SRAM tiers share 4 TB/s. With local accumulation, double-buffered
128-step tiles, a residual, two exchange chunks and the input packet
need 1,867,776 bytes. In the output phase two logits shards and a residual
need 2,576,384 bytes. Both fit the 4 MiB scratchpad separately.
The entire BF16 logits tensor takes 8,208,384 bytes and cannot fit.

## Reproduce

After [building the extension](../../CONTRIBUTING.md#setup), run from
the repository root. The sizing search visits 10 points. The tests
independently visit all 21, including the pruned points. Three meet the
target. The next smaller compute width takes 10.084 ms.
At the same price, 120 columns instead of 112 give 9.051 ms and 65.27 W
but leave just 0.535 mm² of logic slack. We report the engine's 112-column
choice throughout. All 21 points use the same power budget.

~~~sh
export PYTHONPATH="$PWD/python"
d=experiments/host_lookup
uv run --no-sync python -m lamport.cli check "$d/machine.yaml"
uv run --no-sync python -m lamport.cli size --model models/llama-3.1-70b \
  --machine "$d/machine.yaml" --prices "$d/prices.yaml" --tpot-target-ms 10 \
  --concurrency 32 --context 4096 --mode engine --weights fp8 --kv fp8 --compute bf16 \
  --jobs 2 --vary level.card.devices=2,4,8 \
  --vary peak.bf16=86.016e12,94.6176e12,103.2192e12,111.8208e12,120.4224e12,129.024e12,137.6256e12 \
  -o host-replay.json
uv run --no-sync python experiments/hackathon/score.py chip host-replay.json "$d/prices.yaml"
uv run --no-sync python "$d/host_rows.py"
uv run --no-sync python -m pytest -q tests/python/test_silicon_host_lookup.py
~~~

The replay needs no GPU. To take a fresh sample in an environment with
NumPy and CUDA PyTorch, run `python experiments/host_lookup/host_rows.py
--capture new-sample.json`. Use a new file and leave about 1 GiB of RAM
for the synthetic table plus the framework's own working memory. New
timings will vary. The original two blocks ran in separate processes.
The command recreates the table between blocks in one process.
