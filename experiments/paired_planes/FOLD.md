# Fold two stacks onto one device

[Machine](folded.yaml) · [Silicon inputs](../../silicon/n7-folded-pairs.yaml) · [Sizing result](folded.json) · [Address replay](fold.py) · [Tests](../../tests/python/test_n7_paired_planes.py)

**$420.21 per card at 9.7956 ms/token.** The [eight-device control](README.md)
stores the same 93,600 MiB on the same 240 buses at 15 TB/s aggregate.
Folding each pair of stacks into one TP4 device saves $78.83 per card.
Both designs run Llama-3.1-70B with FP8 weights and KV, BF16 compute,
32 concurrent requests, context 4,096 and one group in flight.

The machine is hypothetical. The scorer counts zero assumed silicon
figures. Of 36 figures, 24 are estimates, ten cite papers and two cite
vendor documents. Four use range midpoints. The plan has **0.321 mm²
of logic headroom**. A drop in yield from 95% to 94.74% per bond would
consume nearly all the advantage of the finer pitch.

## What changed

The [first fold](https://github.com/Neutize/lamport/blob/be35d54c1607dfb2190ae3c482c1a48ab52f0739/experiments/paired_planes/FOLD.md)
removed one wafer and one bonding step from the four-device geometry
of [#440](https://github.com/xieshubin2020/lamport/tree/3264511fc822f227770e5700536ed70350cb3280/experiments/kv_stripes).
Both had 488 bonded sites. This revision keeps the page mapping and
changes the central wiring, ring schedule and arrays.

| Per device | TP8 control | #440 | First fold | This fold |
| --- | ---: | ---: | ---: | ---: |
| Channels | 30 | 58 | 60 | 60 |
| Planes × banks per channel per plane | 2 × 78 | 4 × 40 | 3 × 52 | 3 × 52 |
| Capacity (MiB) | 11,700 | 23,200 | 23,400 | 23,400 |
| Side (mm) | 9.288 | 10.788 | 10.788 | 10.584 |
| Bonded sites per wafer | 665 | 488 | 488 | 508 |
| DRAM wafer ($) | 5,992 | 4,988 | 5,992 | 5,992 |
| Whole card ($) | 499.04 | 498.35 | 438.13 | 420.21 |

The [split-row design in #437](https://github.com/strongkeep-debug/lamport/blob/1d0a364d4e51c800123d9ae62769e6c796a9cca7/experiments/split_rows/README.md)
pointed me to Arnaud's thin-TSV process and uses 12 GB/s per serial
lane. I reproduced its $423.60 at 9.8601 ms on the same engine. Here
one full-width bus serves both groups, the two ring directions work in
parallel and the memory density remains the [original LPDDR6 proxy](README.md#where-the-savings-come-from).

[Lamport](../../python/lamport/silicon.py) applies the DRAM wafer yield
and defect factor once per stack. Requiring all three planes to yield
independently raises this estimate to $525.47 per card. That sensitivity
is outside the score.

## Retaining the request distribution

For each original device pair, assign shard `g` to channels
`30*g + c`. A page stays on its channel and row. The two 2 KiB halves
stay in an even/odd pair of banks. Thus every per-channel page count
in the [original permutation](README.md#a-page-permutation-without-padding)
carries over to each of the two heads separately, including partial
batches and unaligned windows. There is no extra bandwidth for the
third plane.

The harder part is keeping adjacent pages in the same *group*. Count
a cold touch once per distinct (channel, plane, bank group, row) in
a window. This counts neither individual DRAM commands nor cycles.
The old arrangement has 39 bank pairs on each of two planes. A simple
transpose maps plane `z` and pair `3*r+j` to plane `j` and pair `2*r+z`.
It is bijective but can spread one old group across all six new groups.

The alternative in [fold.py](fold.py) uses these eight runs. Flatten
old pairs as `39*z + pair` and new pairs as `26*z + pair`. Each interval
includes both ends.

| New plane | First group (12 pairs) | Second group (14 pairs), in order |
| ---: | --- | --- |
| 0 | 0–11 | 24–37 |
| 1 | 12–23 | 63–76 |
| 2 | 39–50 | 51–62, 38, 77 |

**One extra group is optimal** for this geometry within a fixed row
and channel. Each old 15-pair group must split because the largest new
group holds 14. Taking that entire old group therefore needs at least
one extra touch. In the table each old group gets its own destination
and both spills use the same last destination. Any subset of pairs
costs at most one additional touch. The script checks all 64 subsets
of old groups. For a fixed set of active old groups, including every
pair they contain maximizes the new count. It also decodes and inverts
both halves of all 5,990,400 pages per device.

At batch 32, the following totals include both heads, starting cold at
the prefix and suffix of each of 80 layers. A full layer appears once.
One page holds 16 tokens of K and V per head. The fold gives up some
locality relative to the original card, particularly on short reads.

| Pages per request | Original | Transpose | Fold |
| ---: | ---: | ---: | ---: |
| 8 | 15,180 | 39,240 | 19,980 |
| 30 | 32,400 | 62,864 | 34,800 |
| 64 | 58,740 | 91,664 | 61,140 |
| 256 | 105,180 | 120,464 | 107,580 |

## Memory and geometry

Two payloads of 2,808,768 pages minus 160 duplicate two-page norms give
5,617,216 pages (23,008,116,736 bytes). Forcing every byte onto the
stack reproduces that number and the same TPOT. The default plan uses
some SRAM and zero host bytes. Allow 44,044 additional pages for one
FP16 scale per 256 payload bytes, rounding each part up separately
and dropping one scale page per duplicate norm. Of 5,690,880 usable
pages at 95%, 29,620 remain. Scale traffic is outside the score.
Without that extra scale allowance the all-stack capacity runs through
context 4,326 at batch 32 (320 pages per added token across the batch).
Using SRAM extends it to 4,332. At 4,333 the default plan touches host.

Each channel places four banks across and thirteen down. The first
six rows carry the 24-bank group. The last seven carry the 28-bank
group. Put **one shared band** between them. Only one group on one
plane drives the 1,024-bit channel at a time. The change saves pad
area without changing the bank addresses or multiplying throughput.

[ATLAS, Fig. 3 and Table 3](https://arxiv.org/pdf/2604.08044#page=7)
gives the 1,280 × 2 KiB bank and a pitch at or below 3 µm.
[Arnaud et al.](https://doi.org/10.1557/mrc.2020.77) describe
wafer-to-wafer bonds at 1–4 µm and a 2 µm thin-TSV process for a
three-wafer stack. The proposed four-wafer assembly needs both
at 2 µm. Its cost, cooling, routing and yield remain unverified.

At the [projected 590 Mb/mm²](https://newsletter.semianalysis.com/p/isscc-2026-nvidia-and-broadcom-cpo),
one bank needs at least 8,887 sites of 2 × 2 µm. Use 88 × 101.
A 352 × 10 band allows 1,024 sites each for data, supply and return
plus 448 for other uses. A channel occupies 352 × 1,323 sites.
Fifteen across and four down fit inside a square of 5,292 sites,
**112.021056 mm²**. The longest group extends 1.414 mm from the band.
The [search](fold.py) also tries every factor pair of 60. A 30 × 2
grid using 44 × 202 banks would save seven cents but double that span.

The following controls keep the new logic and rates constant. Allow
the grid to change on the two-band controls.

| Pitch | Bands per channel | Grid | Die side (mm) | Sites | Card ($) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 µm | 2 | 15 × 4 | 10.788 | 488 | 438.13 |
| 3 µm | 1 | 15 × 4 | 10.620 | 504 | 423.60 |
| 2 µm | 2 | 10 × 6 | 10.640 | 502 | 425.35 |
| 2 µm | 1 | 15 × 4 | 10.584 | 508 | 420.21 |

Against the 3 µm single band the finer pitch saves $3.39. Either
a DRAM wafer price of $6,090.21 or a per-bond yield of 94.739% on the
2 µm stack consumes that saving, varying one input at a time. The
yield calculation removes the package charge before applying three
bond factors. The nominal bank needs 589.883 Mb/mm². Resizing it on
the 15 × 4 grid at 5% or 10% below 590 raises cost to $447.77 or
$476.21. Extra space for refresh, keep-outs or spares has a real cost.

## Two ring directions, one bandwidth budget

Use two six-lane ports and one host lane. A
[112 Gb/s RX/TX pair](https://doi.org/10.1109/JSSC.2023.3313524)
carries 12 GB/s per direction after reserving 2 GB/s from the raw 14.
Split the message into disjoint halves as in
[Laskar et al., Fig. 2](https://people.it.tamu.edu/~abdullah.muzahid/files/hpca24.pdf#page=5).
Send one half clockwise and the other counterclockwise. Each device
injects **2 × 72 = 144 GB/s**. This counts outgoing bytes once.
Each port must sustain simultaneous sends and receives.

A 32 × 8,192 BF16 message is 524,288 bytes. Each half is divided
into four 65,536-byte chunks. Three reduce-scatter rounds and three
all-gather rounds send 786,432 bytes per device in total. At 200 ns
per hop the time for one reduction is
`6 × (200 ns + 65,536 B / 72 GB/s) = 6,661.33 ns`. The
[replay](fold.py) tracks each source rank in every chunk, checking
that contributions never overlap during reduction and that every
rank receives both complete halves. The [test](../../tests/python/test_n7_paired_planes.py)
matches two reductions against the engine's synchronization time in
**all 80 layers**. A single available direction at 72 GB/s would
raise TPOT to 10.6694 ms.

## Delivery and logic area

Budget two [ATLAS controllers](https://arxiv.org/pdf/2604.08044#page=10),
each using 30 of 32 channels at 62.5 GB/s. The pin ceiling at
0.5 Gb/s is 64 GB/s per channel. Eight 120-row BF16 arrays use two
operations per MAC at the [TPUv4i clock](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
of 1.05 GHz. Feeding both edges at the widest point takes
8 × (120 + 128) × 2 B × 1.05 GHz = 4.1664 TB/s of the 6 TB/s SRAM
target before partial sums.

| Columns | TFLOP/s | Logic mm² | Card $ | TPOT ms | At 98% | At 90% |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 | 193.536 | 101.416 | 420.21 | 11.0739 | 11.2743 | 12.1652 |
| 104 | 209.664 | 106.558 | 420.21 | 10.3856 | 10.5720 | 11.4004 |
| 112 | 225.792 | 111.700 | 420.21 | 9.7956 | 9.9700 | 10.7449 |
| 120 | 241.920 | 116.842 | 440.02 | 9.2843 | 9.4482 | 10.1768 |
| 128 | 258.048 | 121.984 | 461.09 | 8.8369 | 8.9917 | 9.6796 |

The last two columns scale compute, stack reads and ring bandwidth
together at fixed purchase cost. The 112-column configuration clears
10 ms at 97.7% and misses at 97.6%. With eight jobs the sizing run evaluates eleven
points. The tests replay all fifteen. Two devices spill to host.
Eight cost at least $840.42.

At 112 columns the 111.700 mm² logic allocation comprises 71.992 mm²
of arrays, 2.298 mm² of SRAM, 9.14 mm² fixed, 20.08 mm² of memory
control and 8.19 mm² for thirteen lanes. The model gives 104.06 W per
device. The array proxy excludes vector and sequencer area. Support
logic, local arbitration and buffering must fit in the fixed allowance
or unused space. One additional mm² beyond the logic allocation raises
cost to $422.83. An extra 10 mm² takes it to $460.01. The page and
ring replays do not change the score.

## Reproduce

From the repository root with the release extension installed, run

```sh
uv run --no-sync lamport check experiments/paired_planes/folded.yaml
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/paired_planes/folded.yaml --prices silicon/n7-folded-pairs.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --jobs 8 --vary level.card.devices=2,4,8 \
  --vary peak.bf16=193.536e12,209.664e12,225.792e12,241.92e12,258.048e12 \
  -o /tmp/lamport-folded.json
uv run --no-sync python experiments/hackathon/score.py chip \
  /tmp/lamport-folded.json silicon/n7-folded-pairs.yaml
uv run --no-sync python experiments/paired_planes/fold.py
uv run --no-sync pytest -q tests/python/test_n7_paired_planes.py
```

Compare the resulting JSON with [folded.json](folded.json).
The [original commands](README.md#reproduce) reproduce the TP8 control.
