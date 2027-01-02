# Equal depth with three ports per region

[Challenge 8 registration](https://github.com/inferphysics/lamport/issues/39#issuecomment-8141206642) · [Machine](machine.yaml) · [Silicon assumptions and sources](../../silicon/n7-equal-ports.yaml) · [Sizing record](sizing.json) · [Tests](../../tests/python/test_silicon_equal_ports.py)

**Four packaged stacks cost $406.15 in the model.** The stock sizing run
gives 9.8848 ms/token for Llama-3.1-70B, TP4, 32 concurrent requests,
4,096 context, FP8 weights and KV, BF16 compute. Reserving the entire SRAM
for scratch raises that to 9.8872 ms. A separate finite-queue calculation
takes **9.9148 ms**. Cutting the queue depth from 18 to 16 misses 10 ms.

This study asks whether one 32-port controller and one 16-port controller
can replace two full 32-port blocks without stranding bank pairs.
Each of 48 ports gets the same number of bank pairs across three planes,
even though there are 97 pairs per region per plane. The change saves
5.04 mm² of interface area, some of which goes back into links, scratch
and vector logic. The improvement over #448 is small and conditional.

| Machine in this checkout | Total area per plane (mm²) | Bonded sites | USD | Engine ms/token |
| --- | ---: | ---: | ---: | ---: |
| [#440](../kv_stripes/) | 110.250000 | 516 | 413.40 | 9.8277 |
| [#448](../cold_rows/) | 109.244304 | 521 | 409.32 | 9.9156 |
| Three ports per region | 108.493056 | 525 | 406.15 | 9.8848 |

These are estimates for four independently packaged accelerators. They
exclude PCB, host, cooling and development. The machine is marked
`assumed`. The scorer counts citations in the price file. It does not
certify the layout, pin rate, timing, thermal performance or manufacturability.

## Addressing and capacity

Use a 4 × 4 array of 2,604 µm regions. Each plane has 18 × 11 rectangular
bank tiles per region less a 2 × 2 hole for wiring. Each bank holds
1,280 rows of 2 KiB. Mirror a tile in the left half into the right half
to store a 4 KiB page. The **96 ordinary pairs** in row-major order
are split round-robin across the three local ports. The last pair, left
coordinate (7, 5) from zero, goes to port 0 on plane 0, port 1 on plane 1
and port 2 on plane 2. Thus every port owns 32 + 32 + 32 + 1 pairs.
This assumes static plane selection and local steering.

For a page `p = 48n + b`, set `(q, i) = divmod(b,16)`. The port is q in
region i. Let `v = 3 ((i + 5q) mod 16) + q`. In the usable range address
`(n + 32v) mod (97 × 1216)`, then divide by 97 for the physical row and
pair. A pair index below 96 selects plane `pair // 32` and ordinary pair
`3 (pair mod 32) + q`. Index 96 selects the extra pair on plane q. The
remaining 64 rows keep their own addresses. [layout.py](layout.py)
inverts every one of the 5,959,680 physical pages from both halves and
checks that the reserve is disjoint.

Each set of 16 consecutive pairs shares a logical open, and the last
pair has its own. The seven boundaries are 0,16,…,96 modulo 97. Multiplying
by −6 maps them to consecutive residues and 32v to 2v. The full aligned
scan has at most four simultaneous boundaries, the minimum possible since
48 × 7 / 97 exceeds three. Enumerating all 4,656 starting offsets gives:

| Offset rule | 16-page aligned | Arbitrary start | Same region |
| --- | ---: | ---: | ---: |
| No phase shift | 48 | 48 | 3 |
| 32b | 6 | 6 | 1 |
| 32v | 4 | 5 | 1 |

This bound measures simultaneous openings in an aligned sweep. Cold starts and asynchronous
stalls break synchrony. Removing the phase shift in the timed replay
actually saves about 0.0016 ms. The opening count per sweep stays fixed.

| Resident pages on each stack | 4 KiB pages |
| --- | ---: |
| 80 layers × 52,224 dense weight pages | 4,177,920 |
| Output table (126 panels per region, padded) | 64,512 |
| Input table | 64,128 |
| Two BF16 norms per layer | 640 |
| KV for 32 sequences × 4,128 positions × 80 layers | 1,320,960 |
| 48 weight and 272 KV scale pages per layer | 25,600 |
| Table scales and final norm | 68 |
| **Total** | **5,653,828** |
| Available after 5% reserve | 5,661,696 |
| Spare | 7,868 |

A dense local row gets one FP32 scale. Round each region's scale
allocation to three pages per layer. KV uses two local KV heads, separate
BF16 scales per K/V head and position, two requests per region, hence
17 pages per region. Each vocabulary table gets 32 FP32 scale pages.
With the same alignment, 519 groups of eight positions leave 188 pages,
while 520 groups miss by 2,372 pages. This is a fixed-length layout.
A single request can use only its three local ports, so skewed batches
can lose the balance of this full-batch example.

## Timing assumptions and negative controls

[replay.py](replay.py) uses integers at 1.05 GHz. It starts from the
unmodified Rust engine with all persistent state in stacked DRAM. It takes
the larger of each modeled engine layer and that layer's schedule, charges
any remaining write drain, and accounts separately for the head, its
gather, the CPU term and a conservative serial allowance of 96 cold pages
plus a full reduction for input embeddings. Phases start cold. The engine
has no knowledge of these additional checks.

* Each port has a 67.5 GB/s raw pin assumption (64 clocks/page), a
  pipelined 62.5 GB/s controller (69 clocks/page), and a 100 ns row cost
  (105 clocks). Both resources must finish before a page can be used.
  A new row uses an issue slot, at most four per clock and one per region.
  No more than 18 pages per port may be outstanding or held. A cold
  transfer always pays an opening. At the pin rate alone 97 sequential
  pages with seven 100 ns gaps allow 60.33 GB/s before rounding or
  arbitration. The advertised 60 GB/s loses this margin above 105.11 ns.
* Each region has 13 panels of 32 × 16 MACs. One dense page holds a 256 × 16
  FP8 tile. Split a K block into two rounds of 128 cycles. Assume 108
  cycles before the stream can be consumed, allowing the last 20 cycles
  of a broadcast to overlap consumption. A double-buffered input may
  only be reused after the slowest region releases it. Fill/drain,
  steering and scratch add 31 + 15 + 7 + 6 cycles per output tile.
  Gate and up occupy paired columns, with 64 cycles per panel plus 16
  for hand-off. The last product must finish before down starts.
* QKV is transposed into two requests per region. Budget 492 clocks
  (480 for 3/4 of 163,840 B over 256 B/clock plus 12 for steering).
  Each region reads 16 pages for a 64-position window. Eight K pages
  each cover 16 positions of two heads for one request. Eight transposed
  V pages each cover 64 positions and 32 dimensions of both heads for
  one request. Reading 64 B from each of the eight V slots requires
  512 B/region/clock, at most 3 × 64 B on any single port. The new
  32-position tail uses half-width windows. Charge all 128 tail pages
  and 16 scale pages on append. The modeled append is to a fresh tail.
* QK and PV require 156 and 92 clocks respectively plus seven for
  steering each. Reserve 16 for direction changes and 32 for the final
  drain. Of 320 assumed vector cycles, only the first 128 of the next
  window can overlap the preceding PV. The recurrence waits for the
  running numerator, and KV slots remain held through PV.
* The directed ring sends 168 payload bytes per clock across 14 lane
  pairs. Each of six reduce steps transfers a quarter block, each of
  three gather steps a full local block. Each hop pays 210 + 16 clocks
  and rounds its data duration up separately. Two message buffers allow
  overlap only after all regions finish the corresponding tile.
* Three overlaps are explicit. Fetch independent KV scales during the
  transpose, read only frozen weights while the previous reduction or
  gate product drains, and append KV after the last down panel gives up
  its queues. Six storage hand-offs each cost six clocks per layer,
  in addition to 5 µs of layer overhead.

| One change at a time | ms/token |
| --- | ---: |
| 18 slots, 100 ns, overlaps on | 9.9148 |
| 16 slots | 10.0279 |
| 110 ns / 125 ns row gap | 9.9932 / 10.1142 |
| 64 GB/s pins | 10.2545 |
| 384 / 512 vector cycles | 9.9293 / 10.5516 |
| No prefetch | 10.1312 |
| No segmented communication, ignoring whole-head storage | 10.3027 |

### Scratch and power

The 7 MiB scratch pool includes 3,538,944 B of page slots, per-slot
tags, steering registers, scoreboards, both norm vectors, ring FIFOs and
pending append data. Attention needs two score buffers and a running FP32
state per head. The output projection frees the second reduction buffer
before FFN temporaries can replace it. During a final reduction only the
independent page slots can refill. The activation passes may reuse the
gate output in place. The maximum in `scratch()` is down at 6,928,896 B
against a 6,973,030 B usable budget. The 44,134 B margin is for the
whole stack.

The queue banks need independent read and fill paths. If fills, consumes
and K broadcasts all cross the same 6 TB/s interface, even
`80 × (2 × (213909504 + 67108864) + 76800 × 2624) / 6e12` seconds plus
0.66 ms of CPU time misses the target before ring traffic. Here 2,624 B
accounts for a 64 B input delivered to 16 regions, written and read
locally, plus 576 B of source/forwarding traffic per inner step. This
is a stress case with that traffic pattern.

The price file charges both queue directions continuously in addition
to the ordinary SRAM traffic. It also charges 32 SoftEx-class vector
units at 53.2 mW each. The stock power estimate is 123.49 W per stack
under a 175 W envelope. Extra controller leakage, retention, active
routing and cooling are uncertain. The estimate alone does not establish
timing closure or thermal feasibility.

## Cost sensitivities

The [price file](../../silicon/n7-equal-ports.yaml) labels the process
proxies. Each 144.5 × 236.5 µm bank needs a 1.286× density multiplier
over the reference die. A 30% increase in bits per wafer does not
guarantee that per-area gain. Edge loss, macro aspect ratios or yield
can consume the difference. Losing 1% of the proxy density while keeping
1% bank margin lifts the price to $411.02. Charging independent DRAM
defects and yield on each plane gives $505.11 here and $509.65 for #448.

The 289 × 473 µm hole holds 13 × 15 groups of 6 × 9 sites. Five group
rows per port give 65 groups, one idle. Each active group has 16 data
positions, two data spares, two duplicated control signals and 32 power
and return sites. At 3.2 µm pitch the footprint is 249.6 × 432 µm. With
12 µm margins the pitch cannot exceed 3.326 µm. The hybrid pads use a
separate 3 µm grid. Matching the same indices on centered grids requires
up to 7.7 µm horizontal and 13.4 µm vertical offset. The endpoint calculation leaves actual routing unverified. At 4 µm, widening the two central seams
costs $429.81. Any two faulty data positions in a group can be skipped.
Three distinct faults can defeat it. With independent site faults at
400 ppm per plane, the extra loss raises the price to $411.36. This
stress treats duplicated controls separately and assumes intact supplies.

Logic occupies 108.1971 mm² vs 108.4931 mm² of storage. An extra 1.25 mm²
for unmodeled steering, interconnect or the area premium of separate
queue banks raises the card to $410.17. The fit is therefore sensitive
to area that is hard to estimate without a physical implementation.

The last comparison in `layout.py` bounds the alternative with two 32-port
controllers, the same process, ring and stock efficiencies. Ignore
memory. For compute width c in units of 2.1504 TFLOP/s and l ring pairs,
the time left after CPU, layer overhead and startup is 8.748 ms.
The two dependent phases need A/c + B/l ms, where the script sums dense,
attention and output work into A and the two per-layer reductions into B.
Cauchy–Schwarz bounds their area below by
`(sqrt(0.31884 × 2.1504 × A) + sqrt(0.63 × B))² / (8.748 − margin_ms)`.
Adding controllers, SRAM, fixed logic and one host pair gives $409.29
at 0.1 ms margin. This bound applies only to the serialized engine approximation.

## Reproduce

Run at the project root with the release extension installed as in
[CONTRIBUTING](../../CONTRIBUTING.md). No model weights are needed.

~~~sh
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/equal_ports/machine.yaml --prices silicon/n7-equal-ports.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --jobs 1 --vary level.card.devices=2,4,8 \
  --vary peak.bf16=189.2352e12,206.4384e12,223.6416e12,240.8448e12,258.048e12 \
  -o experiments/equal_ports/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/equal_ports/sizing.json silicon/n7-equal-ports.yaml
uv run --no-sync python experiments/equal_ports/layout.py
uv run --no-sync python experiments/equal_ports/replay.py
uv run --no-sync pytest -q tests/python/test_silicon_equal_ports.py
~~~

The tests run all 15 choices individually, including the six pruned by
the search. The extra grid points check optimizer behavior with fixed
coefficients. The physical design and the constant power allowance are
specific to the winning grid point. The search does not assert global
optimality.
