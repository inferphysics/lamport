# A four-plane card for one resident Llama-3.1-70B decode step

[Machine](machine.yaml) · [Silicon estimates](../../silicon/n7-kv-stripes.yaml) · [Sizing](sizing.json) · [Replay](replay.py) · [Tests](../../tests/python/test_silicon_kv_stripes.py) · [Reproduce](#reproduce)

**498.35 USD for four packaged stacks at 9.4411 ms/token** in the
[Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip) engine search.
All 32 requests have 4,096 tokens of context. Weights and KV are FP8, compute
is BF16. TP4, DP1, PP1 gives 3,389 tokens/s across the batch. This is a
design study. Board, host, cooling and development costs are outside the price.

A fourth DRAM wafer buys enough area reduction to cover another bond.
It saves 33.04 USD (6.22%) against #437 under the official yield rule.
**The ranking reverses if each DRAM plane has independent die loss.**
Timing also depends on how the arrays are fed. A separate replay with finite
queues takes 9.9132 ms with four pages per port and 10.0744 ms with two.

## Reference points

I reran each entry's public grid with the same engine. These
comparisons change several things at once. The controlled variants below
keep the process costs, stack count and untied vocabulary tables fixed.

| Design and inputs | Stacks × planes | USD | ms/token |
| --- | ---: | ---: | ---: |
| [#414, vertical wiring](../hackathon/n7_five_plane.md) | 8 × 5 | 662.00 | 9.2102 |
| [#421, host lookup](../host_lookup/README.md) | 8 × 5 | 632.39 | 9.5306 |
| [#433, four planes](https://github.com/Neutize/lamport/blob/b225ded93ecb30039fe0bcaeca47e5c92e8f1123/experiments/hackathon/n7_quad_strips.md) | 8 × 4 | 603.74 | 9.2102 |
| [#435, rotating pairs](https://github.com/Neutize/lamport/blob/82308851fb7de2fcc3a78a9a2f528d6f1f55f892/experiments/hackathon/n7_rotating_pairs.md) | 8 × 3 | 545.53 | 9.2102 |
| [#437, split rows](https://github.com/strongkeep-debug/lamport/blob/328fd93256c16f0d082ebe0637164b8c0d1617e1/experiments/split_rows/README.md) | 4 × 3 | 531.39 | 9.5659 |
| 58 full-width ports, 40 banks per port per plane | 4 × 4 | 498.35 | 9.4411 |

## How much storage must fit?

For one TP rank, count 4 KiB pages directly from the
[model](../../models/llama-3.1-70b/config.json). Each of the 80 layers takes
52,228 pages for weights. In order, norm, QKV, O, norm, gate/up and down take
`2 + 5120 + 4096 + 2 + 28672 + 14336`. Add two tables, each
`128256 × 8192 / 4 / 4096 = 64128` pages. Both stay on the card.
K and V for two heads of width 128 take 512 bytes per position, so each
request takes 512 pages per layer. Total use is 5,617,216 pages or
23,008,116,736 bytes. Explicitly placing all of it on the stack, with zero
weights or KV in SRAM or host memory, reproduces the winning time.

Each port has 20 mirrored pairs of banks per plane. Each pair supplies a
page from two 2 KiB rows, one transfer after the other. For page number `p`,
successive `divmod` operations by 58, 20 and 4 yield port, pair and plane
as remainders. The quotient is the bank row. Even and odd ports go to
opposite controllers. The [replay](replay.py) inverts all 5,939,200 pages
from both sides. Reserve the last 64 of 1,280 rows in every bank for the
engine's 5% margin. That leaves 5,642,240 pages, 25,024 more than needed.

Reserve nine extra KV columns per request in every layer. This leaves
1,984 pages (7.75 MiB) for everything else and allows **4,168 tokens** at
whole-page granularity. The engine's byte limit is 4,174. A 522nd column
per request won't fit. Extra FP8 scale tables, ECC or allocator metadata
could consume the difference.

## Why 58 ports?

Use the 3 µm pitch, bank shape and shared bus of
[ATLAS §§2.2, 3.1 and Table 3](https://arxiv.org/pdf/2604.08044#page=7).
A physical bank stores `1280 × 2048 B = 2.5 MiB`. Scale the *whole* 16 Gb,
36.00 mm² [Micron Y52K planar die](https://www.techinsights.com/blog/micron-y52k-d1b-16-gb-ddr5-dram-transistor-characterization),
including its original periphery, to `36 × 2.5 / 2048 = 0.0439453125 mm²`
per bank. This transfers only the planar density. New decoders and longer
local wires could easily use more area.

~~~text
One plane has two controller columns, each with 29 of these port regions.

                790 pitches          218          790
           ┌──────────────────┬─────────────┬──────────────────┐
           │  0   1   …    9  │             │   9   …   1   0  │ 62
           │ 10  11   …   19  │ shared vias │  19   …  11  10  │ 62
           └──────────────────┴─────────────┴──────────────────┘
           Equal numbers form a pair. Each bank is 79 × 62 pitches.
~~~

* A port is 1,798 × 124 pitches. The plane is a square of
  `2 × 1798 = 29 × 124 = 3596` pitches or 10.788 mm per side.
  Each plane stores 6,081,740,800 bytes. Four give 23,200 MiB.
* At a 6 µm via pitch, subtract one column and row for clearance. The
  strip holds `(109−1)(62−1) = 6588` sites. Following [#421](../host_lookup/README.md)
  and [Wang et al. §§2.2–2.2.1](https://www.mdpi.com/2079-9292/12/5/1077),
  budget twins for 1,024 data, 1,024 supply, 1,024 return and 128 other
  connections. That takes 6,400 sites, with 188 left. Losing a second row
  and column still leaves 6,420. Routing and current density need validation.
* Of 116.380944 mm², the banks need 101.953125 and the 58 strips take
  14.110704. Just **0.317115 mm²** remains. A 0.31% loss of planar density
  nearly exhausts this particular tiling.

### A lower bound for this layout family

Fix four stacks, this compute and link budget, two equal groups of at most
32 ports each and fully resident data. Even with 24 pairs per port,
`resident(ports=50, pairs=24)` takes 10.1649 ms. Fewer ports provide still
less bandwidth. For each even `n` from 52 through 64, at least
`ceil(5617216 / (1216 × 4 × n))` pairs per port are needed. A rectangular
strip with `(w−1)(h−1) ≥ 6400` needs at least `81²` sites before clearance
by AM–GM. Add the planar bank area to that minimum at 36 µm² per site.
Only 58 passes the area test. The next smallest bound is 116.586351 mm²
at 56 ports.

Could 58 fit one pitch less on each side? At most 1,797 × 123 pitches
would be available per port. The strip needs at least
`2 × (1 + ceil(6400 / (floor(123/2)−1))) = 216` pitch columns. The rest
has 1,750,167 µm² for banks that need 1,757,812.5 µm².

Relax all tiling and clearance constraints. For depth `d` the larger of
logic area and `2 × ceil(5617216 / (1216 × d))` banks plus 52 bare strips
of 6,400 sites gives optimistic price floors of 643.18, 523.75, 493.00
and 597.39 USD for two through five planes. These bounds apply only to
the stated family.

### Control with the original 32-bank logical row

72 ports give 5,603,328 usable pages, too few. At 74, use 29 + 29 + 16 ports
and pay another 5.00 mm² controller and 4.57 mm² fixed share. Two 8 × 2
flanks of 98 × 50 banks and a 264 × 100 strip give 6,419 sites per port
after clearance. A 2 × 37 grid needs 3,664 × 3,700 pitches. Logic now sets
the side at 3,724 pitches. At unchanged lane speed, the all-stack replay
takes 9.4411 ms for **538.41 USD**. The 40-bank option saves 40.06 USD by
avoiding the third controller.

## Keep short KV reads balanced

Let `c` be the page column (eight positions), `r` the request and `l` the
layer, all zero-based. Use this page address for KV.

~~~text
4306496 + 32 × (521 × l + c) + (r XOR ((c // 29) AND 1))
~~~

For **all 32 requests reading the same consecutive k columns**, the pages
form one contiguous run, so the busiest port gets exactly `ceil(32k/58)`
pages. For **one request**, advancing by 32 visits all 29 ports of one
parity because 16 and 29 are coprime. The XOR flips parity every 29 columns.
The port sequence repeats every 58, so any consecutive k columns hit a
port at most `ceil(k/58)` times. The plain transpose only visits 29 ports.

Following [#436](https://github.com/inferphysics/lamport/pull/436), check the busiest port.
The table gives peak transfers / slowest port in ns, taking each maximum
over the 80 layer offsets. Start at request and column zero, with closed
rows. Count 64 ns per page at 64 GB/s and a trial 100 ns per distinct
logical row when reads to that row are grouped. Compare request-major
packing (stride 512 plus end padding), per-request padding (stride 521),
a transpose and the XOR variant. All use the same layer stride.

| Requests × columns | Packed | Padded | Transpose | XOR |
| --- | ---: | ---: | ---: | ---: |
| 32 × 1 | 2 / 328 | 1 / 164 | 1 / 164 | 1 / 164 |
| 32 × 32 | 19 / 2516 | 32 / 3548 | 18 / 1352 | 18 / 1352 |
| 32 × 512 | 283 / 19712 | 288 / 20032 | 283 / 19712 | 283 / 19712 |
| 1 × 58 | 1 / 164 | 1 / 164 | 2 / 328 | 1 / 164 |
| 1 × 512 | 9 / 776 | 9 / 776 | 18 / 2652 | 9 / 1476 |

Packing has better row locality for one long request. The XOR buys no
extra speed on the scored full batch. Partial pages still incur a transfer.
Three disjoint columns 0, 29 and 58 use the same 32 ports, so one port
gets three pages instead of the counting bound of two. With staggered
positions, all 32 requests can hit one port. The tests construct both cases.

## Can the ports feed a batch of 32?

One 1,024-bit bus at 0.5 Gb/s per pin supplies **64 GB/s** across all four
planes of a port. Only one physical bank drives it at a time. The proposed
80 KiB activation groups 40 banks, up from 32 in ATLAS. A 100 ns gap after
every full row gives `81920 / (1280 + 100) = 59.36` GB/s. The machine
assumes 90% of raw rate, 57.6 GB/s per port or 3,340.8 GB/s total.
Its [stock](../../machines/fractile-like.yaml) 100 ns path latency gives
no guarantee about row timing.

The replay replaces a layer's overlapped read/compute interval only when
the sum of busiest-port times is longer. It checks the output projection
separately. It also serializes 64 input pages, adds one full-page write
per request per layer (32 distinct ports), and adds a BF16 input all-reduce
and logits gather on the ring. At 126 GB/s those two collectives take
`9 × 200 + (1.5 × 32 × 8192 × 2 + 0.75 × 32 × 128256 × 2) / 126` ns.

| Joint reduction of compute, DRAM and ring | Engine ms | Row replay ms at 57.6 GB/s before reduction, plus 100 ns per open |
| ---: | ---: | ---: |
| 0% | 9.4411 | 9.7194 |
| 2% | 9.6082 | 9.8811 |
| 5% | 9.8721 | 10.1364 |
| 7% | 10.0574 | 10.3157 |

Charging gaps **again** after derating deliberately stresses the design.
At nominal rates the replay moves from 9.9911 to 10.1270 ms between 150
and 175 ns. At the full pin rate and 100 ns it gives 9.5216 ms.

### A second replay with finite queues and matrix tails

Split each of eight 128 × 112 arrays into four 32 × 112 panels so the
batch fills the short dimension. At the
[TPUv4i clock](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
this gives `8 × 128 × 112 × 2 × 1.05 = 240844.8` GFLOP/s. The exercise
below uses the same array count throughout, including partial tiles.

* TP4 yields `K × N` shapes 8192 × 2560, 2048 × 8192, 8192 × 14336,
  7168 × 8192 and 8192 × 32064 for QKV, O, gate/up, down and the head.
  Slice N into tiles of 3,584 columns. The last widths are 2,560, 1,024,
  3,584, 1,024 and 3,392. Store one 64 × 64 FP8 block per page.
* For 64 K steps, take one page each from up to 56 consecutive ports.
  A port can start only when its bus and next FIFO slot are free. Charge
  one gap on the first page and at each row change. Wait for every page
  in the group, round to a logic clock edge, then stream 64 B per active
  port per cycle for 64 cycles. Only then release the slots. Six pipelined
  shifts can rotate 58 lanes. Charge six cycles and a full 31 + 111 cycle
  array drain on every tile. Each array shares its input across four panels.
* Serialize tiles and projections. Charge the slower of attention traffic
  and attention math at the engine's 60% efficiency. Within each tile,
  bound SRAM time by `64 × (8K + tile width)` bytes for BF16 inputs and
  outputs over the assumed 6 TB/s. The shared path adds a write and read
  of every FP8 weight. Keep the engine layer and head times as floors.

| Path | GB/s per port | Slots | Added gap in ns | Replay ms |
| --- | ---: | ---: | ---: | ---: |
| Dedicated ingress | 64 | 4 | 100 | 9.9132 |
| Dedicated ingress | 64 | 2 | 100 | 10.0744 |
| Shared SRAM bandwidth | 64 | 4 | 100 | 10.6955 |
| Dedicated ingress | 64 | 4 | 125 | 10.0509 |
| Dedicated ingress | 57.6 | 4 | 0 | 9.9666 |
| Dedicated ingress | 57.6 | 4 | 100 | 10.5151 |

The last two use the machine's derated bandwidth. Adding another 100 ns
after that reduction pushes the finite-queue replay over budget.

The 8 MiB buffer has 7,969,177 usable whole bytes. Reserve 1,048,576
for two residuals, 917,504 for two FP32 output tiles, 950,272 for queues
and 22,272 for rotation registers. Layer temporaries (gate/up, QKV,
attention accumulators) need 1,347,584 bytes. Reuse their space for two
BF16 logits shards of 4,104,192 bytes total. The larger phase fits at
7,042,816 bytes. Stream the gather instead of buffering all logits.

The direct path needs independently banked queues and a wide local
network. The schedule assumes simultaneous row activation, pipelined
FP8 conversion, enough internal wiring, and no added refresh, skew or
turnaround stalls beyond the stated rates and gaps. This replay checks
a proposed data path. It is separate from the official score.

## Logic, power and temperature

| 7 nm logic per stack | mm² | Basis |
| --- | ---: | --- |
| Compute | 76.790956 | [TPUv4i Tables 1 and 7](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf), 11% of 400 mm² per 138 TFLOP/s |
| SRAM | 2.298479 | [29.2 Mb/mm²](https://doi.org/10.1109/VLSICircuits18222.2020.9162985), rounded to 0.274 mm² per decimal MB |
| Controllers | 20.08 | Two complete 32-port blocks from [ATLAS Table 4, Stratum panel (a)](https://arxiv.org/pdf/2604.08044#page=10) |
| Links | 6.93 | Eleven [RX/TX pairs](https://doi.org/10.1109/JSSC.2023.3313524) at 0.63 mm² |
| Fixed | 9.14 | Two non-core shares of `800/16 − 45.43` from ATLAS Table 3, as in #414 |

The 115.239435 mm² total leaves 1.141509 mm² under the DRAM. As in
[#404](../paired_banks/README.md), each ring lane receives from the predecessor and transmits to the successor. Ten
112 Gb/s lanes at 90% give 126 GB/s. The eleventh budgets 12 GB/s for
the host. The machine retains stock hop times and compute efficiencies.

The Stratum controller serves 5 GiB at 32 ports, equivalent to 160 MiB
per port. Here 29 active ports serve **11,600 MiB** at the same raw pin
rate. Page addresses within a port grow from 16 to 17 bits (40,960 to
102,400 pages). A direct bank selector grows from four to six bits.
Pin count and line rate motivate the area proxy. Scheduling more banks,
driving the longer rows and routing 58 wide lanes could invalidate it.

Round the side up to pairs of bond pitches in each logic sensitivity.
Increasing controller area 39.5% costs 530.81 USD, 40% costs 531.93 USD.
Scaling directly with capacity costs 618.45 USD. The fixed allowance
doesn't separately price vector, core control or a mesh. Adding one
ATLAS vector/control pair (1.25 + 3.67 mm²) costs 516.33 USD, two cost
539.70 USD, and adding both 6.60 mm² networks as well costs 606.52 USD.

The [power inputs](../../silicon/n7-kv-stripes.yaml) give 103.82 W per stack
under a 175 W electrical limit. For compute use 3.13 W / 15.36 TFLOP/s
from the **ATLAS** matrix and throughput rows, rounded to 0.204 pJ/FLOP.
Stratum's 8.19 TFLOP/s belongs to the other panel. The 16.01 W idle
estimate scales TPUv4i's 55 W to this footprint only. The larger logic
controls are price sensitivities and would need new power estimates.

At 40 °C coolant, staying below the [85 °C retention limit at an assumed
10,000 W/(m² K)](https://arxiv.org/pdf/2604.08044#page=9) needs total
thermal resistance below 0.433 K/W. Even the ideal coolant film needs
231 mm² of area, nearly twice the die. A spreader with four times the
die area leaves 22.7 K for everything else. Adding two more SRAM accesses
at 0.219 pJ/bit for all 58 lanes at 64 B/cycle brings power to 117.48 W
and leaves 19.8 K. Hotspots, refresh and package thermal drops need
physical verification.

## Which assumptions move the price?

Use the [bonded model](../../docs/design/silicon-cost.md#wafer-bonded-stacked-dram-wafer_bonded)
with the [#344](https://github.com/inferphysics/lamport/pull/344) economics
and the #435 and #437 DRAM wafer proxy. The [AccelStack parameters](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
bracket [D1b at 13 nm](https://www.techinsights.com/discover-inaugural-analysis-reports-d1b-dram-and-232l-qlc-3d-nand)
with the 14 and 10 nm entries. The midpoint is a process proxy, with no
custom DRAM quote. At area `A`, use the negative-binomial die yield
`Y(A,D) = (1 + A × D / 1000)⁻¹⁰` and 488 bonded sites.

~~~text
good = Y(A,0.09) × 0.975 × Y(A,0.08) × 0.95⁴ × 0.99 = 0.64570443
USD per stack = ((9500 + 4 × (4988 + 1000)) / 488 + 10) / good
                + 0.025253 × A = 124.587786
~~~

The same calculation at #437's 149.0841 mm² and three layers reproduces
531.39 USD. Charging DRAM wafer and die yields independently for **each**
layer gives **705.02 versus 703.55 USD**. Varying bond yield alone also
flips the order. At 90% the totals are 615.83 and 622.31 USD, at 89%
643.44 and 643.01 USD. The scored bond yield is 95%.

For density loss, keep the bank count and round up both bank area and
clearance on the pitch grid. `Guard g` removes g total via rows and
columns from each strip. For #437 keep its different wiring rule and
37.47 mm² reference, rounding up bank height at fixed width 58 and
growing its 44 strips as needed.

| Loss | Guard | Bank, minimum strip width (pitches) | Side (pitches) | USD | #437 at same loss, USD |
| ---: | ---: | --- | ---: | ---: | ---: |
| 0% | 1 | 79 × 62, 212 | 3596 | 498.35 | 531.39 |
| 2% | 4 | 80 × 63, 226 | 3654 | 516.33 | 551.22 |
| 5% | 1 | 82 × 63, 210 | 3700 | 530.81 | 593.71 |
| 5% | 4 | 81 × 64, 222 | 3712 | 534.59 | 593.71 |
| 10% | 4 | 84 × 65, 218 | 3796 | 562.50 | 672.92 |

The 2% alternative also fits one extra vector/control pair at the same
price, with just 0.006 mm² left. At 5% with the larger clearance, this
design already costs more than an unchanged #437.

To isolate the planar density choice, also use #437's
[37.47 mm² Y52P](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report)
for this design. A bank then occupies 81 × 63 pitches. Guards of one and
four give sides of 3,660 and 3,692 pitches, costing **518.59 and 528.32
USD** respectively. The latter leaves only 3.06 USD against #437.

## Reproduce

After [building the extension](../../CONTRIBUTING.md#setup), run from the
repository root. Only the model config is needed.

~~~sh
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/kv_stripes/machine.yaml --prices silicon/n7-kv-stripes.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --jobs 2 --vary level.card.devices=2,4 \
  --vary peak.bf16=172.032e12,206.4384e12,240.8448e12,275.2512e12,309.6576e12 \
  -o experiments/kv_stripes/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/kv_stripes/sizing.json silicon/n7-kv-stripes.yaml
uv run --no-sync python experiments/kv_stripes/replay.py
uv run --no-sync pytest -q tests/python/test_silicon_kv_stripes.py

# Additional derated-queue and matched-density rows
uv run --no-sync python - <<'PY'
from experiments.kv_stripes.replay import layout, price, resident, stream_ms
for gap in (0, 100):
    print(gap, stream_ms(resident(), gap, 57.6, 126, slots=4))
for guard in (1, 4):
    side, w, h, strip = layout(1 - 36 / 37.47, guard)
    print(guard, side, w, h, strip, price(side**2 * 9e-6))
PY
~~~

The search checks widths 80, 96, 112, 128 and 144 on two and four devices.
Two devices hit the host and miss even at width 144. The search checks
112 as a neighbor on two devices and prunes the other three, recording
seven points. On four, 96 takes 10.6395 ms at no saving. Width 128 costs
47.65 USD extra for 9.0733 ms. Widths 112, 128 and 144 all meet the target.

The silicon file has 22 estimates, five paper figures and one vendor
figure. Its four ranges use their midpoints. Zero `assumed` refers only
to those 28 rated inputs. The experimental machine is labeled `assumed`.
As a check, the tests put back #414's eight unused fields for HBM and
LPDDR price, interface and energy, plus chiplet assembly and overhead.
They run each of the ten points separately under both books. All have a
single logic die per stack and identical costs, power, splits and TPOT
with either book. The feasible set and winner agree, including after
replaying the three pruned points.
