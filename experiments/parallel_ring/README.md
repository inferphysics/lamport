# Eight ports per stack for 32 concurrent Llama decodes

> For the current challenge 8 entry see the [eleven-column design](striped/README.md).
> This page records the preceding eight-port study and keeps its reproduction commands intact.

[Machine](machine.yaml) · [Silicon inputs](prices.yaml) · [Sizing run](grid.json) ·
[Page schedule](ring.py) · [Memory test](bist/README.md) ·
[Independent checks](../../tests/python/test_parallel_ring.py)

The lowest passing point costs **$225.21 per card** in the Lamport
model. The stock step takes **9.471101 ms**. A separate schedule
with finite queues, refresh, network transfers and a cache write
takes **9.898280 ms**. Both use Llama 3.1 70B, 32 concurrent
requests, 4,096 cached positions per request, FP8 weights, FP8 KV
and FP8 matrix products. The CPU allowance is 660 µs. Each step
returns one token per request.

This is a hypothetical part. The price excludes the board, power
delivery, cooling, design cost and margin. Two constraints have little slack.
Bank rectangles leave about 0.12% area beyond the projected
requirement. Adding one ns per 4 KiB page to the 32-pair schedule
misses the deadline. A 16-pair alternative can absorb two.

## Why change the previous card?

The previous [four-stack entry in #460](https://github.com/Neutize/lamport/tree/458293df19bc6f2ac354dd13e6a1a96485d38489/experiments/parallel_ring)
spent area on 32 buses per stack. Double the stack count to keep
one KV head local per stack. Share eight data paths across four
memory planes. A smaller die gives more sites per wafer. Testing the
memory six ports at a time costs more per stack than the closest
alternative. The gain in sites outweighs that charge.

Thanks to [@strongkeep-debug, #455 at a44a3d5](https://github.com/strongkeep-debug/lamport/tree/a44a3d53fa25b9ec4738a0eceaf2b5602c0e0bc0/experiments/split_rows)
for the TP8 comparison, the FP8 datapath measurements, the density
and thermal estimates and the independent sweep of our earlier
design. I reproduced both earlier sizing grids byte for byte.
This version keeps their 14-panel compute point. It changes the
bank and pad layout, activation schedule, port width budget,
vector count, FIFO schedule and memory test. The two ring streams
and the basic controller derive from our earlier entry.

| Source | Stacks × memory planes | Ports per stack | Site side | Sites per wafer | Test per stack | USD per card |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| #460 at 458293d | 4 × 4 | 32 | 8.124 mm | 929 | 0.58 | 239.46 |
| #455 at a44a3d5 | 8 × 4 | 16 | 5.784 mm | 1,862 | 0.47 | 228.54 |
| This schedule | 8 × 4 | 8 | 5.736 mm | 1,894 | 0.53 | 225.21 |

The per-card comparison below keeps the same wafer and assembly
inputs. A serial control allows nine logic intervals, as in the
earlier comparison. The six-bus control charges the same concurrency
on all cards. The comparison rows change prices only. The controller checks
cover the chosen implementation.

| Test or yield control | TP4, 32 ports | TP8, 16 ports | TP8, 8 ports |
| --- | ---: | ---: | ---: |
| Zero tester fee | 236.16 | 223.48 | 219.51 |
| Six simultaneous ports | 242.24 | 229.30 | 225.21 |
| Eight simultaneous ports | 241.39 | 228.54 | 224.46 |
| Serial control | 259.09 | 245.45 | 241.13 |
| $10 per stack | 293.06 | 331.18 | 327.11 |
| Per-plane DRAM yield, original fees | 300.81 | 266.02 | 261.81 |
| 5 mm edge exclusion, original fees | 246.33 | 234.64 | 231.34 |

A large flat tester fee favors fewer stacks. The $3.33 advantage
over #455 is smaller than the uncertainty in the estimates. Adding
one full vector group to this layout brings it to $229.30.
The official score uses the supplied price file and the common
DRAM yield per stack.

## From the array to a bonded site

Use 1,024 banks on each of four planes. Each of eight ports owns
a tile of 8 columns by 16 banks. Place four tiles side by side
in each of two bands. Two banks on opposite sides of a field
supply the two 2 KiB halves of a page. One plane contributes
`8 × 128 × 1,452 × 2,048 = 3,045,064,704` bytes. All planes
share the same eight buses.

* The bank holds 1,452 rows and needs 31,168.3 µm² using the
  0.59 Gb/mm² projection and 83% local fraction linked in
  [prices.yaml](prices.yaml). Use binary gigabits for capacity.
  A 177.7 × 175.6 µm rectangle supplies 31,204.12 µm².
  This extrapolates the density and peripheral split from
  different DRAM products. The vendor has yet to give the
  die area for this projection.
* The two bands span 5,686.4 µm horizontally. Their height is
  `32 × 175.6 + 2 × 30 + 8 = 5,687.2` µm with a 30 µm bond field
  in each band and an 8 µm center gap. Charge 5,688 µm square
  and a 24 µm rim on each side. The usable bank addresses include
  the spare rows.
* Each field uses 1,024 shared data signals plus 32 command
  signals for each plane, or 1,152 distinct signals. Collect four
  signals into a group of 13 sites, reserving the other nine for
  power, ground and separation. At 3 µm pitch use 36 groups per
  row and eight rows plus guards. This needs `470 × 10` sites per
  field, including two edge columns, within 1,421.6 × 30 µm.
  See [Wang et al., \2.1](https://www.mdpi.com/2079-9292/12/5/1077)
  for the pitch assumption. Repair, power routing, through vias
  and keep-out need physical validation.

### Capacity, addressing and append writes

Each stack has 12,180,258,816 bytes. Reserve at least 5% of the
rows for repair and other losses. That leaves 1,379 usable rows,
each with 256 stripes of eight 4 KiB pages. For a port in `0..7`,
two banks in its tile supply one page together. The two halves of
the tile each have eight bank depths and eight columns.

| Use | Stripes per stack |
| --- | ---: |
| 80 layers × 4,291 | 343,280 |
| Output projection | 4,016 |
| Embedding | 4,016 |
| Vocabulary scales and final norm | 3 |
| Append space, 20 per layer | 1,600 |
| Free | 109 |
| Usable | **353,024** |

* Put the layers first, then the output projection. Within each
  layer put all pages in packet order. Count 26,112 FP8 weight
  pages, 8,192 cache pages, 19 metadata pages and five pad pages.
  Metadata uses 32,768 bytes for two BF16 norms, 16,384 for
  32 sets of rotary factors, 26,112 for 6,528 FP32 weight scales
  and 256 for request-specific K and V scales.
* Each untied vocabulary table pads its 16,032 local rows to
  16,064. Mask the last 32 logits of **each** shard. Reserve
  `2 × 126 × 64 × 4 + 16,384 = 80,896` bytes for scales and
  the last BF16 norm. One weight scale slot per 128 × 128
  block allows repeats along K. Hold a common power-of-two
  scale per output block along K for the panel accumulator.
* Save 256 bytes of new KV per request on each stack. Use four
  stripes for 32 requests and mask 256 bytes into each request's
  page. Repeat at successive offsets for 16 tokens, then proceed
  to a fresh group. Five groups hold 80 positions per layer.
  The timing covers **one** step at 4,096 positions. The stock
  engine still fits 4,198 and rejects 4,199 on capacity. Those
  longer contexts have no layout or timing claim here.

`locate` in [ring.py](ring.py) takes the row from the stripe index
divided by 256. Divide the remainder into groups of 32 consecutive
pair addresses per port. Rotate planes with each group. Visit
the first 32 pairs on each plane, then the next 32. The two tile
bands and four tiles per band give unique bank pairs for all
2,048 pages per row. The tests enumerate them at both ends of the
address space.

### Bandwidth and refresh

Each port moves 1,024 bits at 2 Gb/s per pin. A 4 KiB burst takes
16 ns. This extrapolates the pin rate from [Samsung HBM2](https://news.samsung.com/us/samsung-starts-producing-8-gigabyte-high-bandwidth-memory-2-highest-data-transmission-speed/)
to a different memory technology. There is no measured bus for
this layout. Charge one full [ATLAS controller](https://arxiv.org/pdf/2604.08044#page=10)
and room for 44 one-bit register equivalents per wire. Allocate
32 to delay and data staging and 12 to local control, enables
and retiming. Crossing the fields and switching planes at this
speed still need verification.

* Open 32 pairs per port, 512 banks in all. Allow 100 ns to
  precharge and activate before sending any stripe in that group.
  A layer can pay 138 openings including misalignment and two
  restarts. That gives `4,291 × 4,096 / (4,291 × 16 + 138 × 100)`
  or 213 B/ns per port before backpressure. Give the stock model
  200 B/ns per port, 1,600 GB/s total. The trace charges every wait.
* At each of 160 layer reductions, stop transfers and advance the
  refresh cursor by 37 groups of 100 ns. A group uses half the
  banks on one plane for one row. Include spare rows. After
  3,700 ns resume with a cold opening, keeping any unused pages
  in the last stripe. Two steps supply 11,840 groups for 11,616
  addresses. Even with one step of phase skew, 30 ms is below
  the [32 ms reference, p. 8](https://assets.eyeknowhow.de/media/downloads/2023/12/20/NewFeatures_in_LPDDR5_20231224.pdf#page=8).
  Prefill and idle need their own refresh service.
* Alternatively open groups of 16 pairs. Start opening the next
  plane up to 80 ns before finishing the current burst group.
  The pair count across both planes remains at most 32 per port.
  This needs independent plane commands, excludes overlap across
  refresh barriers and gives no extra data bandwidth.

## Connecting the stacks

Use a 4 × 2 rectangle, with 1 mm gaps, 25.944 × 12.472 mm before
package margins. Place ranks 0–3 left to right above ranks 7–4.
Rotate the entire bottom row's dies 180°. Each die sends on its
local east edge to the next rank's west edge and in reverse on
the same wires. The two end links turn outside the rectangle.

```text
     host    host    host    host
       0 ----- 1 ----- 2 ----- 3
       |                       |
       7 ----- 6 ----- 5 ----- 4
     host    host    host    host
```

Use the simultaneous bidirectional **Turbo proposal** in the
[ODSA BoW slides, pp. 3–6, 12 and 15](https://146a55aca6f00848c565-a7635525d40ac1c70300198708936b4e.ssl.cf1.rackcdn.com/images/19c496c4b550cc30f4bed90fe2f7163ecd8dae0e.pdf).
Four slices per neighbor, each with 16 wires at 16 Gb/s each
way, net 115.2 GB/s per direction at 90% payload. Two links
give 230.4 GB/s of injection and the same in reception. A ninth
slice carries 12 GB/s of control. Decode keeps weights and cache
local.

Allow 16 data, two clock and one mode signal, plus eight supply
and return pads per slice. Add four signals and eight supply and
return pads per link. Charge all `9 × 19 + 3 × 4 = 183` signal
IOs at 0.02 mm² each. This uses 279 positions
on a 42 × 42 grid at 130 µm pitch. The test places two 4 × 30
edge groups and a 3 × 13 control group on every stack. It bounds
pad-to-pad displacement by 2.186 mm between columns and 10.506 mm
between rows. Actual traces need to escape the pads, turn at the
ends and meet the 50 mm channel budget. Power delivery, signal
integrity and substrate routing remain open.

### Collective schedule

Split a 32 × 8,192 BF16 residual (524,288 bytes) into eight chunks.
Send 32,768 bytes of each chunk in each direction. At hop `t` in
direction `h = ±1`, rank `i` sends chunk `(i − h × t) mod 8` to
`(i + h) mod 8`. Reduce for seven hops, then distribute for seven.
The tests track the contribution of each source through every hop.

Charge `100 + ceil(32,768 / 115.2) = 385` ns per hop and 96 ns
to finish the last row and inverse RMS, or 5,486 ns per reduction.
Overlap the residual and sum of squares with arrivals. At 230.4 B/ns,
six FP16-equivalent operations per BF16 element need 691.2 GOP/s.
Two vector groups supply 960. The two multiplies per element that
follow need 547 ns. Allow 640 ns for that pass, including the 16 KiB
norm broadcast. Use FP32 statistics. Keep the final norm separate.

For a vocabulary wave of `w` panels, each stack contributes
`w × 64 × 32 × 2` bytes. Both directions carry half. Seven hops
at `100 + ceil(2,048 × w / 115.2)` ns plus 128 ns to drain the
result give 46,159 ns for all 18 waves. Consume each wave before
reusing the buffers. Sampling and CPU-side work must fit the
engine's 660 µs allowance.

## Replay one step without unbounded buffers

[ring.py](ring.py) uses integer ns for issue, movement and service.
The FIFO has 48 slots. Each owns eight independently enabled,
single-ported 4 KiB banks. A packet may touch the last stripe of
its predecessor or several complete stripes.

1. The reader requests the next packet. Generate the missing writes
   as early as their producer credits allow. Check the bus, the
   physical opening, the last consumer of each reused slot and any
   refresh or gather barrier. A late packet holds the consumer.
2. Wait for the complete final stripe plus two ns of visibility
   and 16 ns for delivery. Keep every slot through its last read.
   A returned credit takes two ns. A later use of a shared stripe
   postpones the return. Do not carry writes over a layer boundary.
3. Transfer a full page in 16 ns on ingress. Read a dense page at
   128 B/ns, or an attention page at 64 B/ns. The total allowance
   is 2,048 B/ns for writes, 2,048 for reads and 6,144 for other
   local transfers. Each bank requires the corresponding port width
   and steering. There is no routed SRAM or crossbar here.

The test independently reconstructs all opening times and final
reads for the 32 layer phases and the one output head phase.
It repeats the check for the interleaved schedule and 18 ns bursts.

| Scratch allocation | 4 KiB banks |
| --- | ---: |
| FIFO, new KV, control, table and layer metadata | 384 + 2 + 16 + 20 + 19 |
| Dense residuals and staging | 128 + 128 + 56 + 56 |
| Attention residual, queries, temporaries, weights, outputs and statistics | 128 + 16 + 16 + 4 + 16 + 32 + 4 |
| Exchange with three residuals and partial chunks | 3 × 128 + 32 |
| Vocabulary input, pipeline and current result | 128 + 56 + 8 × 28 |

Only the first row stays live across phases. The peak of 857 banks
fits in 1,094 after reserving 5% of 4.5 MiB. The engine reports
zero scratch usage on this workload. This check is separate.

### Dense waves and precision

Use the [FP8 panel study from #455](https://github.com/strongkeep-debug/lamport/blob/a44a3d53fa25b9ec4738a0eceaf2b5602c0e0bc0/experiments/split_rows/dot/README.md)
for area, alignment and conversion. One panel has 32 × 64 MACs
at 2 GHz. Fourteen panels provide 114.688 TFLOP/s. Stage one
64 × 64 page per panel in 32 ns. Store by wave, reduction step
and panel, in that order. Preserve partial sums across steps.
Add 117 ns per wave for drain and alignment after the last input.
Allow earlier tiles to convert during the next wave.

| Local product | K × N | Waves | 32 ns steps per wave |
| --- | --- | --- | ---: |
| QKV | 8,192 × 1,280 | 2 × 10 panels | 128 |
| Output | 1,024 × 8,192 | 8 × 13 then 2 × 12 | 16 |
| Gate and up | 8,192 × 7,168 | 8 × 14 in adjacent pairs | 128 |
| Down | 3,584 × 8,192 | 8 × 13 then 2 × 12 | 56 |
| Vocabulary | 8,192 × 16,064 | 17 × 14 then 1 × 13 | 128 |

After QKV and gate/up allow 192 ns each. The last tiles have
20,480 projected values at four operations or 14,336 gated pairs
at five. Retrieving the data and applying rotation, activation
and casts must fit this budget. After output and down allow
144 ns each for the last cast. At six bytes per element,
`13 × 32 × 64 × 6 / 144` needs about 1,110 B/ns.

Follow the scale convention of [#454](https://github.com/inferphysics/lamport/pull/454)
and #455. Use finite E4M3, rounding ties to even and saturating
overflow. Exclude NaNs before issue. Use powers of two for input rows, output
blocks and per-request K and V. Keep both scales constant over
each dot product and combine exponents on conversion. Requantize
the concatenated heads before the output projection. This needs
a compatible calibrated checkpoint. The tests check arithmetic
and data movement. They do not establish model accuracy.

### Attention

Split 32 requests into four cohorts of eight. One stack serves
eight query heads and one KV head per request. Process a window
of 128 positions across all four cohorts before moving on. Follow
128 cached jobs with four local jobs containing one valid position
each. Mask out the other 127 positions of each local job. Add three
ticks to flush the pipeline. A tick takes 200 ns before stalls.

| Tick `i` | Job | Work |
| --- | --- | --- |
| QK | `i` | 4 panels |
| Scores and reductions | `i − 1` | First vector group |
| Weighted values | `i − 2` | 4 other panels |
| Rescale and accumulate | `i − 3` | Second vector group |

* Ignore out-of-range jobs. Load 32 K and 32 V pages for a full
  tick. The two products use 16 independent 8 × 64 paths each.
  Feed two successive pages per path at 64 B/ns for 128 ns.
  Split by position for QK and by output column for PV. With
  eight ns of steering and 70 clocks of drain, the bound is
  `8 + (256 + 70) / 2 = 171` ns.
* Keep two alternating probability tiles. Bank each entry by
  `(row + column) mod 128` to permit row writes and column reads.
  One vector group has 480 FP16-equivalent operations per ns.
  Allow eight per score, including the exponential, mask, scaling,
  maximum, cast and reductions. At 8,192 scores plus a 48 ns
  pipeline tail, this needs up to 185 ns. The fixed-function
  exponential and reduction rates are design assumptions.
* Keep the running maximum `m`. Let `m'` be its maximum with the
  current packet's scores. Multiply the previous numerator and
  mass by `exp(m − m')`. Add this packet's weighted values and
  mass with the same weights in both operations. Store the
  exponentials relative to `m'` at scale 1/256 in finite E4M3.
  Invalid positions contribute zero. The next packet of the
  same cohort arrives four ticks later.
* Budget two FP32 operations per output element on the second
  group at 240 operations/ns. For 8,192 values, allow the larger
  of 69 ns of arithmetic and 128 ns of streaming plus 39 ns
  of depth. This leaves 33 ns for scalar work, including the
  updates for 64 rows. Reserve 32 ns for it. Removing one
  vector group from #455 depends on this overlap. The final
  32,768 outputs have another 192 ns for normalization and
  casting. At 240 operations/ns one multiply per element plus
  39 ns of depth fits if the reciprocals are ready.

The tests check packet order, cohort dependencies, bank selection
and the online recurrence against double precision softmax for
both positions of the current token in the traversal. The numeric
check isolates the recurrence, with no E4M3 rounding.

### Timing ledger

The engine selects TP8, DP1, PP1. Its layer body uses the larger
of 93,065.578 ns of compute and 87,928.480 ns of reads. It allows
10,764.444 ns for two collectives. Keep the higher time from
the trace and the engine separately for each layer body, its
collectives and the output projection. Count 5 µs of overhead
per layer and 660 µs of CPU time once. The trace constrains
refresh inside each exchange and subtracts the exchange time
from the body before the comparison.

| Added to 9,471.101 µs | µs per step |
| --- | ---: |
| Layer bodies, 96,884–96,984 ns each | 305.974 |
| Two reductions per layer at 5,486 ns each | 16.604 |
| Four masked writes × (100 + 16 + 32) ns per layer | 47.360 |
| Embedding, first reduction, table metadata, final norm | 11.082 |
| Vocabulary gathers | 46.159 |
| **Total added** | **427.179** |

Serialize 32 embedding lookups at `100 + 16 + 16` ns. Each
8 KiB row fits within one stripe of the aligned table. Add one
reduction, three cold table stripes and 1,024 ns for the last norm.
The padded vocabulary replay takes 82,598 ns before gathers. Keep
the 104,698.776 ns engine floor for the unpadded projection.
`stalls` reports time already in the layer bodies.

| Timing change, separate unless noted | Replay in ms |
| --- | ---: |
| Default | **9.898280** |
| 17 ns bursts | 10.031835 |
| Read before every masked write | 9.945640 |
| 24 FIFO slots | 9.930312 |
| 200 ns per network hop | 10.136280 |
| 120 ns per opening and refresh group | 9.989712 |
| 208 ns per attention tick | 9.984680 |
| 224 ns per attention tick | 10.157480 |
| Interleaved, 16 ns bursts | 9.898540 |
| Interleaved, 18 ns bursts | 9.913470 |
| Interleaved, 18 ns bursts and reads before writes | 9.961470 |
| Interleaved, 19 ns bursts | 10.052555 |

The engine alone meets 10 ms with 1,440 GB/s and misses at 1,400.
It also misses with only one link's worth of injection. The
independent schedule is a second feasibility test. It needs a
tighter burst bound than that engine bandwidth threshold suggests.

## Area, price and thermal assumptions

The challenge scorer finds zero `assumed` tags among the 30 silicon
figures. Many are extrapolations. [prices.yaml](prices.yaml)
records each source and its use. The machine has `assumed`
confidence. The wafer price, street and DRAM access energy carry
ranges with midpoint values.

| Active logic | mm² |
| --- | ---: |
| 14 FP8 panels | 10.095194 |
| Panel alignment | 0.435021 |
| Sequencer and two vector groups | 6.170000 |
| Shared control, distribution and routing | 4.570000 |
| DRAM controller and delays | 5.270000 |
| SRAM | 1.292894 |
| Link IOs | 3.660000 |
| Memory test controller | 0.160000 |
| **Total** | **31.653109** |
| **Active area** | **32.353344** |
| **Unused** | **0.700235** |

For operand alignment allow `32 × 8 × sum(0..63) = 516,096`
top stages. Another 80,640 stages implement left delays of
`1 + r + floor(r / 8)` clocks for each of 32 rows on 14 panels,
ten bits per lane. At 0.2916 µm² and 40% packing this costs
0.435021 mm². Charge 44 stages per DRAM data wire on top of
the full controller budget. The [ATLAS estimates](https://arxiv.org/pdf/2604.08044#page=10)
supply 3.67 mm² for the sequencer, 1.25 per vector group and
`800 / 16 − 45.43` for common functions. Add 0.548352 mm² for
the rim. The memory sets the site side. Local routing, retiming,
the global clock, power distribution and the memory periphery
may consume more than the allowance.

### Counting sites, screening and yield

A 5.816 mm pitch includes an 80 µm scribe. A 26 × 33 mm field
fits four pitches by five. Count only pitches whose four corners
lie within 147 mm of the center on a grid straddling both axes.
There are 1,908 such squares. The stock approximation uses 1,894.
With the sourced midpoint rates:

* `(9,500 + 4 × (5,992 + 1,000)) / 1,894` costs $19.78247
  per diced stack including four bonds.
* The [ATS 2010 reference, \\III and IV-A](https://pure.tue.nl/ws/portalfiles/portal/114339147/ats10.pdf#page=6)
  gives a tester time reference of 6 s for 50 mm². Scale to
  3.948204 s for one interval here. Use one interval for logic
  and external IO, two per memory plane divided across six ports,
  and 1% per vertical interface. At `0.0382 × 321.943 / 218.056`
  USD/s after the [CPI adjustment](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm),
  this gives $0.528485. Round up to $0.53.
* [The memory test](bist/README.md) uses 21,938,192 command slots
  plus 305 refresh sweeps. Its 4.741926 s fit within the 5.422200 s
  memory allowance. At 226 ns per slot the array phase alone
  exceeds its share. The mapped lane and RTL each detected 1,026
  injected faults. The test time model does not measure coverage
  on production hardware.
* For area `A = 5.736²` use logic yield `(1 + 0.09 A / 1,000)⁻¹⁰`
  and one stack memory factor `0.975 × (1 + 0.08 A / 1,000)⁻¹⁰`.
  Multiply by `0.95⁴ × 0.99` for four bonds and final attach.
  The combined yield is 0.743493. Divide wafer and test costs by
  this yield, add $0.830867 of organic packaging per final stack
  and multiply by eight. The result is **$225.209525**.

Changing the geometry also moves the test charge, site count and
yield. `enclosure` tries integer group counts and whole 0.1 µm
bank dimensions with a 2:1 aspect limit. These variations reprice
the part without retiming it.

| One change | Site side, µm | USD per card |
| --- | ---: | ---: |
| Density `16 × 1.30 / 37.47` from an earlier [16 Gb die](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report) with 30% uplift | 5,908 | 239.96 |
| Keep the entire projected die area per bit | 6,285 | 274.12 |
| 4 µm bond pitch | 5,757 | 227.04 |
| 5 mm² extra control area | 6,103 | 257.22 |
| 1.01 mm² extra logic | 5,764 | 227.55 |
| One more vector group, 1.25 mm² | 5,785 | 229.30 |

### Power

Price the panel at 0.54 pJ/FLOP and local SRAM at 0.219 pJ/bit.
Charge nine slices both ways at 0.7 pJ/bit against 242.4 GB/s of
useful injection, rounded to 1.67 pJ/bit. The 15.56 W fixed charge
includes switching for all 596,736 operand stages and 32 data
stages per wire. At 0.77 pJ/bit and 1,600 GB/s the full estimate
is 108.526464 W per stack, about **868 W per card**.

Use a water-cooled interface at 25 °C inlet, a 10 K hot spot
allowance and an 85 °C ceiling. The resistance is
`(7.1 + 4 × 1.2 + 300 / 130) / 5.736² = 0.432 K/W`.
The 50 K budget gives 115.78 W per stack rounded down. Pricing
memory at 0.88 pJ/bit and all 2,048 GB/s gives 113.09 W, or
83.83 °C. The same case at a 30 °C inlet reaches 88.83 °C.
Transfer of these thermal parameters to a four-bond stack is
uncertain. See [the cap and power sources](prices.yaml).

## Reproduce

Run from the repository root in the development environment with
the release native extension. The sizing run is CPU-only. Write
a separate grid and compare the bytes to the checked-in file.

```sh
d=experiments/parallel_ring
out=$(mktemp -d "${TMPDIR:-/tmp}/parallel-ring.XXXXXXXX")
uv run --no-sync lamport check "$d/machine.yaml"
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine "$d/machine.yaml" --prices "$d/prices.yaml" \
  --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute fp8 --mode engine --jobs 1 \
  --vary level.card.devices=1,2,4,8 \
  --vary peak.fp8=81.92e12,90.112e12,98.304e12,106.496e12,114.688e12,122.88e12,131.072e12,139.264e12 \
  -o "$out/grid.json"
cmp "$out/grid.json" "$d/grid.json"
uv run --no-sync python experiments/hackathon/score.py chip "$out/grid.json" "$d/prices.yaml"
uv run --no-sync python "$d/ring.py"
uv run --no-sync pytest -q tests/python/test_parallel_ring.py
```

The sizing grid evaluates 11 points after pruning. The tests also
call the engine for **all 32** combinations. Only eight stacks with
14 or 15 panels pass the time, capacity and power gates. At 13
panels the engine takes 10.052 ms. The 15th panel adds about
$0.12, bringing engine time to 9.053 ms. The detailed
replay and layout apply only to the selected 14-panel card.

OpenAI Codex developed and tested this submission for Neutize.
