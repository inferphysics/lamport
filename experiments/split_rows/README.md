# One KV head per stack

[Machine](machine.yaml) · [Prices](../../silicon/n7-split-rows.yaml) · [Search](sizing.json) · [Replay](replay.py) · [Tests](../../tests/python/test_split_rows.py) · [Memory test](screen/README.md) · [Arithmetic and layout](dot/README.md)

**$228.54 per card at 9.471101 ms/token.** The stock engine selects
TP8, DP1, PP1 for Llama-3.1-70B with 32 concurrent requests, 4,096
cached positions, FP8 weights, KV and compute, and no host spill.
A separate schedule takes **9.841248 ms** with finite queues, refresh,
the current token, the append and all vocabulary gathers.

The previous eight-stack card was too large on the logic side for
a fourth DRAM plane to pay off. I replaced its BF16 panels with a
[finite FP8 design](dot/README.md) and changed the way operands reach
them. Each new stack uses **16 ports** and **four memory planes**.
The card saves **$13.76 before any testing changes** relative to the
[previous revision](https://github.com/strongkeep-debug/lamport/tree/b4c47c31f18d5536fa29def375fbe696733c4492/experiments/split_rows).
At a common full serial test budget the new card is **$245.45**.

These are estimates from the [challenge cost model](../../docs/design/silicon-cost.md).
The price covers recurring logic, memory, bonding, test and package
costs. A board, power supply, cooling, mask set, development, software
and margin are outside that price. The arithmetic blocks use a
predictive 7 nm library. No part has been fabricated. The largest
risks are the projected DRAM density, the 2 GHz sustained issue
rate, area for a complete implementation and the cooling system.

## What changes the cost

Eight equal stacks sit side by side, with the memory of one local
KV head above each logic die. Each device also owns eight query
heads. The ring exchanges BF16 partial results. No cached keys or
values cross a device boundary.

| Fixed design | Stacks × planes | Side mm | Sites | Good fraction | Ports per stack | Engine ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| This TP8 | 8 × 4 | 5.784 | 1,862 | 0.7428 | 16 | 9.471101 |
| [TP4 at #460](https://github.com/Neutize/lamport/tree/458293df19bc6f2ac354dd13e6a1a96485d38489/experiments/parallel_ring) | 4 × 4 | 8.124 | 929 | 0.7030 | 32 | 9.92884 |
| [Prior TP8](https://github.com/strongkeep-debug/lamport/tree/b4c47c31f18d5536fa29def375fbe696733c4492/experiments/split_rows) | 8 × 3 | 6.672 | 1,392 | 0.7674 | 24 | 9.79603 |

Both four-plane cards have 128 ports in all at a proposed 1 Gb/s
per data pin. The older three-plane card used 192 at 0.5 Gb/s.
Both comparison cards use BF16 compute. All three use FP8 storage.
The change in compute format is material. The dense products now
accumulate exactly from finite FP8 and round once to binary32.
This requires calibrated operand scales and does not establish
equal model quality. This is a comparison within the FP8 workload
of [challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip).

| USD per card | New TP8 | TP4 | Prior TP8 |
| --- | ---: | ---: | ---: |
| Wafers and bonding after yield | 216.72 | 229.49 | 228.25 |
| Organic substrate and attach | 6.76 | 6.67 | 8.99 |
| **Subtotal before test** | **223.48** | **236.16** | **237.24** |
| All ports at once | 227.25 | **239.46** | 241.30 |
| Eight ports at once | **228.54** | 241.39 | **242.87** |
| Short serial interface check | 235.87 | 249.01 | 249.96 |
| Full serial program | 245.45 | 259.09 | 259.24 |
| Two full serial programs | 267.42 | 282.02 | 281.23 |
| Flat $10 per stack | 331.18 | 293.06 | 341.49 |

The last six rows are alternative **totals**, keeping the physical
layouts fixed and giving each the same per-second and wafer rates.
Bold totals mark the submitted policies. Use `matrix()` for the
unrounded values. Different implementations of the same screening
policy could require area changes. The two other grids are included
by reference. The checks below are for the new layout.

The new card trades a fourth wafer and bond against the extra
sites available on every wafer. Against TP4 the before-test
difference is $12.68. Effective yield improves on a smaller site
despite eight stacks per card. Even with the same test policy this
ordering can reverse if the tester charges mainly per stack.

## Test policy and risk

Price one test on every diced stack, including those that fail,
before attaching it to the substrate. I use the tester-time method
of [#460](https://github.com/inferphysics/lamport/pull/460).
[Taouil et al., ATS 2010, sections III and IV-A](https://pure.tue.nl/ws/portalfiles/portal/114339147/ats10.pdf#page=6)
use six seconds per die, 50 mm² in their example, and 3.82 US cents
per tester second. Treat duration as proportional to area at constant
parallelism. Convert only the price per second to 2025 USD with
[annual US CPI-U](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm).
This is a costing proxy for a proposed program. A vendor may quote
a fixed fee or require different tests.

### Testing the selected card

Use [eight ports in parallel](screen/README.md) with a separate
generator and comparator on each of 16 paths. Test one plane at a
time. Following [Wang et al., §4.2](https://hsienhsinlee.github.io/MARS/pub/3dic12.pdf#page=4),
only independent paths get credit for parallelism. Keep one complete
logic test and the two passes over each plane's arrays. Add serial
walking checks at the 1:100 interface ratio in the short control.

~~~text
one interval       6 × 5.784² / 50 = 4.01455872 s
total intervals    1 + 2 × 4 / 8 + 4 / 100 = 2.04
tester time        8.1896997888 s
USD per second     0.0382 × 321.943 / 218.056 = 0.05639938
USD per stack      round up 0.461894 to 0.47
~~~

The controller simulation checks **16,640,016** commands and 308
full refreshes. At 200 ns per command, the repeated array passes
with an extra address check take 3.554739 s of 4.014559 s.
Walking patterns and wire signatures take 0.131530 s of 0.160582 s.
In this test mode the wires transfer on one edge of a 500 MHz
clock. Faster failures can escape. The 4.015 s allowance for
logic, external links and associated overhead remains unmeasured.

Why pay $1.29 more per card than the 16-port estimate? Varying the
groups gives each pair of ports at least one scan in which one is
active while the other is idle. With 16 together there would be
none. Even a fixed pair of eight-port groups misses **2,688 of
5,760** injected faults under one particular idle-neighbor model.
The rotating version detects all 5,760. The study also tests
consistent address exchanges that it cannot detect. At four
active ports per scan the model charges $0.69 per stack and
**$230.91** per card. Use that as a power-constrained sensitivity.

### Serial controls

Charge nine intervals for the full program, one for logic and
one for each memory die and bond. Each bond interval includes
a repeated array pass. This gives 36.13102848 seconds, rounded
up to **$2.04** per stack. The traffic check `probe_budget()`
uses raw 4 KiB pages including spares. Ten accesses on each of
two backgrounds give 14,888,960 accesses per plane for one pass
over the 16 ports in series. A cold 100 ns opening and 64 ns
data transfer per access plus a sweep of 11,632 groups every
15 ms or less of access time gives 2.631391 s. Add 11.911 ms for
a separate walking-one and walking-zero check of each interface.

The short serial program keeps one pass per die and reserves 1%
of one interval per interface, using the ratio in
[Taouil et al., Impact of mid-bond testing](https://research.tudelft.nl/en/publications/impact-of-mid-bond-testing-in-3d-stacked-ics/)
([interconnect example](https://www.academia.edu/47936104/Impact_of_mid_bond_testing_in_3D_stacked_ICs)).
It leaves 40.146 ms for the walking check but omits the repeat.
The price is $1.15 per stack or **$235.87** per card.

The $16.91 between the grouped and full serial estimates does
**not** measure a difference in defect rates. Neither option
establishes at-speed, analog, retention or process-corner coverage.
At a hypothetical $500 incremental loss per failed card the
saving would be exhausted by 3.38 percentage points more failures.
Only device data could say where actual failure rates lie. Another
whole serial program could cover extra voltages, patterns or
temperatures. Repeating identical tests need not improve coverage.

The [flat-fee control](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026)
applies the midpoint of a $5–15 tested-chiplet range to each stack.
After yield, each dollar adds $10.7701 to new TP8 and $5.6901 to TP4.
A fee **replacing** the time charge favors TP4 above $2.50 per stack.
An equal surcharge **on top of** the two submitted policies favors
TP4 above $2.15. Both thresholds lie well within the uncertainty
of applying a historical tester rate to this design.

## Wafer and area accounting

Use [Chiplet Actuary, Fig. 2](https://arxiv.org/pdf/2203.12268#page=2)
for N7 defects and clustering. Use the
[Silicon Analysts N7 interval](https://siliconanalysts.com/guide/semiconductor-costs)
of $8,100–10,900 at its midpoint. For DRAM use the 10 nm proxy in
[AccelStack's parameter file](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
The 0.975 DRAM factor comes from its nearest entry with that field,
16 nm. Use the WoW entry for bonding and the OS entry for attach.
Neither the wafer price nor the yield is a quote for this process.

Take an 80 µm shared street from the
[ITRS 60–100 µm interval](https://www.semiconductors.org/wp-content/uploads/2018/08/2011AP.pdf#page=77).
Use the 3 mm trim in [DISCO, Fig. 8](https://disco.co.jp/eg/solution/technical_review/doc/TR16-09_The%20effects%20of%20edge%20trimming_20160610.pdf#page=2)
as an exclusion on all five wafers. The cuts and sites must align.
Using the [stock model](../../docs/design/silicon-cost.md), put A in
mm² and write d for the number of DRAM planes.

~~~text
r          = 147 / (sqrt(A) + 0.08)
sites      = floor(pi × r × (r − sqrt(2)))
good       = (1 + 0.09 A / 1000)^−10 × 0.975 × (1 + 0.08 A / 1000)^−10
             × 0.95^d × 0.99
wafer cost = (9500 + d × (5992 + 1000)) / sites
card       = devices × ((wafer cost + test) / good + 0.025253 A)
~~~

The substrate term includes four times the die area at $0.005/mm²
and C4 at $0.005/mm² of die, divided by 0.99 and rounded up.
`sites_in_disk()` counts whole pitch squares by their outer corners
on a 147 mm radius disk. Center a site or a street crossing to get
1,877 or 1,876. Bill 1,862. A 4 × 5 field takes 23.456 × 29.32 mm
within the [26 × 33 mm limit](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
The count permits partial shots. Notch and alignment mark losses
could consume this margin. The Lamport breakdown is $40.87 logic,
$180.91 memory including bonding and test, and $6.76 package per
card. Use the matched sites and combined yield above to reproduce
the total. The simpler die-only count in the breakdown is not the
matched site count.

| Vary one common input, USD per card | New TP8 | TP4 | Prior TP8 |
| --- | ---: | ---: | ---: |
| Each as submitted | 228.54 | 239.46 | 242.87 |
| Edge exclusion 5 mm | 234.64 | 246.33 | 249.45 |
| Street 200 µm | 237.76 | 246.59 | 251.37 |
| Bond yield 94% | 238.13 | 249.52 | 250.41 |
| DRAM wafer $7,000 | 251.86 | 264.15 | 265.52 |
| Independent DRAM yield per plane | 266.02 | 300.81 | 273.14 |

The engine uses the DRAM yield once per stack, with a separate
bond loss at each step. The last row raises the entire DRAM factor
to the number of planes. Neither treatment models package-level
rework or correlated failure across neighboring stacks.

## Fitting the memory

[ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7) gives
2 KiB rows, 1,280 rows per bank, 32 banks per active logical row
and 1,024 data pins at 0.5 Gb/s per channel. Use 1,454 rows per
bank, two groups of 32 banks and four memory planes. Each path
selects one bank at a time for transfer. The four planes share the
same data wires. The channel needs 1 Gb/s per pin as discussed in
[logic and power](#logic-and-power).

[SK hynix](https://news.skhynix.com/en/1c-lpddr6-development-2026/)
describes a 16 Gb 1c LPDDR6 part.
[SemiAnalysis, ISSCC 2026](https://newsletter.semianalysis.com/p/isscc-2026-nvidia-and-broadcom-cpo)
projects 0.59 Gb/mm² from the GDDR7 change. No die area was disclosed.
Use 2³⁰ bits per nominal DRAM Gb. Transfer the 83% fraction for arrays
and local peripherals from the [Y52P floorplan](https://www.techinsights.com/blog/micron-technology-mt62f1g64d4am-031xtc-d1b-nm-16-gb-lpddr5-memory-floorplan-analysis).
The 71% subarray fraction alone leaves out local circuitry.
[Wang et al., sections 2.1–2.2](https://www.mdpi.com/2079-9292/12/5/1077)
describe relocating common control, I/O and test to logic. Those
functions have to fit in the logic budget below. These transfers
across designs and vendors are significant uncertainties.

* **One bank.** `1454 × 2048 × 8 × 0.83 × 10⁶ / (0.59 × 2³⁰)`
  gives 31,211.21 µm². Allocate 179 × 175 = 31,325 µm².
  The fixed bank requires at least 0.58786 Gb/mm².
* **One port.** Two 8 × 4 blocks around a 1,434 × 30 µm pad strip
  need 1,430 µm of height and 1,432 µm of width for banks. Reserve
  1,434 µm square. Use a 3 µm grid following Wang et al. and
  [Arnaud et al.](https://doi.org/10.1557/mrc.2020.77).
  Of 478 × 10 sites leave one guard row and column on each edge.
  Pack 36 × 8 groups of 13, each with four signal, four supply,
  four return and one spare. That gives 1,152 signals for 1,024
  data plus 32 command and clock wires per plane. For example,
  allocate 11 row bits, six bank bits and a group selector within
  each 32. Signals bound for higher planes must traverse lower
  planes. Through connections, via clearance and current delivery
  need further layout work.
* **One plane.** Arrange 4 × 4 ports in a 5.736 mm square. Leave
  24 µm per edge, including a seal comparable to the 20 µm example
  in [US20200185337A1](https://www.freepatentsonline.com/y2020/0185337.html).
  The resulting 5.784 mm square holds
  `16 × 64 × 1454 × 2048 = 3,049,259,008` bytes. Four planes give
  12,197,036,032 bytes per stack and 97,576,288,256 per card.

### Changing the geometry

`footprint()` searches integer bank widths and heights with
aspect ratio at most two, repacks the bond strip with guards
and rounds up to whole pitches. Recompute tester time with the
new side. Each row below changes only this entry. The density
projection is particularly important. Treating 0.59 Gb/mm² as
decimal instead of the usual nominal DRAM capacity unit already
erases the advantage against the unchanged $239.46 control.

| Memory change | Side mm | USD per card |
| --- | ---: | ---: |
| 0.58 Gb/mm² | 5.832 | 232.54 |
| 0.57 Gb/mm² or 86% retained area | 5.880 | 236.65 |
| 0.55511 Gb/mm² | 5.964 | 244.01 |
| 590 million bits per mm² | 6.000 | 247.08 |
| Keep 100% of the reference die | 6.324 | 276.92 |
| Twice as many bond groups | 5.832 | 232.54 |
| 4 µm pitch | 5.824 | 231.88 |
| 6 µm pitch | 5.952 | 242.89 |
| 50 µm rim | 5.836 | 232.91 |

The 0.55511 control comes from
[16 Gb in 37.47 mm²](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report)
times [1.30](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1).
That transfers a bits-per-wafer projection to density. Both
four-plane entries actually use 0.59. The table makes no claim
that only one would face a density shortfall.

Hold capacity, logic and port count fixed. Even with zero area
for pads on DRAM, each of d planes needs
`12197036032 × 8 × 0.83 / (0.59 × 2³⁰ × d)` mm² of banks.
Take the larger of this and 32.77310861824 mm² active logic,
take the square root and add 0.048 mm of rim. With the grouped
fee and d wafer and bonding charges the lower bounds for two,
three, four and five planes are $273.80, $235.33, $227.54 and
$282.11. At four the logic sets this bound. A fifth also goes
past the selected technology limit. This explains the choice
for this layout only.

## Addressing and capacity

`locate()` and `inverse()` map a 4 KiB page to two bank rows.

~~~text
stripe, port = divmod(page, 16)
row, offset  = divmod(stripe, 128)
pair         = offset % 32
plane        = [0, 2, 1, 3, 2, 0, 3, 1][offset // 16]
banks        = pair, pair + 32
~~~

Each of 16 ports supplies one page per stripe. Open 16 pairs at
a time **per port**. That gives 64 KiB per open port, 1 MiB in
total. An individual stripe across all ports is 64 KiB.
The two visits to a given plane in the sequence use disjoint
bank groups. `walk()` round-trips both banks at every one of
2,977,792 addresses including reserves.

Lamport puts **11,504,713,728 B** per stack in DRAM. Per layer the
engine counts 26,112 pages of weights, 8,192 of K and V and four
of norms. Each untied table adds 32,064 pages. Use a larger ledger
for physical storage.

| Allocation on one stack | 4 KiB pages |
| --- | ---: |
| 80 × 2,145 stripes × 16 | 2,745,600 |
| Two tables × 2,008 stripes × 16 | 64,256 |
| Table metadata, two stripes | 32 |
| 96 extra positions per request | 15,360 |
| **Total** | **2,825,248** |
| Usable after 5% reserve, rounded down | 2,828,902 |
| Remaining usable | 3,654 |

Layer i starts at stripe 2145i. Its first stripe carries the two
BF16 norms (32,768 B), rotary data (16,384 B), four bytes per
64-output weight group (1,552 B), K and V scales for 32 requests
(256 B) and another 256 B for tail scales. That is 51,216 B of
65,536 B. Keep any operand scales applied at a dot boundary
constant along its entire reduction. Input scales can use the
remaining space. The 34,304 data pages fill exactly 2,144 stripes.

The output and input shards start at stripes 171,600 and 173,608.
Round each 16,032-entry shard to 16,064 with 32 masked entries.
Use one weight scale per output group across the full reduction,
with 251 groups in the head. The allowance of two 64 × 126 tables
of four-byte scales is more than this requires. The tables and
16,384 B final norm fit in two stripes starting at 175,616.
Neither vocabulary table can expand to BF16 within the allocation.

The tail starts at stripe 175,618. For each 16-position block in
a layer, store the 32 requests in order. One 4 KiB page holds
16 × (128 K + 128 V) bytes. Every append touches two stripes.
At position 4,096 each such page starts empty. The 96-position
reserve establishes room to append. Timing is for the specified
context only. Repair must work within the spare physical rows.

## Logic and power

| Per stack | mm² | Derivation |
| --- | ---: | --- |
| 14 FP8 panels | 10.095194 | [Routed blocks](dot/README.md) including drain, selectors and conversion |
| Operand delays | 0.435021 | 596,736 × 0.2916 µm² at 40% |
| 16 controllers and interfaces | 5.250 | 5.00 + 0.25 |
| One sequencer and three vector groups | 7.420 | 3.67 + 3 × 1.25 |
| Non-core allowance | 4.570 | 800 / 16 − 45.43 |
| 4.5 MiB SRAM | 1.292894 | 4.718592 × 0.274 |
| Link slices and auxiliary pads | 3.660 | 183 × 0.02 |
| [Memory test](screen/README.md#hardware-boundary) | 0.050 | Controller plus 16 worst lanes at 40% |
| **Active logic / available** | **32.773109 / 32.901696** | 5.736² active |
| Rim | 0.552960 | 5.784² − 5.736² |
| **Logic / bonded footprint** | **33.326069 / 33.454656** | 5.784² site |

[ATLAS, Tables 3 and 4](https://arxiv.org/pdf/2604.08044#page=10)
supplies the 1 GHz sequencer, three copies of its 480 GFLOP/s FP16
vector unit and the 16-channel control budget. Use its die area less
16 cores divided by 16 for the non-core share. We have no mesh across
16 compute cores inside a stack. Fit local distribution, clocking,
common DRAM functions and power delivery within that allowance
and the component budgets. A five by three grid of
1,133.568 × 636.12 µm panels fits by outline. Populate 14 sites.
There is only **0.12859 mm²** left after adding the other functions.
Routing the repeated blocks addresses one part of that risk. No
top-level placement, timing or SRAM compiler result is available.

Each panel has 32 rows and 64 columns. It consumes one FP8 pair per
cell each 500 ps during issue. The [arithmetic study](dot/README.md)
uses full die outlines of the three blocks, with 512 two-by-two
patches, 128 two-column selectors and 64 converters per panel.
It exercises the complete 32 × 64 data flow and the extraction,
local power grids, setup and hold of all three block types. The
tightest isolated setup slack is **0.768 ps** at the slow corner.
Any extra skew or variation could cost the target frequency.

### Getting data to the panels

* For the top inputs, attention uses up to 32 independent 64-byte
  streams (16 each for QK and PV). Dense products use up to 14.
  Column c needs c cycles of delay. Allow
  `32 × (0 + … + 63) × 8 = 516096` one-bit stages. Allocate a
  first stream to each dense panel, with three extra choices per
  attention panel. One implementation dedicates the extra choices
  to six of eight attention panels, with the other two receiving
  rerouted streams from the six idle dense panels during attention.
  No stream is required by both operations in the same wave.
* Allow `14 × 10 × Σ(1 + r + floor(r/8)) = 80640` further stages
  on the left for rows 0 through 31. Each lane carries a byte
  and aligned control. Bypass unneeded stages for the four
  eight-row paths. Dispatch the drain strobe directly at the same
  edge on every row. The clock phases, tap choices and steering
  must be implemented in the control and fabric allowances.
* Use 1 Gb/s per pin, as in the
  [HBM1 example, p. 31](https://www-vlsi.stanford.edu/people/alum/pdf/1810_Ha_DRAMEnergy.pdf#page=31).
  The DRAM path needs 32 transfers per 4 KiB page and one page
  every 32 ns. Take two transfers per 500 MHz period with local
  edge capture. Budget four two-beat register stages in each
  direction (16 one-bit registers per wire), with four further
  register-equivalents per wire for phase selection and steering.
  This adds `16 × 1024 × 20 × 0.2916 / 0.40` µm², rounded up to
  0.25 mm². DFFHQNx1 area is from the same ASAP7 cells as the
  panel and the placement fraction follows the [test study](screen/README.md).
  This transfers a pin rate from another memory. A real PHY,
  internal bank timing and clock distribution remain open.

Keep memory size fixed and increase logic area in isolation.
Take the square root of the larger active requirement, add 48 µm,
round up to the next µm and reprice the site and test. Larger
outlines need a fresh layout and thermal analysis.

| Logic change | Side mm | USD per card |
| --- | ---: | ---: |
| Extra 0.25 mm² | 5.795 | 229.43 |
| 10% more panel area | 5.861 | 235.03 |
| Twice the SRAM area | 5.885 | 237.06 |
| 5% more active area overall | 5.915 | 239.78 |
| A second sequencer | 6.085 | 254.77 |
| Two 5 mm² controllers instead of 5.25 mm² | 6.174 | 262.83 |
| Two controllers and 10% more panel area | 6.256 | 270.62 |

### Peak estimate and cooling

Use the largest of the three [switching estimates](dot/README.md#switching-power).
A 16-bit feed costs 0.159937 mW in that run. Apply this at full
rate to 596,736 alignment stages and half rate to 262,144 interface
registers. This charges another 7.2752 W even when idle. Allow
7.44 W more from [TPUv4i Table 1](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
and ATLAS. The idle density of 55 W divided by 400 mm² is a lower
bound on the reference value. Scale to this site and add 0.73 W
for control, three times 0.38 W for vectors and twice 0.48 W for
fabric. These categories can overlap. The price book rounds up
to 14.72 W for the fixed total.

| Per stack | W | Calculation |
| --- | ---: | --- |
| Fixed including input delays | 14.720 | As above |
| Matrix and conversion | 61.932 | 114.688 TFLOP/s × 0.54 pJ/FLOP |
| SRAM | 17.940 | 10.24 TB/s × 8 × 0.219 pJ/bit |
| DRAM | 9.856 | 1.6 TB/s × 8 × 0.77 pJ/bit |
| Peer and host links | 3.238 | 0.2424 TB/s × 8 × 1.67 pJ/bit |
| **Total** | **107.686** | **861.49 W per card** before board losses |

The full rate estimate is about 322 W/cm² of footprint. For
comparison, replacing only matrix energy with the TT or SS
estimates gives 93.49 W or 83.35 W. Driving the memory pins
at their raw rate and charging the top of the DRAM interval
(2.048 TB/s at 0.88 pJ/bit) gives **112.248 W**. These sensitivity
cases are separate. The submitted rate is the interval midpoint
at effective bandwidth.

The earlier cooler would exceed the junction target with a
25 °C inlet. This entry **requires better cooling**. Use the
[single-phase microchannel experiment](https://doi.org/10.1109/SEMI-THERM.2014.6892207)
at 0.071 K/W over 1 cm². The reported test used water, a
214 kPa pressure difference and 1,002 W/cm² heat flux. Transfer
the area product of 7.1 mm² K/W to this smaller footprint. Add
four [hybrid interfaces](https://doi.org/10.3390/electronics14132682)
at 1.2 mm² K/W each and [300 µm of silicon](https://arxiv.org/pdf/2612.32492#page=3)
at 130 W/(m K), counting the whole stack path. Reserve 10 K
for hot spots. With a 25 °C inlet and the
[85 °C limit](https://arxiv.org/pdf/2604.08044#page=9), the
ceiling is `50 × 33.454656 / (7.1 + 4 × 1.2 + 300 / 130)` W,
floored to 117.73. Use `temperature()` for the following cases.

| Cooling area resistance, inlet | Nominal °C | Raw DRAM stress °C |
| --- | ---: | ---: |
| 7.1 mm² K/W, 25 °C | 80.73 | 82.67 |
| [10.8 mm² K/W](https://doi.org/10.1109/ITherm55375.2024.10709474), 25 °C | 92.64 | 95.08 |
| 10.8 mm² K/W, 17 °C | 84.64 | 87.08 |

The nominal 25 °C case permits at most **8.43 mm² K/W** from
the cooler with this hot-spot allowance. The measured point is
for one test sample. Extending it to a different area, heat
flux, eight stacks and a full manifold is a material assumption.
Every extra kelvin at the inlet also adds a kelvin at the junction.
Flow distribution, thermal contact, DRAM heating, pump cost and
actual hot spots need engineering. No cooler is included in the
silicon score.

## Replay of one decode step

[replay.py](replay.py) schedules queues, bank opens, transfers and
consumers, retaining Lamport's compute, memory, collective and host
floors. The [tests](../../tests/python/test_split_rows.py) sweep the
event intervals independently. These timings are budgets. The
silicon file labels 27 inputs as estimates, eight as paper values
and one as a vendor value. All four published ranges use their
midpoints. The machine itself has confidence `assumed`.

### Row commands, queues and refresh

One data path supplies 128 B/ns per port. At startup, each cold
restart and each transition to a new 16-pair group, allow the full
100 ns from the stock path to open the row group. Do not overlap
an opening with the preceding burst. A steady train takes
`16 × 32 + 100 = 612` ns per 1 MiB across the ports, or
1,713.36 GB/s. Cap the engine at **1,600 GB/s**, 25/32 of the
2,048 GB/s raw rate. The trace charges each opening, including
partial groups, and stalls for the actual downstream queue.
Simultaneous activation current and a 100 ns full turnaround need
validation on memory hardware.

Use 24 groups of 16 single-port SRAM banks of 4 KiB each. Stripe k
occupies group k modulo 24. Before starting a write or a cold open
the producer waits for the last reader of stripe k−24 and two ns
of credit delay. Hold every stripe in a packet until consumption
of its last page. The consumer waits two ns after the last burst
then allows 5 ns SRAM and 11 ns steering and delivery. Pipeline
back-to-back packets. Writer stalls total **1,068,520 ns** across
80 layers. They overlap useful work and are already in the trace.

The busiest bank supplies 4 KiB in 32 ns, or 64 B per 2 GHz cycle.
For example, gang eight single-port 64-bit slices of 64 rows each.
This is a speed and density requirement. The area input is a
[high-density SRAM macro](https://www-vlsi.es.kit.ac.jp/thesis/doctor/pdf/yokoyama.pdf#page=111).
For comparison [Clinton et al., ISSCC 2018](https://doi.org/10.1109/ISSCC.2018.8310253)
report 4.4 GHz on a high-current macro at 1.115 V and −40 °C.
Those conditions provide no guarantee at this density or temperature.

The two reductions follow output and down. At each barrier stop
the DRAM stream, keep any unread suffix and refresh 37 groups
across all ports at 100 ns each. After the first 3,700 ns a cold
restart is possible during the reduction. The second reduction
ends the layer. Repeat 11,840 visits over 320 barriers in two
steps. Visit all `4 × 2 × 1454 = 11632` plane, row and group
combinations including spares and repeat the first 208. Two steps
take 19.68 ms. Even a step of additional delay fits the
[32 ms target, p. 8](https://assets.eyeknowhow.de/media/downloads/2023/12/20/NewFeatures_in_LPDDR5_20231224.pdf#page=8).
This needs custom refresh. The controller must refresh independently
during idle, prefill, thermal excursions or long stalls.

One sequencer broadcasts to all ports, with local endpoint counters.
A reader slot starts a packet with its active mask. A writer slot
has separate enables for row command and burst. Across 32 starting
phases, `control()` counts 2,131 reader and 2,317–2,318 writer
starts in 1 ns bins, including the first refresh. Between 25 and
43 bins need both slots. No bin needs two openings, two burst starts
or two reader starts. During the second refresh the reader is idle.
The head requires 2,304 reader and 2,134 writer slots before gathers.

### Local storage and traffic

With a 5% reserve, 4.5 MiB gives 1,094 usable pages. Always reserve
384 for the FIFO, 128 for the residual, 32 for two 64 KiB peer
chunks and 32 for metadata. Recycle other space by phase.

| Phase | Additional pages at peak | Total |
| --- | --- | ---: |
| Dense | 128 normalized inputs, 128 partials, 56 gated intermediate, 56 FP32 tiles | 944 |
| Attention | 16 Q, 128 inputs, 32 numerator, 4 stats, 16 QK, 8 P, 16 PV, 2 fresh KV, 16 output | 814 |
| Vocabulary | 128 inputs, 56 FP32 tiles, 8 × 14 pages of logits | 872 |

The two FP32 tiles alternate between drain and postprocessing.
Allowance for Q, P and final activations includes space to expand
to two bytes where needed. The two table-scale grids and the final
norm use 80,896 B in metadata. Consume each gathered head wave
before recycling its space. Allow control state in the remaining
150 pages or more.

Charge 2,048 B/ns incoming, 4,096 B/ns FIFO reads and 4,096 B/ns
local, for 10,240 GB/s in all. Dense products need up to
14 × 128 B/ns of weights and one left stream broadcast at up to
128 B/ns including conversion. The peak drain writes 3,584 B/ns
with all 64 converters active in 14 panels, leaving room
for the input stream. Stop previous tile conversion before the
next drain. Even a 1,024-wide product has 512 ns of issue time.
This gives room to move 172,032 B for a 14-panel FP32-to-BF16
tile at 1,344 B/ns over 128 ns.

In attention, at most four pages per FIFO port are live in the
same read, in distinct groups. Lay out the two halves per path
in successive 16-page stripes. Each page provides 64 B/ns for
64 ns, packed as 128 B/ns for one half of the interval and
zero for the other half. Supply one page in each half to each
path from different FIFO groups. The maximum
read is 64 pages in 64 ns. The local budget below allows
concurrent stage activity.

| Local path | B/ns |
| --- | ---: |
| QK and PV drains, four panels each × 64 FP32 | 2,048 |
| QK to vector unit | 256 |
| P writes | 64 |
| PV to merge | 256 |
| Numerator read and write | 512 |
| Statistics | 128 |
| Q and P to paths | 256 |
| Current position K and V | 256 |
| **Total / available** | **3,776 / 4,096** |

QK and PV each transfer 32 KiB to the next stage in 128 ns.
P writes take the same time for 8 KiB. For each fresh position
supply just the nonzero operand bytes and generate the masked
padding locally. Q and P each need only 64 B per half-ns edge
by broadcasting each set of eight rows to its two paths. These
are rate and capacity checks. A banked local SRAM implementation
must handle the indicated concurrent transfers.

### Dense products

Store weights in wave, 64-wide reduction step and panel order.
Every active panel takes one 64 × 64 FP8 page per step, or
32 ns at 2 GHz. Carry the partial sum through every step in
the [dot lanes](dot/README.md#issue-and-drain). Supply zero slots
when pages arrive late. All other products advance every clock
within the step. Insert 117 ns beyond the last input of each wave
for alignment, drain, conversion and steering. The engine retains
0.7 decode and 0.6 attention efficiency as separate floors.

| Matrix | Local K × N | Active panel counts |
| --- | --- | --- |
| QKV | 8,192 × 1,280 | 10, 10 |
| Output | 1,024 × 8,192 | eight waves of 13 and two of 12 |
| Gate and up | 8,192 × 7,168 | eight waves of 14, adjacent gate/up pairs |
| Down | 3,584 × 8,192 | eight waves of 13 and two of 12 |
| Output table | 8,192 × 16,064 | seventeen waves of 14 and one of 13 |

After QKV and gate/up allow 180 ns for the last tile. For example
20,480 QKV values at four operations per value take 57 ns at
1,440 GOP/s. Five operations for each of 14,336 gated pairs take
50 ns. After output and down allow 140 ns. A 13-panel tile moving
six bytes per FP32-to-BF16 conversion needs 1,142 B/ns in 140 ns.
The previous tile drains while its successor runs.

Move the first metadata stripe in 64 ns. Allow 440 ns before QKV
and again before gate/up. Fold the residual and squared-sum
reduction into the preceding exchange, including the input exchange
at the start. At 230.4 B/ns, five operations per BF16 value take
576 GOP/s. Use the 96 ns of drain for the last row and inverse RMS.
Two multiplies per hidden value take 365 ns at 1,440 GOP/s.
Moving 512 KiB in and out plus the 16 KiB weight broadcast takes
260 ns. Charge 1,024 ns separately for final normalization.

The residual reductions run in BF16 with FP32 statistics.
Round scaled, finite FP8 inputs to nearest with ties to even,
saturating at finite endpoints. Use fixed power-of-two scales
between 2⁻³² and 2³² following the format work in
[#454](https://github.com/inferphysics/lamport/pull/454).
For each operand of a dense product use one scale per row on
the left and one per 64 outputs on the right. Keep the scales
fixed over K. Quantize concatenated heads to a common row scale
before the output projection. Fold the combined exponent into
the output conversion. This needs hardware casts and exponent
adjustment, including subnormals. There is no general multiply
for every fetched weight. A [published FP8 Llama variant](https://huggingface.co/amd/Llama-3.1-70B-Instruct-FP8-KV)
illustrates FP8 KV use. This study requires its own quantization
and does not evaluate that checkpoint.

### Attention including the current position

Use four round-robin groups of eight requests. Each request has
eight query heads and one KV head here. For each of 32 windows
of 128 cached positions run four packets, then four last packets
with one live position and 127 masked entries from local storage.
At tick i run QK for i, transform scores for i−1, multiply by V
for i−2 and merge for i−3. Wait for any missing pages before
advancing. Four ticks later the merge for that group is complete.
Store pages in consumption order, K0, K1, K2, V0, K3, V1,
through K127, V125, V126 and V127.

* **Products.** Allocate four panels each to QK and PV, each
  split into four paths of eight rows and 64 columns. Two paths
  per request cover 128 outputs. One 128 × 64 FP8 operand takes
  two 4 KiB pages. Use transposed K and row-major V. Each path
  issues 64 B on each of 128 clocks. Steering, fill, drain and
  conversion take the total to at most 169 ns. Each tick
  processes at most 32 K pages and 32 V pages.
* **Scores.** For 8,192 scores, allow eight FP16-equivalent
  operations each for scaling, masking, maximum, centering,
  exponential, quantization and reduction. One 480 GOP/s unit
  takes 137 ns plus 48 ns of depth. The budget assumes pipelined
  casts, reductions and exponentials. Interleave probability
  tile (r,c) by `(r + c) % 128`. This gives 128 distinct banks
  per row and 64 distinct banks per column. Alternate two tiles.
* **Merge.** Maintain the running maximum. For a larger maximum,
  multiply both previous numerator and denominator by
  `exp(old_max − new_max)` before adding this packet's weighted
  values and mass. Scale weights after exponentiation in [0,1]
  by 256 and round to finite E4M3. Use the same rounded values
  for mass and the PV product. Per request, K and V each use
  a fixed scale across all windows. Merge 8,192 numerator elements
  at two FP32 operations each. At 240 GOP/s the second vector
  unit takes 69 ns plus 39 ns of depth. Allow 128 ns of streaming
  data plus this depth. Use the third vector unit for scalar
  corrections, statistic updates and reciprocals.
* **Drain.** Count 135 ticks of 200 ns before stalls. The last
  includes the final merge. Divide by multiplying by reciprocals
  and convert 32,768 outputs, allowing 48 ns at six bytes per
  value plus 144 ns including vector time and pipeline depth.

[attention.py](dot/attention.py) compares a 4,097-position
synthetic example with direct double precision attention. It
uses the exact integer dot, binary32 conversion and merge,
half-precision exponential inputs and outputs, and the FP8
probabilities above. It fills invalid keys and values with
large data to make mask errors visible. With seed 885 and
NumPy 2.4.6, unit normal inputs and Q, K, V scales of 2⁻⁶,
the RMS difference is 0.0013675 and the largest absolute
difference 0.0056694. Constant values are preserved within
6 × 10⁻⁸. A dominant final token gives its expected value
exactly. This checks the recurrence on a small example.
It does not measure accuracy across layers, calibration on
real weights, or throughput of a physical vector unit.

## Interconnect and timing

Place two rows of four stacks on one organic substrate. At a 1 mm
gap the inner rectangle is 26.136 × 12.568 mm. Put the peer links
on opposite sides and the host link on an outer edge, rotating the
second row by 180°. Connect adjacent stacks along each row. Turn
round outside the two ends to close the ring. For instance, a 4 mm
outward detour and 6.784 mm between centers need about 14.8 mm
before escape and length matching. Keep each route under 50 mm.
The charged substrate area is 1,070.5 mm². A 38 × 28 mm envelope
would allow those detours.

Use the simultaneous bidirectional Turbo proposal from the
[ODSA BoW presentation, slides 3–6, 12 and 15](https://146a55aca6f00848c565-a7635525d40ac1c70300198708936b4e.ssl.cf1.rackcdn.com/images/19c496c4b550cc30f4bed90fe2f7163ecd8dae0e.pdf),
following #460. One slice sends 16 wires at 16 Gb/s each way.
Allow 90% payload. Four slices give 115.2 GB/s **per neighbor and
direction**. With two neighbors the aggregate send rate is 230.4
GB/s, with equal receive rate. A ninth slice carries the 12 GB/s
host connection. None of the stored weights or KV uses that link
during the step.

At 130 µm pitch fit 44 × 44 positions inside the rim. Give every
slice 9 × 3 positions for 16 data, two clock, one mode and eight
power and return pads. Include a 4 × 3 block for each of three
sets of four auxiliary signals and their supply and return. Each
peer link uses 40 columns, the host uses 13. **279 positions,
183 signals**. The placement check excludes overlap. Area is
charged at 0.02 mm² per signal and energy at 0.7 pJ per raw bit,
including host headroom. This needs the proposed physical layer.
Unidirectional slices, error correction, longer traces or a stricter
power grid would require new checks.

The 100 ns hop is an explicit target for a direct link with fixed
routing and streaming reduction. Slide 6 gives a PHY target of
less than 30 divided by Gbaud. As a separate reference the
[BoW PHY specification, p. 6](https://www.opencompute.org/documents/bunch-of-wires-phy-specification-pdf/#page=6)
targets under 5 ns between logic interfaces without FEC. Neither
value measures a complete reduction hop. Allocate 5 ns to the
link, 32 ns for two local steering pipelines, 32 ns for the
reduction and retiming path and 31 ns of control slack. There is
no per-chunk host dispatch. The 200 ns value from the stock machine
is examined below.

### Two streams

Split a 524,288 B BF16 partial into eight chunks. Send half of
each chunk clockwise, the other half counterclockwise. For
direction h equal to +1 or −1, rank i sends chunk `(i − h × t) % 8`
to `(i + h) % 8` at round t. Reduce for rounds 0 through 6, then
gather for rounds 7 through 13. The test tracks each contributing
rank by a bit and rejects duplicates. Per exchange allow

~~~text
14 × (100 + ceil(32768 / 115.2)) + 96 = 5,486 ns
~~~

The two 64 KiB chunks in SRAM alternate. Apply RMS statistics only
to completed values, including the local completed chunk.
Use the remaining vector capacity for the incoming partial sums.
No partial value needs to wait for all 524,288 bytes to arrive.

### From the engine to the trace

Retain the larger of the engine's compute/read floor and each
layer's scheduled body. Separately retain the larger collective
time. Insert the first exchange in the trace to constrain refresh
and dependencies and subtract it once from the body. The second
exchange follows down. Keep the engine's 660 µs CPU charge and
all 80 × 5 µs layer overhead.

| Time added to 9,471.101 µs from Lamport | µs per step |
| --- | ---: |
| Body of 96,436 ns against 93,065.58 ns × 80 | 269.634 |
| Two 5,486 ns reductions against 10,764.44 ns × 80 | 16.604 |
| Append two stripes × (100 + 32 + 32) ns × 80 | 26.240 |
| Input lookup, exchange, table metadata and final norm | 11.510 |
| Vocabulary gathers | 46.159 |
| **Total added** | **370.147** |

For each embedding lookup two adjacent 4 KiB pages occupy one
stripe because the first table entry is aligned and 16 is even.
Serialize 32 random pairs at 148 ns each. Exchange inputs in
5,486 ns, read two metadata stripes at 132 ns each and allow
1,024 ns for the final norm. The first tail write can fill the
remaining page with zeros. A separate case reads the previous
contents first.

The head runs for 81,666 ns with cold restarts between waves.
Retain the larger engine floor of 104,698.78 ns for 16,032 real
outputs. After each wave stop both producer and consumer of
weights, preserving any unread suffix, and gather over seven
rounds with half the data on each ring. For n panels charge
`7 × (100 + ceil(4096 n / 230.4)) + 128` ns including cast and
drain. The largest wave collects 458,752 B including the local
share. Consume and recycle that space. There are 8,224,768 B of
BF16 logits across all waves including padding. For example, a
streaming maximum requires 115.2 comparisons/ns at full receive
rate with the local share available during casting. Sampling
on the host and off-card logit transfer are outside this workload.

### Timing limits

Recompute the engine floor when bandwidth, clock, panel count,
link or device capacity changes. The default engine retains its
1,600 GB/s limit. The integer trace can stall on a slower physical
burst even while the engine sees the same bandwidth.

| Change | Engine ms | Schedule ms |
| --- | ---: | ---: |
| Selected | 9.471101 | **9.841248** |
| 13 panels | 10.051866 | 10.525129 |
| 15 panels | 9.053153 | 9.630549 |
| Three slices per neighbor | 9.683486 | 10.065794 |
| 80 ns hop | 9.426301 | 9.793648 |
| 200 ns hop | 9.695101 | 10.079248 |
| 200 ns hop, 15 panels | 9.277153 | 9.867849 |
| 200 ns hop, 16 panels | 9.271045 | 9.779859 |
| 14 FIFO groups | 9.471101 | 9.868568 |
| 120 ns row opening and refresh | 9.471101 | 9.930648 |
| Refresh outside the exchanges | 9.471101 | 10.433248 |
| Read, modify, write the append | 9.471101 | 9.862368 |
| 208 ns ticks | 9.471101 | 9.927648 |
| Ten operations per score | 9.471101 | 10.046448 |
| 95% issue within a dense step | 9.471101 | 10.161248 |
| 36 ns bursts | 9.471101 | 10.115024 |
| 40 ns bursts | 9.967579 | 10.512220 |
| 1.90 GHz | 9.868466 | 10.173958 |

The schedule has **159 µs** of margin rounded to the nearest µs.
A dense step at 1.98 GHz already rounds from 32 to 33 ns and
gives 10.004705 ms in this integer model. A change of that size
could require another panel. At the stock 200 ns hop, a 15th
panel brings the trace under 10 ms. In the grid the extra panel
costs $4.26. For a separate layout sensitivity, even applying 15/14
to **all** alignment area, rounding the side to 5.839 mm and
updating the grouped test to $0.48 gives $233.18. Power and
routing for that different layout remain to be checked.

## Reproduce

I ran the sizing and replay on a Ryzen 7 7800X3D under Ubuntu on WSL2,
Python 3.11.16, Rust 1.101.0, a release build of Lamport 0.5.0 on
[e6535a1](https://github.com/inferphysics/lamport/tree/e6535a18967ae875fec657625ce18e4135c2bd97)
with this study. This is a CPU simulation. No weights, GPU
driver or external inference server are needed.

~~~sh
uv sync --locked --python 3.11 --no-install-project
uv sync --python 3.11 --frozen --no-build-isolation-package lamport
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/split_rows/machine.yaml --prices silicon/n7-split-rows.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute fp8 --mode engine --jobs 1 --vary level.card.devices=1,2,4,8 \
  --vary peak.fp8=81.92e12,90.112e12,98.304e12,106.496e12,114.688e12,122.88e12,131.072e12,139.264e12 \
  -o experiments/split_rows/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/split_rows/sizing.json silicon/n7-split-rows.yaml
uv run --no-sync python experiments/split_rows/replay.py
uv run --no-sync python experiments/split_rows/dot/attention.py
uv run --no-sync pytest -q tests/python/test_split_rows.py
~~~

The sizer evaluated 11 of 32 points. `test_full_grid` covers them
all, including exclusions. The engine prunes the one-device case.
Two and four devices cannot store the workload locally. At eight
devices 10–13 panels miss and 14–16 pass. The 17th breaches the
117.73 W cap. Lamport charges $228.54, $232.80 and $237.91 for
the three passing points at a fixed test price. This study lays
out and schedules the 14-panel point. The memory test study has
[separate reproduction steps](screen/README.md#reproduce), as
does the [arithmetic study](dot/README.md#reproduction).

For cost and timing controls, from the repository root with
the same environment, run

~~~sh
uv run --no-sync python - <<'PY'
from experiments.split_rows.replay import (
    Config, MACHINE, card, footprint, grouped_fee, machine, matrix,
    replay, simulated, temperature,
)
for row in matrix():
    print(row)
for s, n, d, w in [(5.784, 8, 4, 8), (8.124, 4, 4, 32), (6.672, 8, 3, 8)]:
    print([card(s, n, d, test=grouped_fee(s, d, width=w), **k)
           for k in [dict(edge=5), dict(street=.2), dict(bond=.94),
                     dict(wafer=7000), dict(independent=True)]])
for options in [dict(density=16 * 1.30 / 37.47), dict(pitch=4), dict(fraction=1)]:
    s = footprint(**options) / 1000
    print(s, card(s, test=grouped_fee(s)))
m = machine.load(MACHINE).data
c = Config(clock=1.98)
print(replay(simulated(m, c), c))
for w in (107.686464, 112.248384):
    print([temperature(w, cooler=r, inlet=i) for r, i in [(7.1,25),(10.8,25),(10.8,17)]])
PY
~~~

Use the pinned earlier TP8 and TP4 revisions in the first table
for their machine files, silicon, search axes and job counts.
Both use `--compute bf16`. On the common engine I reproduced
the TP4 sizing JSON from its two YAML inputs. No change to the
planner or scorer is needed.

Thanks to #144, #162, #176, #178, #215, #216, #344, #377, #394 and
#414 for the cost and architecture work, #421, #437 and #448 for
density, wiring and packing, #440 for finite queues, #442 for
comparing card layouts and #454 for pipelined attention, conversion
and accumulator accounting. The opposite ring streams, BoW reference,
3 mm edge source, full test program and test workload follow #460.
The [previous TP2 study](https://github.com/strongkeep-debug/lamport/tree/bcd6634a2122639e9751c9366c0cac8aa34d1e55/experiments/split_rows)
has the earlier split-row and seal comparisons.
