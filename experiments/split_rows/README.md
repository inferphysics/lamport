# One KV head per stack

[Wafer process](PROCESS.md) · [Machine](machine.yaml) · [Prices](../../silicon/etched-rows.yaml) · [Search](sizing.json) · [Replay](replay.py) · [Tests](../../tests/python/test_split_rows.py) · [Memory test](screen/README.md) · [Arithmetic and layout](dot/README.md)

**$173.83 per card at 9.471101 ms/token** with a 99.5% bonding yield
proxy. With the previous 95% per bond the same layout costs **$207.83**.
The stock engine selects TP8, DP1, PP1 for Llama-3.1-70B with 32 concurrent
requests, 4,096 cached positions, FP8 weights, KV and compute, and no host
spill. A separate schedule gives **9.878848 ms**, including finite queues,
refresh, the current token, append and vocabulary gathers.

The change from the [$187.34 revision](https://github.com/strongkeep-debug/lamport/tree/a353f4e4c0ac62b3d1f7c0792b6cd9babff364ef/experiments/split_rows)
is how the wafers are priced, trimmed and cut. Credit to @sdwous
in [#474](https://github.com/inferphysics/lamport/pull/474) for
the SF7 comparison and for reconsidering the edge. The same $8,000
logic wafer with their 2.25 mm exclusion and 80 µm street costs
**$178.51**. Here a trim before bonding at 2 mm and aligned
10 µm streets give 1,972 billed sites, up from 1,917. The
[shot map](singulation.py) fits 1,976 including field-edge
metrology. The gain would disappear with roughly $1,032 of extra
processing per wafer set or a 2.72% additional loss of stacks.

| Test, USD per card | This design | #474 |
| --- | ---: | ---: |
| Subtotal before testing | 169.71 | 174.39 |
| Eight ports in rotating groups | 173.83 | 178.51 |
| Four ports at a time | 175.79 | 180.47 |
| Full serial allowance | 187.69 | 192.36 |

The [process study](PROCESS.md) covers the sources, limits,
sensitivity to different logic area and package accounting, and
the alternatives at 95% bond yield. No test coverage was removed.

I kept [the FP8 panels](dot/README.md) and sixteen 1 Gb/s ports per
stack. The previous revision reduced the port pitch, paired the vertical signal contacts
and scheduled the work on two vector groups. The
[contact map](bonds.py) checks which opens the pairs can tolerate.
That redundancy earns **no** extra yield credit.

## N7 reference comparisons

The following tables compare the earlier revisions on common
N7 pricing with 3 mm exclusion and 80 µm streets. This isolates
changes to the layout and yield. The memory and logic sensitivity
tables below also use this reference. In these tables “this card”
denotes the 5.732 mm layout. See [SF7 prices](PROCESS.md) for the
current process and [reproduction steps](#reproduce) for both.

The largest change in the N7 comparison comes from a different
source for bonding.
The table below applies each source to all three designs. At the same
95% and the same eight-port test rule, geometry saves **$0.36** against
[#460](https://github.com/inferphysics/lamport/pull/460). The difference
grows to **$1.12** with the selected test programs. Moving this design
from 95% to 99.5% accounts for another **$36.75**. The latter depends
on transferring a process result to a hypothetical stack.

These are estimates from the [challenge cost model](../../docs/design/silicon-cost.md).
They include recurring logic, memory, bonding, test and packaging. They
exclude the board, cooler, power supply, masks, development, software and
margin. The projected DRAM density, full-chip routing, sustained clock
and cooling all pose risks. No part of this card has been fabricated.

### What changes the cost

Eight equal stacks sit side by side. Each logic die has four DRAM
planes above it. Each device owns one KV head and eight query heads.
A two-way ring exchanges BF16 partial results. The cached keys and
values stay local. All three layouts use FP8 compute and storage,
14 panels per stack and the same engine point. Calibrated scales are
required. I have no model-quality result for these arithmetic choices.

| Layout | Side mm | Sites | Good fraction at 99.5% | Ports × Gb/s per pin | Test USD per stack |
| --- | ---: | ---: | ---: | ---: | ---: |
| This entry | 5.732 | 1,897 | 0.89476 | 16 × 1 | 0.46 |
| [#460](https://github.com/Neutize/lamport/tree/130bba1798b6a07afd438cc5c6824186155d5702/experiments/parallel_ring) | 5.736 | 1,894 | 0.89469 | 8 × 2 | 0.53 |
| [Prior #455](https://github.com/strongkeep-debug/lamport/tree/a44a3d53fa25b9ec4738a0eceaf2b5602c0e0bc0/experiments/split_rows) | 5.784 | 1,862 | 0.89386 | 16 × 1 | 0.47 |

### Yield comparison

[XMC's M-stacking description](https://www.xmcwh.com/en/site/3D-IC-platform)
gives 99.5% for bumpless copper-to-copper multi-wafer bonding. Use
this single figure as an optimistic **estimate per interface**. It is a
bonding result, distinct from die yield and substrate attach. It gives
`0.995⁴ = 0.9801495` for the four bonds. I chose a process-specific
figure because the layout needs multiple wafer bonds and fine-pitch
copper interconnects. [XMC describes three wafers](https://www.xmcwh.com/en/site/details/124)
and [distinguishes process development from volume production](https://www.xmcwh.com/en/site/details/63?details=3).
The source gives no matching pitch, area, denominator, defect map or
five-wafer data for this design. A [review, Fig. 18c](https://ieeexplore.ieee.org/document/10735198)
describes the platform result as an upper value. Do not read it as a
guaranteed per-site production yield.

As another reference [Shiina et al.](https://doi.org/10.23919/ICEP-HBS69241.2026.11550533)
report [10 million connections at 0.8 µm](https://eurekamag.com/research/108/301/108301678.php).
Half the wafers reached 100% and the others exceeded 94%. The 94%
and 97% scenarios below are stress cases, the latter the lower bound
on an equally weighted mean of those wafer results. The 95% row
uses the [AccelStack WoW parameter](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
used in the two comparison entries. These are separate studies with
different test vehicles.

| Common yield per bond | This card | #460 | Prior #455 | This card full serial | #460 full | Prior #455 full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 94% | 233.50 | 234.66 | 238.13 | 250.89 | 251.27 | 255.77 |
| 95% | 224.09 | 225.21 | 228.54 | 240.77 | 241.13 | 245.45 |
| 97% | 206.71 | 207.73 | 210.81 | 222.05 | 222.39 | 226.37 |
| 99.5% | 187.34 | 188.27 | 191.06 | 201.20 | 201.51 | 205.11 |

Each row reprices all three cards at the named yield in USD. First
use the respective test programs, then a serial program on each
design. The original submitted prices for #460 and prior #455 appear
in the 95% row. For example the nominal cost here consists of $176.59 in
wafers and bonds, $4.11 for test after yield and $6.64 for packaging.

| Policy at 99.5% per bond, USD per card | This card | #460 | Prior #455 |
| --- | ---: | ---: | ---: |
| Before test | 183.23 | 183.53 | 186.85 |
| All ports at once | 186.36 | 187.65 | 189.99 |
| Selected port counts | 187.34 | 188.27 | 191.06 |
| Eight ports at once | 187.34 | 187.65 | 191.06 |
| Four ports at once | 189.31 | 189.61 | 193.03 |
| Short serial | 193.33 | 193.64 | 197.15 |
| Full serial | 201.20 | 201.51 | 205.11 |
| Two full serial budgets | 219.17 | 219.48 | 223.37 |
| Fixed $10 per stack | 272.64 | 272.95 | 276.35 |

Before test is a subtotal. The chosen counts are eight, six and
eight active ports respectively. Applying eight to #460 exercises
all its ports together. A serial budget is one way to provide extra
time for measurements. Coverage depends on how that time is used.
A 4 µm increase in side or a modest yield shift could erase the
geometry advantage.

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
one interval       6 × 5.732² / 50 = 3.94269888 s
total intervals    1 + 2 × 4 / 8 + 4 / 100 = 2.04
tester time        8.0431057152 s
USD per second     0.0382 × 321.943 / 218.056 = 0.05639938
USD per stack      round up 0.453626 to 0.46
~~~

The controller simulation checks **16,617,488** commands and 308
full refreshes. At 200 ns per command, the repeated array passes
with an extra address check take 3.549850 s of 3.942699 s.
Walking patterns and wire signatures take 0.131421 s of 0.157708 s.
In this test mode the wires transfer on one edge of a 500 MHz
clock. Faster failures can escape. The 3.943 s allowance for
logic, external links and associated overhead remains unmeasured.

Why pay $0.98 more per card than the 16-port estimate? Varying the
groups gives each pair of ports at least one scan in which one is
active while the other is idle. With 16 together there would be
none. Even a fixed pair of eight-port groups misses **2,688 of
5,760** injected faults under one particular idle-neighbor model.
The rotating version detects all 5,760. The study also tests
consistent address exchanges that it cannot detect. At four
active ports per scan the model charges $0.68 per stack and
**$175.79** per card ($189.31 with N7 pricing). Use that as a power-constrained sensitivity.

### Serial controls

Charge nine intervals for the full program, one for logic and
one for each memory die and bond. Each bond interval includes
a repeated array pass. This gives 35.48428992 seconds, rounded
up to **$2.01** per stack. The traffic check `probe_budget()`
uses raw 4 KiB pages including spares. Ten accesses on each of
two backgrounds give 14,868,480 accesses per plane for one pass
over the 16 ports in series. A cold 100 ns opening and 64 ns
data transfer per access plus a sweep of 11,616 groups every
15 ms or less of access time gives 2.627772 s. Add 11.910 ms for
a separate walking-one and walking-zero check of each interface.

The short serial program keeps one pass per die and reserves 1%
of one interval per interface, using the ratio in
[Taouil et al., Impact of mid-bond testing](https://research.tudelft.nl/en/publications/impact-of-mid-bond-testing-in-3d-stacked-ics/)
([interconnect example](https://www.academia.edu/47936104/Impact_of_mid_bond_testing_in_3D_stacked_ICs)).
It leaves 39.427 ms for the walking check but omits the repeat.
The price is $1.13 per stack or **$179.82** per card ($193.33 with N7 pricing).

The **$13.86** difference between grouped and full serial programs
buys time for measurements. At-speed, analog, retention and
process-corner coverage remain unproven. A single open can be masked
by the second conductor under either program.
At a hypothetical $500 incremental loss per failed card the
saving would be exhausted by 2.77 percentage points more failures.
Only device data could say where actual failure rates lie. Another
whole serial program could cover extra voltages, patterns or
temperatures. Repeating identical tests need not improve coverage.

The [flat-fee control](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026)
applies the midpoint of a $5–15 tested-chiplet range to each stack.
At this yield each dollar per stack adds $8.94 per card. All three
cards have eight stacks, so even a large fixed test fee makes little
difference to their relative position. A four-stack design could
fare better under such pricing.

## N7 wafer and area accounting

Use [Chiplet Actuary, Fig. 2](https://arxiv.org/pdf/2203.12268#page=2)
for N7 defects and clustering. Use the
[Silicon Analysts N7 interval](https://siliconanalysts.com/guide/semiconductor-costs)
of $8,100–10,900 at its midpoint. For DRAM use the 10 nm proxy in
[AccelStack's parameter file](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
The 0.975 DRAM factor comes from its nearest entry with that field,
16 nm. Use the WoW entry for the bonding charge, XMC for the
nominal bond yield and OS for substrate attach. A vendor quote
could change any of these figures.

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
             × 0.995^d × 0.99
wafer cost = (9500 + d × (5992 + 1000)) / sites
card       = devices × ((wafer cost + test) / good + 0.025253 A)
~~~

The substrate term includes four times the die area at $0.005/mm²
and C4 at $0.005/mm² of die, divided by 0.99 and rounded up.
`sites_in_disk()` counts whole pitch squares by their outer corners
on a 147 mm radius disk. Center a site or a street crossing to get
1,901 or 1,908. Bill 1,897. A 4 × 5 field takes 23.248 × 29.06 mm
within the [26 × 33 mm limit](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
The count permits partial shots. Notch and alignment mark losses
could consume this margin. The Lamport breakdown is $40.10 logic,
$140.61 memory including bonding and test, and $6.64 package per
card. Use the matched sites and combined yield above to reproduce
the total. The simpler die-only count in the breakdown is not the
matched site count.

| Vary one common input, USD per card | This card | #460 | Prior #455 |
| --- | ---: | ---: | ---: |
| Selected tests, bond 99.5% | 187.34 | 188.27 | 191.06 |
| Edge exclusion 5 mm | 192.42 | 193.37 | 196.13 |
| Street 200 µm | 194.92 | 195.87 | 198.72 |
| Bond yield 94% | 233.50 | 234.66 | 238.13 |
| DRAM wafer $7,000 | 206.35 | 207.31 | 210.44 |
| Independent DRAM yield per plane | 217.58 | 218.68 | 222.21 |

The engine uses the DRAM yield once per stack, with a separate
bond loss at each step. The last row raises the entire DRAM factor
to the number of planes. Neither treatment models package-level
rework or correlated failure across neighboring stacks.

## Fitting the memory

[ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7) gives
2 KiB rows, 1,280 rows per bank, 32 banks per active logical row
and 1,024 data pins at 0.5 Gb/s per channel. Use 1,452 rows per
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

* **One bank.** `1452 × 2048 × 8 × 0.83 × 10⁶ / (0.59 × 2³⁰)`
  gives 31,168.27 µm². Allocate 177.625 × 175.625 = 31,195.39 µm².
  The layout needs at least 0.58949 Gb/mm². The 0.087% area margin
  is small enough that array rounding could matter.
* **One port.** Two 8 × 4 blocks above and below a 1,421 × 16 µm strip.
  Width `8 × 177.625 = 1421`, height `8 × 175.625 + 16 = 1421`.
  Share 1,024 data signals across all planes. Allocate another
  32 per plane, including 11 row bits, six bank bits, group select,
  clocks and commands.
* **One plane.** Arrange 4 × 4 ports in a 5.684 mm square. Leave
  24 µm per edge, including a seal comparable to the 20 µm example
  in [US20200185337A1](https://www.freepatentsonline.com/y2020/0185337.html).
  The resulting 5.732 mm square holds
  `16 × 64 × 1452 × 2048 = 3,045,064,704` bytes. Four planes give
  12,180,258,816 bytes per stack and 97,442,070,528 per card.

### Two paths per signal

[Arnaud et al.](https://doi.org/10.1557/mrc.2020.77) report a 2 µm
pitch process with 1 µm diameter via-last TSVs in 10 µm silicon for
a three-wafer stack. I am extending the pitch to five wafers. Reserve
the pad strips on both logic and DRAM. Put 710 × 8 sites at 2 µm
pitch on each strip, centered, leaving at least one empty row and
column at each edge. Use the middle 672 sites on each of six rows,
in groups of 14. The repeated pattern is

~~~text
A P B G C P D A G B P C G D
~~~

Each group has three supply and three return sites, and two contacts
14 µm apart for each of signals A–D. There are 48 groups per row.
One boundary per stack has 36,864 signal contacts, 13,824 supply
and 13,824 return. The program [bonds.py](bonds.py) enumerates every
site on that map. Repeat it on each of the four boundaries. At the
nominal DRAM power, even allocation of 9.856 W over the supply
contacts at 1.2 V would require 0.594 mA per contact on the first
boundary. This average leaves local peak current and IR drop open.

Use [parallel paths as described in the background of EP 2433301, p. 2](https://data.epo.org/publication-server/rest/v1.2/publication-dates/20201021/patents/EP2433301NWB1/document.pdf#page=2).
Join each pair locally at every landing plane and at the logic die.
The four 14 µm runs in a group need separate horizontal tracks. For
scale, four tracks at [96 nm pitch](dot/README.md) occupy 384 nm
of a 2 µm row. Contacts, fanout, shielding and routing rules need
a real layout. The clearance strip reserves area but does not prove
that the process supports this routing.

For a net that reaches the top, enumerate two open/closed contacts
at each of four interfaces. Of 256 patterns, links tied on every
plane conduct in 81 cases, versus 31 with ties at the ends only.
A single open per pair on every boundary may alternate sides.
Two opens on one boundary cut the path. These counts carry no
probabilities. Shorts, common failures in the ties and driver faults
can still break the signal. A logic test may also miss an open on
the redundant member.

For the extra path count four more via and pad loads plus five ties.
Use [3 fF for a 1 × 10 µm via, p. 105](https://pure.manchester.ac.uk/ws/portalfiles/portal/83387042/FULL_TEXT.PDF#page=105)
as a size proxy from a via-first model, [0.08 fF per 2 µm pitch pad, p. 4](https://gtcad.gatech.edu/www/papers/tvlsi23-gauthaman.pdf#page=4)
and [0.2 fF/µm](https://pages.hmc.edu/harris/class/hal/lect4.pdf#page=2)
for local ties. These give `4 × (3 + 0.08) + 5 × 14 × 0.2 = 26.32 fF`.
Charge all 18,432 nets once per ns at [HBM1's 1.2 V](https://news.skhynix.com/en/the-story-of-sk-hynixs-hbm-development/).
That adds **0.698588 W** in the fixed budget, with no subtraction
from the baseline I/O power. Even quadrupling this increment gives
114.57 W with the raw DRAM stress below. A transient check is still
needed for edge rate, noise, coupling and a single surviving via.

### Changing the geometry at N7 prices

Search whole-µm square port widths in `footprint()`. Repack the
guarded strip and split the remaining height evenly between eight
rows of banks. Bound bank aspect ratio by two. Recompute tester
time at the new side. Each row below varies this entry alone.
Switching from 2 to 3 µm without changing anything else already
erases its advantage over #460 repriced at the same bond yield.

| Memory change | Side mm | USD per card |
| --- | ---: | ---: |
| 0.58 Gb/mm² | 5.780 | 190.75 |
| 0.57 Gb/mm² | 5.828 | 194.08 |
| 86% retained area | 5.832 | 194.40 |
| 0.55511 Gb/mm² | 5.908 | 199.88 |
| 590 million bits per mm² | 5.936 | 201.87 |
| Keep 100% of the reference die | 6.284 | 228.33 |
| Twice as many bond groups | 5.756 | 188.99 |
| 3 µm pitch | 5.764 | 189.51 |
| 4 µm pitch | 5.812 | 192.99 |
| 6 µm pitch | 5.932 | 201.63 |
| 50 µm rim | 5.784 | 191.06 |

The 0.55511 control comes from
[16 Gb in 37.47 mm²](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report)
times [1.30](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1).
That transfers a bits-per-wafer projection to density. All three
four-plane entries use 0.59. A shortfall could affect all three.

Hold capacity, logic and port count fixed. Even with zero area
for pads on DRAM, each of d planes needs
`12180258816 × 8 × 0.83 / (0.59 × 2³⁰ × d)` mm² of banks.
Take the larger of this and 31.88688461824 mm² active logic,
take the square root and add 0.048 mm of rim. With the grouped
fee and d wafer and bonding charges the price floors for two,
three, four and five planes are **$250.45, $205.66, $184.94 and
$218.84** under this formula. Memory sets the four-plane bound.
A fifth also goes past the selected limit. Different storage or
logic requirements change this comparison.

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
2,973,696 addresses including reserves.

Lamport puts **11,504,713,728 B** per stack in DRAM. Per layer the
engine counts 26,112 pages of weights, 8,192 of K and V and four
of norms. Each untied table adds 32,064 pages. Use a larger ledger
for physical storage.

| Allocation on one stack | 4 KiB pages |
| --- | ---: |
| 80 × 2,145 stripes × 16 | 2,745,600 |
| Two tables × 2,008 stripes × 16 | 64,256 |
| Table metadata, two stripes | 32 |
| 80 extra positions per request | 12,800 |
| **Total** | **2,822,688** |
| Usable after 5% reserve, rounded down | 2,825,011 |
| Remaining usable | 2,323 |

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
At position 4,096 each such page starts empty. The 80-position
reserve establishes room to append. Timing is for the specified
context only. Repair must work within the spare physical rows.

## Logic and power

| Per stack | mm² | Derivation |
| --- | ---: | --- |
| 14 FP8 panels | 10.095194 | [Routed blocks](dot/README.md) including drain, selectors and conversion |
| Operand delays | 0.435021 | 596,736 × 0.2916 µm² at 40% |
| 16 controllers and interfaces | 5.250 | 5.00 + 0.25 |
| One sequencer and two vector groups | 6.170 | 3.67 + 2 × 1.25 |
| Pad strips on logic | 0.363776 | 16 × 1.421 × 0.016 |
| Non-core allowance | 4.570 | 800 / 16 − 45.43 |
| 4.5 MiB SRAM | 1.292894 | 4.718592 × 0.274 |
| Link slices and auxiliary pads | 3.660 | 183 × 0.02 |
| [Memory test](screen/README.md#hardware-boundary) | 0.050 | Controller plus 16 worst lanes at 40% |
| **Active logic / available** | **31.886885 / 32.307856** | 5.684² active |
| Rim | 0.547968 | 5.732² − 5.684² |
| **Logic / bonded footprint** | **32.434853 / 32.855824** | 5.732² site |

[ATLAS, Tables 3 and 4](https://arxiv.org/pdf/2604.08044#page=10)
supplies the 1 GHz sequencer, two copies of its 480 GFLOP/s FP16
vector unit and the 16-channel control budget. Use its die area less
16 cores divided by 16 for the non-core share. We have no mesh across
16 compute cores inside a stack. Fit local distribution, clocking,
common DRAM functions and power delivery within that allowance
and the component budgets. A four by four grid of
1,133.568 × 636.12 µm panels fits by outline. Populate 14 sites,
each in the upper 702.5 µm of a port, above the pad strip.
There is only **0.42097 mm²** left after adding the other functions.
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

| Logic change | Side mm | N7 USD per card |
| --- | ---: | ---: |
| Extra 0.25 mm² | 5.732 | 187.34 |
| 10% more panel area | 5.784 | 191.06 |
| Twice the SRAM area | 5.809 | 192.77 |
| 5% more active area overall | 5.835 | 194.71 |
| A second sequencer | 6.011 | 207.42 |
| Two 5 mm² controllers instead of 5.25 mm² | 6.101 | 214.17 |
| Two controllers and 10% more panel area | 6.184 | 220.55 |

### Peak estimate and cooling

Use the largest of the three [switching estimates](dot/README.md#switching-power).
A 16-bit feed costs 0.159937 mW in that run. Apply this at full
rate to 596,736 alignment stages and half rate to 262,144 interface
registers. This charges another 7.2752 W even when idle. Allow
6.97 W more from [TPUv4i Table 1](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
and ATLAS. The idle density of 55 W divided by 400 mm² is a lower
bound on the reference value. Scale to this site and add 0.73 W
for control, twice 0.38 W for vectors and twice 0.48 W for
fabric. These categories can overlap. Include the extra 0.698588 W for
[paired contacts](#two-paths-per-signal). Round up to 14.95 W fixed.

| Per stack | W | Calculation |
| --- | ---: | --- |
| Fixed including input delays | 14.950 | As above |
| Matrix and conversion | 61.932 | 114.688 TFLOP/s × 0.54 pJ/FLOP |
| SRAM | 17.940 | 10.24 TB/s × 8 × 0.219 pJ/bit |
| DRAM | 9.856 | 1.6 TB/s × 8 × 0.77 pJ/bit |
| Peer and host links | 3.238 | 0.2424 TB/s × 8 × 1.67 pJ/bit |
| **Total** | **107.916** | **863.33 W per card** before board losses |

The full rate estimate is about 328 W/cm² of footprint. For
comparison, replacing only matrix energy with the TT or SS
estimates gives 93.72 W or 83.58 W. Driving the memory pins
at their raw rate and charging the top of the DRAM interval
(2.048 TB/s at 0.88 pJ/bit) gives **112.478 W**. These sensitivity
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
at 130 W/(m K), retaining the previous 300 µm path as a thermal allowance
even though the 2 µm via process would require thinning. Reserve 10 K
for hot spots. With a 25 °C inlet and the
[85 °C limit](https://arxiv.org/pdf/2604.08044#page=9), the
ceiling is `50 × 32.855824 / (7.1 + 4 × 1.2 + 300 / 130)` W,
floored to 115.62. Use `temperature()` for the following cases.

| Cooling area resistance, inlet | Nominal °C | Raw DRAM stress °C |
| --- | ---: | ---: |
| 7.1 mm² K/W, 25 °C | 81.67 | 83.64 |
| [10.8 mm² K/W](https://doi.org/10.1109/ITherm55375.2024.10709474), 25 °C | 93.82 | 96.31 |
| 10.8 mm² K/W, 16 °C | 84.82 | 87.31 |

The nominal 25 °C case permits at most **8.12 mm² K/W** from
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
back-to-back packets. Writer stalls total **1,106,120 ns** across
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
steps. Visit all `4 × 2 × 1452 = 11616` plane, row and group
combinations including spares and repeat the first 224. Two steps
take 19.76 ms. Even a step of additional delay fits the
[32 ms target, p. 8](https://assets.eyeknowhow.de/media/downloads/2023/12/20/NewFeatures_in_LPDDR5_20231224.pdf#page=8).
This needs custom refresh. The controller must refresh independently
during idle, prefill, thermal excursions or long stalls.

One sequencer broadcasts to all ports, with local endpoint counters.
A reader slot starts a packet with its active mask. A writer slot
has separate enables for row command and burst. Across 32 starting
phases, `control()` counts 2,131 reader and 2,317–2,318 writer
starts in 1 ns bins, including the first refresh. Between 25 and
34 bins need both slots. No bin needs two openings, two burst starts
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

After QKV and gate/up allow 215 ns for the last tile. For example
20,480 QKV values at four operations per value take 86 ns at
960 GOP/s. Five operations for each of 14,336 gated pairs take
75 ns. After output and down allow 140 ns. A 13-panel tile moving
six bytes per FP32-to-BF16 conversion needs 1,142 B/ns in 140 ns.
The previous tile drains while its successor runs.

Move the first metadata stripe in 64 ns. Allow 640 ns before QKV
and again before gate/up. Fold the residual and squared-sum
reduction into the preceding exchange, including the input exchange
at the start. At 230.4 B/ns, five operations per BF16 value take
576 GOP/s. Use the 96 ns of drain for the last row and inverse RMS.
Two multiplies per hidden value take 547 ns at 960 GOP/s.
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
  at two FP32 operations each. The second vector unit at 240 GOP/s
  can do the arithmetic in 69 ns. Allow the slower 128 ns stream
  plus 39 ns of depth. Follow it with up to 32 more operations on
  each of the 64 scalar states in the packet, including corrections,
  statistics and reciprocals. Charge 9 ns for those, for a total of
  176 ns. This leaves 24 ns before the next merge.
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
gap the inner rectangle is 25.928 × 12.464 mm. Put the peer links
on opposite sides and the host link on an outer edge, rotating the
second row by 180°. Connect adjacent stacks along each row. Turn
round outside the two ends to close the ring. For instance, a 4 mm
outward detour and 6.732 mm between centers need about 14.7 mm
before escape and length matching. Keep each route under 50 mm.
The charged substrate area is 1,051.4 mm². A 38 × 27 mm envelope
would allow those detours.

Use the simultaneous bidirectional Turbo proposal from the
[ODSA BoW presentation, slides 3–6, 12 and 15](https://146a55aca6f00848c565-a7635525d40ac1c70300198708936b4e.ssl.cf1.rackcdn.com/images/19c496c4b550cc30f4bed90fe2f7163ecd8dae0e.pdf),
following #460. One slice sends 16 wires at 16 Gb/s each way.
Allow 90% payload. Four slices give 115.2 GB/s **per neighbor and
direction**. With two neighbors the aggregate send rate is 230.4
GB/s, with equal receive rate. A ninth slice carries the 12 GB/s
host connection. None of the stored weights or KV uses that link
during the step.

At 130 µm pitch fit 43 × 43 positions inside the rim. Give every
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
| Body of 96,906 ns against 93,065.58 ns × 80 | 307.234 |
| Two 5,486 ns reductions against 10,764.44 ns × 80 | 16.604 |
| Append two stripes × (100 + 32 + 32) ns × 80 | 26.240 |
| Input lookup, exchange, table metadata and final norm | 11.510 |
| Vocabulary gathers | 46.159 |
| **Total added** | **407.747** |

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
| Selected | 9.471101 | **9.878848** |
| 13 panels | 10.051866 | 10.562729 |
| 15 panels | 9.053153 | 9.668014 |
| Three slices per neighbor | 9.683486 | 10.103394 |
| 80 ns hop | 9.426301 | 9.831248 |
| 200 ns hop | 9.695101 | 10.116848 |
| 200 ns hop, 15 panels | 9.277153 | 9.905314 |
| 200 ns hop, 16 panels | 9.271045 | 9.814659 |
| 14 FIFO groups | 9.471101 | 9.906168 |
| 120 ns row opening and refresh | 9.471101 | 9.968248 |
| Refresh outside the exchanges | 9.471101 | 10.470848 |
| Read, modify, write the append | 9.471101 | 9.899968 |
| 208 ns ticks | 9.471101 | 9.965248 |
| Ten operations per score | 9.471101 | 10.084048 |
| 95% issue within a dense step | 9.471101 | 10.198848 |
| 36 ns bursts | 9.471101 | 10.152624 |
| 40 ns bursts | 9.967579 | 10.547020 |
| 1.90 GHz | 9.868466 | 10.211558 |

There is **121 µs** of schedule margin to the nearest µs. A dense
step at 1.98 GHz already rounds from 32 to 33 ns and gives
10.042305 ms. At the stock 200 ns hop a 15th panel brings the
trace under 10 ms. That step costs $1.65 in the grid. As a
separate sensitivity, scale all alignment area by 15/14 and the
compute area by the same ratio. With the new rim and rounding up
to 5.762 mm, the grouped allowance is $0.46 and the card costs
$175.75. A different layout still needs routing and power checks.
The 16-panel case in the timing table fails the power check.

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
  --machine experiments/split_rows/machine.yaml --prices silicon/etched-rows.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute fp8 --mode engine --jobs 1 --vary level.card.devices=1,2,4,8 \
  --vary peak.fp8=81.92e12,90.112e12,98.304e12,106.496e12,114.688e12,122.88e12,131.072e12,139.264e12 \
  -o experiments/split_rows/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/split_rows/sizing.json silicon/etched-rows.yaml
uv run --no-sync python experiments/split_rows/replay.py
uv run --no-sync python experiments/split_rows/singulation.py
uv run --no-sync python experiments/split_rows/bonds.py
uv run --no-sync python experiments/split_rows/dot/attention.py
uv run --no-sync pytest -q tests/python/test_split_rows.py
~~~

The sizer evaluated 11 of 32 points. `test_full_grid` covers them
all, including exclusions. The engine prunes the one-device case.
Two and four devices cannot store the workload locally. At eight
devices 10–13 panels miss and 14–15 pass. The 16th and 17th
breach the 115.62 W cap. Lamport charges $173.83 and $175.48 for
the two passing points at the same test price. This study lays
out and schedules the 14-panel point. The memory test study has
[separate reproduction steps](screen/README.md#reproduce), as
does the [arithmetic study](dot/README.md#reproduction).

For the earlier N7 cost and timing controls, from the repository root with
the same environment, run

~~~sh
uv run --no-sync python - <<'PY'
from experiments.split_rows.replay import (
    Config, MACHINE, card, footprint, grouped_fee, machine,
    replay, simulated, temperature,
)
for s, w in [(5.732, 8), (5.736, 6), (5.784, 8)]:
    print(s, [round(card(s, test=grouped_fee(s, width=w), **k), 4)
             for k in [dict(edge=5), dict(street=.2), dict(bond=.94),
                       dict(wafer=7000), dict(independent=True)]])
for options in [dict(density=.58), dict(density=.57), dict(fraction=.86),
                dict(density=16*1.30/37.47), dict(density=590e6/2**30),
                dict(fraction=1), dict(groups=576), dict(pitch=3), dict(pitch=4),
                dict(pitch=6), dict(rim=50)]:
    s = footprint(**options) / 1000
    print(options, s, card(s, test=grouped_fee(s)))
for d in range(2, 6):
    banks = 12180258816 * 8 * .83 / (.59 * 2**30 * d)
    s = max(banks, 31.88688461824)**.5 + .048
    print(d, banks, s, card(s, planes=d, test=grouped_fee(s, d)))
m = machine.load(MACHINE).data
c = Config(clock=1.98)
print(replay(simulated(m, c), c))
for w in (107.916464, 112.478384):
    print([temperature(w, cooler=r, inlet=i) for r, i in [(7.1,25),(10.8,25),(10.8,16)]])
import math
for da in [.25, .1*10.09519386624, 1.292894208, .05*31.88688461824,
           3.67, 4.75, 4.75+.1*10.09519386624]:
    s = max(5.732, math.ceil(((31.88688461824+da)**.5+.048)*1000)/1000)
    print(s, card(s, test=grouped_fee(s)))
PY
~~~

For the comparison cards use the two pinned revisions in the
first table for their machine files, silicon, axes and job counts.
Both use `--compute fp8`. I reproduced both grid results with
the stock engine at their original yields.

Thanks to #144, #162, #176, #178, #215, #216, #344, #377, #394 and
#414 for the cost and architecture work, #421, #437 and #448 for
density, wiring and packing, #440 for finite queues, #442 for
comparing card layouts and #454 for pipelined attention, conversion
and accumulator accounting. The opposite ring streams, BoW reference,
3 mm edge source, full test program and test workload follow #460.
I used #460's latest 1,452-row choice, two vector groups and
normalization budget. The earlier #455 contains the FP8 panels,
16 lower-rate ports and eight-way rotating test. The paired-contact revision
changes the bank shape, contact pitch and connectivity, charges
the landing area and added switching, and tests the new schedule.
The [previous TP2 study](https://github.com/strongkeep-debug/lamport/tree/bcd6634a2122639e9751c9366c0cac8aa34d1e55/experiments/split_rows)
has the earlier split-row and seal comparisons.
