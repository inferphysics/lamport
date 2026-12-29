# One KV head per stack

[Wafer process](PROCESS.md) · [Machine](machine.yaml) · [Prices](../../silicon/etched-rows.yaml) · [Search](sizing.json) · [Replay](replay.py) · [Tests](../../tests/python/test_split_rows.py) · [Control](control/README.md) · [Memory test](screen/README.md) · [Arithmetic and layout](dot/README.md)

**$165.53 per card at 9.471101 ms/token** in the stock engine.
This is a hypothetical FP8 design for Llama-3.1-70B at batch 32
and 4,096 cached positions, with FP8 KV and weights. The engine
chooses TP8, DP1, PP1 with zero host spill. A second schedule
takes **9.883979 ms** including finite queues, refresh, append,
the current position and vocabulary gathers. No silicon was built.

The [four-plane version](https://github.com/strongkeep-debug/lamport/tree/66b67ae94c46260bde8204ace7fe998a0e03e6d2/experiments/split_rows)
was limited by logic area as well as memory. The key change here
is to generate one command schedule for the 16 ports. Every port
takes its next row or page at the same time, at the same address.
Use one [pair of issue streams](control/README.md), one controller
per four ports, and independent physical data wires. I mapped,
placed, routed and simulated the issue and group logic. This
reduces the estimated logic area enough to add a fifth DRAM plane
and cut the side length from 5.732 to 5.160 mm. The number of
stacks, 14 compute panels per stack and useful bandwidth stay fixed.

| What sets the result | Five planes | Previous four |
| --- | ---: | ---: |
| Billed wafer sites | 2,442 | 1,972 |
| Wafer set with bonds | $42,960 | $35,968 |
| Tester allowance per stack | $0.42 | $0.46 |
| USD per card, 99.5% per bond | **165.53** | **173.83** |
| USD per card, 95% per bond | 207.23 | 207.83 |
| USD per card, 94% per bond | 218.20 | 216.53 |
| Water temperature at the cooler | 17 °C | 25 °C |

The main risks are the amount of shared memory logic, density of
the memory arrays, yield across five interfaces and the separate
[cooling requirement](#peak-estimate-and-cooling). Restoring
sixteen fully independent controller budgets raises the estimate
to $186.18. The target is a 17 °C inlet. Using 25 °C fails the thermal check.
The extra cooling equipment could easily consume the difference
in a system purchase. The score covers the costs in the
[wafer study](PROCESS.md).

## Yield comparison

[XMC's M-stacking description](https://www.xmcwh.com/en/site/3D-IC-platform)
gives 99.5% for bumpless copper-to-copper multi-wafer bonding. Use
this single figure as an optimistic **estimate per interface**. It is a
bonding result, distinct from die yield and substrate attach. It gives
`0.995⁵ = 0.9752488` for the five bonds. I chose a process-specific
figure because the layout needs multiple wafer bonds and fine-pitch
copper interconnects. [XMC describes three wafers](https://www.xmcwh.com/en/site/details/124)
and [distinguishes process development from volume production](https://www.xmcwh.com/en/site/details/63?details=3).
The source gives no matching pitch, area, denominator, defect map or
six-wafer data for this design. A [review, Fig. 18c](https://ieeexplore.ieee.org/document/10735198)
describes the platform result as an upper value. Do not read it as a
guaranteed per-site production yield.

As another reference [Shiina et al.](https://doi.org/10.23919/ICEP-HBS69241.2026.11550533)
report [10 million connections at 0.8 µm](https://eurekamag.com/research/108/301/108301678.php).
Half the wafers reached 100% and the others exceeded 94%. The 94%
and 97% scenarios below are stress cases, the latter the lower bound
on an equally weighted mean of those wafer results. The 95% row
uses the [AccelStack WoW parameter](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
as a conservative control. These studies use different test vehicles.

| Common yield | Five planes | Previous four | #474 | Five, serial | Four, serial | #474, serial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 94% | 218.20 | 216.53 | 222.40 | 236.75 | 233.92 | 239.80 |
| 95% | 207.23 | 207.83 | 213.46 | 224.83 | 224.50 | 230.13 |
| 97% | 187.26 | 191.74 | 196.92 | 203.12 | 207.08 | 212.26 |
| 99.5% | 165.53 | 173.83 | 178.51 | 179.49 | 187.69 | 192.36 |

Amounts in USD per card. Apply the same per-bond yield to each
layout. The first three columns use eight active ports. The
last three give each array and each bond a full test interval.
At 95% the choice of test actually changes the ranking. The
independent-yield, package and process cases are in
[PROCESS.md](PROCESS.md#cost-sensitivity). Credit to @sdwous
for the SF7 process comparison and edge study in
[#474](https://github.com/inferphysics/lamport/pull/474).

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
logic test and the two passes over each plane's arrays. The 1% serial
reference is a starting point for walking checks.

Use 1.2% of a block per link in both the grouped and short programs. The
[command count](screen/README.md#time-budget) exceeds the 1%
reference time with the taller stack.

~~~text
one interval       6 × 5.160² / 50 = 3.195072 s
total intervals    1 + 2 × 5 / 8 + 5 × 0.012 = 2.31
tester time        7.38061632 s
USD per second     0.0382 × 321.943 / 218.056 = 0.05639938
USD per stack      round up 0.416262 to 0.42
~~~

The controller simulation checks **16,773,140** commands and
305 full refreshes. At 200 ns per command the arrays including
the coordinate tests use 3.546048 s of 3.993840 s. Walking
patterns and wire signatures use 0.164820 s of 0.191704 s.
The other 3.195072 s for logic, external links and overhead is
an allowance. Testing the data wires on one edge of a 500 MHz
clock can miss a failure at the full rate.

| Test at 99.5% per bond | USD per stack, five | USD/card, five | Previous four | #474 |
| --- | ---: | ---: | ---: | ---: |
| Before testing | 0.00 | 161.80 | 169.71 | 174.39 |
| All ports at once | 0.31 | 164.55 | 172.84 | 177.52 |
| **Eight rotating** | **0.42** | **165.53** | **173.83** | **178.51** |
| Four at once | 0.65 | 167.58 | 175.79 | 180.47 |
| Short serial | 1.10 | 171.58 | 179.82 | 184.50 |
| Full serial | 1.99 | 179.49 | 187.69 | 192.36 |
| Two full serial budgets | 3.98 | 197.19 | 205.66 | 212.26 |
| Flat fee | 10.00 | 250.71 | 259.12 | 263.80 |

The 16-port option is the lowest time estimate here. The
eight-port schedule costs $0.98 more per card. Rotating the
groups lets every pair of ports see a scan with one of the pair
idle. A fixed eight-port grouping misses 2,688 of 5,760 synthetic
idle-neighbor faults. Rotating detects all 5,760. The tests also
include aliases, address exchanges that escape and single-bit
faults. The cheaper all-active option cannot exercise this idle
case. The four-port case allows lower simultaneous demand. Neither
alternate width has its own mapped controller here.

### Serial controls

Allow eleven intervals for the full program, one for logic and
one for each memory die and bond. Each bond interval includes
a repeated array pass. This gives 35.145792 seconds or **$1.99**
per stack. In `probe_budget()` a serial pass over all ports uses
11,960,320 page accesses per plane including spares. Charge a
100 ns open and 64 ns transfer per access and sweep all 11,680
groups every 15 ms or less of access time. That takes 2.114500 s.
Allow another 11.916 ms for a walking test per interface.
The short serial case keeps one pass per die and 1.2% of a
block per bond. It omits the second array pass.

The $13.96 difference between grouped and full serial tests buys
time for more measurements. Additional voltage, temperature,
retention and at-speed checks would need actual tester programs.
Repeating a test need not improve coverage. A redundant contact
can mask an open under either program. At a hypothetical $500
loss per failed card, 2.79 percentage points of extra failures
would exhaust the saving. There is **no measured outgoing defect
rate**. The [flat-fee case](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026)
uses the midpoint of a $5–15 example per tested chiplet.

## Fitting the memory

[ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7) gives
2 KiB rows, 1,280 rows per bank, 32 banks per active logical row
and 1,024 data pins at 0.5 Gb/s per channel. Use 1,168 rows per
bank, two groups of 32 banks and five memory planes. Each path
selects one bank at a time for transfer. The five planes share the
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

* **One bank.** `1168 × 2048 × 8 × 0.83 × 10⁶ / (0.59 × 2³⁰)`
  gives 25,072.00 µm². Allocate 159.75 × 157.5 = 25,160.625 µm².
  The layout needs 0.58792 Gb/mm² or better. Array rounding or
  extra routing could use the 0.35% bank margin.
* **One port.** Put 8 × 5 and 8 × 3 blocks either side of
  a 1,278 × 18 µm strip. The width and height are
  `8 × 159.75 = 8 × 157.5 + 18 = 1278`. Share 1,024 data
  signals. Allocate 32 more signals per plane, including 11
  row bits, six bank bits, group select, clocks and commands.
* **One plane.** Put 4 × 4 ports in a 5.112 mm square. Give
  each edge 24 µm, including a seal comparable to the 20 µm
  example in [US20200185337A1](https://www.freepatentsonline.com/y2020/0185337.html).
  One 5.160 mm square plane holds
  `16 × 64 × 1168 × 2048 = 2,449,473,536` bytes. Five give
  12,247,367,680 bytes per stack or 97,978,941,440 per card.

### Two paths per signal

[Arnaud et al.](https://doi.org/10.1557/mrc.2020.77) report
2 µm pitch via-last TSVs 1 µm in diameter in 10 µm silicon
for a three-wafer stack. Extend the pitch to six wafers.
Each strip has 639 × 9 sites. Populate the inner seven rows
with six rows of 43 groups and a seventh of 38. Leave an
empty border. The repeated pattern is

~~~text
A P B G C P D A G B P C G D
~~~

Each group has three supply and three return sites, and two
contacts 14 µm apart for each signal A–D. That gives 37,888
signal contacts and 14,208 each for supply and return per
boundary. [bonds.py](bonds.py) enumerates every site.
Repeat on all five boundaries. Even allocation of 9.856 W
at 1.2 V over the first boundary gives 0.578 mA per supply
contact. Local peaks and IR drop still need analysis.

Use [parallel paths as described in the background of EP 2433301, p. 2](https://data.epo.org/publication-server/rest/v1.2/publication-dates/20201021/patents/EP2433301NWB1/document.pdf#page=2).
Join each pair locally at every landing plane and at the logic die.
The four 14 µm runs in a group need separate horizontal tracks. For
scale, four tracks at [96 nm pitch](dot/README.md) occupy 384 nm
of a 2 µm row. Contacts, fanout, shielding and routing rules need
a real layout. The clearance strip reserves area but does not prove
that the process supports this routing.

For a net that reaches the top, enumerate two open/closed contacts
at each of five interfaces. Of 1,024 patterns, links tied on every
plane conduct in 243 cases, versus 63 with ties at the ends only.
A single open per pair on every boundary may alternate sides.
Two opens on one boundary cut the path. These counts carry no
probabilities. Shorts, common failures in the ties and driver faults
can still break the signal. A logic test may also miss an open on
the redundant member.

For the extra path count five more via and pad loads plus six ties.
Use [3 fF for a 1 × 10 µm via, p. 105](https://pure.manchester.ac.uk/ws/portalfiles/portal/83387042/FULL_TEXT.PDF#page=105)
as a size proxy from a via-first model, [0.08 fF per 2 µm pitch pad, p. 4](https://gtcad.gatech.edu/www/papers/tvlsi23-gauthaman.pdf#page=4)
and [0.2 fF/µm](https://pages.hmc.edu/harris/class/hal/lect4.pdf#page=2)
for local ties. These give `5 × (3 + 0.08) + 6 × 14 × 0.2 = 32.20 fF`.
Charge all 18,944 nets once per ns at [HBM1's 1.2 V](https://news.skhynix.com/en/the-story-of-sk-hynixs-hbm-development/).
That adds **0.878395 W** with no deduction from the baseline
I/O power. Quadrupling this increment and using the raw DRAM
stress together gives 114.93 W, above the 113.87 W ceiling.

### Geometry limits

`footprint()` searches square port widths in whole µm, allowing
for guarded pads and bank aspect ratio up to two. The theoretical
minimum by this packing rule is 5.152 mm. I kept 5.160 mm for
a round 157.5 µm bank height and extra array space. Alternatives
are area and test price sensitivities. New layouts need a fresh
field map, timing and cooling checks.

| Memory change | Side mm | USD/card |
| --- | ---: | ---: |
| Minimum from packing alone | 5.152 | 164.98 |
| 0.58 Gb/mm² | 5.196 | 168.07 |
| 0.57 Gb/mm² | 5.240 | 171.05 |
| 86% retained area | 5.244 | 171.27 |
| 0.55511 Gb/mm² | 5.308 | 175.86 |
| 590 million bits/mm² | 5.336 | 177.82 |
| Keep 100% of the reference die | 5.648 | 200.88 |
| 4 µm pitch | 5.240 | 171.05 |

The 0.55511 control comes from [16 Gb in 37.47 mm²](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report)
times [1.30](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1).
That transfers a bits-per-wafer projection to density. A density
shortfall could affect all three entries.

Why stop at five? Hold capacity, logic and pricing fixed. Even
ignoring the DRAM contacts, each of d planes needs at least
`12247367680 × 8 × 0.83 / (0.59 × 2³⁰ × d)` mm² of banks.
Take the larger of that and 25.432435 mm² active logic, take
the square root, add 48 µm of rim and reprice the grouped test.
The resulting estimates are $191.13 for three, $172.90 for four,
$162.46 for five and $186.88 for six. At six planes the logic
sets the size and we buy another wafer and bond. This extrapolation
even ignores the extra control and cooling a sixth plane might need.

## Addressing and capacity

`locate()` and `inverse()` map a 4 KiB page to two bank rows.

~~~text
stripe, port = divmod(page, 16)
group, low   = divmod(stripe, 16)
row, offset  = divmod(group, 10)
plane        = offset % 5
pair         = low + 16 × (offset // 5)
banks        = pair, pair + 32
~~~

Each of 16 ports supplies one page per stripe. Open 16 pairs at
a time **per port**. That gives 64 KiB per open port, 1 MiB in
total. An individual stripe across all ports is 64 KiB.
The two visits to a given plane in the sequence use disjoint
bank groups. `walk()` round-trips both banks at every one of
2,990,080 addresses including reserves.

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
| Alignment, 80 × 5 stripes × 16 | 6,400 |
| **Total** | **2,829,088** |
| Usable after 5% reserve, rounded down | 2,840,576 |
| Remaining usable | 11,488 |

Layer i starts at stripe 2160i. Its first stripe carries the two
BF16 norms (32,768 B), rotary data (16,384 B), four bytes per
64-output weight group (1,552 B), K and V scales for 32 requests
(256 B) and another 256 B for tail scales. That is 51,216 B of
65,536 B. Keep any operand scales applied at a dot boundary
constant along its entire reduction. Input scales can use the
remaining space. The 34,304 data pages fill exactly 2,144 stripes.

The output and input shards start at stripes 172,800 and 174,808.
Round each 16,032-entry shard to 16,064 with 32 masked entries.
Use one weight scale per output group across the full reduction,
with 251 groups in the head. The allowance of two 64 × 126 tables
of four-byte scales is more than this requires. The tables and
16,384 B final norm fit in two stripes starting at 176,816.
Neither vocabulary table can expand to BF16 within the allocation.

Each layer uses the following ten stripes for its KV tail and leaves
five for alignment. With 1,152 rows per bank the usable pages would
fall short. For each 16-position block in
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
| Four group controllers and 16 interfaces | 1.500 | 4 × (5.00 / 16) + 0.25 |
| [Command issue](control/README.md) | 0.001263 | One routed 35.424 × 35.64 µm outline |
| Four supervisors | 0.920 | 4 × 0.23 |
| Command distribution | 0.040 | 16 × 192 × 16 bits at 40%, rounded up |
| Two vector groups | 2.500 | 2 × 1.25 |
| Pad strips on logic | 0.368064 | 16 × 1.278 × 0.018 |
| Non-core allowance | 4.570 | 800 / 16 − 45.43 |
| 4.5 MiB SRAM | 1.292894 | 4.718592 × 0.274 |
| Link slices and auxiliary pads | 3.660 | 183 × 0.02 |
| [Memory test](screen/README.md#hardware-boundary) | 0.050 | Controller plus 16 worst lanes at 40% |
| **Active logic / available** | **25.432435 / 26.132544** | 5.112² active |
| Rim | 0.493056 | 5.160² − 5.112² |
| **Logic / bonded footprint** | **25.925491 / 26.625600** | 5.160² site |

[ATLAS, Tables 3 and 4](https://arxiv.org/pdf/2604.08044#page=10)
gives 5.00 mm² for the memory control of 16 channels and
10.04 mm² for the 32-channel Stratum comparison. For our
synchronized stream, budget one control block per group of four
channels. Keep 16 physical interfaces. The estimate that only
a quarter of the controller area is needed, beyond the explicit
datapath allowance, is a major extrapolation. Shared row and
burst decisions remove independent requests and queues. Any
per-wire cost or bank control that does not share must still fit.

I replaced the 3.67 mm² general core control allowance with a
[fixed issue engine and four supervisors](control/README.md).
The RTL issues writer and reader events at 1 GHz. Testing the
scheduled commands in the routed cells covers 17,578,362 clocks.
Each group controller also has a routed 35.424 × 35.64 µm
outline, inside the corresponding 0.3125 mm² allowance. For
each supervisor reserve an entire 0.23 mm²
[Ariane area reference, slide 19](https://riscv.org/wp-content/uploads/2018/05/14.15-14.40-FlorianZaruba_riscv_workshop-1.pdf#page=19)
at GF22FDX without scaling. This is a size comparison for setup,
configuration and local housekeeping. The on-cycle work goes
through the fixed controller. The analogy does not establish
a working control complex. Keep the original control power.

Use two copies of the ATLAS 480 GFLOP/s FP16 vector group.
Use its die area less 16 cores divided by 16 as the non-core
allowance. The design has no internal 16-core mesh. Local
distribution, clocking, common DRAM functions and power delivery
must fit the remaining budgets. Fourteen 1,133.568 × 636.12 µm
panels fit in the upper 787.5 µm of 14 port outlines. There
is **0.70011 mm²** remaining after the other budgets. Top-level
placement, timing and compiled memory macros are unverified.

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

| Extra active logic | Side mm | USD per card |
| --- | ---: | ---: |
| 0.70 mm² | 5.160 | 165.53 |
| 1 mm² | 5.190 | 167.65 |
| 2.75 mm², restore ATLAS core control budget | 5.357 | 179.27 |
| 3.75 mm², restore all sixteen controllers | 5.451 | 186.18 |
| 6.50 mm², restore both | 5.699 | 204.81 |

### Peak estimate and cooling

Use the largest of the three [switching estimates](dot/README.md#switching-power).
At 0.159937 mW per 16-bit feed, charge full rate for the 596,736
alignment stages and 49,152 command distribution registers, plus
half rate for 262,144 interface registers. That is 7.767 W before
rounding. For idle, use [TPUv4i, Table 1](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf#page=2)
at 55 W divided by 400 mm², a lower bound on its density.
Scale to this area, add 0.73 W for control, twice 0.38 W for
vectors and twice 0.48 W for fabric. Round up to 6.12 W. Add
0.878395 W for [paired contacts](#two-paths-per-signal).
These allowances can overlap. Round the sum up to 14.77 W.

| Per stack | W | Calculation |
| --- | ---: | --- |
| Fixed | 14.770 | As above |
| Matrix and conversion | 61.932 | 114.688 TFLOP/s × 0.54 pJ/FLOP |
| SRAM | 17.940 | 10.24 TB/s × 8 × 0.219 pJ/bit |
| DRAM | 9.856 | 1.6 TB/s × 8 × 0.77 pJ/bit |
| Peer and host links | 3.238 | 0.2424 TB/s × 8 × 1.67 pJ/bit |
| **Total** | **107.736** | **861.89 W per card** before board losses |

This is about 405 W/cm². Changing only matrix energy to the TT or
SS estimate gives 93.54 W or 83.40 W. Driving memory pins at
2.048 TB/s and charging 0.88 pJ/bit gives **112.298 W**. The
nominal point uses effective bandwidth and midpoint energy.

Use the [single-phase microchannel experiment](https://doi.org/10.1109/SEMI-THERM.2014.6892207)
at 0.071 K/W over 1 cm² with water, 214 kPa pressure difference
and 1,002 W/cm². Transfer the area product of 7.1 mm² K/W
to the smaller footprint. Add five [hybrid interfaces](https://doi.org/10.3390/electronics14132682)
at 1.2 mm² K/W and 60 µm of [silicon at 130 W/(m K)](https://arxiv.org/pdf/2612.32492#page=3).
Each of six wafers must be thinned to 10 µm. Reserve 10 K for
hot spots. Apply the [ASHRAE W17 limit](https://ashrae.org/file%20library/technical%20resources/bookstore/supplemental%20files/therm-gdlns-5th-r-e-refcard.pdf#page=8)
as a 17 °C **cold plate inlet** target. The facility supply must
be colder to cover any plumbing or exchanger rise. Condensation
control and possibly chilling are required. For an
[85 °C ceiling](https://arxiv.org/pdf/2604.08044#page=9), the
power limit is `58 × 26.6256 / (7.1 + 5 × 1.2 + 60 / 130)` W,
floored to 113.87 W.

| Plate mm² K/W, inlet and path | Nominal °C | Raw DRAM stress °C |
| --- | ---: | ---: |
| 7.1, 17 °C, 60 µm | 81.87 | 84.20 |
| 7.1, 25 °C, 60 µm | 89.87 | 92.20 |
| 7.1, 17 °C, 350 µm | 90.90 | 93.61 |
| [10.8](https://doi.org/10.1109/ITherm55375.2024.10709474), 17 °C, 60 µm | 96.85 | 99.80 |

The nominal case allows 7.87 mm² K/W at the plate with this
hot-spot allowance. Extending a single result to a new area,
heat flux, manifold and eight stacks is uncertain. Flow sharing,
thermal contact, DRAM heating and hot spots need measurements.
The score includes no cooler.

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
of its last page. After the last burst allow 16 ns return to the
FIFO, two ns of settling, then 5 ns SRAM and 11 ns steering
and delivery. Pipeline
back-to-back packets. Writer stalls total **1,116,320 ns** across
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
steps. Visit all `5 × 2 × 1168 = 11680` plane, row and group
combinations including spares and 160 extra visits. Keep the
cursor running across steps. Two steps take 19.77 ms. Even a step of additional delay fits the
[32 ms target, p. 8](https://assets.eyeknowhow.de/media/downloads/2023/12/20/NewFeatures_in_LPDDR5_20231224.pdf#page=8).
This needs custom refresh. The controller must refresh independently
during idle, prefill, thermal excursions or long stalls.

The [sequencer](control/README.md) sends timed instructions to
four groups of ports. Each has its own burst counter. The reader
specifies the packet and how many pages to consume. The writer
specifies the operation and all 16 enables. Across 32 starting
phases, `control()` counts 2,131 reader and 2,317–2,318 writer
starts in 1 ns bins, including the first refresh. Between 25 and
34 bins need both slots. No bin needs two openings, two burst starts
or two reader starts. During the second refresh the reader is idle.
The layer template issues 2,359 memory commands including the
second refresh and append. The head requires 2,304 reader and
2,134 writer slots, with pauses for gathers.

### Local storage and traffic

With a 5% reserve, 4.5 MiB gives 1,094 usable pages. Always reserve
384 for the FIFO, 128 for the residual, 32 for two 64 KiB peer
chunks, 32 for metadata and 32 for the two SRAM program banks. Recycle other space by phase.

| Phase | Additional pages at peak | Total |
| --- | --- | ---: |
| Dense | 128 normalized inputs, 128 partials, 56 gated intermediate, 56 FP32 tiles | 976 |
| Attention | 16 Q, 128 inputs, 32 numerator, 4 stats, 16 QK, 8 P, 16 PV, 2 fresh KV, 16 output | 846 |
| Vocabulary | 128 inputs, 56 FP32 tiles, 8 × 14 pages of logits | 904 |

The two FP32 tiles alternate between drain and postprocessing.
Allowance for Q, P and final activations includes space to expand
to two bytes where needed. The two table-scale grids and the final
norm use 80,896 B in metadata. Consume each gathered head wave
before recycling its space. There are at least 118 spare usable
pages beyond these allocations.

Charge 2,048 B/ns incoming, 4,096 B/ns FIFO reads and 4,096 B/ns
local, for 10,240 GB/s in all. Reserve up to 16 B/ns within the
local allowance for instruction reads. Dense products need up to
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
| Two instruction banks | 16 |
| **Total / available** | **3,792 / 4,096** |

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
  and convert 32,768 outputs, allowing 49 ns at six bytes per
  value with 4,080 B/ns available plus 144 ns including vector time and pipeline depth.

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
gap the inner rectangle is 23.640 × 11.320 mm. Put the peer links
on opposite sides and the host link on an outer edge, rotating the
second row by 180°. Connect adjacent stacks along each row. Turn
round outside the two ends to close the ring. For instance, a 4 mm
outward detour and 6.160 mm between centers need about 14.2 mm
before escape and length matching. Keep each route under 50 mm.
The charged substrate area is 852.02 mm². A 34 × 25 mm envelope
would allow those detours.

Use the simultaneous bidirectional Turbo proposal from the
[ODSA BoW presentation, slides 3–6, 12 and 15](https://146a55aca6f00848c565-a7635525d40ac1c70300198708936b4e.ssl.cf1.rackcdn.com/images/19c496c4b550cc30f4bed90fe2f7163ecd8dae0e.pdf),
following #460. One slice sends 16 wires at 16 Gb/s each way.
Allow 90% payload. Four slices give 115.2 GB/s **per neighbor and
direction**. With two neighbors the aggregate send rate is 230.4
GB/s, with equal receive rate. A ninth slice carries the 12 GB/s
host connection. None of the stored weights or KV uses that link
during the step.

At 130 µm pitch fit 39 × 39 positions inside the rim. Give every
slice 9 × 3 positions for 16 data, two clock, one mode and eight
power and return pads. Include a 4 × 3 block for each of three
sets of four auxiliary signals and their supply and return. Each
peer link takes 36 positions along the edge for its slices.
Put the four auxiliary columns directly behind the middle, one
slice depth inward. The host takes 13 columns. **279 positions,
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
| Body of 96,936 ns against 93,065.58 ns × 80 | 309.634 |
| Two 5,486 ns reductions against 10,764.44 ns × 80 | 16.604 |
| Append two stripes × (100 + 32 + 32) ns × 80 | 26.240 |
| Input lookup, exchange, table metadata and final norm | 12.054 |
| Vocabulary gathers | 46.159 |
| Program start and command distribution, 81 × 27 ns | 2.187 |
| **Total added** | **412.878** |

For each embedding lookup two adjacent 4 KiB pages occupy one
stripe because the first table entry is aligned and 16 is even.
Serialize 32 random pairs at 164 ns each. Exchange inputs in
5,486 ns, read two metadata stripes at 148 ns each and allow
1,024 ns for the final norm. The first tail write can fill the
remaining page with zeros. A separate case reads the previous
contents first.

The head runs for 81,954 ns with cold restarts between waves.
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
| Selected | 9.471101 | **9.883979** |
| 13 panels | 10.051866 | 10.566820 |
| 15 panels | 9.053153 | 9.673145 |
| Three slices per neighbor | 9.683486 | 10.108525 |
| 80 ns hop | 9.426301 | 9.836379 |
| 200 ns hop | 9.695101 | 10.121979 |
| 200 ns hop, 15 panels | 9.277153 | 9.910445 |
| 200 ns hop, 16 panels | 9.271045 | 9.824030 |
| 14 FIFO groups | 9.471101 | 9.915019 |
| 120 ns row opening and refresh | 9.471101 | 9.977459 |
| 32 ns return from DRAM | 9.471101 | 9.887083 |
| Refresh outside the exchanges | 9.471101 | 10.475979 |
| Read, modify, write the append | 9.471101 | 9.905099 |
| 208 ns ticks | 9.471101 | 9.970379 |
| Ten operations per score | 9.471101 | 10.089179 |
| 95% issue within a dense step | 9.471101 | 10.202939 |
| 36 ns bursts | 9.471101 | 10.161875 |
| 40 ns bursts | 9.967579 | 10.554891 |
| 1.90 GHz | 9.868466 | 10.215649 |

The margin is **116 µs**. Even 1.98 GHz rounds a dense step
from 32 to 33 ns, giving 10.046396 ms. A 15th panel brings the
200 ns hop case under 10 ms. The grid charges $0.14 more for
the extra panel. A revised layout would have to cover the larger
area, input steering and power. The 16-panel case exceeds the cap.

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
breach the 113.87 W cap. Lamport charges $165.53 and $165.67 for
the two passing points at the same test price. This study lays
out and schedules the 14-panel point. The memory test study has
[separate reproduction steps](screen/README.md#reproduce), as
do the [arithmetic](dot/README.md#reproduction) and
[controller](control/README.md#reproduce) studies.

The following checks exercise the stack height and geometry limits
and reproduce the extra timing and temperature cases.

~~~sh
uv run --no-sync python - <<'PY'
from experiments.split_rows.replay import (
    Config, MACHINE, card, etched, footprint, grouped_fee, machine,
    replay, simulated, temperature,
)
for opts in [dict(density=.58), dict(density=.57), dict(fraction=.86),
             dict(density=16*1.30/37.47), dict(density=590e6/2**30),
             dict(fraction=1), dict(pitch=4)]:
    s = footprint(**opts) / 1000
    print(opts, s, etched(s))
for d in range(3, 7):
    banks = 12247367680 * 8 * .83 / (.59 * 2**30 * d)
    s = max(banks, 25.4324351296)**.5 + .048
    print(d, s, card(s, planes=d, test=grouped_fee(s, d), street=.015, edge=2, logic=8000))
m = machine.load(MACHINE).data
c = Config(clock=1.98)
print(replay(simulated(m, c), c))
for w in (107.736464, 112.298384):
    print([temperature(w, cooler=r, inlet=i, silicon=t)
           for r, i, t in [(7.1,17,60),(7.1,25,60),(10.8,17,60),(7.1,17,350)]])
PY
~~~

Thanks to #144, #162, #176, #178, #215, #216, #344, #377, #394 and
#414 for the cost and architecture work, #421, #437 and #448 for
density, wiring and packing, #440 for finite queues, #442 for
comparing card layouts and #454 for pipelined attention, conversion
and accumulator accounting. The opposite ring streams, BoW reference,
3 mm edge source, full test program and test workload follow #460.
Credit to @Neutize in #460 for the two vector groups and
normalization budget. Earlier #455 revisions developed the FP8
panels, 16 lower-rate ports, rotating tests, redundant contacts
and aligned singulation. The current revision changes the controller,
bank dimensions, packet layout, cooling and the fifth boundary.
The [previous TP2 study](https://github.com/strongkeep-debug/lamport/tree/bcd6634a2122639e9751c9366c0cac8aa34d1e55/experiments/split_rows)
has the earlier split-row and seal comparisons.
