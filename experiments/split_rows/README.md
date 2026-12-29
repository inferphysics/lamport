# One KV head per stack

[Machine](machine.yaml) · [Prices](../../silicon/n7-split-rows.yaml) · [Search](sizing.json) · [Replay](replay.py) · [Tests](../../tests/python/test_split_rows.py) · [Memory screen](screen/README.md)

**$242.87 per card at 9.796030 ms/token** for Llama-3.1-70B with
32 concurrent requests, 4,096 cached positions, FP8 weights and KV
and BF16 compute. A separate schedule takes **9.906008 ms** including
the current position, finite queues, refresh, append and the output
exchange. The plan has eight devices, TP8, DP1, PP1 and no host spill.

The same card costs **$259.24** with the full serial test time
used in #460. The $16.37 difference is a tester-time estimate.
The new [test circuitry](screen/README.md) checks eight memory
ports at a time and keeps both passes over the arrays. It adds
0.07 mm² per stack within the existing die size.

The [challenge](../../HACKATHON.md#8-design-the-cheapest-chip) scores a
hypothetical design. The figures cover recurring silicon, bonding,
test and package costs in Lamport. There is no board, cooling equipment,
power supply, mask set, software or margin in the price. No physical
timing or fault coverage has been measured.

## Where the saving comes from

The previous two-stack card has 96 memory ports per stack. Keep
192 ports on the card but spread them over eight stacks, one per KV
head. Split a port's 64 banks into two groups of 32. Interleave the
groups across three DRAM planes so a plane change can start while
the current group finishes. The ring carries the two reductions per
layer. None of the cached keys or values crosses the ring.

Here and below a stack means one logic die and the DRAM planes
bonded above it. The eight stacks sit side by side. They use 24
memory dies and eight logic dies in all.

| Fixed layout | Stacks | Planes each | Side, mm | Matched sites | Good fraction | Engine ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Earlier TP2](https://github.com/strongkeep-debug/lamport/tree/bcd6634a2122639e9751c9366c0cac8aa34d1e55/experiments/split_rows) | 2 | 4 | 11.568 | 444 | 0.6270 | 9.86759 |
| [#460 TP4](https://github.com/Neutize/lamport/tree/b7f35d350bca81fd0c8697c636e209e44dba67c1/experiments/parallel_ring) | 4 | 4 | 8.436 | 859 | 0.6969 | 9.92884 |
| This TP8 | 8 | 3 | 6.672 | 1,392 | 0.7674 | 9.79603 |

All three columns below use the same $9,500 N7 logic wafer, $5,992
DRAM wafer, $1,000 bond, 80 µm street and 3 mm edge exclusion.
I reproduced the published TP2 and TP4 searches before changing
anything. TP2 originally used 5 mm exclusion and a flat $10 test,
giving $315.93. With the 3 mm exclusion it gives $307.82 at that fee.

| USD per complete card | TP8 | TP4 | TP2 |
| --- | ---: | ---: | ---: |
| Logic, DRAM and bonding after yield | 228.25 | 250.37 | 269.16 |
| Organic substrate and attach | 8.99 | 7.19 | 6.76 |
| **Subtotal before test** | **237.24** | **257.56** | **275.92** |
| **Eight ports at a time** | **242.87** | **263.24** | **281.82** |
| Short serial interface check | 249.96 | 271.50 | 290.50 |
| Full serial program as in #460 | 259.24 | 282.47 | 301.95 |
| Two full serial programs | 281.23 | 307.38 | 327.97 |
| Flat $10 per stack | 341.49 | 314.95 | **307.82** |

Each of the last five rows gives a total under one test policy.
Use the unrounded numbers in `matrix()`. The TP4 and TP2 numbers
in the first priced row give those designs the same parallelism,
without charging them any extra area. Only TP8 has a circuit and
command trace here. Those comparisons hold site sizes fixed.
The three prices per stack are $0.54, $0.99 and $1.85. On that
basis the saving against TP4 is **$20.37**. Of the **$23.23** saved
under full serial testing, **$20.32** is present before test.
Smaller sites and one fewer bond per stack save $22.12 in fabrication after yield. The extra
package area costs $1.80. The serial test saves another $2.91 after
yield even though twice as many stacks need testing.

The density projections differ. Repacking TP8 at TP4's
[Micron-based estimate](#changing-the-geometry) gives a 6.870 mm side
and **$258.95** with the parallel program. With serial testing it
costs **$276.44**, leaving $6.02 of that lead (unrounded). At the other extreme,
give TP4 the denser memory and remove all avoidable area above its
reported 70.265204032 mm² of active logic. Keeping the 24 µm rim
gives a side of at least 8.43043 mm and about **$282.06** under its
current logic design and serial testing. These are fixed-layout
comparisons. All three designs could change.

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

[Wang et al., §4.2](https://hsienhsinlee.github.io/MARS/pub/3dic12.pdf#page=4)
map parallel built-in test to memory layers. This layout instead
uses the independent ports within a layer. The 24 ports share one
sequencer. Each gets a local generator and comparator. Compare the
same two passes per plane with the serial program, dividing only
array time by eight. Keep all logic time and add serial checks
of the three interfaces at the 1:100 ratio discussed below.

~~~text
one interval       6 × 44.515584 / 50 = 5.34187008 s
total intervals    1 + 2 × 3 / 8 + 3 / 100 = 1.78
tester time        9.5085287424 s
USD per second     0.0382 × 321.943 / 218.056 = 0.05639938
USD per stack      round up 0.536275 to 0.54
~~~

An independent [controller simulation](screen/README.md) issues
16,667,148 page commands and 303 refresh sweeps. The array passes
and a separate address-tag check take an estimated 3.4512 s out
of 4.0064 s at 200 ns per command. Walking patterns and a separate
wire signature check use 0.1171 s of 0.1603 s. This leaves 0.5983 s
of data-test margin plus 5.3419 s for logic and external links.
All timing figures are budgets or simulations. A slower memory
interface, limited test power, setup and repair can use the saving.

Keeping the same port groups through the four scans missed 4,032
of 13,248 synthetic coupling faults between ports. Rotating the
groups caught all 13,248 in that model. The [fault study](screen/README.md#what-the-fault-experiment-tests)
also shows cases the scheme misses. These counts do not estimate
manufacturing yield or the fraction of bad devices shipped.

| TP8 alternative | Test USD per stack | Total USD per card |
| --- | ---: | ---: |
| Six ports at a time | 0.62 | 243.70 |
| Four ports at a time | 0.77 | 245.27 |
| Eight plus three seconds overhead | 0.71 | 244.64 |
| Eight plus ten seconds overhead | 1.11 | 248.81 |
| Two separately billed eight-port runs | 1.08 | 248.50 |
| Eight plus $1 fixed handling | 1.54 | 253.29 |

Only the eight-port case has mapped logic. For the other group
sizes reprice the array time with `grouped_fee(width=...)`.
For extra seconds add time before rounding. Each extra second
per stack adds $0.588 per card before rounding. Repeating the
test under different conditions or using a serial run can
expose other faults. Simply repeating identical stimuli does
not guarantee a better screen.

### Serial controls

~~~text
one interval       6 × 44.515584 / 50 = 5.34187008 s
full program       1 logic + 3 memory + 3 interfaces = 7 intervals
tester time        37.39309056 s
USD per second     0.0382 × 321.943 / 218.056 = 0.05639938
USD per stack      round up 2.108947 to 2.11
~~~

For the full serial program, each interface interval includes a data-path
check and a repeat of the memory test above that interface.
`probe_budget()` checks the traffic for that choice.

* Use local pattern generation and comparison. On a plane, scan
  every 4 KiB page on one port at a time, including spares. Write a
  background. In one ascending pass read and invert. In another
  ascending pass read and restore. Repeat both passes downwards. Read the final
  background. Ten accesses per location on each of a uniform and a
  checkerboard background give 19,845,120 accesses.
* Each access pays a cold 100 ns opening and a 64 ns transfer. After
  at most 15 ms of accesses, including the last block, refresh all
  7,752 groups across the three planes in 775.2 µs. Total **3.422818 s**
  per plane.
* Across a boundary, write and read one page per walking-one and
  walking-zero pattern on each of 1,024 wires per port. This takes
  **17.672 ms** including refresh. It fits together with the second
  array pass in 5.342 s. Testing the external ring at speed, scan of
  the logic, contact, repair, loading, turnaround and retest still
  need engineering estimates. The host bridge only carries commands
  and results in this traffic check.

For a short check, keep every die interval and reserve 1% of one
interval per interface. The relative cost comes from
[Taouil et al., Impact of mid-bond testing in 3D stacked ICs](https://research.tudelft.nl/en/publications/impact-of-mid-bond-testing-in-3d-stacked-ics/)
([text on the interconnect ratio](https://www.academia.edu/47936104/Impact_of_mid_bond_testing_in_3D_stacked_ICs)).
The 53.419 ms window accommodates the walking patterns but drops the
second array pass. Total 21.528 s and **$1.22** per stack. The
corresponding TP4 and TP2 budgets are $2.43 and $4.57, versus $4.34
and $8.16 in the full case. Repeating a full program is a time and
price sensitivity. Extra tests might use different voltages,
temperatures or patterns.

**No escape rate follows from these times.** The short serial
option saves $9.28 against the full serial program per TP8 card.
For example, with $500 of extra loss per escaped bad card, an
increase of 1.86 percentage points in escapes would use up
the saving. This is a break-even calculation only. Real escape
rates would need fault models, coverage and production data.
For the $16.37 saving with the grouped test the same threshold
would be 3.27 percentage points.

The [flat-fee control](https://siliconanalysts.com/analysis/cowos-packaging-cost-chiplet-vs-monolithic-2026)
uses the midpoint of $5–15 per tested chiplet, applied to a stack as
in the earlier TP2 study. Each extra dollar per stack adds $10.4252
to TP8 after yield and $5.7400 to TP4. TP4 beats TP8 above **$4.34**
if a uniform fee replaces the test program, or above **$4.96** if
handling is added to the full serial program. For the eight-port
row the additional handling crossover is $4.35. A flat fee can favor fewer
stacks regardless of how long the electrical checks take.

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
as an exclusion on all four wafers. The cuts and sites must align.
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
1,397 or 1,396. Bill 1,392. A 3 × 4 field occupies 20.256 × 27.008 mm
within the [26 × 33 mm limit](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
This permits partial shots near the boundary and ignores notch and
alignment mark losses. Four sites is a small margin.

The following cost tables use the full serial test as a common
control. For another comparison, use the same eight-port price rule
on both designs and repack TP8 at 0.55511 Gb/mm². That gives
$258.95 against TP4's $263.24, a $4.28 difference before rounding.

| Change one assumption at a time | TP8 USD | TP4 USD | TP2 USD |
| --- | ---: | ---: | ---: |
| Edge exclusion 5 mm | 265.81 | 289.66 | 310.07 |
| Street 200 µm | 267.74 | 289.97 | 308.15 |
| Each bond yields 94% | 267.31 | 294.37 | 314.71 |
| DRAM wafer costs $7,000 | 281.88 | 309.41 | 330.91 |
| Apply DRAM yield independently per plane | 291.63 | 359.34 | 445.11 |

Lamport applies the DRAM factor once and the bond yield per step.
The last row highlights the size of that modeling choice. Further
losses when attaching multiple known good stacks, restrictions on
rework and package-level failures could change the ranking.

## Fitting the memory

[ATLAS, Table 3](https://arxiv.org/pdf/2604.08044#page=7) gives
2 KiB rows, 1,280 rows per bank, 32 banks in an active logical row,
1,024 pins per channel and 0.5 Gb/s per pin. Use **1,292** rows per
bank here, 12 more than that reference. Each port has two 32-bank
groups on each of three planes. Select one physical bank at a time
on the shared data wires. There is no bandwidth multiplier for extra
planes.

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

* **One bank.** `1292 × 2048 × 8 × 0.83 × 10⁶ / (0.59 × 2³⁰)`
  gives 27,733.75 µm². Allocate 138 × 202 = 27,876 µm². At this
  partition the fixed bank needs at least 0.58699 Gb/mm².
* **One port.** Put two 8 × 4 blocks around a 1,104 × 36 µm pad
  strip. Total height 1,652 µm within 1,656. Use a 3 µm grid per
  Wang et al. and [Arnaud et al.](https://doi.org/10.1557/mrc.2020.77).
  Of 368 × 12 sites, leave a guard row and column on each side.
  This fits 28 × 10 groups of 13. Each has four signals, four
  supply, four return and one spare. That gives 1,120 signals,
  exactly 1,024 data and 32 commands and clocks per plane. For
  example, reserve 11 row bits, six bank bits and one group bit
  within each 32. Signals for planes above must pass through the
  lower planes. Via keep-outs, repair and current density need a
  routed design.
* **One plane.** Six columns and four rows of ports occupy
  6,624 × 6,624 µm. Leave 24 µm at every edge, including a seal
  comparable to the 20 µm example in
  [US20200185337A1](https://www.freepatentsonline.com/y2020/0185337.html).
  The resulting 6.672 mm square holds
  `24 × 64 × 1292 × 2048 = 4,064,280,576` bytes per plane.
  Three planes per stack give 12,192,841,728 bytes. The whole card
  has 97,542,733,824 physical bytes.

### Changing the geometry

`footprint()` tries integer bank widths and sufficient integer
heights with aspect ratio at most two. It repacks the bond strip
with guards, rounds up to whole pitches and adds both rim widths.
Use the indicated side with `card()`, keeping the logic minimum.
For TP4's proxy use the [16 Gb, 37.47 mm² Y52P](https://www.techinsights.com/blog/micron-d1b-lpddr5x-dram-transistor-characterization-report)
with the [1.30× projection](https://www.mouser.lt/pdfDocs/1-gamma-technology-brief.pdf#page=1)
from bits per wafer to density, `16 × 1.30 / 37.47 = 0.55511`.
None of these repacks proves timing on another technology.

| One change | Side, mm | USD/card |
| --- | ---: | ---: |
| 0.58 Gb/mm² | 6.726 | 263.95 |
| 0.57 Gb/mm² or 86% retained area at 0.59 | 6.792 | 269.61 |
| Same density proxy as TP4 | 6.870 | 276.44 |
| Keep the whole source die at 0.59 | 7.302 | 316.27 |
| Twice as many bond groups | 6.726 | 263.95 |
| 4 µm pitch | 6.720 | 263.28 |
| 6 µm pitch | 6.888 | 278.02 |
| 50 µm rim | 6.724 | 263.76 |

Why stop at three planes? Hold the logic and raw byte count fixed.
Even allowing zero bond-strip area, a plane needs at least
`12192841728 × 8 × 0.83 / (0.59 × 2³⁰ × d)` mm². Take the larger
of that and 43.762894208 mm² of logic. Add 0.048 mm to the square
root and reprice with d bonds and `1 + 2d` test intervals. The
floors for two, three and four planes are **$289.36, $258.51 and
$333.18**. Beyond three, logic sets the size while each extra plane
adds a wafer and a bond. These are bounds for this layout only.

## Addressing and capacity

`locate()` and `inverse()` implement a bijection between 4 KiB pages
and pairs of bank rows. Each stripe contains one page per port.

~~~text
stripe, port = divmod(page, 24)
row, offset  = divmod(stripe, 96)
pair         = offset % 32
plane        = [0, 2, 1][(offset // 16) % 3]
banks        = pair, pair + 32
~~~

A page takes 32 ns from each bank. Open 16 pairs together for a
64 KiB group. The plane sequence is 0, 2, 1, 0, 2, 1. The second
group on a plane uses its other pairs. `walk()` round-trips both
banks for all 2,976,768 addresses, including the unused rows.

The engine places **11,504,713,728 B** per stack in DRAM. Its
per-layer count is 26,112 pages of projection weights, 8,192 pages
of K and V and four pages of norms. The two untied tables add
32,064 pages each. The physical schedule rounds up as follows.

| Storage per stack | 4 KiB pages |
| --- | ---: |
| 80 layers × 1,431 stripes × 24 | 2,747,520 |
| Two tables × 1,339 stripes × 24 | 64,272 |
| Table metadata, two stripes | 48 |
| 96 extra positions per request | 15,360 |
| **Total** | **2,827,200** |
| Usable after the 5% reserve, rounded down | 2,827,929 |
| Unassigned whole pages | 729 |

Each layer starts with one stripe for two BF16 norms (32,768 B),
four-byte scales per 128 × 128 weight or KV block (34,304 B),
rotary data (16,384 B) and 256 B of tail scales. The 83,712 B fit
in 98,304 B. End with 16 pages of padding. Each vocabulary shard
rounds 16,032 entries to 16,064, padding 32. Its 32,128 pages need
another eight for stripe alignment. The two 64 × 126 scale tables
and a final BF16 norm fit together in one stripe. Two full stripes
are charged. The active layers and tables leave no room to expand
either vocabulary table to BF16.

A tail page holds 16 positions of 128 K and 128 V bytes for one
request. For each 16-position block, store requests 0 through 31
consecutively. Start offsets modulo 24 are 0, 8 or 16. Every append
therefore touches two stripes. Position 4,096 begins a clean page.
The extra 96 positions are a capacity reserve. The timing applies
at the specified context only. The tail ends eight stripes into row
1,227. A repair scheme must work with the physical spares outside
the usable 95%.

## Logic and power

| Per stack | mm² | Calculation |
| --- | ---: | --- |
| 14 BF16 panels | 19.250 | 14 × 32 × 64 × 44 / (4 × 128 × 128) |
| 24 parallel memory controllers | 7.500 | 24 × 5 / 16 |
| One sequencer and three vector groups | 7.420 | 3.67 + 3 × 1.25 |
| One non-core allowance | 4.570 | 800 / 16 − 45.43 |
| 4.5 MiB SRAM | 1.293 | 4.718592 × 0.274 |
| Nine slices and three auxiliary blocks | 3.660 | 183 × 0.02 |
| [Memory test circuits](screen/README.md#hardware-boundary) | 0.070 | 24 worst lanes and one controller, rounded up |
| **Active logic / available** | **43.763 / 43.877** | 6.624 mm square |
| Rim | 0.638 | 6.672² − 6.624² |
| **Total / bonded site** | **44.401 / 44.516** | 6.672 mm square |

The area per MAC is from
[TPUv4i, Tables 1 and 7](https://www.cs.cmu.edu/~18742/papers/Jouppi2021.pdf).
Price 11% of a 400 mm² upper bound for four 128 × 128 arrays.
At 2 GHz each 32 × 64 panel has 8.192 TFLOP/s of BF16 throughput.
The clock is a transfer from [Tesla D1, slide 13](https://hc2024.hotchips.org/assets/program/conference/day2/17_HC2024_Tesla_TTPoE_v5.pdf#page=13).
TPUv4i runs at 1.05 GHz. Smaller panels, higher clock, steering,
data conversion, accumulators and wiring must fit together here.
The available **0.1145 mm²** is about 0.26% of the active square.
It would be easy to spend that margin in routing.

Use [ATLAS, Tables 3 and 4](https://arxiv.org/pdf/2604.08044#page=10)
for controller, vector, sequencer and fixed fabric inputs. The
controller scaling is 24/16 of the 5 mm² reference. The 32-channel
Stratum comparison gives 10.04 mm². At that rate 24 channels need
7.53 mm² and still fit. Charging two whole 16-channel controllers
adds 2.50 mm². Common memory functions, scan logic and routing
must fit these allowances. With the same panels the following are
costs of enlarging the site, recomputing test duration and rounding
the side up to the next µm.

| Logic change | Side, mm | USD/card |
| --- | ---: | ---: |
| Double SRAM area | 6.761 | 266.86 |
| 10% more panel area | 6.808 | 270.92 |
| 5% more of all active logic | 6.827 | 272.63 |
| Two full controllers | 6.850 | 274.68 |
| Another sequencer | 6.936 | 282.20 |
| Two full controllers plus 10% more panel area | 6.990 | 287.25 |

The [power model](../../silicon/n7-split-rows.yaml) gives **56.13 W
per stack**, 449 W across eight stacks. Charge 8.96 W static including
the sequencer, three vector groups and
two fabric allowances. Count SRAM at the full 6,656 GB/s and all
nine link slices at their raw rates in both directions. The peak
estimate is 126 W/cm². With all DRAM pins active at 0.88 pJ/bit
instead of the effective rate at 0.77, the increase is 1.94 W.

Use [Feng et al.'s microchannel heater result](https://doi.org/10.1109/ITherm55375.2024.10709474)
of 10.8 mm² K/W. Add three [hybrid interfaces](https://doi.org/10.3390/electronics14132682)
at 1.2 each and [250 µm of silicon](https://arxiv.org/pdf/2612.32492#page=3)
at 130 W/(m K). A 25 °C inlet, 10 K hot spot allowance and an
[85 °C limit](https://arxiv.org/pdf/2604.08044#page=9) leave
`50 × 44.515584 / (10.8 + 3 × 1.2 + 250 / 130)` W. Round down to
136.35 W. The model gives **55.58 °C** at nominal power and 56.29 °C
at the higher DRAM power. The [27 mm² K/W alternative](https://doi.org/10.1016/j.applthermaleng.2019.114535)
gives **76.01 °C** at nominal power. A 35 °C inlet then exceeds 85 °C.
The transfer from a heater to eight stacks needs real flow and
hot-spot data, including local array heating and refresh.

## Replay of one decode step

The [replay](replay.py) schedules memory commands, queues and
consumers, retaining Lamport's compute, read, collective and host
floors. The [tests](../../tests/python/test_split_rows.py) check
the trace independently. All times below are engineering budgets.
The schedule does not simulate gates, transistor behavior or
quantization accuracy. The silicon file contains 27 estimates,
eight paper values and one vendor value, with four published
ranges at their midpoints. The machine itself is marked `assumed`.

### Row commands, queues and refresh

Every port has one data path at 64 B/ns. A first opening, or a
restart after a barrier, pays the full 100 ns from the stock
machine. On a transition, issue the next precharge and activate up
to 64 ns early, on a different plane with an available queue slot.
A 96-stripe period takes `96 × 64 + 6 × (100 − 64) = 6,360` ns.
That would supply 1,483.83 GB/s. Use 1,440 GB/s, 15/16 of the raw
rate, in the machine. The trace charges all individual openings
including those for partial groups. Simultaneous commands and
data, the 100 ns budget and activation current need validation.

Use 20 groups of 24 single-port SRAM banks with one 4 KiB page per
bank. Write stripe k to group k modulo 20. The writer needs the
last reader of k−20 to finish and two ns to return the credit.
Hold all banks involved through a packet. With no free slot the
writer waits, even before an early opening. The reader waits two
ns after the last arriving burst, then allows 5 ns for SRAM and
7 ns for steering, decode and broadcast. Consecutive reads can use
the pipeline back to back. There are 312,030 ns of writer waits
across 80 layers, mostly concurrent with consumption.

The busiest bank supplies 4 KiB in 32 ns, or 64 B per 2 GHz cycle.
For example, gang eight single-port 64-bit slices of 64 rows each.
This is a speed and density requirement. The area input is a
[high-density SRAM macro](https://www-vlsi.es.kit.ac.jp/thesis/doctor/pdf/yokoyama.pdf#page=111).
For comparison [Clinton et al., ISSCC 2018](https://doi.org/10.1109/ISSCC.2018.8310253)
report 4.4 GHz on a high-current macro at 1.115 V and −40 °C.
Those conditions provide no guarantee at this density or temperature.

The first reduction per layer follows the output projection, the
second follows down. During each, stop the DRAM stream and refresh
25 groups at 100 ns each across all ports in parallel. Keep any
unread suffix in SRAM. After the first 2,500 ns the next opening
can proceed cold during the remaining reduction time. The layer ends
with the second reduction. Use a repeating schedule of 8,000 visits
in 320 reductions over two decode steps, touching every one of
`3 × 2 × 1292 = 7,752` groups and repeating the first 248. Even
one extra step of jitter fits the
[32 ms retention target, p. 8](https://assets.eyeknowhow.de/media/downloads/2023/12/20/NewFeatures_in_LPDDR5_20231224.pdf#page=8).
This needs custom refresh commands. During idle, prefill, thermal
excursions or longer stalls the controller must refresh independently.

One sequencer broadcasts to all ports, with counters at each
endpoint. A reader slot starts a packet with its active mask. A
writer slot carries separate enables for the row command and
burst. The starts are binned at 1 ns. Across all 32 stripe phases,
`control()` counts 2,131 reader and 1,463–1,466 writer ticks,
including the first refresh barrier. Three to thirteen ticks need
both slots. No tick requires two openings, two burst starts or two
read starts. The second refresh has the reader idle. The separate
head trace uses 2,304 reader and 1,357 writer ticks before gathers.

### Local storage and traffic

With the 5% reserve, 4.5 MiB of SRAM gives 1,094 whole pages.
Reserve 480 for the FIFO, 128 for the residual, 32 for two 64 KiB
peer chunks and 24 for metadata. Reuse the remaining space across
phases. Read table metadata separately from the layer metadata.

| Phase | Additional pages at peak | Total |
| --- | --- | ---: |
| Dense | 128 normalized inputs, 128 partial output, 56 intermediate, two 28-page FP32 tiles | 1,032 |
| Attention | 16 Q, 128 inputs, 32 numerator, 4 stats, 16 QK, 8 probabilities, 16 PV, 2 new KV, 16 output | 902 |
| Vocabulary | 128 inputs, 56 FP32 tiles, 8 × 14 pages of logits | 960 |

The two table-scale grids and final norm occupy 80,896 B and fit
the 24 metadata pages. Keep the extra head padding masked. Consume
each gathered wave as it arrives before recycling its buffers.
The remaining space must also cover counters and control state.

Charge the sum of 1,536 B/ns of incoming bursts, 2,048 B/ns of FIFO
reads and 3,072 B/ns of local traffic. Dense needs at most 14 × 128
B/ns of FIFO rate plus 128 B/ns local input. During attention the
two 16-page runs in each 64 ns half can hit the same port, always
in distinct groups. This needs at most 32 × 64 B/ns. Allow 512 B/ns
each for score forwarding, PV forwarding, numerator reads and
numerator writes. Q and the two probability directions take 256
each, leaving 256 for stats and fresh KV. The extra paths require
banking and direct forwarding from alternating accumulators.

### Dense products

Each panel holds 32 rows of 64 outputs and accumulates in FP32.
For every 64-wide step of K, broadcast inputs and deliver one
64 × 64 FP8 page per active panel. Store weights in wave, step and
panel order. Each step takes 64 clocks, or 32 ns. Add 31 + 63
clocks of fill and drain and 12 ns per wave. The machine retains
0.7 decode and 0.6 attention efficiency as separate engine floors.
The packet schedule assumes continuous issue only inside a tile.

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
347 ns. Charge 1,024 ns separately for final normalization.

As in [#454](https://github.com/inferphysics/lamport/pull/454),
use finite E4M3FN and power-of-two scales, here 2⁻³² through 2³².
Handle zero, normalize subnormals and shift the exponent on BF16
expansion. Use fixed scales for the tail per request and K or V.
This needs hardware conversion. A general multiply per stored byte
would exceed the vector budget. Calibration and clipping are untested.

### Attention including the current position

Group eight requests at a time. On each stack every request has
eight query heads and one KV head. Visit groups 0 to 3 at each of
32 windows of 128 positions. Use 128 cached packets and four final
packets with one valid position each, masked and supplied from SRAM.

At tick i run QK for i, transform scores for i−1, multiply by V for
i−2 and merge for i−3. Omit out-of-bounds stages and stall all
stages for late data. The four-tick reuse interval lets the merge
finish before the same group returns. Lay out cached pages in
consumption order, starting K0, K1, K2, V0, K3, V1 and ending
K127, V125, V126, V127. Each packet of K or V takes 32 pages.

* **Products.** Give four panels each to QK and PV. Split a panel
  into four paths of 8 × 64 MACs. Assign two paths per request.
  Each path reads two pages in succession at 64 B/ns, issuing on
  alternate MAC clocks. Use transposed K and row-major V. With
  12 ns of steering, 256 clocks to inject and 70 clocks to drain,
  the requirement is 175 ns.
* **Scores.** Each 64 × 128 tile takes 8,192 scores. Model seven
  FP16-equivalent operations per value for scaling, maximum, shifts,
  exponential, summation and conversion. One 480 GOP/s vector unit
  takes 120 ns plus 48 ns depth. This assumes pipelined reductions
  and exponentials. Stripe the BF16 probability tile over 128 banks
  by `(row + column) % 128`. Ping-pong buffers separate row writes
  from column reads.
* **Merge.** When the maximum changes, scale the old numerator and
  denominator by `exp(old_max − new_max)` before adding the new
  weighted values and weight sum. Charge two operations per
  numerator element in FP32, 69 ns on a half-rate 240 GOP/s block
  plus 39 ns overhead. Use the third vector group for scalar work.
  The test checks the recurrence against a dense 4,097-position
  example in double precision.
* **Drain.** Count 135 ticks of 176 ns before stalls, including the
  last merge. Divide by multiplying by prepared reciprocals and cast.
  The 32,768 elements need 46 ns at 720 GOP/s. Budget 64 ns of
  traffic at six bytes per element plus 64 ns overhead.

## Interconnect and timing

Place two rows of four stacks on one organic substrate. At a 1 mm
gap the inner rectangle is 29.688 × 14.344 mm. Put the peer links
on opposite sides and the host link on an outer edge, rotating the
second row by 180°. Connect adjacent stacks along each row. Turn
round outside the two ends to close the ring. For instance, a 4 mm
outward detour and 7.672 mm between centers need about 15.7 mm
before escape and length matching. Keep each route under 50 mm.
The charged substrate area is 1,424.5 mm². A 44 × 32 mm envelope
would allow those detours.

Use the simultaneous bidirectional Turbo proposal from the
[ODSA BoW presentation, slides 3–6, 12 and 15](https://146a55aca6f00848c565-a7635525d40ac1c70300198708936b4e.ssl.cf1.rackcdn.com/images/19c496c4b550cc30f4bed90fe2f7163ecd8dae0e.pdf),
following #460. One slice sends 16 wires at 16 Gb/s each way.
Allow 90% payload. Four slices give 115.2 GB/s **per neighbor and
direction**. With two neighbors the aggregate send rate is 230.4
GB/s, with equal receive rate. A ninth slice carries the 12 GB/s
host connection. None of the stored weights or KV uses that link
during the step.

At 130 µm pitch fit 50 × 50 positions inside the rim. Give every
slice 9 × 3 positions for 16 data, two clock, one mode and eight
power and return pads. Include a 4 × 3 block for each of three
sets of four auxiliary signals and their supply and return. Each
peer link uses 40 columns, the host uses 13. **279 positions,
183 signals**. The placement check excludes overlap. Area is
charged at 0.02 mm² per signal and energy at 0.7 pJ per raw bit,
including host headroom. This needs the proposed physical layer.
Unidirectional slices, error correction, longer traces or a stricter
power grid would require new checks.

The 80 ns hop is an explicit target for a direct link with fixed
routing and streaming reduction. Slide 6 gives a PHY target of
less than 30 divided by Gbaud. As a separate reference the
[BoW PHY specification, p. 6](https://www.opencompute.org/documents/bunch-of-wires-phy-specification-pdf/#page=6)
targets under 5 ns between logic interfaces without FEC. Neither
value measures a complete reduction hop. Allocate 5 ns to the
link, 24 ns for two local steering pipelines, 32 ns for the
reduction and retiming path and 19 ns of control slack. There is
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
14 × (80 + ceil(32768 / 115.2)) + 96 = 5,206 ns
~~~

The two 64 KiB chunks in SRAM alternate. Apply RMS statistics only
to completed values, including the local completed chunk.
Use the remaining vector capacity for the incoming partial sums.
No partial value needs to wait for all 524,288 bytes to arrive.

### From the engine to the trace

Each layer retains the larger of the engine's compute/read floor
and the replay body. Likewise retain the larger collective time.
The first exchange is inserted in the trace for refresh and
dependency checks, then subtracted once from the body before
comparison. The final exchange follows that body. Keep the full
660 µs CPU charge and 80 × 5 µs layer overhead.

| Time added to the engine | µs per step |
| --- | ---: |
| Body of 97,756–97,856 ns against 97,687.2 ns | 7.464 |
| Two 5,206 ns reductions against 10,204.44 ns per layer | 16.604 |
| Two append stripes × (100 + 64 + 24) ns × 80 | 30.080 |
| Input lookup and exchange, table metadata and final norm | 12.190 |
| All vocabulary gathers | 43.639 |
| **Total added** | **109.977** |

For each input token the two 4 KiB halves occupy adjacent ports
in one stripe because the table begins on a stripe and 24 is even.
Serialize 32 random pairs at 176 ns each, exchange the distributed
inputs in 5,206 ns, read two metadata stripes at 164 ns each and
pay 1,024 ns for the final norm.

The output head runs for 92,578 ns with cold restarts between
waves, keeping any unread suffix. Retain the longer 104,698.78 ns
engine floor for 16,032 real outputs. After each wave stop both
producer and consumer of weights. Gather the logits over seven
rounds, with half the data on each ring. A wave of n panels costs
`7 × (80 + ceil(4096 n / 230.4)) + 128` ns including cast and
drain. The largest wave collects 458,752 B including the local
share. Stream it to the on-card consumer and reuse that space.
There are 8,224,768 B of BF16 logits including padding across all
waves. For example a streaming maximum needs about
115.2 comparisons/ns at the full receive rate, with the local
share available during casting. Host sampling or transferring all logits off the card is
outside this workload.

### Timing limits

The [replay](replay.py) changes one condition at a time except
where stated. The engine floor is recomputed for changes in
bandwidth, clock, panel count, link or device capacity.

| Change | Engine ms | Schedule ms |
| --- | ---: | ---: |
| 14 panels, 24 ports, 80 ns hop | 9.796030 | **9.906008** |
| 13 panels | 10.007066 | 10.111046 |
| Three slices per neighbor | 10.008416 | 10.130554 |
| 100 ns hop | 9.840830 | 9.953608 |
| 200 ns hop | 10.064830 | 10.191608 |
| 48 ns opening lead | 9.796030 | 9.975328 |
| 32 ns opening lead | 9.796030 | 10.045028 |
| No early openings | 10.022844 | 10.220888 |
| Refresh outside exchanges | 9.796030 | 10.306008 |
| Read, modify, write the append | 9.796030 | 9.932248 |
| 182 ns ticks | 9.796030 | 9.970808 |
| Eight operations per score | 9.796030 | 10.003208 |
| 70% issue within each dense tile | 9.796030 | 11.642641 |
| 66 ns bursts | 9.796030 | 10.046156 |
| 1.90 GHz | 9.823666 | 10.086478 |

### Keeping the stock 200 ns hop

Adding slices stresses pad placement. Instead, leave all the link
hardware unchanged and add **two memory ports** per stack. A
second sizing run with the serial test gives **$263.09**, **9.695101 ms** in Lamport
and **9.861168 ms** with the same replay. Even adding a read before
the append and using eight operations per score together gives
9.984608 ms. This is a separate sensitivity case.

Use 26 ports, 1,193 rows and 32 pairs on each of three planes.
Arrange 13 × 2 port fields of 513 × 3,333 µm. In each use two
4 × 8 blocks of 128 × 203 µm banks around a 72 µm strip. The
13 columns take 6,669 µm plus 48 µm of rim. At 3 µm pitch the
guarded strip holds 13 × 22 groups of 13, six groups above the
280 required. The bank blocks plus strip take 3,320 µm of height.

The queue uses 520 pages. Scratch peaks at 1,074 pages and the
layer takes 1,321 stripes. Round each layer's 192 tail pages to
eight stripes for the first append. The layout consumes 2,828,644
pages of the 2,828,841 usable. Use the same wave and packet order.
The [extra-port test](../../tests/python/test_split_rows.py) checks
both the geometry and all starting phases. The timing result is
specific to the first append. Later offsets on this wider layout
can touch three stripes and would need a revised append budget.

To rerun the wider control make these substitutions on copies of
the machine and price files, then repeat the same sizing command.

| Field | Value |
| --- | ---: |
| Card hop | 200 ns |
| Stack capacity and rate | 12,196,773,888 B and 1,560 GB/s |
| SRAM rate | 6,784 GB/s |
| Layer density | 90,110,006.565216 B/mm² |
| Fixed area with adjusted rim | 12.702528 mm² |
| Memory interface | 8.125 mm² per 1,560 GB/s |
| Static and cap | 9.04 W and 138.20 W |
| Test | $2.14 |

Peak power is 57.17 W. This control carries the same 0.07 mm²
test allowance and would need a different sequencer and group
schedule for parallel testing. The floorplan needs validation.

## Reproduce

I ran the sizing and replay on a Ryzen 7 7800X3D under Ubuntu on WSL2,
Python 3.11.16, Rust 1.101.0, a release build of Lamport 0.5.0 on
[332297a](https://github.com/inferphysics/lamport/tree/332297ae82a11eb10b1499893ad4f6b5b676a628)
with this study. This is a CPU simulation. No weights, GPU
driver or external inference server are needed.

~~~sh
uv sync --locked --python 3.11 --no-install-project
uv sync --python 3.11 --frozen --no-build-isolation-package lamport
uv run --no-sync lamport size --model models/llama-3.1-70b \
  --machine experiments/split_rows/machine.yaml --prices silicon/n7-split-rows.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 --weights fp8 --kv fp8 \
  --compute bf16 --mode engine --jobs 1 --vary level.card.devices=1,2,4,8 \
  --vary peak.bf16=81.92e12,90.112e12,98.304e12,106.496e12,114.688e12,122.88e12,131.072e12,139.264e12 \
  -o experiments/split_rows/sizing.json
uv run --no-sync python experiments/hackathon/score.py chip \
  experiments/split_rows/sizing.json silicon/n7-split-rows.yaml
uv run --no-sync python experiments/split_rows/replay.py
uv run --no-sync pytest -q tests/python/test_split_rows.py
~~~

The sizer evaluated 11 of 32 combinations. `test_full_grid`
examines them all with explicit engine searches. No plan is returned
for one device. Two or four need host traffic and miss
the target. At eight devices 10–13 panels miss and 14–17 pass.
Panel 15 takes logic past the memory footprint and raises cost
to $250.22. The full layout and program are for 14 panels.
Keeping test cost fixed for the larger losing points is favorable
to those points.

For the test table use `matrix()`. The default `card()` uses the
full serial control. Call `card(test=grouped_fee())` for the selected
program. To check a single change to
test price, copy the price file, replace `wafer_bonded.test_price`
with the derived budget and its source, and regenerate the sizing
output. `card()` recomputes cost without the engine. For example,
from the repository root, after installing the project as above,

~~~sh
uv run --no-sync python - <<'PY'
from experiments.split_rows.replay import card, footprint, grouped_fee, probe_budget

print(card(test=grouped_fee()))
print(probe_budget(24, 32, 3, 1292))
for args in [(6.672, 8, 3), (8.436, 4, 4), (11.568, 2, 4)]:
    print([card(*args, **kw) for kw in (
        {}, {"edge": 5}, {"street": .2}, {"bond": .94},
        {"wafer": 7000}, {"independent": True})])
for geometry in ({"density": 16 * 1.30 / 37.47}, {"pitch": 4}, {"fraction": 1}):
    side = footprint(**geometry) / 1000
    print(side, card(side))
PY
~~~

To compare the published grids use the pinned TP2 and TP4 links
in the first table. Use each revision's machine file, price file,
grid axes and job count (one for TP2, two for TP4) with the same
model, formats and target. Both grid files matched byte for byte
on the build above. Only the input data is needed from those
revisions.

Thanks to #144, #162, #176, #178, #215, #216, #344, #377, #394 and
#414 for the cost and architecture work, #421, #437 and #448 for
density, wiring and packing, #440 for finite queues, #442 for
comparing card layouts and #454 for pipelined attention, conversion
and accumulator accounting. The opposite ring streams, BoW reference,
3 mm edge source, full test program and test workload follow #460.
The [previous TP2 study](https://github.com/strongkeep-debug/lamport/tree/bcd6634a2122639e9751c9366c0cac8aa34d1e55/experiments/split_rows)
has the earlier split-row and seal comparisons.
