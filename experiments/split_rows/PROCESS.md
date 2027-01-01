# Cost and process limits for four memory planes

[Design](README.md) · [Prices](../../silicon/etched-rows.yaml) · [Field placement](singulation.py) · [Recompute](replay.py)

## Price per card

The price is per eight-stack card in the [challenge model](../../docs/design/silicon-cost.md).
The primary sources and classifications are in the [silicon file](../../silicon/etched-rows.yaml).
Use an equal-area square for gross sites in the engine, then check
the actual rectangles against a [field map](singulation.py).

~~~text
A = 3.000 × 5.904 = 17.712 mm²
r = (150 − 2) / (√A + 0.0125)
N = floor(π r (r − √2)) = 3,706 sites per 300 mm wafer
W = 8576 + 2 × (5308 + 1285) = 21,762 USD per wafer set
G = 0.969 × 0.99 × 0.995² × (1 + 0.09 A/1000)⁻²⁰ = 0.919962563
P = 8 × 0.025253 × A = 3.578249 USD
C = 8 × (W/N + 0.37) / G + P = 57.859582 USD
~~~

At the same area, rates and test time, perfect yield gives
**$53.52**. These are recurring silicon, test and package
estimates. They exclude the cooler, board, power supply, masks,
software, licensing, labor beyond the unit rates and margin.

### What goes into a wafer set?

* Take the midpoint of the [$7,000–9,000 SF7 range](https://siliconanalysts.com/data/wafer-pricing)
  as in #474. Add three times the [SavanSys two-layer price,
  p. 11](https://www.semi.org/sites/semi.org/files/2025-06/16_Jekaterina%20Viktorova%20NEW.pdf#page=11) of $192 per 300 mm wafer equivalent to both
  endpoints. This pays for six layers of redistribution on
  the exposed back of the outer memory wafer. The power planes require thick copper.
  Pricing them like 2/2 µm semi-additive wiring could miss
  substantial cost.
* Add two wafer-to-wafer bonds at [$1,000 each](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
  Pay for two via processes through the memory wafers. Each
  has to support 5 µm supply vias and 2 µm signal vias. Start at the
  [EMC-3D $190 estimate](https://www.globenewswire.com/news-release/2008/09/04/1249660/0/en/emc-3d-consortium-develops-process-and-cost-model-for-interconnect-thru-silicon-via-or-itsv-tm-structures.html) for 5 µm vias.
  [CPI-U](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm)
  gives $190 × 321.943 / 215.303 from 2008 to 2025. Round up
  to $285. See also the [stack cost analysis](https://link.springer.com/article/10.1007/s10836-011-5270-3).
  The finer, shorter vias on memory and the area covered differ.
  Some charges could overlap thinning or metal in another quote.
  See the [signal and power requirements](ARRAY.md#external-connections).
* For the two memory wafers use the process estimate below.
  The [periphery](ARRAY.md#circuits-under-the-cells) must
  fit on each memory wafer. A separate $5,992 peripheral wafer
  per memory wafer, each with a $1,285 join and via module, plus two further
  join losses, would give $92.90 before any extra device loss.

All wiring charges enter before yield. Omitting explicit via
and redistribution charges gives $55.17, adding just vias $56.51
and doubling both charges $60.55. If the smaller holes need a
second module at $285 on both wafers, the result is $59.20.
The process needs aligned openings, diffusion barriers and
planarization compatible with both wafer faces.

### Memory wafer price

Estimate a **mature production cost** for the two memory
wafers. Model purchased logic at a foundry price and memory
at manufacturing cost in an integrated supply chain. A customer
buying finished stacks should expect other terms.

1. Read the 16 Gb DDR5 **production cost** lines in
   [TrendForce and KGI Research, April 30, 2025, Fig. 13](https://www.kgi.com.hk/en/-/media/files/kgishk/research-reports/tw-reports/2024/01/memory-sector_30042025.pdf#page=6).
   The figure separately shows the contract price and cash
   cost. Use the solid 1α production line at about $2.0.
2. Take the 53.27 mm² **full** die size for an
   [SK hynix 16 Gb DDR5 D1a, final paragraph](https://www.techinsights.com/ko/node/51799).
   This supplies a geometry for the technology generation,
   without assuming the analyst used that particular product.
   Charge a full unit cost for every equivalent piece of
   a 300 mm disk, including sites lost at edges, in streets
   and to defects. This deliberately overcounts saleable units.
3. [Applied Materials, p. 16](https://ir.appliedmaterials.com/static-files/2e2e3831-97bb-439c-a469-14b855b6d4f0#page=16)
   compares wafer fab equipment spending per wafer start.
   Use the ratio of 3D DRAM to D1a on **all** cost, including any
   non-fab content embedded in the unit estimate.

~~~text
ceil(π × 150² / 53.27) × $2.0 × 2.0/1.0 = $5,308
~~~

**Reproducing the graph reading.** Extract the 1,406 × 974
pixel image on page 6 (Image46). Count from the top left
starting at zero. Across columns 880–1,325 the $9, $6 and $3
gridlines center at rows 195.5, 234 and 272.5. Extrapolate
$0 at 311. The solid blue line (RGB 34, 85, 164) occupies rows
284–287. Its center gives (311 − 285.5) × 3 / 38.5 ≈ 1.99.
The dashed blue 1β production line around row 289 gives ≈ 1.71.
Use the nearest tenth of a dollar. These are readings of
single lines. The source gives no price interval for either
line. A one-pixel read error corresponds to about $0.078 per
die. The table below varies the primary price by ±10% as well.

**Independent checks.** A [Micron 1β DDR5 part, Y52K](https://www.techinsights.com/ko/node/57875)
has a 36.00 mm² full die. The same method gives
ceil(π × 150² / 36) × $1.7 × 2.0/1.1 = **$6,070.55**. This
uses a denser reference and the less distinct dashed line.

Check the scale against [Nanya's 2025 statement of operating costs,
PDF p. 74](https://cdn.financialreports.eu/financialreports/media/filings/52061/2026/RNS/52061_rns_2026-04-07_8fac942b-9bfd-4553-a481-6f68df2f53a7.pdf#page=74).
Use manufacturing costs before inventory changes, other costs
and work stoppage in thousands of NT dollars. The [2025 ESG
report, p. 130](https://www.nanya.com/ESG/storage/file/967508ca-aad4-41bd-b337-12c56638caf1#page=130)
shows 665 thousand 12-inch raw wafers in and output capacity of
644 thousand. Use the smaller denominator. At the [annual rate
of NT$31.166/USD](https://www.cbc.gov.tw/en/cp-480-1879-66035-2.html) this gives

~~~text
(44,749,462 + 99,449 + 581,627) / 644 / 31.166 = $2,263.50
$2,263.50 × (5992 / 3677) × (2.0 / 1.5) ≈ $4,918.11
~~~

The second line treats all capacity as 20 nm, scales to 10 nm
with [AccelStack sections 20 and 10](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
and then scales D1d to 3D DRAM. Capacity, starts and good units
differ. The [product mix includes 20 nm and 1B](https://www.nanya.com/ESG/storage/file/967508ca-aad4-41bd-b337-12c56638caf1#page=13).
The equipment base is mature. [PDF p. 32](https://cdn.financialreports.eu/financialreports/media/filings/52061/2026/RNS/52061_rns_2026-04-07_8fac942b-9bfd-4553-a481-6f68df2f53a7.pdf#page=32)
shows accumulated depreciation and impairment of 196,569,345
on gross machinery of 243,215,675. This is a check on scale
with substantial uncertainty in both directions.

### What if the process costs more?

The equipment chart does not specify depth. Equipment intensity
misses differences in cycle time, materials, depreciation and
yield. Applying it to a new stack with 128 levels and logic under
the cells is the largest uncertainty here. Starting from $5,992
for the AccelStack 10 nm example and applying 2.0/1.5 gives
$7,989.33 per memory wafer and **$70.44** per card. Even on the
1β basis, combining two via processes per wafer, independent
wafer losses and two test conditions gives **$69.02**. Both
exceed the $68.18 comparison.

| USD per memory wafer | USD per card | Extra 1% stack loss | Extra 5% |
| ---: | ---: | ---: | ---: |
| 4,777.20 (−10%) | 55.37 | 55.89 | 58.09 |
| 4,918.11 | 56.03 | 56.56 | 58.79 |
| **5,308** | **57.86** | 58.41 | 60.72 |
| 5,838.80 (+10%) | 60.35 | 60.92 | 63.34 |
| 6,070.55 | 61.44 | 62.02 | 64.48 |
| 7,110 | 66.32 | 66.95 | 69.62 |
| 9,346 | 76.81 | 77.55 | 80.66 |

**Cross-check by bit.** [ASM Investor Day 2021, slide 49](https://www.asm.com/media/bmqmre3a/asmi-investor-day-2021-presentation.pdf#page=49)
plots a possible path to 128 stacks. The illustration uses
silicon and SiGe. Read the 2029 point at about 0.46 per bit
relative to D1z, versus about 0.95 for D1a. A forecast made
in 2021 gives neither a shipping date nor an oxide process
price. Use it to check what happens if the memory is charged
by usable content as a commodity instead of by wafer area.

~~~text
USD per 16 Gb = 2 × 0.46 / 0.95
Wafer equivalent = 3706 × (6106906624 / 2³¹) × 2 × 0.46 / 0.95 = 10206.13
~~~

Keeping the scorer's yields gives **$80.85**. Charging the
finished memory content only once, outside the yield division,
gives **$77.01**. The adjacent-point controls at 0.44 and 0.52
give $78.76 and $87.09 with scorer yields. For #474 at the
last planar point (≈0.82) the same method gives **$116.98**
or **$109.77**. That proxy favors vertical cells. It ignores
each design's real array efficiency and adds no commodity
premium for I/O. The scored comparison uses wafer pricing.

### Common inputs

[replay.py](replay.py) starts by reproducing the submitted
prices from these snapshots. They differ in geometry, rates,
test programs, wiring allowances and features.

| Snapshot | mm × mm | Memory wafers | Test per stack | USD per card |
| --- | --- | ---: | ---: | ---: |
| [Earlier #455](https://github.com/strongkeep-debug/lamport/tree/d42f384c2b7b51f344ffe2d7a837cf78e80054da/experiments/split_rows) | 3.072 × 4.848 | 4 | $0.35 | 70.97 |
| [#505](https://github.com/inferphysics/lamport/pull/505/commits/fb2c4002b2c7b09876f6b26f4b277b2a1cd06e61) | 3.944 × 4.968 | 4 | $0.28 | 112.62 |
| [#474](https://github.com/inferphysics/lamport/pull/474/commits/32fc467f4719cc02db9852f53146188401361b1c) | 3.008 × 4.848 | 4 | $0.20 | 68.18 |
| Here | 3.000 × 5.904 | 2 | $0.37 | 57.86 |

The earlier #455 and #474 use $4,777.20 per memory wafer.
At $5,308 with their original test charges they give $75.17
and $72.29. At their rate this design gives $55.37.

Next match process prices, loss rates, wiring prices per step
and test fees. Keep each layout's area and physical wafer count.
The final row changes the substrate and attach policy for the
**original** snapshots at their own prices. These calculations
do not establish another entry's feature set or performance.

| USD per card | Here | #505 area, 4 wafers | #474 area, 4 wafers |
| --- | ---: | ---: | ---: |
| Before test | 54.64 | 96.07 | 70.54 |
| All ports together | 56.99 | 98.45 | 72.90 |
| Selected partition | 57.86 | 99.33 | 73.77 |
| Four ports | 59.86 | 101.35 | 75.78 |
| Selected partition, all cold opens | 59.51 | 101.00 | 75.43 |
| Two conditions | 61.08 | 102.59 | 77.00 |
| $10 per stack | 141.60 | 184.20 | 157.88 |
| Selected, 95% per join | 63.12 | 118.72 | 88.17 |
| Selected, independent DRAM loss per wafer | 60.50 | 114.47 | 83.91 |
| Both loss changes | 66.02 | 136.94 | 100.38 |
| Shared substrate and doubled substrate rate | 65.15 | 124.23 | 75.68 |

At 99.5% per bond two joins give 99.0025%. Applying the
[XMC figure](https://www.xmcwh.com/en/site/3D-IC-platform)
to these particular interfaces is optimistic. The scorer uses
the memory yield term once. For independent loss apply the
whole DRAM factor including 0.969 once per wafer, following the
[product model in AccelStack, Eq. 13](https://baichen318.github.io/misc/c20-paper.pdf#page=6).
The last row replaces P and the single attach factor. Pay
$0.010/mm² on four times the combined die area plus $0.005/mm²
of die area for bumps, then discard the assembly if any of
eight attachments fail. See the [prior package comparison](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/PROCESS.md).

### Fewer, larger stacks

The [sizing grid](sizing.json) changes device count at fixed
capacity per device. As a separate control, [combine](replay.py)
two or four active rectangles per stack. Keep one outer 24 µm rim,
two physical memory wafers per stack, the same total bytes, bandwidth and compute
across the card, and 172.8 GB/s per ring edge. Hold fab rates
fixed and exclude test charges.

| Stacks | Site mm × mm | Gross sites | USD before test | Engine ms/token |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 3.000 × 5.904 | 3,706 | 54.64 | 9.627486 |
| 4 | 5.952 × 5.904 | 1,839 | 56.64 | 9.410123 |
| 2 | 5.952 × 11.760 | 901 | 61.20 | 9.107397 |

Combining stacks saves time in the engine, even as gross sites
per card and yield decline. The larger stacks have no physical
link layout, thermal analysis or detailed timing check here.

## How much can the process and cooler cost?

Keep each reference at its snapshot price. Let x be extra
dollars per wafer set specific to this design and f an additional
probability of losing a stack. Replace W by W + x and G by
G × (1 − f). The table gives break-even values.

| Reference | Extra USD/set at f = 0 | At f = 1% | f at x = 0 |
| --- | ---: | ---: | ---: |
| Previous #455 | 5,586.76 | 5,299.56 | 19.45% |
| #505 | 23,338.32 | 22,873.61 | 50.22% |
| #474 | 4,397.91 | 4,122.59 | 15.97% |

Against #474, assign all extra cost to two memory wafers. The
wafer can cost $7,506.95 at no extra loss, $7,369.30 at 1%,
$6,818.67 at 5% or $6,130.40 at 10%. A cooler premium specific
to this design consumes the $10.32 difference directly. Using
five times the nominal memory defect density (0.45/cm²)
with independent wafer losses gives
**$68.20**, just above #474.

## Test time

Use [Taouil et al., sections III and IV-A](https://pure.tue.nl/ws/portalfiles/portal/114339147/ats10.pdf#page=6)
at 0.0382 × 321.943 / 218.056 dollars per second, with
[CPI-U for 2010 and 2025](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm).
At six seconds per 50 mm², one interval on this die takes
2.12544 s. Keep the [prior allowances](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/PROCESS.md#test-time)
of one logic interval, fourteen array intervals divided by
eight and 10.8% of a logic interval for links.
For each bucket charge at least the time for enumerated work.

~~~text
Array = max(14 × 2.12544 / 8, 4.099855168) = 4.099855168 s
Links = max(0.108 × 2.12544, 0.17379312 + 0.15339872 + 0.005 + 0.000003)
      = 0.33219484 s
Total = 2.12544 + 4.099855168 + 0.33219484 = 6.557490008 s
6.557490008 × 0.0382 × 321.943 / 218.056 = 0.369838... USD
~~~

Round up to **$0.37 per stack** before yield. In the [selected
program](screen/paired/README.md) run the wire test on the
alternate setting, then the complete program including a second
wire test on the shipping map. This takes 29,603,872 page
transfers and 402 refresh sweeps, including two extra sweeps for
the [32 ms holds](screen/README.md#holding-both-values). The
4.12238528 s raw interval includes 2 × 0.15339872 s for wires.
Bypass correction and directly check all 1,036 logical bits.
Then use the [service path at 1 GHz](screen/README.md#service-rate-burst).
Add 0.284267328 s for the array, 0.0203944 s for links and
5.003 ms for additional setup and configuration traffic. This
uses 4 µs of control per 2,048 ns trip, 1 ms per setup slot
and 512 MB/s tester traffic.

| Program | USD per stack | USD per card |
| --- | ---: | ---: |
| All 16 ports together | 0.27 | 56.99 |
| Eight rotating, always reopen | 0.38 | 57.95 |
| Eight rotating, add same-value writes and always reopen | 0.46 | 58.64 |
| Eight, bank-selective, 80 ns inside a read burst | 0.37 | 57.86 |
| Same, 100 ns inside a read burst | 0.39 | 58.03 |
| Same, 20 MB/s tester | 0.41 | 58.21 |
| Same, always reopen | 0.56 | 59.51 |
| Four ports, always reopen | 0.60 | 59.86 |

The all-active option saves $0.8696 per card. It can miss
disturbances that require another port to be idle at
the same address. The selected test changes both port and
bank masks to expose such errors. Its time depends on a row
remaining open across eight transfers. If that fails, repeat
the same program with cold opens. The four-port option may
help with supply limits. Only the eight-port versions have
RTL. See the [time model](screen/paired/budget.py) and
[unbatched controls](replay.py).

For a stack with an alarm, [diagnostics](screen/README.md#locating-an-error)
can identify a suspect group. Reject that stack under the scored
policy. A separate recovery option would inspect the fault, qualify
a spare, program the [lookup](control/README.md#replacing-damaged-groups)
and retest. At a repeat fraction f the extra test alone costs
8 × $0.37 × f / G per card. Diagnosis, map programming, recovery
yield and warranty effects are unknown.

For illustration, at $150 incremental cost per failed card,
the selected test pays for itself over the all-active case if
it avoids 5.80 incidents per 1,000 cards. That threshold ignores
scrap and repair costs. Simulated fault coverage does not give
a field failure rate. More screening can reduce shipped yield
by finding faults the factory cannot repair. Choosing a production
policy needs lot data, returns and costs per failure.

## Field and cut checks

Use a 2 mm radial edge exclusion on each wafer and 12.5 µm plasma
streets. See the [edge, etch and alignment references](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/PROCESS.md#why-these-dimensions).
At horizontal field boundaries only, add 90 µm of monitor space
and a second 12.5 µm cut. The one-direction choice follows the first
option in [DE102008049059A1](https://patents.google.com/patent/DE102008049059A1/en).
Put the wider test and overlay structures at
[field edges](https://patents.justia.com/patent/20260305210).
Vertical field edges retain ordinary cuts. Both the foundry mark
set and process-control sampling must permit this restriction.

Following @sdwous in #474, take the midpoint of the 10–15 µm
widths described by [Lishan and Lazerand](https://imapsource.org/api/v1/articles/56056-wafer-dicing-using-dry-etching-on-standard-tapes-and-frames.pdf#page=4).
Apply the [imec aligned-openings concept, paragraphs 12–18](https://data.epo.org/publication-server/rest/v1.2/publication-dates/20200603/patents/EP3171399NWB1/document.pdf#page=4)
to a three-wafer cut. That extrapolation needs demonstration.

At 3.0125 × 5.9165 mm pitch, an eight-by-five field occupies
24.100 × 29.685 mm with the added strip, within a
[26 × 33 mm reticle](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Use x₀ = 702 and y₀ = 20,759 µm in the [map](singulation.py).
Keep all corners of every site including half streets at
least 150 µm inside a 148 mm radius. With the monitor strip,
78 full shots and 33 partial shots give 3,706 sites, the number
charged by the scorer. Minimum clearance is 155.07 µm.

| Extra x / y per field, µm | Whole sites here | USD/card with count capped at scorer sites |
| --- | ---: | ---: |
| 0 / 0 | 3,711 | 57.86 |
| 0 / 102.5 | 3,706 | 57.86 |
| 0 / 150 | 3,697 | 57.98 |
| 0 / 200 | 3,688 | 58.11 |
| 102.5 / 102.5 | 3,679 | 58.23 |

A stricter 200 µm margin with x₀ = 2,280 and y₀ = 20,592 µm
leaves 3,702 sites ($57.91). At 12.5 µm streets, a 3 mm edge
costs $58.57 in the scorer, and a 5 mm edge costs $60.04.

Stop redistribution and other metal before the streets. Pre-open
the dielectrics. Budget 105 µm for through depth. Logic silicon
and two memory wafers consume 30 + 2 × (7 + 10.24) = 64.48 µm
including the full cell films. That leaves 40.52 µm for wiring,
bonds and process tolerance, excluding the pre-opened back
wiring. See [Jourdain et al., p. 1](https://www.set-sas.fr/wp-content/uploads/electricallyyieldingcollectivehybridbondingfor3dstackingofics.pdf)
for thinning context on a different process. Exhaust four sign
patterns per axis for two offsets of 0.20 µm. With 0.30 µm
inward error on each side, common opening is at least 11.5 µm
and the rim at least 23.3 µm. Depth over opening is 9.13.
At 699 nm offsets the opening falls to 10.502 µm. At 700 nm
it fails the strict ratio below 10. A 15 µm street permits
14 µm opening and a 110 µm depth. Bow, mixed materials, edge
damage and handling need physical verification.

## Cooler

A [jet microchannel experiment](https://www.nature.com/articles/s41928-025-01449-4)
with a [university summary](https://mech.pku.edu.cn/xwzx/xwkx/0baed6d32511433dab994392c9de3f0b.htm)
reports an embedded cooler with 25 µm channels at 120 mL/min.
Transfer its reported 0.036 K cm²/W to a target of 3.6 mm² K/W.
Here a separate silicon cooler would have to reach that target
after attachment to the exposed logic back. The published test
used a different structure. Flow, spreading, pressure drop,
sealing and area scaling all require new measurements.

Budget a further 0.20 mm² K/W for the joint. Start with
[100 nm thermal oxide on each face](https://mlfinfo.jp/_src/proposals/reports/jpd/ExpReport_2019B0185.pdf#page=1).
Use [1.36 W/m K and at least 150 MW/m² K for the central boundary](https://arxiv.org/pdf/2601.03106#page=8)
and [3.6 × 10⁻⁹ m² K/W per silicon/oxide interface](https://engineering.purdue.edu/oxidemems/conferences/mems2008/PDFs/Papers/113_0695.pdf#page=3).
In mm² K/W that gives 0.200 / 1.36 + 2 × 0.0036 + 1/150
= 0.16093. With 1.25 W/m K the budget still covers 200 nm
total oxide but fails at 250 nm. A void or extra passivation
layer can invalidate this estimate.

### Internal contacts

Use 1.2 mm² K/W per hybrid Cu/dielectric joint. This is the
Oprins W2W result reported in [section 2.6](https://www.mdpi.com/2079-9292/14/13/2682).
Apply it to both the logic-to-A and A-to-B interfaces. Use
[Brunschwiler, Table 1.3](https://cuvillier.de/get/ebook/89/9783954040346.pdf#page=25)
for first estimates of back-end resistance. Round 3.499 to
3.5 mm² K/W for logic and 1.434 to 1.5 for each memory wafer.
Values for layers inside thinned, bonded devices have substantial
process dependence. Either interface could have voids or barriers.

From coolant to the substrate the model has these elements.

1. Cooler and bond at 3.8 mm² K/W. Logic silicon 30 µm thick.
   Logic devices and power, then 3.5 + 1.2 mm² K/W.
2. Wafer A, back facing logic. Silicon 7 µm, then peripheral
   devices and a 128 × 80 nm cell stack. Give its 10.24 µm film
   1.2 W/(m K), near [1.23 for SiO₂](https://jzus.zju.edu.cn/article.php?comnowpage=0&doi=10.1631%2Fjzus.A0820493).
3. The two memory wiring layers and the face-to-face join,
   1.5 + 1.2 + 1.5 mm² K/W.
4. Wafer B, film and periphery in reverse order, then 7 µm
   silicon. Put rear wiring losses on its outer surface. No
   heat leaves through the package in this calculation.

The two cell films and central wiring contribute 21.2667 mm² K/W
between memory devices. For each of the 7,374 [power and ground
paths](ARRAY.md#supply-and-return) add a local parallel path
only between those surfaces. Apply [Wiedemann–Franz, Eq. 1](https://link.aps.org/accepted/10.1103/PhysRevApplied.13.024007#page=5)
at the cold end using the resistance between electrical taps.
Retain 25% as an engineering stress case. A contact with heat
spreading or interface resistance can conduct less. Subtract the
uniform path displaced by the hole. No credit for signal copper.

~~~text
G per path in W/K = 0.25 × 2.44e−8 × 290.15 / 0.13675
                    − π × 0.0025² / 21.2667
                  ≈ 0.00001202
~~~

### Local heating

[spreading.py](spreading.py) models the die first, then
[rails.py](rails.py) adds delivery losses. Use 120 W/(m K),
the [350 K value for high-purity silicon, Table I-10](https://ntrs.nasa.gov/api/citations/19660014513/downloads/19660014513.pdf#page=40).
Place SRAM and delivery along both sides of the panels and move
one quarter of their combined area and load to the unused panel
sites 5 and 10 (numbered from zero). Resolve the heat sources
over occupied rectangles. Charge both sets of prefetch circuits
at full duty. In the first two cases assign half the dynamic
memory load to logic. In the remaining cases put all of it on
the memory wafers. Keep Joule losses at the electrical planes,
splitting vertical losses equally between endpoints.

| 8 µm mesh at 17 °C | Internal W | Loss W | Without paths °C | Quarter credit °C |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 94.15 | 4.65 | 67.70 | 66.46 |
| Stress | 103.33 | 5.40 | 75.31 | 73.68 |
| Stress, even split | 103.33 | 5.02 | 84.47 | 82.14 |
| Even split with all SRAM local | 103.33 | 5.08 | 86.16 | 83.78 |
| 50.1% on B | 103.33 | 5.02 | 84.50 | 82.16 |
| **55% on B** | **103.33** | **4.99** | **85.72** | **83.26** |
| All on B | 103.33 | 4.71 | 97.07 | 93.94 |
| Factory, arithmetic stopped, 21 W on B | 50.93 | 0.94 | 80.25 | 77.58 |
| Factory, continuous refresh at 32.768 W | 62.69 | 1.48 | 81.62 | 79.36 |

For a separate check, put every delivery loss on the far back
and omit the via cooling. At 55% on B the peak reaches 90.62 °C.
In [the electrical controls](rails.py) on the 24 µm mesh, even
50.1% on B with quarter credit reaches 91.46 °C with a 5.0
mm² K/W plate and 87.57 °C with twice the via resistance.
The contact paths, heat exchanger, bias and duty cycle matter.
Maintaining 17 °C inlet can require a chiller and dew point control.

**Traffic and transients.** [schedule.py](columns/schedule.py)
packs the command images without the engine's extra idle time,
including 32 input reads and two scales all on B. Charge every
120 ns open or refresh for 512 rows at 7.68 nJ, and every data
transfer for 16 × 1,056 bits per clock at 1.1264 pJ. Frequent
refresh gives 192,842 commands in 8.795919 ms and 50.0414% of
that energy on B. The standard image gives 50.0432%. A 55% share
allows some imbalance. Arbitrary long runs to one wafer need
throttling or a new thermal design.

For a temporal check use three silicon heat capacities over
the cell area and [1.63 J/(cm³ K)](https://ntrs.nasa.gov/api/citations/19690031798/downloads/19690031798.pdf#page=18).
Use the series resistances above, omit via credit and all
other heat capacity and hold logic and distribution losses
constant. Diagonalize the capacity-normalized conductance
matrix. Integrate each constant-power segment exactly in each
mode, choosing the initial state to match the final one. The
largest rise at segment boundaries above the period average
is 0.464 K with frequent refresh or 0.469 K with the normal
image. Allow 0.47 K. These uniform slabs miss local device
peaks and changes in supply losses during a transient.

At fixed power fractions and voltage the heat from circuits
scales linearly in power and the losses quadratically. For
scaling **up**, apply the quadratic factor to both. At the
55% condition the thermal limit in watts is
103.33049 × √((85 − 17 − 0.47)/(83.26 − 17)) = 104.32.
Use **104 W**. The [current check](ARRAY.md#current-and-temperature-limits)
is looser. The limit applies to the specified placement, duty
and material assumptions. A 1 K change in inlet already consumes
most of the temperature margin at stress.

### Conduction check

With insulated sides the cell-centered lateral Laplacian has
cosine eigenvectors. For the square root v of each nonnegative
eigenvalue of the negative Laplacian, a slab of thickness t and
conductivity k has diagonal flux coefficient kv coth(tv) and
off-diagonal −kv / sinh(tv). Use k/t and −k/t at zero. Join
resistances couple neighboring faces. Apply the cooler at the
logic back and solve a tridiagonal system per mode. Interpolate
temperature at each power path. Solve the Schur complement in
the individual path currents, injecting heat with the transpose
interpolator. Check residuals and net power leaving the plate.

From this directory use SciPy and NumPy with Python 3.11.
Run `python rails.py --scale 1`, then scales 2 and 3. Widths
are 125, 250 and 375 cells and heights 246, 492 and 738.
At 50.1% on B the three meshes give 81.73, 82.04 and 82.16 °C
with the electronic paths. At 55% the same sequence gives
82.88, 83.19 and 83.26 °C. Grid refinement cannot validate
the assumed material properties or resolve individual cells.
Use `--direct` at scale 1 to check the electrical solution
and `--controls` for one-parameter variations.
