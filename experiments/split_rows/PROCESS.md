# Cost and process limits for four memory planes

[Design](README.md) · [Prices](../../silicon/etched-rows.yaml) · [Field placement](singulation.py) · [Recompute](replay.py)

## Price per card

The price is per eight-stack card in the [challenge model](../../docs/design/silicon-cost.md).
The primary sources and classifications are in the [silicon file](../../silicon/etched-rows.yaml).
Use an equal-area square for gross sites in the engine, then check
the actual rectangles against a [field map](singulation.py).

~~~text
A = 3.120 × 5.040 = 15.7248 mm²
r = (150 − 2) / (√A + 0.0125)
N = floor(π r (r − √2)) = 4,183 sites per 300 mm wafer
W = 8576 + 7962 + 1570 = 18,108 USD per wafer set
G = 0.969 × 0.99 × 0.995 × (1 + 0.09 A/1000)⁻²⁰ = 0.927893631
P = 8 × 0.025253 × A = 3.176787 USD
C = 8 × (W/N + 0.36) / G + P = 43.603408 USD
~~~

At the same area, rates and test time, perfect yield gives
**$40.69**. These are recurring silicon, test and package
estimates. They exclude the cooler, board, power supply, masks,
software, licensing, labor beyond the unit rates and margin.

### What goes into a wafer set?

* Take the midpoint of the [$7,000–9,000 SF7 range](https://siliconanalysts.com/data/wafer-pricing)
  as in #474. Add three times the [SavanSys two-layer price,
  p. 11](https://www.semi.org/sites/semi.org/files/2025-06/16_Jekaterina%20Viktorova%20NEW.pdf#page=11) of $192 per 300 mm wafer equivalent to both
  endpoints. This pays for six layers of redistribution on
  the exposed cell side of the memory wafer. The power planes require thick copper.
  Pricing them like 2/2 µm semi-additive wiring could miss
  substantial cost.
* Add one [wafer-to-wafer bond at $1,000](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
  Keep two via charges, through the films and the thinned
  memory substrate. Use the
  [EMC-3D $190 estimate](https://www.globenewswire.com/news-release/2008/09/04/1249660/0/en/emc-3d-consortium-develops-process-and-cost-model-for-interconnect-thru-silicon-via-or-itsv-tm-structures.html) for 5 µm vias.
  [CPI-U](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm)
  gives $190 × 321.943 / 215.303 from 2008 to 2025. Round up
  to $285. See also the [stack cost analysis](https://link.springer.com/article/10.1007/s10836-011-5270-3).
  The 5 µm supply paths and 1 µm signal vias have different
  depths and materials. Some operations could overlap thinning
  or redistribution in another quote. See the [pad field](README.md#two-paths-per-signal)
  and [supply paths](ARRAY.md#supply-and-return).
* Charge one dual-deck wafer. The [periphery](ARRAY.md#circuits-under-the-cells)
  must fit underneath. A separate $5,992 wafer at the AccelStack
  10 nm rate, a $1,285 join and via module and another 0.5% loss
  would give $58.88 before any extra device loss.

All wiring charges enter before yield. Omitting the vias and
redistribution gives $41.24. Vias only give $42.42 and doubling
both charges gives $45.97. A third via module at $285 gives
$44.19. The process needs aligned openings, diffusion barriers
and planarization compatible with both wafer faces.

### Memory wafer price

Estimate a **mature production cost** for the memory wafer.
Model purchased logic at a foundry price and memory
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
   Use the ratio of 3D DRAM to D1a on all cost, even embedded
   non-fab content. Estimate one base and the full incremental
   cost of going from 1.0 to 2.0 for **each** array deck.

~~~text
D1a equivalent = ceil(π × 150² / 53.27) × $2.0 = $2,654
One deck = $2,654 × 2.0 = $5,308
Two decks = $2,654 × (1 + 2 × (2.0 − 1.0)) = $7,962
~~~

The second array adds films, switches, stairs, registration and
wiring. Reuse the substrate and underlying CMOS. The equipment
chart specifies neither the level count nor the share common to
both decks. Mapping the increment onto the extra deck is the
central price assumption here. A full duplicate at $10,616
and independent losses are separate controls.

In [#460](https://github.com/Neutize/lamport/tree/32e932cd28c132769d28dd25a586abf190f54209/experiments/parallel_ring/striped)
@Neutize counts 1,252 **whole** 7.45 × 7.15 mm dies instead of
1,327 area equivalents. The implied rates are $5,008 and
$7,512. This counts complete reference units on one offset
grid in a full disk. Our cost control keeps the higher rates
to charge for all lost output in the conversion.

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
ceil(π × 150² / 36) × $1.7 × 2.0/1.1 = **$6,070.55** per
single-deck wafer. This uses a denser reference and the less
distinct dashed line. Apply the same 1.5× multiplier for a
dual-deck control.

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

Equipment intensity misses differences in materials, cycle
time, depreciation and yield. One possible change is to use
the [AccelStack 10 nm](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
price of $5,992 and apply 2.0/1.5 before the deck multiplier.
That gives $11,984 and **$51.89** per card. Using the 1β basis
with two full charges and separate losses on both decks gives
$54.51. These are higher than either comparison price below.

| USD per dual-deck wafer | USD per card | Extra 1% stack loss | Extra 5% |
| ---: | ---: | ---: | ---: |
| 7,165.80 (−10%) | 41.96 | 42.35 | 44.00 |
| 7,377.16 (capacity proxy) | 42.40 | 42.79 | 44.46 |
| **7,962** | **43.60** | 44.01 | 45.73 |
| 8,758.20 (+10%) | 45.24 | 45.67 | 47.46 |
| 9,105.82 (1β) | 45.96 | 46.39 | 48.21 |
| 10,616 (twice 1α) | 49.07 | 49.54 | 51.49 |
| 12,141.09 (twice 1β) | 52.22 | 52.71 | 54.80 |

**Cross-check by bit.** [ASM Investor Day 2021, slide 49](https://www.asm.com/media/bmqmre3a/asmi-investor-day-2021-presentation.pdf#page=49)
plots a possible path to 128 stacks. The illustration uses
silicon and SiGe. Read the 2029 point at about 0.46 per bit
relative to D1z, versus about 0.95 for D1a. A forecast made
in 2021 gives neither a shipping date nor an oxide process
price. Use it to check what happens if the memory is charged
by usable content as a commodity instead of by wafer area.

~~~text
USD per 16 Gb = 2 × 0.46 / 0.95
Wafer equivalent = 4183 × (12213813248 / 2³¹) × 2 × 0.46 / 0.95 = 23039.52
~~~

Keeping the scorer's yields gives **$74.68**. Charging the
finished memory content outside the yield division gives
**$71.26**. The 0.44 and 0.52 controls give $72.62 and
$80.87 with scorer yields. For #474, using 0.46 for the same
number of bits spread over two wafers gives $76.89 or $73.16.
This view removes most of the benefit from making the memory
denser. It ignores the process behind a roadmap estimate and
any commodity premium for I/O. The score uses wafer pricing.

### Common inputs

Use **frozen revisions** for comparisons. Their own inputs
differ on test, wafer price and the number of physical joins.
Keep their geometry and use [card and matched](replay.py)
to recompute with equal test charges and a common single-deck
price. No credit here for a change in the probability of a
shipped fault.

| Entry | Site mm² | Memory wafers | Price per wafer | Test | USD/card |
| --- | ---: | ---: | ---: | ---: | ---: |
| This version | 15.7248 | 1 | 7,962 | 0.36 | 43.60 |
| [Earlier #455](https://github.com/strongkeep-debug/lamport/tree/b43a55bb4c3f567dfca15ec93686b3b91c873939/experiments/split_rows) | 17.712 | 2 | 5,308 | 0.37 | 57.86 |
| #460 [463e7db](https://github.com/Neutize/lamport/tree/463e7db29903ef5e77351d48f384916234e84ed6/experiments/parallel_ring/striped) | 16.64832 | 2 | 5,008 | 0.16 | 51.29 |
| #474 [968ef09](https://github.com/sdwous/lamport/tree/968ef09b3df03160546e11beaa0213c6999d30d5/experiments/sf7_split_rows) | 16.5548544 | 2 | 5,008 | 0.16 | 50.99 |

The two concurrent-test entries overlap scan with array work.
#460 keeps four check bits. #474 has no parity or column repair.
The serial program here checks the shipping map and verifies
two settings of the redundant path. The [common test](#test-time)
rows price the same dollar allowance on all four geometries.
They say nothing about the relative coverage per tester second.

| Common inputs, USD per card | Here | Earlier #455 | #460 | #474 |
| --- | ---: | ---: | ---: | ---: |
| $5,308, no test, 1.5× here | 40.50 | 54.64 | 51.22 | 50.91 |
| As above, $0.36 test | 43.60 | 57.77 | 54.34 | 54.04 |
| Same with $5,008 | 42.68 | 56.36 | 53.02 | 52.73 |
| Same with $6,070.55 | 45.96 | 61.35 | 57.70 | 57.37 |
| $5,308, $0.36, 2× here | 49.07 | 57.77 | 54.34 | 54.04 |
| As above, independent losses | 51.22 | 60.40 | 56.77 | 56.44 |
| Both penalties and $0.72 tests | 54.47 | 63.69 | 60.04 | 59.72 |
| Scored wafer rates here on all, $0.36, 95% join | 45.52 | 63.03 | 59.29 | 58.95 |
| Scored wafer rates here on all, $0.36, $9,500 logic | 46.70 | 61.29 | 57.64 | 57.32 |
| **Each as submitted**, common substrate replacement | 49.51 | 65.15 | 57.91 | 57.58 |

At common prices, moving from two wafers to one
removes the second join. Even if the second deck costs as much
as a full wafer, the smaller site and avoided join matter.
Charging the full second price and full loss here alone would
put us $0.23 above the as-submitted #474 snapshot.

At 99.5% per bond two joins give 99.0025%. Applying the
[XMC figure](https://www.xmcwh.com/en/site/3D-IC-platform)
to these particular interfaces is optimistic. The scorer uses
the memory yield term once. For independent loss apply the
whole DRAM factor including 0.969 once per deck, following the
[product model in AccelStack, Eq. 13](https://baichen318.github.io/misc/c20-paper.pdf#page=6).
The last row replaces P and the single attach factor. Pay
$0.010/mm² on four times the combined die area plus $0.005/mm²
of die area for bumps, then discard the assembly if any of
eight attachments fail. See the [prior package comparison](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/PROCESS.md).

### Fewer, larger stacks

The [sizing grid](sizing.json) changes device count at fixed
capacity per device. As a separate control, [combine](replay.py)
two or four active rectangles per stack. Keep one outer 24 µm rim,
one physical memory wafer per stack, the same total bytes, bandwidth and compute
across the card, and 172.8 GB/s per ring edge. Hold fab rates
fixed and exclude test charges.

| Stacks | Site mm × mm | Gross sites | USD before test | Engine ms/token |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 3.120 × 5.040 | 4,183 | 40.50 | 9.627486 |
| 4 | 6.192 × 5.040 | 2,077 | 41.80 | 9.410123 |
| 2 | 6.192 × 10.032 | 1,020 | 44.72 | 9.107397 |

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
| Earlier #455 | 6,916.70 | 6,651.40 | 26.07% |
| #460 | 3,727.87 | 3,494.45 | 15.97% |
| #474 | 3,584.02 | 3,352.04 | 15.45% |

If the whole surcharge goes to the memory wafer, the break-even
prices against #474 are $11,546 at no extra loss, $11,314 at
1%, $10,386 at 5% and $9,226 at 10%. At $10,616 even a 5%
loss gives $51.49. Separately, multiplying the area defect
density on memory by five and ten gives $45.95 and $49.05.

As an example, $500 extra per set and 1% additional stack loss
give $45.05. With no extra losses, $7.39 of *differential*
cooling cost per card, outside the scorer, would use the entire
modeled advantage over #474. No claim is made about the cost of
building either cooler.

## Test time

Use [Taouil et al., sections III and IV-A](https://pure.tue.nl/ws/portalfiles/portal/114339147/ats10.pdf#page=6)
at 0.0382 × 321.943 / 218.056 dollars per second, with
[CPI-U for 2010 and 2025](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm).
At six seconds per 50 mm², one interval on this die takes
1.886976 s. Keep the [prior allowances](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/PROCESS.md#test-time)
of one logic interval, fourteen array intervals divided by
eight and 10.8% of a logic interval for links.
For each bucket charge at least the time for enumerated work.

~~~text
Array = max(14 × 1.886976 / 8, 4.099855168) = 4.099855168 s
Links = max(0.108 × 1.886976, 0.17379312 + 0.15339872 + 0.005 + 0.000003)
      = 0.33219484 s
Total = 1.886976 + 4.099855168 + 0.33219484 = 6.319026008 s
6.319026008 × 0.0382 × 321.943 / 218.056 = 0.356389... USD
~~~

Round up to **$0.36 per stack** before yield. In the [selected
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
| All 16 ports together | 0.25 | 42.66 |
| Eight rotating, always reopen | 0.36 | 43.60 |
| Eight rotating, add same-value writes and always reopen | 0.45 | 44.38 |
| Eight, bank-selective, 80 ns inside a read burst | 0.36 | 43.60 |
| Same, 100 ns inside a read burst | 0.38 | 43.78 |
| Same, 20 MB/s tester | 0.40 | 43.95 |
| Same, always reopen | 0.55 | 45.24 |
| Four ports, always reopen | 0.58 | 45.50 |

The all-active option saves $0.9484 per card. It can miss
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
8 × $0.36 × f / G per card. Diagnosis, map programming, recovery
yield and warranty effects are unknown.

For illustration, at $150 incremental cost per failed card,
the selected test pays for itself over the all-active case if
it avoids 6.32 incidents per 1,000 cards. That threshold ignores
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
to a two-wafer cut. That extrapolation needs demonstration.

At 3.1325 × 5.0525 mm pitch, an eight-by-six field occupies
25.060 × 30.4175 mm with the added strip, within a
[26 × 33 mm reticle](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Use x₀ = 1,425 and y₀ = 2,525 µm in the [map](singulation.py).
Keep all corners of every site including half streets at
least 200 µm inside a 148 mm radius. With the monitor strip,
68 full shots and 38 partial shots give 4,183 sites, the number
charged by the scorer. Minimum clearance is 200.13 µm.

| Extra x / y per field, µm | Whole sites here | USD/card with count capped at scorer sites |
| --- | ---: | ---: |
| 0 / 0 | 4,189 | 43.60 |
| 0 / 102.5 | 4,183 | 43.60 |
| 0 / 150 | 4,172 | 43.70 |
| 0 / 200 | 4,161 | 43.80 |
| 102.5 / 102.5 | 4,159 | 43.82 |

At a 150 µm margin the alternate x₀ = 915 and y₀ = 5,120 µm
give 4,184 sites. At 12.5 µm streets a 3 mm edge costs $44.13
in the scorer, and a 5 mm edge costs $45.19.

Stop redistribution and other metal before the streets. Pre-open
the dielectrics. Budget 105 µm for through depth. Logic silicon
and the memory wafer consume 30 + 7 + 2 × 10.24 = 57.48 µm
including both cell films. That leaves 47.52 µm for wiring,
bond and process tolerance, excluding the pre-opened outer
wiring. See [Jourdain et al., p. 1](https://www.set-sas.fr/wp-content/uploads/electricallyyieldingcollectivehybridbondingfor3dstackingofics.pdf)
for thinning context on a different process. Check independent
registration errors at the bond and final cut, both signs on
each axis for two offsets of 0.20 µm. With 0.30 µm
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
Apply it to the single join. Use
[Brunschwiler, Table 1.3](https://cuvillier.de/get/ebook/89/9783954040346.pdf#page=25)
for first estimates of back-end resistance. Round 3.499 to
3.5 mm² K/W for logic and 1.434 to 1.5 for each memory
wiring stack. These terms have substantial process dependence.
Bond voids and contact barriers would raise the resistance.

From coolant to the substrate the model has these elements.

1. Cooler and bond at 3.8 mm² K/W. Logic silicon 30 µm thick.
   Logic devices and power, then 3.5 + 1.2 mm² K/W.
2. The [memory back bonded to the logic face](https://doi.org/10.1109/ECTC51909.2023.00025).
   Silicon 7 µm, then peripheral devices, then one 128 × 80 nm
   cell deck. Give the 10.24 µm film
   1.2 W/(m K), near [1.23 for SiO₂](https://jzus.zju.edu.cn/article.php?comnowpage=0&doi=10.1631%2Fjzus.A0820493).
3. Inter-deck wiring with 1.5 mm² K/W, another identical
   cell film and a further 1.5 mm² K/W of wiring.
4. Put outer distribution losses at the package side. Reject
   no heat through the package in this calculation.

Both films and wiring contribute 20.0667 mm² K/W between
the memory CMOS and outer wiring. For each of the 7,886
[power and return paths](ARRAY.md#supply-and-return) add a
local parallel path only between those surfaces. Use
[Wiedemann–Franz, Eq. 1](https://link.aps.org/accepted/10.1103/PhysRevApplied.13.024007#page=5)
at the cold end with the resistance between electrical taps.
Use 25% of this term as a sensitivity to contact and spreading
resistance. Subtract the background displaced by the hole.
Give no credit for signal copper.

~~~text
G per path in W/K = 0.25 × 2.44e−8 × 290.15 / 0.14
                    − π × 0.0025² / 20.0667
                  ≈ 0.00001166
~~~

### Local heating

[spreading.py](spreading.py) models the die first, then
[rails.py](rails.py) adds delivery losses. Use 120 W/(m K),
the [350 K value for high-purity silicon, Table I-10](https://ntrs.nasa.gov/api/citations/19660014513/downloads/19660014513.pdf#page=40).
Place SRAM and delivery along both sides of the panels and move
one quarter of their combined area and load to the unused panel
sites 5 and 10 (numbered from zero). Resolve the heat sources
over occupied rectangles. Charge the shared prefetch circuits
at full duty. Split dynamic array draw equally between logic
and memory for the first two rows. Assign all of it to the
memory wafer otherwise. Within that wafer put half in CMOS
and the rest equally on the two cell films unless indicated.
Charge each film's heat on its far surface. Keep Joule losses
at the electrical planes, splitting vertical losses equally
between endpoints. The two temperature columns differ only in
the path conductance above. Both include 10% of the lateral
Wiedemann–Franz contribution from both polarities of each of
three power grids, using the resistances in [the voltage
model](ARRAY.md#supply-and-return). The sheet term per grid
is 0.10 × 2 × 2.44e−8 × 290.15 / sheet resistance in ohms.

| 8 µm mesh at 17 °C | Internal W | Loss W | Without vertical paths °C | Quarter credit °C |
| --- | ---: | ---: | ---: | ---: |
| Nominal | 90.40 | 4.54 | 61.22 | 60.45 |
| Stress | 99.58 | 5.43 | 68.91 | 67.79 |
| Stress, all array draw on memory | 99.58 | 5.30 | 77.49 | 75.93 |
| As above with all SRAM local | 99.58 | 5.34 | 78.74 | 77.17 |
| 55% of film heat on far deck | 99.58 | 5.30 | 77.84 | 76.26 |
| All film heat on far deck | 99.58 | 5.30 | 81.02 | 79.19 |
| **75% in films, 55% of that on far deck** | **99.58** | **5.30** | **83.35** | **81.31** |
| 100% in films, 55% on far deck | 99.58 | 5.30 | 88.92 | 86.36 |
| Manufacture, arithmetic stopped, 21 W array, films on far deck | 47.18 | 1.18 | 66.53 | 65.23 |
| Manufacture, continuous refresh at 32.768 W | 58.94 | 1.82 | 76.92 | 75.30 |

For a separate check put every delivery loss at the outside and
omit the vertical paths. At the selected 75% and 55% fractions
the peak reaches 87.00 °C. In [the controls](rails.py) on the
24 µm mesh, start at 80.89 °C with the vertical paths. With
half the lateral sheet credit it reaches 82.30 °C. Without
that credit it reaches 101.89 °C. With a 5.0 mm² K/W plate
it reaches 90.48 °C. These controls make the heat exchanger,
copper continuity and heat split material to this design.
Maintaining 17 °C inlet can require a chiller and dew point
control.

**Traffic and transients.** [schedule.py](columns/schedule.py)
packs the command images without the engine's extra idle time,
including 32 input reads and two scales all on the far deck B. Charge every
120 ns open or refresh for 512 rows at 7.68 nJ, and every data
transfer for 16 × 1,056 bits per clock at 1.1264 pJ. Frequent
refresh gives 192,842 commands in 8.795919 ms and 50.0414% of
that energy on B. The standard image gives 50.0432%. A 55% share
allows some imbalance. Arbitrary long runs to one deck need
throttling or a new thermal design.

For a temporal check use four uniform regions over the active
cell area. Use [1.63 J/(cm³ K)](https://ntrs.nasa.gov/api/citations/19690031798/downloads/19690031798.pdf#page=18)
for both silicon volumes. Approximate the deposits by [silica
at 2.203 g/cm³ and 703 J/(kg K)](https://www.crystran.com/optical-materials/fused-silica-sio2/).
Lump each region's heat capacity on the face away from the cooler.
Use the series resistances above, omit via credit and all
other heat capacity and hold logic and distribution losses
constant. Diagonalize the capacity-normalized conductance
matrix. Integrate each constant-power segment exactly in each
mode, choosing the initial state to match the final one. The
largest rise at segment boundaries above the period average
with 75% in the films is 0.3811 K or less on frequent refresh
and 0.3734 K or less with the normal image. Allow 0.382 K plus
0.108 K guard. This misses local device peaks, subsegment peaks
and changes in delivery loss during a transient.

At fixed power fractions and voltage the heat from circuits
scales linearly in power and the losses quadratically. For
scaling **up**, apply the quadratic factor to both. At the
selected heat split the thermal limit in watts is
99.58049 × √((85 − 17 − 0.49)/(81.31 − 17)) = 102.03.
Use **102 W**. The [current check](ARRAY.md#current-and-temperature-limits)
is looser. At stress the remaining margin is about 3.2 K.
The power limit applies only to the specified heat map, duty
and material assumptions.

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
are 130, 260 and 390 cells and heights 210, 420 and 630.
For 75% in films and 55% of that on the far deck the three
meshes give 80.89, 81.12 and 81.31 °C with vertical conduction.
Grid refinement cannot validate
the assumed material properties or resolve individual cells.
Use `--direct` at scale 1 to check the electrical solution
and `--controls` for one-parameter variations.
