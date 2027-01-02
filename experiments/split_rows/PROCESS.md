# Cost and process limits for two decks on one wafer

[Design](README.md) · [Prices](../../silicon/etched-rows.yaml) · [Field placement](singulation.py) · [Recompute](replay.py)

## Price per card

The price is per eight-stack card in the [challenge model](../../docs/design/silicon-cost.md).
The primary sources and classifications are in the [silicon file](../../silicon/etched-rows.yaml).
Use an equal-area square for gross sites in the engine, then check
the actual rectangles against a [field map](singulation.py).

~~~text
A = 2.880 × 5.040 = 14.5152 mm²
r = (150 − 2) / (√A + 0.0125)
N = floor(π r (r − √2)) = 4,537 sites per 300 mm wafer
W = 8576 + 7512 + 1570 = 17,658 USD per wafer set
G = 0.969 × 0.99 × 0.995 × (1 + 0.09 A/1000)⁻²⁰ = 0.929913364
P = 8 × 0.025253 × A = 2.932419 USD
C = 8 × (W/N + 0.24) / G + P = 38.479809 USD
~~~

At the same area, rates and test time, perfect yield gives
**$35.99**. These are recurring silicon, test and package
estimates. They exclude the cooler, board, power supply, masks,
software, licensing, labor beyond the unit rates and margin.

Here is how the changes from [a585138](https://github.com/strongkeep-debug/lamport/tree/a58513878139236d80f0c4553b9089a3fea505a7/experiments/split_rows)
affect the unrounded score. Each step keeps the earlier changes.
Intermediate steps are price comparisons.

| Change | mm² | Memory wafer USD | Test USD | USD per card |
| --- | ---: | ---: | ---: | ---: |
| Previous entry | 15.7248 | 7,962 | 0.36 | 43.6034 |
| Eleven columns per arm, smaller logic | 14.5152 | 7,962 | 0.36 | 40.3654 |
| Shorter test sequence, still serial | 14.5152 | 7,962 | 0.29 | 39.7632 |
| Concurrent panel tests | 14.5152 | 7,962 | 0.24 | 39.3331 |
| Count complete D1a reference dies | 14.5152 | 7,512 | 0.24 | 38.4798 |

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
  The 7 µm supply paths and 1 µm signal vias have different
  depths and materials. Some operations could overlap thinning
  or redistribution in another quote. See the [pad field](README.md#two-paths-per-signal)
  and [supply paths](ARRAY.md#supply-and-return).
* Charge one dual-deck wafer. The [periphery](ARRAY.md#circuits-under-the-cells)
  must fit underneath. A separate $5,992 wafer at the AccelStack
  10 nm rate, a $1,285 join and via module and another 0.5% loss
  would give $52.53 before any extra device loss.

All wiring charges enter before yield. Omitting the vias and
redistribution gives $36.31. Vias only give $37.39 and doubling
both charges gives $40.65. A third via module at $285 gives
$39.02. The process needs aligned openings, diffusion barriers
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
2. Take the 7.45 × 7.15 mm **full** die for an
   [SK hynix 16 Gb DDR5 D1a, final paragraph](https://www.techinsights.com/ko/node/51799).
   This supplies a geometry without assuming the analyst used
   that particular product. Follow @Neutize's [#460, 32e932c](https://github.com/Neutize/lamport/tree/32e932cd28c132769d28dd25a586abf190f54209/experiments/parallel_ring/striped)
   in counting 1,252 whole dies. In [reference()](replay.py)
   take center coordinates (7.45 i + 3.125, 7.15 j) mm for
   integer i and j. Count a site if its farthest corner lies
   within 150 mm of the origin. Use the full disk without a
   street, edge exclusion or yield deduction at this stage.
   Production cost per good die times this idealized output
   can overstate the dollars spent per wafer start.
3. [Applied Materials, p. 16](https://ir.appliedmaterials.com/static-files/2e2e3831-97bb-439c-a469-14b855b6d4f0#page=16)
   compares wafer fab equipment spending per wafer start.
   Use the ratio of 3D DRAM to D1a on all cost, even embedded
   non-fab content. Estimate one base and the full incremental
   cost of going from 1.0 to 2.0 for **each** array deck.

~~~text
D1a basis = 1,252 × $2.0 = $2,504
One deck = $2,504 × 2.0 = $5,008
Two decks = $2,504 × (1 + 2 × (2.0 − 1.0)) = $7,512
~~~

The second array adds films, switches, stairs, registration and
wiring. Reuse the substrate and underlying CMOS. The equipment
chart specifies neither the level count nor the share common to
both decks. Mapping the increment onto the extra deck is the
central price assumption. A full duplicate at $10,016 and
independent losses are separate controls.

The earlier calculation took ceil(π × 150² / 53.27) = 1,327
area equivalents, including material outside complete dies.
Keeping that basis gives $5,308 and $7,962. It puts this entry
at $39.33 with the proposed test or $39.76 with a serial test.
Those are both under the [#474 snapshot](#common-inputs).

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
has a 36.00 mm² full die. Using the earlier area method gives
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
That gives $11,984 and **$46.96** per card. Using the 1β basis
with two full charges and separate losses on both decks gives
$49.28.

| USD per dual-deck wafer | USD per card | Extra 1% stack loss | Extra 5% |
| ---: | ---: | ---: | ---: |
| 6,760.80 (−10%) | 37.06 | 37.40 | 38.85 |
| 7,377.16 (capacity proxy) | 38.22 | 38.58 | 40.08 |
| **7,512** | **38.48** | 38.84 | 40.35 |
| 7,962 (earlier method) | 39.33 | 39.70 | 41.25 |
| 8,263.20 (+10%) | 39.90 | 40.28 | 41.85 |
| 9,105.82 (1β) | 41.50 | 41.89 | 43.53 |
| 10,016 (twice 1α) | 43.23 | 43.63 | 45.35 |
| 12,141.09 (twice 1β) | 47.26 | 47.71 | 49.59 |

**Cross-check by bit.** [ASM Investor Day 2021, slide 49](https://www.asm.com/media/bmqmre3a/asmi-investor-day-2021-presentation.pdf#page=49)
plots a possible path to 128 stacks. The illustration uses
silicon and SiGe. Read the 2029 point at about 0.46 per bit
relative to D1z, versus about 0.95 for D1a. A forecast made
in 2021 gives neither a shipping date nor an oxide process
price. Use it to check what happens if the memory is charged
by usable content as a commodity instead of by wafer area.

~~~text
USD per 16 Gb = 2 × 0.46 / 0.95
Wafer equivalent = 4537 × (12213813248 / 2³¹) × 2 × 0.46 / 0.95 = 24989.32
~~~

Keeping the scorer's yields gives **$71.62**. Charging the
finished memory content outside the yield division gives
**$68.30**. The 0.44 and 0.52 controls give $69.56 and
$77.80 with scorer yields. For #474 at 0.46 the same payload
on a different site area gives $72.33 or $68.94.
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
| This version | 14.5152 | 1 | 7,512 | 0.24 | 38.48 |
| [Earlier #455](https://github.com/strongkeep-debug/lamport/tree/a58513878139236d80f0c4553b9089a3fea505a7/experiments/split_rows) | 15.7248 | 1 | 7,962 | 0.36 | 43.60 |
| #460 [463e7db](https://github.com/Neutize/lamport/tree/463e7db29903ef5e77351d48f384916234e84ed6/experiments/parallel_ring/striped) | 16.64832 | 2 | 5,008 | 0.16 | 51.29 |
| #474 [07b6115](https://github.com/sdwous/lamport/tree/07b6115f32abbb893ce53727b810336612e3963c/experiments/sf7_split_rows) | 15.405312 | 1 | 7,512 | 0.15 | 40.03 |

The previous #455 prices serial tests. This version includes two
wire settings and a service-rate check, with partial overlap on
the arithmetic side. #460 keeps four check bits. #474 drops
parity and column repair. A common test fee isolates costs other
than test. It cannot establish equal coverage.

| Common inputs, USD per card | Here | Earlier #455 | #460 | #474 |
| --- | ---: | ---: | ---: | ---: |
| $5,008, no test, 1.5× on dual decks | 36.42 | 39.57 | 49.90 | 38.74 |
| As above, $0.24 test | 38.48 | 41.64 | 51.98 | 40.81 |
| Same with $5,308 | 39.33 | 42.57 | 53.30 | 41.71 |
| Same with $6,070.55 | 41.50 | 44.93 | 56.65 | 44.02 |
| $5,008, $0.24, 2× on dual decks | 43.23 | 46.80 | 51.98 | 45.86 |
| As above, independent losses | 45.06 | 48.84 | 54.29 | 47.84 |
| Both penalties and $0.48 tests | 47.22 | 51.01 | 56.48 | 50.00 |
| $5,008, $0.24, 1.5×, 95% join | 40.16 | 43.46 | 56.70 | 42.59 |
| $5,008, $0.24, 1.5×, $9,500 logic | 41.32 | 44.73 | 55.28 | 43.83 |
| **Each as submitted**, common substrate replacement | 43.80 | 49.51 | 57.91 | 45.62 |

Among the one-wafer designs, the smaller site saves $2.32
against #474 before test at equal rates. That advantage would
survive full duplication of cost and independent losses on all
two-deck wafers. If those penalties apply here alone, the
$45.06 result loses to the $40.03 reference.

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
| 8 | 2.880 × 5.040 | 4,537 | 36.42 | 9.627486 |
| 4 | 5.712 × 5.040 | 2,256 | 37.45 | 9.410123 |
| 2 | 5.712 × 10.032 | 1,110 | 39.84 | 9.107397 |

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
| Earlier #455 | 2,702.07 | 2,487.58 | 12.60% |
| #460 | 6,754.22 | 6,499.21 | 26.49% |
| #474 | 817.38 | 621.74 | 4.18% |

If the whole surcharge goes to the memory wafer, the break-even
prices against #474 are $8,329 at no extra loss, $8,134 at
1%, $7,351 at 5% and $6,373 at 10%. Even at $7,512, a further
5% loss gives $40.35. Separately, multiplying the area defect
density on memory by five and ten gives $40.38 and $42.88.

As an example, $500 extra per set and 1% additional stack loss
give $39.80. With no extra losses, $1.55 of *differential*
cooling cost per card, outside the scorer, would use the entire
modeled advantage over #474. No claim is made about the cost of
building either cooler.

## Test time

Use [Taouil et al., sections III and IV-A](https://pure.tue.nl/ws/portalfiles/portal/114339147/ats10.pdf#page=6)
at 0.0382 × 321.943 / 218.056 dollars per second, with
[CPI-U for 2010 and 2025](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm).
At six seconds per 50 mm², one interval on this die takes
1.741824 s. Keep the [prior allowances](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/PROCESS.md#test-time)
of one logic interval, fourteen array intervals divided by
eight and 10.8% of a logic interval for links.
For each bucket charge at least the time for enumerated work.

~~~text
Array = max(14 × 1.741824 / 8, 2.865773504 − 0.144911296 + 0.284267328)
      = max(3.048192, 3.005129536) = 3.048192 s
Links = max(0.108 × 1.741824, 2 × 0.144911296 + 0.0203944 + 0.005003)
      = 0.315219992 s
Total = 1.741824 × (1 − 0.50) + 3.048192 + 0.315219992 = 4.234323992 s
4.234323992 × 0.0382 × 321.943 / 218.056 = 0.238813... USD
~~~

Round up once to **$0.24 per stack** before yield. The [selected
program](screen/paired/README.md) runs the wire test on the
alternate setting, then the full program including a second
wire test on the shipping map. It uses 29,603,872 page transfers
and 402 refresh sweeps including two extra sweeps for the
[32 ms holds](screen/README.md#holding-both-values). During
3.0106848 s of raw testing, bypass correction and directly
compare all 1,036 logical bits. Then exercise the [service path
at 1 GHz](screen/README.md#service-rate-burst). The latter uses
4 µs of control per 2,048 ns trip, 1 ms per setup slot and
512 MB/s tester traffic.

Count 0.870912 s of [concurrent tests](screen/paired/README.md#concurrent-work)
on isolated logic blocks. The cycle simulation finds over
1.72 s of suitable array reads. The amount of independent test
work and isolation still require design for test. The serial
alternative below has the same planned patterns.

| Test configuration | USD per stack | USD per card |
| --- | ---: | ---: |
| Selected, 50% overlap | 0.24 | 38.48 |
| Same patterns, 30% | 0.26 | 38.65 |
| Same patterns, serial | 0.29 | 38.91 |
| Same, reopen on every transfer and run serially | 0.48 | 40.54 |
| Two complete selected tests at different conditions | 0.48 | 40.54 |
| Two complete map tests plus final check | 0.70 | 42.44 |
| Older all-active test, 16 ports together | 0.25 | 38.57 |
| Older eight-port test, always reopen | 0.36 | 39.51 |
| Older four-port test, always reopen | 0.58 | 41.40 |

The old all-active test can miss disturbances that require
a neighboring port to be idle at the same address. The selected
test varies both port and bank masks to expose such errors.
The four-port option may help with supply limits. Only the
eight-port versions have RTL. See the [time model](screen/paired/budget.py)
and [other controls](replay.py).

For a stack with an alarm, [diagnostics](screen/README.md#locating-an-error)
can identify a suspect group. Reject that stack under the scored
policy. A separate recovery option would inspect the fault, qualify
a spare, program the [lookup](control/README.md#replacing-damaged-groups)
and retest. At a repeat fraction f the extra test alone costs
8 × $0.24 × f / G per card. Diagnosis, map programming, recovery
yield and warranty effects are unknown.

For illustration, at $150 incremental cost per failed card,
a second condition adds $2.065 per card and pays for itself
if it avoids 13.76 incidents per 1,000 cards. That threshold ignores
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

At 2.8925 × 5.0525 mm pitch, an eight-by-six field occupies
23.140 × 30.4175 mm with the added strip, within a
[26 × 33 mm reticle](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Use x₀ = 9 and y₀ = 139 µm in the [map](singulation.py).
Keep all corners of every site including half streets at
least 125 µm inside a 148 mm radius. With the monitor strip,
76 full shots and 40 partial shots give 4,537 sites, the number
charged by the scorer. Minimum clearance is 132.19 µm.

| Extra x / y per field, µm | Whole sites here | USD/card with count capped at scorer sites |
| --- | ---: | ---: |
| 0 / 0 | 4,543 | 38.48 |
| 0 / 102.5 | 4,537 | 38.48 |
| 0 / 150 | 4,526 | 38.56 |
| 0 / 200 | 4,511 | 38.67 |
| 102.5 / 102.5 | 4,514 | 38.65 |

With the prior 200 µm margin the alternate x₀ = 1,445 and
y₀ = 405 µm give 4,534 sites at $38.50. At 12.5 µm streets a
3 mm edge costs $38.94 in the scorer, and a 5 mm edge $39.90.

Stop redistribution and other metal before the streets. Pre-open
the dielectrics. Budget 105 µm for through depth. Logic silicon
and the memory wafer consume 30 + 7 + 2 × 11.28 = 59.56 µm
including both cell films. That leaves 45.44 µm for wiring,
bond and process tolerance. Reserving the entire 29 µm via
height for films and their wiring leaves 39 µm. Pre-open
the outer redistribution layers in either case. See [Jourdain et al., p. 1](https://www.set-sas.fr/wp-content/uploads/electricallyyieldingcollectivehybridbondingfor3dstackingofics.pdf)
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
   Silicon 7 µm, then peripheral devices, then one 141 × 80 nm
   cell deck. Give the 11.28 µm film
   1.2 W/(m K), near [1.23 for SiO₂](https://jzus.zju.edu.cn/article.php?comnowpage=0&doi=10.1631%2Fjzus.A0820493).
3. Inter-deck wiring with 1.5 mm² K/W, another identical
   cell film and a further 1.5 mm² K/W of wiring.
4. Put outer distribution losses at the package side. Reject
   no heat through the package in this calculation.

Both films and wiring contribute 21.8 mm² K/W between
the memory CMOS and outer wiring. For each of the 7,886
[power and return paths](ARRAY.md#supply-and-return) add a
local parallel path only between those surfaces. Use
[Wiedemann–Franz, Eq. 1](https://link.aps.org/accepted/10.1103/PhysRevApplied.13.024007#page=5)
at the cold end with the resistance between electrical taps.
Use 25% of this term as a sensitivity to contact and spreading
resistance. Subtract the background displaced by the hole.
Give no credit for signal copper.

~~~text
G per path in W/K = 0.25 × 2.44e−8 × 290.15 / 0.083
                    − π × 0.0035² / 21.8
                  ≈ 0.00001956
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
| Nominal | 88.11 | 3.69 | 62.35 | 61.03 |
| Stress | 97.29 | 4.43 | 70.69 | 68.75 |
| Stress, all array draw on memory | 97.29 | 4.35 | 80.59 | 77.59 |
| As above with all SRAM local | 97.29 | 4.38 | 81.96 | 78.97 |
| 55% of film heat on far deck | 97.29 | 4.35 | 81.00 | 77.94 |
| All film heat on far deck | 97.29 | 4.35 | 84.78 | 81.09 |
| **75% in films, 55% of that on far deck** | **97.29** | **4.35** | **87.51** | **83.36** |
| 100% in films, 55% on far deck | 97.29 | 4.35 | 94.03 | 88.79 |
| Manufacture, arithmetic stopped, 25 W array, film draw on far deck | 51.18 | 1.20 | 74.37 | 71.09 |
| Manufacture, continuous refresh at 32.768 W | 58.94 | 1.59 | 79.74 | 76.40 |
| Manufacture, 7 W array and 10 W concurrent logic | 43.18 | 0.86 | 49.11 | 48.38 |

For a separate check put every delivery loss at the outside and
omit the vertical paths. At the selected 75% and 55% fractions
the peak reaches 90.17 °C. In [the controls](rails.py) on the
24 µm mesh, start at 83.03 °C with the vertical paths. With
half the lateral sheet credit it reaches 84.75 °C before pulses.
Without that credit it reaches 108.25 °C. With a 5.0 mm² K/W
plate it reaches 93.00 °C. Doubling the top via resistance
gives 86.91 °C. The cooler, copper paths and heat split can
each decide whether this fits the operating temperature.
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
with 75% in the films is 0.407 K or less on frequent refresh
and 0.396 K or less with the normal image. Allow 0.407 K plus
0.093 K guard. This misses local device peaks, subsegment peaks
and changes in delivery loss during a transient.

At fixed power fractions and voltage the heat from circuits
scales linearly in power and the losses quadratically. For
scaling **up**, apply the quadratic factor to both. At the
selected heat split the thermal limit in watts is
97.28673 × √((85 − 17 − 0.50)/(83.37 − 17)) = 98.11.
Use **98 W**. The [current check](ARRAY.md#current-and-temperature-limits)
gives 98.27 W. At stress the remaining temperature margin
after the 0.50 K allowance is about 1.14 K.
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
are 120, 240 and 360 cells and heights 210, 420 and 630.
For 75% in films and 55% of that on the far deck the three
meshes give 83.03, 83.22 and 83.36 °C with vertical conduction.
Grid refinement cannot validate
the assumed material properties or resolve individual cells.
Use `--direct` at scale 1 to check the electrical solution
and `--controls` for one-parameter variations.
