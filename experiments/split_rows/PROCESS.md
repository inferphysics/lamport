# Cost and process limits for four memory planes

[Design](README.md) · [Prices](../../silicon/etched-rows.yaml) · [Field placement](singulation.py) · [Recompute](replay.py)

## Price per card

The price is per eight-stack card in the [challenge model](../../docs/design/silicon-cost.md).
The primary sources and classifications are in the [silicon file](../../silicon/etched-rows.yaml).
Use an equal-area square for gross sites in the engine, then check
the actual rectangles against a [field map](singulation.py).

~~~text
A = 3.072 × 4.848 = 14.893056 mm²
r = (150 − 2) / (√A + 0.0125)
N = floor(π r (r − √2)) = 4,420 sites per 300 mm wafer
W = 8576 + 4 × (4777.20 + 1285) = 32,824.80 USD per wafer set
G = 0.969 × 0.99 × 0.995⁴ × (1 + 0.09 A/1000)⁻²⁰ = 0.915412294
P = 8 × 0.025253 × A = 3.008755 USD
C = 8 × (W/N + 0.35) / G + P = 70.968736 USD
~~~

At the same area, rates and test time, perfect yield gives
**$65.22**. These are recurring silicon, test and package
estimates. They exclude the cooler, board, power supply, masks,
software, licensing, labor beyond the unit rates and margin.

### What goes into a wafer set?

* Take the midpoint of the [$7,000–9,000 SF7 range](https://siliconanalysts.com/data/wafer-pricing)
  as in #474. Add three times the [SavanSys two-layer price,
  p. 11](https://www.semi.org/sites/semi.org/files/2025-06/16_Jekaterina%20Viktorova%20NEW.pdf#page=11) of $192 per 300 mm wafer equivalent to both
  endpoints. This pays for six layers of redistribution on
  the back of logic. The power planes require thick copper.
  Pricing them like 2/2 µm semi-additive wiring could miss
  substantial cost.
* Add four wafer-to-wafer bonds at [$1,000 each](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
  Pay for four via processes, one through logic and one through
  each of the three intermediate memory wafers. Start at the
  [EMC-3D $190 estimate](https://www.globenewswire.com/news-release/2008/09/04/1249660/0/en/emc-3d-consortium-develops-process-and-cost-model-for-interconnect-thru-silicon-via-or-itsv-tm-structures.html) for 5 µm vias.
  [CPI-U](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm)
  gives $190 × 321.943 / 215.303 from 2008 to 2025. Round up
  to $285. See also the [stack cost analysis](https://link.springer.com/article/10.1007/s10836-011-5270-3).
  The finer, shorter vias on memory and the area covered differ.
  Some charges could overlap thinning or metal in another quote.
  See the [signal and power requirements](ARRAY.md#external-connections).
* For the four memory wafers use the process estimate below.
  It assumes the [peripheral circuits](ARRAY.md#circuits-under-the-cells)
  fit on each memory wafer. No separate control wafer is included.

All wiring charges enter before yield. Omitting both explicit
charges gives $67.58. Adding just vias gives $69.83. Including
both gives $70.97. Doubling both gives $74.36. These cases
keep geometry and yield fixed. Routing failure cannot be repaired
by adding a dollar surcharge to an otherwise unchanged stack.

### Memory wafer price

Estimate a **mature production cost** for the four memory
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
   Use the ratio of 4F² to D1a on **all** cost, including any
   non-fab content embedded in the unit estimate.

~~~text
ceil(π × 150² / 53.27) × $2.0 × 1.8/1.0 = $4,777.20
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
ceil(π × 150² / 36) × $1.7 × 1.8/1.1 = **$5,463.49**. This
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
$2,263.50 × (5992 / 3677) × (1.8 / 1.5) ≈ $4,426.30
~~~

The second line treats all capacity as 20 nm, scales to 10 nm
with [AccelStack sections 20 and 10](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
and then scales D1d to 4F². Capacity, starts and good units
differ. The [product mix includes 20 nm and 1B](https://www.nanya.com/ESG/storage/file/967508ca-aad4-41bd-b337-12c56638caf1#page=13).
The equipment base is mature. [PDF p. 32](https://cdn.financialreports.eu/financialreports/media/filings/52061/2026/RNS/52061_rns_2026-04-07_8fac942b-9bfd-4553-a481-6f68df2f53a7.pdf#page=32)
shows accumulated depreciation and impairment of 196,569,345
on gross machinery of 243,215,675. This is a check on scale
with substantial uncertainty in both directions.

### The risk of a later node

[Tokyo Electron, p. 65](https://www.tel.com/ir/library/investors-guide/hq95qj0000000734-att/InvestorsGuide_E20261109_rev02.pdf#page=65)
shows F = 10 nm for D1d and a 24 nm capacitor pitch for
4F² vertical-channel cells at F = 12 nm. The [array design](ARRAY.md#circuits-under-the-cells)
needs 21 nm bitline pitch as well as 24 nm capacitor spacing.
[Micron's reported objections](https://www.tomshardware.com/pc-components/dram/micron-pulls-the-plug-on-future-4f2-dram-after-two-decades-of-research-in-dramatic-shift-company-says-architecture-offers-no-meaningful-density-advantages-increases-manufacturing-complexity-and-costs-and-has-fundamental-scaling-limitations)
to scaling this class of memory include capacitor pitch and process
complexity. Tool spending does not predict utilization, yield,
integration of oxide devices, lithography or the premium for
a new process. Neither the roadmap nor the pricing proxies
establish that the proposed stack can be made.

For a separate control, the earlier estimate starts with
AccelStack's $5,992 at 10 nm and scales by 1.8/1.5 to $7,190.40.
An alternative 3F convention for the 24 nm wordline pitch
in [Lee et al., Table 2](https://doi.org/10.1109/JXCDC.2026.3704358)
implies F = 8 nm. Interpolating between $9,346 at 7 nm and
$5,992 at 10 nm gives $8,228. These are alternative proxies
for the same input. Hold geometry and test time fixed.

| USD per memory wafer | USD per card | Extra 1% stack loss | Extra 5% |
| ---: | ---: | ---: | ---: |
| 4,299.48 | 67.19 | 67.84 | 70.57 |
| 4,426.30 | 68.19 | 68.85 | 71.62 |
| **4,777.20** | **70.97** | 71.66 | 74.55 |
| 5,254.92 | 74.75 | 75.47 | 78.52 |
| 5,463.49 | 76.40 | 77.14 | 80.26 |
| 5,992 | 80.58 | 81.36 | 84.66 |
| 7,110 | 89.42 | 90.29 | 93.97 |
| 7,190.40 | 90.05 | 90.93 | 94.64 |
| 8,000 | 96.46 | 97.40 | 101.38 |
| 8,228 | 98.26 | 99.22 | 103.27 |
| 9,346 | 107.10 | 108.15 | 112.58 |

If each plane needs **another** $5,992 wafer, $1,000 join
and $285 via process, charging four additional bond losses
alone brings the total to **$131.06**. Any added device loss,
heat or thickness would need further changes.

### Common inputs

[replay.py](replay.py) starts by reproducing the submitted
prices from these snapshots. They differ in geometry, rates,
test programs, wiring allowances and features.

| Snapshot | mm × mm | Memory planes | Test per stack | USD per card |
| --- | --- | ---: | ---: | ---: |
| [Earlier #455](https://github.com/strongkeep-debug/lamport/tree/f41542c0ae56890570c4ccaa6efb7397d215437d/experiments/split_rows) | 3.456 × 4.848 | 4 | $0.36 | 101.53 |
| [#505](https://github.com/inferphysics/lamport/pull/505/commits/fb2c4002b2c7b09876f6b26f4b277b2a1cd06e61) | 3.944 × 4.968 | 4 | $0.28 | 112.62 |
| [#474](https://github.com/inferphysics/lamport/pull/474/commits/5a5f4b3391ead0ddaae6ca2564af5d9cfd4c3d76) | 3.369984 × 4.848 | 4 | $0.22 | 97.74 |
| Here | 3.072 × 4.848 | 4 | $0.35 | 70.97 |

The earlier #455 and #474 both use $7,190.40 per memory wafer.
Keeping that input gives $90.05 here. At $4,777.20 for all,
the figures are $79.95, $76.72 and $70.97 in that order.
The earlier designs keep their original charges per test.

Next fix prices, wiring charges, yields per process, and dollars
per test at this design's values. Vary only the area for the first
nine rows. The final row changes the substrate and attach policy
for each **original** snapshot at its own prices. These controls
do not verify another design's schedule, test time or features.

| USD per card | Here | Area of #505 | Area of #474 |
| --- | ---: | ---: | ---: |
| Before test | 67.91 | 90.47 | 74.79 |
| All ports together | 70.09 | 92.67 | 76.98 |
| Selected partition | 70.97 | 93.56 | 77.86 |
| Four ports | 72.98 | 95.58 | 79.87 |
| Selected partition, all cold opens | 72.54 | 95.14 | 79.44 |
| $10 per stack | 155.30 | 178.60 | 162.41 |
| Selected, 95% per join | 84.79 | 111.78 | 93.02 |
| Selected, independent DRAM loss per wafer | 80.76 | 107.78 | 88.94 |
| Both loss changes | 96.58 | 128.89 | 106.35 |
| Each snapshot with shared substrate and doubled substrate rate | 78.72 | 124.23 | 107.70 |

At 99.5% per bond the four joins give 98.015%. Applying the
[XMC figure](https://www.xmcwh.com/en/site/3D-IC-platform)
to these particular interfaces is optimistic. The scorer uses
the memory yield term once. For independent loss apply the
whole DRAM factor including 0.969 four times, following the
[product model in AccelStack, Eq. 13](https://baichen318.github.io/misc/c20-paper.pdf#page=6).
The last row replaces P and the single attach factor. Pay
$0.010/mm² on four times the combined die area plus $0.005/mm²
of die area for bumps, then discard the assembly if any of
eight attachments fail. See the [prior package comparison](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/PROCESS.md).

### Fewer, larger stacks

The [sizing grid](sizing.json) changes device count at fixed
capacity per device. As a separate control, [combine](replay.py)
two or four active rectangles per stack. Keep one outer 24 µm rim,
four memory planes, the same total bytes, bandwidth and compute
across the card, and 172.8 GB/s per ring edge. Hold fab rates
fixed and exclude test charges.

| Stacks | Site mm × mm | Gross sites | USD before test | Engine ms/token |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 3.072 × 4.848 | 4,420 | 67.91 | 9.627486 |
| 4 | 6.096 × 4.848 | 2,197 | 70.01 | 9.410123 |
| 2 | 6.096 × 9.648 | 1,080 | 74.82 | 9.107397 |

Combining stacks saves time in the engine, even as gross sites
per card and yield decline. The larger stacks have no physical
link layout, thermal analysis or detailed timing check here.

## How much can the process and cooler cost?

Keep the references fixed at their snapshot prices except
for the last row, which updates only the memory wafer price.
Let x be extra dollars per wafer set specific to this design and
f an additional probability of losing a completed stack. Replace
W by W + x and G by G × (1 − f). The table gives the break-even
x at two loss rates, then the break-even loss at no extra charge.

| Reference | Extra USD/set at f = 0 | At f = 1% | f at x = 0 |
| --- | ---: | ---: | ---: |
| Earlier #455 | 15,458.89 | 14,960.58 | 31.02% |
| #505 | 21,066.87 | 20,512.48 | 38.00% |
| #474 | 13,541.48 | 13,062.34 | 28.26% |
| #474 at the same $4,777.20 wafer rate | 2,908.54 | 2,535.74 | 7.80% |

The last row is the tighter comparison. At zero extra loss, if
the tighter bitline pitch alone costs an extra $727.13 on each
memory wafer, the advantage is gone. A cooler premium specific
to this design would consume the $5.75 difference directly.
The 1β control at $5,463.49 applied only here leaves $0.32.

## Test time

Use [Taouil et al., sections III and IV-A](https://pure.tue.nl/ws/portalfiles/portal/114339147/ats10.pdf#page=6)
at 0.0382 × 321.943 / 218.056 dollars per second, with
[CPI-U for 2010 and 2025](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm).
At six seconds per 50 mm², one interval on this die takes
1.78716672 s. Keep the [prior allowances](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/PROCESS.md#test-time)
of one logic interval, fourteen array intervals divided by
eight and 10.8% of a logic interval for links.
For each bucket charge at least the time for enumerated work.

~~~text
Array = max(14 × 1.78716672 / 8, 4.099855168) = 4.099855168 s
Links = max(0.108 × 1.78716672, 0.17379312) = 0.19301400576 s
Total = 1.78716672 + 4.099855168 + 0.19301400576 = 6.08003589376 s
6.08003589376 × 0.0382 × 321.943 / 218.056 = 0.342910... USD
~~~

Round up to **$0.35 per stack** before yield. The [bank-selective
program](screen/paired/README.md) has 29,338,640 commands with
22,830,080 page hits. Bypass the normal codec to check all
1,036 bits. The raw interval of 3.96898656 s includes refresh,
[both retention holds](screen/README.md#holding-both-values)
and 0.15339872 s of link work. Next use the normal codec and
check the [queue at 1 GHz](screen/README.md#service-rate-burst).
Allow 4 µs of control per 2,048 ns trip, 1 ms setup per plane
per test and 512 MB/s effective transfer. This adds 0.284267328 s
for the array and 0.0203944 s for links. At 20 MB/s the same
sequences give $0.38 per stack or $71.23 per card.

| Program | USD per stack | USD per card |
| --- | ---: | ---: |
| All 16 ports together | 0.25 | 70.09 |
| Eight rotating ports, always reopen | 0.36 | 71.06 |
| Eight rotating, add same-value writes and always reopen | 0.44 | 71.76 |
| Eight, bank-selective, 80 ns inside a read burst | 0.35 | 70.97 |
| Same, 100 ns inside a read burst | 0.36 | 71.06 |
| Same, always reopen | 0.53 | 72.54 |
| Four ports, always reopen | 0.58 | 72.98 |

The all-active option saves $0.8739 per card. It misses
disturbances that require a different port to be idle at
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
8 × $0.35 × f / G per card. Diagnosis, map programming, recovery
yield and warranty effects are unknown.

For illustration, at $150 incremental cost per failed card,
the selected test pays for itself over the all-active case if
it avoids 5.83 incidents per 1,000 cards. That threshold ignores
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
to a five-wafer cut. That extrapolation needs demonstration.

At 3.0845 × 4.8605 mm pitch, an eight-by-six field occupies
24.676 × 29.2655 mm with the added strip, within a
[26 × 33 mm reticle](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Use x₀ = 1,500 and y₀ = 9,690 µm in the [map](singulation.py). Require all
four corners of each site including adjacent half streets
at least 200 µm inside a 148 mm usable radius. Count only
complete sites on partial shots. With the monitor strip in y,
76 full shots and 34 partial shots give 4,421 usable sites
and minimum clearance of 204.84 µm. The scorer charges 4,420.

| Extra x / y per field, µm | Whole sites at this offset |
| --- | ---: |
| 0 / 0 | 4,430 |
| 0 / 102.5 | 4,421 |
| 0 / 150 | 4,408 |
| 0 / 200 | 4,397 |
| 102.5 / 102.5 | 4,391 |

Wider marks on both axes would fall short at this origin.
The price takes no credit for extra sites.

Stop redistribution and metal before the streets. Pre-open
the dielectrics. Target 105 µm through depth including 30 µm
logic, four 7 µm memory layers and up to 47 µm for films and
process tolerance. See [Jourdain et al., p. 1](https://www.set-sas.fr/wp-content/uploads/electricallyyieldingcollectivehybridbondingfor3dstackingofics.pdf)
for thinning context on a different process. Exhaust all
16 sign patterns per axis for four offsets of 0.20 µm.
With two inward errors of 0.30 µm the common opening is at
least 11.1 µm and the rim at least 22.9 µm. Depth over opening
is 9.46. At 349 nm offsets the opening falls to 10.504 µm.
At 350 nm it fails the strict ratio below 10.

A 15 µm street gives 13.6 µm opening and costs **$71.04**
at unchanged yield. With 105 µm extra per field, x₀ = 1,410 and
y₀ = 19,500 µm the map gives 4,415 sites at 200 µm margin.
With 12.5 µm streets and a 3 mm edge the price is $71.86.
At 5 mm it is $73.72. Bow, residual films, handling and
edge damage require physical verification.

## Cooler

A [jet microchannel experiment](https://www.nature.com/articles/s41928-025-01449-4)
with a [university summary](https://mech.pku.edu.cn/xwzx/xwkx/0baed6d32511433dab994392c9de3f0b.htm)
reports an embedded cooler with 25 µm channels at 120 mL/min.
Transfer its reported 0.036 K cm²/W to a target of 3.6 mm² K/W.
Here a separate silicon cooler would have to reach that target
after attachment to the outer 7 µm wafer. The published test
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

[Table 3 of the hybrid bonding review](https://www.mdpi.com/2079-9292/14/13/2682)
reports 0.80 ± 0.08 mm² K/W at 1.75 µm pitch and 22% copper
for the Oprins study. Use the central value for thermal landing
pads over the bank regions. Use 1.2 mm² K/W, the comparison
in section 2.6, for the electrical fields and rim. The
[thermal pads in US20240021488A1](https://patents.google.com/patent/US20240021488A1/en)
illustrate electrically isolated pads. Patterning over an array
without interfering with its interconnect or causing unacceptable
stress is a requirement for this design.

Use 419 columns and 683 rows at 1.75 µm pitch per port.
Across 16 ports the 4,578,832 pitch cells cover 94.16% of
the die. Allow 94% effective area. This leaves little spare
pad area. The keep-outs on the logic die for external vias
apply to active circuits. This calculation requires thermal
pads in the bond metal above those regions too. The spatial
study below also removes the affected pads. For a first
check use parallel conductances between isothermal surfaces.

~~~text
R = 1 / (0.94/0.80 + 0.06/1.20) = 0.81633 mm² K/W
~~~

Round up to 0.82 at each of four interfaces. A measured
0.88 on the filled part would instead need about 0.90
effective. A uniform estimate with 130 W/(m K) silicon,
17 °C coolant, all heat at logic, 10 K local allowance
and an 85 °C ceiling gives 58 × A / (3.6 + 0.20 + 4 × 0.82
+ 58 / 130) = 114.77 W. Maintaining 17 °C could require
a chiller and condensation control. The spatial check
below sets a lower limit.

### Local heating

[spreading.py](spreading.py) models the die first, then
[rails.py](rails.py) adds delivery losses. Use 120 W/(m K),
the [350 K value for high-purity silicon, Table I-10](https://ntrs.nasa.gov/api/citations/19660014513/downloads/19660014513.pdf#page=40).
Doping, thin films, temperature gradients and interconnect
can all change this bulk reference.

Rotate the [panels](dot/README.md#switching-power) through
90 degrees. Number the ports in row-major order from zero.
Leave 5 and 10 vacant for 14 panels. Put
four stagger rows on each attention panel and one on the
others. Spread all 312 blocks' switching power over the rows
even when a path is idle. Place two bands of storage and
delivery beside the panel sites. Compare moving one eighth
of their total area to each empty site with keeping all
of it local. Use one codec and selector per port, fourteen
edge link rectangles, duplicate-wire power on the strips,
idle power over the full die and residual power over free
bank area. Split memory power equally between logic and the
four arrays together. Also put it all at logic. Check bounds,
intersections, free area and power conservation.

| 14 panels, peak °C before delivery losses | Nominal | Stress | Stress, heat at logic |
| --- | ---: | ---: | ---: |
| 120 W/(m K), filled 0.80 | 70.57 | 74.49 | 76.08 |
| 120 W/(m K), filled 0.88 | 72.73 | 76.78 | 78.52 |
| 100 W/(m K), filled 0.88 | 73.97 | 78.09 | 79.85 |
| 120 W/(m K), filled 0.88, logic 15 µm and memory 10 µm | 74.79 | 78.94 | 80.71 |

At 0.88 and 120 W/(m K), include [the DC grid and via losses](ARRAY.md#current-and-temperature-limits).
Use the peak over 24, 12 and 8 µm meshes. At the engine's
87.5306 W the coupled model gives 75.36 °C. Stress at
96.71049 W includes the higher row energy and refresh budget
at the shorter engine time. With local storage, up to 5.32 W of
delivery heat and all sources at logic, the peak stays below
82.96 °C. Raising the filled resistance to 1.2 gives **92.87 °C**
in the 24 µm control.

Also exclude any 1.75 µm pitch cell intersecting a 12 µm
via square. Apply all 3,794 exclusions at **each** bond, even
though the external vias are on logic. This removes 208,544
distinct pitch cells per interface. Keep the same allowance
per cell for an effective 89.72% covered area. Integrate the
remaining rectangles onto each grid and re-solve. With all
heat on logic and SRAM local, the respective peaks at 24,
12 and 8 µm are **82.774, 83.009 and 83.121 °C**. Use 83.13 °C
rounded up for the power limit.

For a fixed map, scale even the nonresistive heat quadratically
above the stress point. With fixed resistances and current
proportional to power this overstates the rise of the linear
terms. The temperature screen gives 96.71049 × √(68 /
(83.13 − 17)) ≈ 98.07 W. The [single-branch stress](ARRAY.md#current-and-temperature-limits)
gives 96.71049 × 200/197.76 = 97.81 W. Round the lower limit
down to **97 W of internal loads**, excluding delivery loss
at the package input. Use 14 panels.
These limits depend on the load distribution, material
properties and supply network.

### Conduction check

Use zero flux on the four edges and the back of logic. Apply
the cooler and joint resistance at the top face. Model each
memory plane as a 7 µm slab with its devices on the lower face
unless changing thickness explicitly. Logic is 30 µm by default.
Resolve both faces of each memory plane and one logic surface.

The cell-centered lateral Laplacian has cosine eigenvectors.
For the square root v of each nonnegative eigenvalue of the
negative Laplacian, a silicon slab of thickness t and conductivity
k has diagonal flux coefficient kv coth(tv) and off-diagonal
−kv / sinh(tv). Use k/t and −k/t at zero. The insulated logic
back contributes kv tanh(tv). Solve a tridiagonal system per
mode, correcting the nonuniform contact flux in physical space.
Check the residual on every face below 10⁻⁶ W/mm² and the total
power at the plate to 10⁻⁶ W. A separate check excites each
plane uniformly and compares to the series resistances.

Run with SciPy from the project's reference extra. For the
first table use 112 × 160 cells, then double and quadruple
both dimensions. Values shown use 448 × 640. The last two
meshes differ by less than 0.02 °C in the four rows shown.
This checks discretization of these maps. It cannot resolve
microscopic hot spots, transients, coolant warming along a
channel or a different floorplan.

~~~sh
for scale in 1 2 4
do
    uv run --no-sync python experiments/split_rows/spreading.py --scale "$scale"
done
uv run --no-sync python experiments/split_rows/rails.py --controls
uv run --no-sync python experiments/split_rows/rails.py --scale 2
uv run --no-sync python experiments/split_rows/rails.py --scale 3
for scale in 1 2 3
do
    uv run --no-sync python experiments/split_rows/rails.py --scale "$scale" --reserve
done
~~~
