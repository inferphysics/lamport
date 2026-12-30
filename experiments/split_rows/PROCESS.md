# Price and process limits for seven memory wafers

[Design](README.md) · [Prices](../../silicon/etched-rows.yaml) · [Field placement](singulation.py) · [Recompute](replay.py)

## How the price falls

The [prior card](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md) used five planes, each with
1,168 rows per bank. Seven planes with 832 rows cost more per
wafer set but make a smaller footprint possible. The reduction in
**rows per bank** and in **logic area per stack** lets the same
wafer accommodate more sites, even with more banks overall.

Use the midpoint of the [SF7 price range](https://siliconanalysts.com/data/wafer-pricing)
following [#474](https://github.com/inferphysics/lamport/pull/474).
The previous [wafer and package inputs](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/PROCESS.md#recurring-cost)
include a $5,992 DRAM wafer and a $1,000 bonding step.
SF7 transfer of the logic, including density and clocks, remains
a design assumption. All costs below are USD.

~~~text
A = 4.388² = 19.254544 mm²
r = (150 − 2) / (4.388 + 0.0125)
N = floor(π r (r − √2)) = 3,404 gross sites
W = 8000 + 7 × (5992 + 1000) = 56,944 USD
G = 0.975 × 0.99 × 0.995⁷ × (1 + 0.09 A/1000)⁻¹⁰ × (1 + 0.08 A/1000)⁻¹⁰
  = 0.9019810099
P = 8 × 0.025253 × A = 3.889880 USD
C = 8 × (W/N + 0.38) / G + P = 155.631918 USD
~~~

Holding these prices, area and test time fixed, even 100% yield
would give **$140.76**. Lower costs would need a different
geometry, wafer bill, package or test. There is no universal
lower bound at that number.

The table uses the same cost equations for each design, with its own
wafer count, die size, street and test duration. For [#474](https://github.com/sdwous/lamport/blob/a0abbaff51e5c2f4c405992fc610ed71b7c1be41/experiments/sf7_split_rows/README.md)
use the area implied by its layer density, 26.180284932 mm². For
the site formula take the square root of the area. This reproduces
its $161.426975 result with all ports active. It does not revalidate
that design's timing or physical layout.

| Price per card, USD | Seven planes | [Prior five](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md) | [#474 at a0abbaff](https://github.com/sdwous/lamport/blob/a0abbaff51e5c2f4c405992fc610ed71b7c1be41/experiments/sf7_split_rows/README.md) |
| --- | ---: | ---: | ---: |
| Before test | 152.26 | 161.80 | 158.76 |
| All 16 ports active | 154.66 | 164.55 | **161.43** |
| Eight rotating ports | **155.63** | **165.53** | 162.40 |
| Four active ports | 157.67 | 167.58 | 164.45 |
| Full serial allowance | 169.65 | 179.49 | 176.09 |
| $10 per stack | 240.96 | 250.71 | 247.61 |
| 95% per join, eight active | 213.69 | 207.23 | 203.31 |
| Independent DRAM loss per plane, eight active | 197.61 | 198.34 | 194.33 |
| Independent DRAM loss per plane, all active | 196.37 | 197.17 | 193.15 |
| Shared package risk and doubled substrate rate, eight active | 170.31 | 182.21 | 178.78 |

The independent case raises the complete DRAM yield factor,
including 0.975, to the number of planes. The shared package
case uses the [same stress calculation](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/PROCESS.md#cost-sensitivity)
across all three cards. The result depends on which loss sources
are correlated within a bonded site.
At the submitted test widths that change puts this design at
**$197.61** and #474 at **$193.15**. The stock scorer applies
one DRAM yield factor per stack, plus a separate bond yield
raised to the number of joins. Defects independent across memory
wafers would matter greatly on a real line.

## How much can the process and cooler cost?

The 99.5% per join in the [price file](../../silicon/etched-rows.yaml)
transfers an [XMC figure](https://www.xmcwh.com/en/site/3D-IC-platform)
to a different structure. Seven joins compound to 96.552%.
At equal join yield on every card, the two break-even points
are **96.4685%** against the prior card and **97.6908%** against
#474. Keep each entry's submitted test width. Negative values
mean this design has lost the price comparison before adding
any new cooling cost.

| Yield per join | Remaining USD vs prior | Remaining USD vs #474 |
| --- | ---: | ---: |
| 95% | −6.46 | −11.61 |
| 97% | 2.04 | −2.61 |
| 98% | 5.51 | 1.09 |
| 99% | 8.54 | 4.33 |
| 99.5% | 9.90 | 5.80 |
| 100% | 11.17 | 7.16 |

An additional wafer-set cost D and a post-process fractional loss L
give `8 × ((W + D)/N + 0.38) / (G × (1 − L)) + P`. At 99.5%,
the entire advantage over #474 is consumed by **$2,224.10** extra
per set at zero loss, **$1,619.49** at 1% loss, or **3.68%**
extra loss with no surcharge. These are alternatives. At $500
and 1% the estimate is $158.48, with $2.95 left for the whole
card's incremental cooler cost. Lamport prices neither the cooler
nor the power to run it. A different cooling system could easily
cost more than that.

## Test time

Use [the earlier tester rate](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#testing-the-selected-card)
of 0.0382 × 321.943 / 218.056 dollars per second. At six seconds
per 50 mm², one interval on a 4.388 mm die is 2.31054528 s.
Budget one full logic interval, two array intervals per plane
across eight ports and 1.8% of one interval for each join.

~~~text
1 + 14/8 + 7 × 0.018 = 2.876 intervals
2.876 × 2.31054528 = 6.64512822528 seconds
6.64512822528 × 0.0382 × 321.943 / 218.056 = 0.374781... USD
~~~

Round that up to **$0.38 per stack** before yield. The
[eight-port controller](screen/README.md) issues 16,859,164
commands with 371 refresh sweeps. At 200 ns per command the data
portion uses 3.803974 s of the 4.334583 s allocation. There is
no measured logic test time or at-speed coverage. Changing test
width also affects switching noise, diagnosability and power.

| Policy | Allowed USD per stack | USD per card |
| --- | ---: | ---: |
| All ports together | 0.27 | 154.66 |
| Eight at a time, with rotating neighbors | 0.38 | 155.63 |
| Four at a time | 0.61 | 157.67 |
| Full serial, 15 intervals | 1.96 | 169.65 |

The all-active version saves $0.98 per card using unrounded
costs. It loses the idle-neighbor checks. The full
serial allowance is a sensitivity using one interval for each
of logic, seven memory planes and seven joins. Only the
eight-port case has the supplied sequencer. None of these
budgets establishes a shipped defect rate.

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
to an eight-wafer cut. That extrapolation needs demonstration.

At 4.4005 mm pitch, a five-by-seven field occupies
22.0025 × 30.906 mm, within a [26 × 33 mm reticle](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Place a field boundary at x = 0 and y = −13,900 µm. Require
all four corners of each site, including its adjacent half streets,
to lie at least 100 µm inside a 148 mm usable radius. Count
only complete sites on partial shots. With ordinary cuts in x
and 102.5 µm extra per field in y, there are 80 full shots and
42 partial shots, 3,414 usable sites and a minimum additional
clearance of 104.499 µm. The scorer charges 3,404.

| Extra x / y per field, µm | Whole sites at this offset |
| --- | ---: |
| 0 / 0 | 3,418 |
| 0 / 102.5 | 3,414 |
| 0 / 150 | 3,408 |
| 0 / 200 | 3,404 |
| 102.5 / 102.5 | 3,392 |

Even a 200 µm radial safety margin works at the selected spacing.
Wider marks on both axes would fall short at this origin. No
extra sites from the map are credited in the price.

Allow 80 µm of silicon plus up to 20 µm of other depth in the
pre-opened cut corridor. The 20 µm is a process requirement.
The full stack thickness has not been measured. Seven signed offsets of
0.20 µm and two inward errors of 0.30 µm leave at least 10.5 µm
of common opening and 22.3 µm of rim. Exhaust all 128 sign
patterns independently per axis. Depth to opening is at most
9.524 under these bounds. At 105 µm depth or 272 nm per-join
offset the strict 10:1 target fails. A 15 µm street gives
13 µm of opening and prices at $155.81, assuming the same
yield. At this width, a separate map with 105 µm extra per field,
zero x offset and −725 µm y offset fits 3,408 sites with a
200 µm margin, eight above the 3,400 charged. At a
3 mm edge with 12.5 µm streets the price is $157.71. At 5 mm
it is $162.00. Bow, residual films, transfer and edge damage
remain unmodeled.

## Cooler

A [jet microchannel experiment](https://www.nature.com/articles/s41928-025-01449-4)
with a [university summary](https://mech.pku.edu.cn/xwzx/xwkx/0baed6d32511433dab994392c9de3f0b.htm)
reports an embedded cooler with 25 µm channels at 120 mL/min.
Transfer its reported 0.036 K cm²/W to a target of 3.6 mm² K/W.
Here a separate silicon cooler would have to reach that target
after attachment to the outer 10 µm wafer. The published test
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

Reserve a pitch along all edges of both bank regions at each port.
At 1.75 µm this leaves 618 columns and 377 + 225 rows of pitch
cells per port. Across 16 ports those cells cover 94.68% of
the die. Allow 94% effective area. Treat the face as parallel
conductances between isothermal surfaces.

~~~text
R = 1 / (0.94/0.80 + 0.06/1.20) = 0.81633 mm² K/W
~~~

Round up to 0.82 at each of seven interfaces. A measured
result of 0.88 on the filled part would instead need about
0.90 effective. The [thermal limits](README.md#thermal-limits)
show both. The raw bandwidth check fails that second case.
The temperature estimate lumps all heat at the logic side
and adds a 10 K local allowance. It omits fine-scale spreading,
temperature-dependent material properties, process yield
of the added contacts and flow variation. Maintaining 17 °C
at the cold plate could require a chiller and condensation
control. There is no supplier quote for these steps.
