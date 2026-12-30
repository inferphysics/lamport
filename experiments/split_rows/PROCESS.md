# Process and price limits for seven memory wafers

[Design](README.md) · [Prices](../../silicon/etched-rows.yaml) · [Field placement](singulation.py) · [Recompute](replay.py)

## Price per card

One 300 mm wafer set holds one SF7 logic wafer, seven 1c-class
DRAM wafers and seven bonds. Use [the pricing file](../../silicon/etched-rows.yaml)
for the primary sources and [the earlier revision](https://github.com/strongkeep-debug/lamport/blob/61be8811d6608088028532d4e647d96c4028cea3/experiments/split_rows/PROCESS.md)
for the previous square. The sizer uses an equal-area square.
The [independent map](singulation.py) below uses rectangles.

~~~text
A = 4.848 × 3.768 = 18.267264 mm²
r = (150 − 2) / (√A + 0.0125)
N = floor(π r (r − √2)) = 3,591 gross sites
W = 8000 + 7 × (5992 + 1000) = 56,944 USD
G = 0.975 × 0.99 × 0.995⁷ × (1 + 0.09 A/1000)⁻¹⁰ × (1 + 0.08 A/1000)⁻¹⁰
  = 0.9034937217
P = 8 × 0.025253 × A = 3.690426 USD
C = 8 × (W/N + 0.36) / G + P = 147.287849 USD
~~~

At fixed area, rates and test duration, perfect yield gives
**$133.43**. Only the recurring items in the [cost model](../../docs/design/silicon-cost.md)
are included. A board, power supply, cooling hardware, masks,
licenses, software, labor beyond the unit rates and margin are
outside that price. The wafer prices are process proxies.

### Common inputs

[replay.py](replay.py) recalculates the three seven-plane cards at
the same rates using different footprints. The [previous version](https://github.com/strongkeep-debug/lamport/blob/61be8811d6608088028532d4e647d96c4028cea3/experiments/split_rows/README.md)
uses 4.388² mm². For [#474](https://github.com/sdwous/lamport/blob/8b05b3e434afe819e4ac1a5bfdd100085acb7176/experiments/sf7_split_rows/README.md)
use 4.388 × 4.349856 mm². This reproduces $153.195151 with
16 active ports. It does not verify the other machine's schedule.

| USD per card | Paired ends | Previous #455 | #474 |
| --- | ---: | ---: | ---: |
| Before test | 144.10 | 152.26 | 150.89 |
| All 16 ports active | 146.31 | 154.66 | **153.20** |
| Eight rotating ports | **147.29** | **155.63** | 154.26 |
| Four active ports | 149.24 | 157.67 | 156.21 |
| Full serial allowance | 160.57 | 169.65 | 168.09 |
| $10 per stack | 232.65 | 240.96 | 239.56 |
| 95% per join, eight active | 202.23 | 213.69 | 211.80 |
| Independent DRAM loss per plane, eight active | 186.15 | 197.61 | 195.72 |
| Independent DRAM loss per plane, all active | 184.91 | 196.37 | 194.36 |
| Shared package risk and doubled substrate rate, eight active | 161.19 | 170.31 | 168.81 |

The stock rule applies memory yield once. The independent
alternative raises the full DRAM term, including 0.975, to the
seventh power. The [shared substrate alternative](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/PROCESS.md)
puts assembly at risk on any of eight failed attachments and
charges 0.010 USD per mm² of organic substrate plus bumps.

The [SK hynix 1c announcement](https://news.skhynix.com/en/1c-lpddr6-development-2026/)
names the 10 nm class. Use the [AccelStack 10 nm row](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini)
as in the prior design. As a sensitivity only, [SK hynix's technology overview](https://news.skhynix.co.kr/expert-insights-dram-nand-prospect-1/)
also places 1c in an 11–12 nm class. Straight interpolation
between the $5,992 and $3,984 rows at 10 and 14 gives
$4,988–$5,490, midpoint $5,239. Process labels do not define
a price curve or establish equivalence to a DRAM process. I
keep $5,992 for scoring. Each comparison below holds its own
test width fixed across all five prices.

| DRAM wafer USD | Paired ends, eight | Previous #455, eight | #474, sixteen |
| ---: | ---: | ---: | ---: |
| 4,988 | 129.96 | 137.32 | 135.05 |
| 5,239 | 134.29 | 141.90 | 139.59 |
| 5,490 | 138.62 | 146.48 | 144.12 |
| **5,992** | **147.29** | **155.63** | **153.20** |
| 6,992 | 164.55 | 173.87 | 171.27 |

## How much can the process and cooler cost?

The [XMC yield](https://www.xmcwh.com/en/site/3D-IC-platform)
is an optimistic transfer to a different structure. At 99.5% per
bond the seven joins give 96.552%. Keep the submitted tester
widths below. At common rates the cost ordering holds over this
sweep because all three cards use the same number of wafers.

| Yield per join | Remaining USD vs prior | Remaining USD vs #474 |
| ---: | ---: | ---: |
| 95% | 11.46 | 8.10 |
| 97% | 9.93 | 7.03 |
| 98% | 9.26 | 6.55 |
| 99% | 8.64 | 6.11 |
| 99.5% | 8.34 | 5.91 |
| 100% | 8.06 | 5.71 |

Let x be extra USD per wafer set specific to this design and
f an additional probability of losing a completed stack. Replace
W by W + x and G by G × (1 − f). At 99.5% per join, the
advantage over #474 is exhausted by $2,395.74 extra per set at
zero loss, $1,789.42 at 1% loss, or 3.95% extra loss at zero
surcharge. At $500 and 1% the estimate is $149.98, leaving $3.21
per card. These limits do not establish the actual loss.

## Test time

Use [the earlier tester rate](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#testing-the-selected-card)
of 0.0382 × 321.943 / 218.056 dollars per second. At six seconds
per 50 mm², one interval on this die is 2.19207168 s.
Budget one full logic interval, two array intervals per plane
across eight ports and 1.8% of one interval for each join.

~~~text
1 + 14/8 + 7 × 0.018 = 2.876 intervals
2.876 × 2.19207168 = 6.30439815168 seconds
6.30439815168 × 0.0382 × 321.943 / 218.056 = 0.355564... USD
~~~

Round that up to **$0.36 per stack** before yield. The
[eight-port controller](screen/README.md) issues 16,859,164
commands with 371 refresh sweeps. At 200 ns per command the data
portion uses 3.803974 s of the 4.112326 s allocation. There is
no measured logic test time or at-speed coverage. Changing test
width also affects switching noise, diagnosability and power.

| Policy | Allowed USD per stack | USD per card |
| --- | ---: | ---: |
| All ports together | 0.25 | 146.31 |
| Eight at a time, with rotating neighbors | 0.36 | 147.29 |
| Four at a time | 0.58 | 149.24 |
| Full serial, 15 intervals | 1.86 | 160.57 |

The all-active version saves $0.97 per card using unrounded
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

At 4.8605 × 3.7805 mm pitch, a five-by-eight field occupies
24.3025 × 30.3465 mm, within a [26 × 33 mm reticle](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Place a field boundary at x = 0 and y = −4,300 µm. Require
all four corners of each site, including its adjacent half streets,
to lie at least 200 µm inside a 148 mm usable radius. Count
only complete sites on partial shots. With ordinary cuts in x
and 102.5 µm extra per field in y, there are 68 full shots and
38 partial shots, 3,598 usable sites and a minimum additional
clearance of 243.605 µm. The scorer charges 3,591.

| Extra x / y per field, µm | Whole sites at this offset |
| --- | ---: |
| 0 / 0 | 3,604 |
| 0 / 102.5 | 3,598 |
| 0 / 150 | 3,588 |
| 0 / 200 | 3,572 |
| 102.5 / 102.5 | 3,574 |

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
13 µm of opening and prices at $147.44, assuming the same
yield. At this width, a separate map with 105 µm extra per field,
zero x offset and −10,900 µm y offset fits 3,594 sites with a
200 µm margin, seven above the 3,587 charged. At a
3 mm edge with 12.5 µm streets the price is $149.23. At 5 mm
it is $153.28. Bow, residual films, transfer and edge damage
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

Reserve a pitch along the edges of the bank region at each port.
At 1.75 µm this leaves 670 columns and 529 rows of pitch
cells per port. Across 16 ports those cells cover 95.07% of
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
