# Process and price limits for six memory wafers

[Design](README.md) · [Prices](../../silicon/etched-rows.yaml) · [Field placement](singulation.py) · [Recompute](replay.py)

## Price per card

One 300 mm wafer set holds one SF7 logic wafer, six 1d-class
DRAM wafers and six bonds. Use [the pricing file](../../silicon/etched-rows.yaml)
for the primary sources and [the earlier revision](https://github.com/strongkeep-debug/lamport/blob/5706156a48456f6d888a2c3bcc55b27bc9456d55/experiments/split_rows/PROCESS.md)
for the previous seven-plane rectangle. The sizer uses an equal-area square.
The [independent map](singulation.py) below uses rectangles.

~~~text
A = 4.752 × 4.064 = 19.312128 mm²
r = (150 − 2) / (√A + 0.0125)
N = floor(π r (r − √2)) = 3,393 gross sites
W = 8000 + 6 × (5992 + 1000) = 49,952 USD
G = 0.975 × 0.99 × 0.995⁶ × (1 + 0.09 A/1000)⁻¹⁰ × (1 + 0.08 A/1000)⁻¹⁰
  = 0.9064249867
P = 8 × 0.025253 × A = 3.901513 USD
C = 8 × (W/N + 0.38) / G + P = 137.190644 USD
~~~

At fixed area, rates and test duration, perfect yield gives
**$124.72**. Only the recurring items in the [cost model](../../docs/design/silicon-cost.md)
are included. A board, power supply, cooling hardware, masks,
licenses, software, labor beyond the unit rates and margin are
outside that price. The wafer prices are process proxies.

### Common inputs

[replay.py](replay.py) recalculates the three cards at
the same rates using different footprints. The [previous version](https://github.com/strongkeep-debug/lamport/blob/5706156a48456f6d888a2c3bcc55b27bc9456d55/experiments/split_rows/README.md)
uses 4.848 × 3.768 mm². For [#474](https://github.com/sdwous/lamport/blob/8b05b3e434afe819e4ac1a5bfdd100085acb7176/experiments/sf7_split_rows/README.md)
use 4.388 × 4.349856 mm². This reproduces $153.195151 with
16 active ports. It does not verify the other machine's schedule.

| USD per card | Six planes | Previous #455 | #474 |
| --- | ---: | ---: | ---: |
| Before test | 133.84 | 144.10 | 150.89 |
| All 16 ports active | 136.13 | 146.31 | **153.20** |
| Eight rotating ports | **137.19** | **147.29** | 154.26 |
| Four active ports | 139.22 | 149.24 | 156.21 |
| Full serial allowance | 148.84 | 160.57 | 168.09 |
| $10 per stack | 222.10 | 232.65 | 239.56 |
| 95% per join, eight active | 179.85 | 202.23 | 211.80 |
| Independent DRAM loss per plane, eight active | 167.32 | 186.15 | 195.72 |
| Independent DRAM loss per plane, all active | 166.02 | 184.91 | 194.36 |
| Shared package risk and doubled substrate rate, eight active | 150.54 | 161.19 | 168.81 |

The stock rule applies memory yield once. The independent
alternative raises the full DRAM term, including 0.975, to the
sixth power here and seventh for the two older designs. The [shared substrate alternative](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/PROCESS.md)
puts assembly at risk on any of eight failed attachments and
charges 0.010 USD per mm² of organic substrate plus bumps.

Holding the previous 3,591-site geometry and $0.36 test price
fixed, removing one wafer and its bond gives $129.42. This intermediate
point does **not** fit the proposed memory. Growing the site reduces
the count to 3,393 and raises the estimate to $137.01. The $0.38
test brings it to $137.19. These differences depend on the order
of substitutions. No yield recovery from repair or correction enters G.

### Fewer, larger stacks

The [sizing grid](sizing.json) changes device count at fixed
capacity *per device*. For a different control, [combine](replay.py)
two or four active rectangles per stack. Keep one outer 24 µm rim,
six memory planes, the same total bytes, bandwidth and compute
across the card, and 172.8 GB/s per ring edge. Hold all fab rates
fixed and exclude test charges throughout.

| Stacks | Site mm × mm | Gross sites | USD before test | Engine ms/token |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 4.752 × 4.064 | 3,393 | 133.84 | 9.627486 |
| 4 | 9.456 × 4.064 | 1,677 | 139.66 | 9.410123 |
| 2 | 9.456 × 8.080 | 822 | 151.55 | 9.107397 |

The four-stack option saves 0.217 ms per token in the engine,
but gross sites per card fall from 424.125 to 419.25 and G falls
from 90.64% to 87.75%. The larger options cost more even with
free local traffic among joined blocks. They have no physical
link layout, thermal analysis or detailed schedule here.

### The risk of a later node

[Tokyo Electron's roadmap, p. 58](https://www.tel.com/ir/library/investors-guide/hq95qj0000000734-att/InvestorsGuide_E20260511_rev00.pdf#page=58)
places generic 1d DRAM at F = 10 nm. For a process-class comparison
use the [AccelStack 10 nm row](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
The prior design already used this rate as a proxy for
[10 nm class 1c](https://news.skhynix.com/en/1c-lpddr6-development-2026/).
This pairing does not equate a marketing name with a measured pitch,
a DRAM wafer with a logic wafer or a projection with an available part.
[Micron's production timeline](https://s25.q4cdn.com/621799436/files/doc_financials/2027/q1/Q1FY27-Prepared-Remarks.pdf#page=2)
puts its 1δ ramp in the second half of 2027. No comparable custom
wafer quote or yield distribution was found. See the [cell and
whole-die estimates](ARRAY.md#how-sensitive-is-the-area) separately.

The [price sweep](replay.py) first applies common inputs. Varying
only the new process is more demanding. Hold the other two
cards fixed at $147.29 and $153.20. A premium on all six DRAM
wafers changes their price from $5,992 to $5,992 × (1 + premium).
The right column also discards another 1% of finished stacks.

| Premium on 1d | USD per card | With 1% extra stack loss |
| ---: | ---: | ---: |
| 0% | 137.19 | 138.54 |
| 5% | 141.87 | 143.26 |
| 10% | 146.54 | 147.98 |
| 15% | 151.22 | 152.71 |
| 20% | 155.89 | 157.43 |

## How much can the process and cooler cost?

The [XMC yield](https://www.xmcwh.com/en/site/3D-IC-platform)
is an optimistic transfer to a different structure. At 99.5% per
bond the six joins give 97.037%. The difference grows at lower
common yields because this stack uses one fewer bond. Use the
submitted test widths and an unchanged rate per wafer.

| Yield per join | Remaining USD vs prior | Remaining USD vs #474 |
| ---: | ---: | ---: |
| 95% | 22.38 | 30.48 |
| 97% | 16.11 | 23.14 |
| 98% | 13.49 | 20.04 |
| 99% | 11.16 | 17.27 |
| 99.5% | 10.10 | 16.00 |
| 100% | 9.10 | 14.80 |

Let x be extra USD per wafer set specific to this design and
f an additional probability of losing a completed stack. Replace
W by W + x and G by G × (1 − f). Solving for x gives the
following break-even values. The last column instead sets x to
zero. A cooling cost charged per finished card would consume
the dollar differences above directly.

| Reference | Extra USD/set at f = 0 | At f = 1% | f at x = 0 |
| --- | ---: | ---: | ---: |
| Seven-plane #455 | 3,881.74 | 3,330.51 | 7.04% |
| #474 at 16 ports | 6,152.73 | 5,578.79 | 10.72% |

At zero extra loss those amounts give $6,638.96 and $7,017.46
per DRAM wafer. Neither is a price prediction.

## Test time

Use [the earlier tester rate](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#testing-the-selected-card)
of 0.0382 × 321.943 / 218.056 dollars per second. At six seconds
per 50 mm², one interval on this die is 2.31745536 s.
Reserve one logic interval plus 1.8% per interface and hold
the seven-plane array allowance at 14 intervals divided by eight.
The smaller 12/8 allowance would miss the raw command budget.

~~~text
1 + 14/8 + 6 × 0.018 = 2.858 intervals
2.858 × 2.31745536 = 6.62328741888 seconds
6.62328741888 × 0.0382 × 321.943 / 218.056 = 0.373549... USD
~~~

Round up to **$0.38 per stack** before yield. The [eight-port
controller](screen/README.md) issues 16,888,344 commands with
342 refresh requests. The tester extends two requests for the
[retention test](screen/README.md#holding-both-values), giving
344 sweeps. Each tag polarity gets a 32 ms gap for every group.
At 200 ns per command these holds bring the raw data portion from
3.778219 s to 3.842219 s of 4.305832 s. Each beat carries all
1,036 raw bits.
The [normal encoder and decoder](ecc/README.md) must be bypassed
so that a correctable error is still visible to the tester.

Use part of the remaining 51.253 ms of interface time for a
[service-rate burst](screen/README.md#service-rate-burst). With
512 MB/s of effective tester traffic and 1 ms setup per plane
the six programs need 30.591 ms in total. At 20 MB/s, charging
the excess beyond the original interface allowance at the same
tester rate gives $0.41 per stack or $137.46 per card. These are
conditions for the extra check. The raw test is the same in both
cases. No other test time is removed.

| Policy | Allowed USD per stack | USD per card |
| --- | ---: | ---: |
| All ports together | 0.26 | 136.13 |
| Eight at a time, rotating | 0.38 | 137.19 |
| Four at a time | 0.61 | 139.22 |
| Repeat the rotating test in full | 0.76 | 140.54 |
| Full serial, 13 intervals | 1.70 | 148.84 |

The rotating schedule costs $1.059106 per card to test for
disturbance of idle neighbors. All-active loses those checks.
At four ports the extra time may help with current limits. No
specific additional coverage was established. The serial case
uses one interval each for logic, six wafers and six joins.
Only the eight-port schedule has a sequencer here.

For a stack with an alarm, [diagnostics](screen/README.md#locating-an-error)
can identify a suspect group. Reject the stack under the scored
policy. A separate recovery option would inspect the fault, qualify
a spare, program the [lookup](control/README.md#replacing-damaged-groups)
and retest. For scale, charging another complete $0.38 on **every**
stack gives $140.54 per card with the original yield. At a repeat
fraction f the tester increment alone is 8 × $0.38 × f / G.
The extra charge prices time only. The cost of diagnosis, providing
the map, testing the new configuration, recovery yield and any
warranty benefit are unknown. There is no recovery assumption in
either column of the price comparison.

An economic break-even calculation needs a cost per escaped fault.
At $150 of additional cost per affected card, avoiding about
7.06 incidents per 1,000 cards would cover $1.059106 per card.
That example ignores changed scrap and repair costs. There is no
measured failure probability, at-speed coverage or test escape
rate. Denser screening can *reduce* the fraction shipped when
it identifies failures that cannot be repaired. A factory would
need per-lot test and return data before deciding.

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
to a seven-wafer cut. That extrapolation needs demonstration.

At 4.7645 × 4.0765 mm pitch, a five-by-eight field occupies
23.8225 × 32.7145 mm, within a [26 × 33 mm reticle](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Use x₀ = 2,320 and y₀ = 12,240 µm in the map. This centers
the inter-field strip at y = −12,240 µm. Require
all four corners of each site, including its adjacent half streets,
to lie at least 200 µm inside a 148 mm usable radius. Count
only complete sites on partial shots. With ordinary cuts in x
and 102.5 µm extra per field in y, there are 68 full shots and
34 partial shots, 3,400 usable sites and a minimum additional
clearance of 201.667 µm. The scorer charges 3,393.

| Extra x / y per field, µm | Whole sites at this offset |
| --- | ---: |
| 0 / 0 | 3,408 |
| 0 / 102.5 | 3,400 |
| 0 / 150 | 3,387 |
| 0 / 200 | 3,377 |
| 102.5 / 102.5 | 3,376 |

Wider marks on both axes would fall short at this origin. No
extra sites from the map are credited in the price.

Allow 70 µm of silicon plus up to 30 µm of other depth in the
pre-opened cut corridor. The 30 µm is a process requirement.
The full stack thickness has not been measured. Six signed offsets of
0.20 µm and two inward errors of 0.30 µm leave at least 10.7 µm
of common opening and 22.5 µm of rim. Exhaust all 64 sign
patterns independently per axis. Depth to opening is at most
9.346 under these bounds. At 107 µm depth or 317 nm per-join
offset the strict 10:1 target fails. A 15 µm street gives
13.2 µm of opening and prices at $137.34, assuming the same
yield. At this width, a separate map with 105 µm extra per field,
x₀ = 2,280 µm and y₀ = 2,080 µm fits 3,397 sites with a
200 µm margin, eight above the 3,389 charged. At a
3 mm edge with 12.5 µm streets the price is $138.98. At 5 mm
it is $142.74. Bow, residual films, transfer and edge damage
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
At 1.75 µm this leaves 656 columns and 571 rows of pitch
cells per port. Across 16 ports those cells cover 95.04% of
the die. Allow 94% effective area. Treat the face as parallel
conductances between isothermal surfaces.

~~~text
R = 1 / (0.94/0.80 + 0.06/1.20) = 0.81633 mm² K/W
~~~

Round up to 0.82 at each of six interfaces. A measured
result of 0.88 on the filled part would instead need about
0.90 effective. The [thermal limits](README.md#thermal-limits)
show both. The raw bandwidth check passes both at a 17 °C inlet.
The temperature estimate lumps all heat at the logic side
and adds a 10 K local allowance. It omits fine-scale spreading,
temperature-dependent material properties, process yield
of the added contacts and flow variation. Maintaining 17 °C
at the cold plate could require a chiller and condensation
control. There is no supplier quote for these steps.
