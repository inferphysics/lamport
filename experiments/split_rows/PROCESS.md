# Process and price limits for six memory wafers

[Design](README.md) · [Prices](../../silicon/etched-rows.yaml) · [Field placement](singulation.py) · [Recompute](replay.py)

## Price per card

One 300 mm wafer set holds one SF7 logic wafer, six 1d-class
DRAM wafers and six bonds. Use [the pricing file](../../silicon/etched-rows.yaml)
for the primary sources and [the earlier revision](https://github.com/strongkeep-debug/lamport/blob/5706156a48456f6d888a2c3bcc55b27bc9456d55/experiments/split_rows/PROCESS.md)
for the previous seven-plane rectangle. The sizer uses an equal-area square.
The [independent map](singulation.py) below uses rectangles.

~~~text
A = 4.476 × 4.064 = 18.190464 mm²
r = (150 − 2) / (√A + 0.0125)
N = floor(π r (r − √2)) = 3,607 gross sites
W = 8000 + 6 × (5992 + 1000) = 49,952 USD
G = 0.975 × 0.99 × 0.995⁶ × (1 + 0.09 A/1000)⁻¹⁰ × (1 + 0.08 A/1000)⁻¹⁰
  = 0.9081522677
P = 8 × 0.025253 × A = 3.674910 USD
C = 8 × (W/N + 0.36) / G + P = 128.840067 USD
~~~

At fixed area, rates and test duration, perfect yield gives
**$117.34**. Only the recurring items in the [cost model](../../docs/design/silicon-cost.md)
are included. A board, power supply, cooling hardware, masks,
licenses, software, labor beyond the unit rates and margin are
outside that price. The wafer prices are process proxies.

### Common inputs

[replay.py](replay.py) recalculates the three cards at
the same rates using different footprints. The [previous version](https://github.com/strongkeep-debug/lamport/blob/5706156a48456f6d888a2c3bcc55b27bc9456d55/experiments/split_rows/README.md)
uses 4.848 × 3.768 mm². For [#474](https://github.com/sdwous/lamport/blob/8b05b3e434afe819e4ac1a5bfdd100085acb7176/experiments/sf7_split_rows/README.md)
use 4.388 × 4.349856 mm². This reproduces $153.195151 with
16 active ports. It does not verify the other machine's schedule.

| USD per card | Six planes | Seven-plane #455 | #474 |
| --- | ---: | ---: | ---: |
| Before test | 125.67 | 144.10 | 150.89 |
| All 16 ports active | 127.96 | 146.31 | **153.20** |
| Eight rotating ports | **128.84** | **147.29** | 154.26 |
| Four active ports | 130.69 | 149.24 | 156.21 |
| Full serial allowance | 139.85 | 160.57 | 168.09 |
| $10 per stack | 213.76 | 232.65 | 239.56 |
| 95% per join, eight active | 168.90 | 202.23 | 211.80 |
| Independent DRAM loss per plane, eight active | 156.44 | 186.15 | 195.72 |
| Independent DRAM loss per plane, all active | 155.37 | 184.91 | 194.36 |
| Shared package risk and doubled substrate rate, eight active | 141.38 | 161.19 | 168.81 |

The stock rule applies memory yield once. The independent
alternative raises the full DRAM term, including 0.975, to the
sixth power here and seventh for the two older designs. The [shared substrate alternative](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/PROCESS.md)
puts assembly at risk on any of eight failed attachments and
charges 0.010 USD per mm² of organic substrate plus bumps.

At the seven-plane #455 footprint and $0.36 test, removing one
wafer and bond takes the price from $147.29 to $129.42 before
resolving capacity. Change to six wider-mat planes and 3,607
sites per wafer and it falls to $128.84. The order matters.

Against [the previous six-plane version](https://github.com/strongkeep-debug/lamport/blob/1a5672d99ac7f8924b38e347de4685278e9bbdfd/experiments/split_rows/PROCESS.md),
keep its $0.37 test and change only the footprint. That takes
the card from $134.82 to $128.93. The final cent per stack saves
$0.0881 a card after yield. The actual array and service checks
take the same time. The logic and link allowances scale with area.
Neither repair nor a reduction in field failures enters G.

### Fewer, larger stacks

The [sizing grid](sizing.json) changes device count at fixed
capacity *per device*. For a different control, [combine](replay.py)
two or four active rectangles per stack. Keep one outer 24 µm rim,
six memory planes, the same total bytes, bandwidth and compute
across the card, and 172.8 GB/s per ring edge. Hold all fab rates
fixed and exclude test charges throughout.

| Stacks | Site mm × mm | Gross sites | USD before test | Engine ms/token |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 4.476 × 4.064 | 3,607 | 125.67 | 9.627486 |
| 4 | 8.904 × 4.064 | 1,784 | 130.80 | 9.410123 |
| 2 | 8.904 × 8.080 | 876 | 141.18 | 9.107397 |

The four-stack option saves 0.217 ms per token in the engine,
but gross sites per card fall from 450.875 to 446 and G falls
from 90.82% to 88.09%. The larger options cost more even with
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
| 0% | 128.84 | 130.10 |
| 5% | 133.23 | 134.54 |
| 10% | 137.62 | 138.97 |
| 15% | 142.01 | 143.41 |
| 20% | 146.40 | 147.84 |

## How much can the process and cooler cost?

The [XMC yield](https://www.xmcwh.com/en/site/3D-IC-platform)
is an optimistic transfer to a different structure. At 99.5% per
bond the six joins give 97.037%. The difference grows at lower
common yields because this stack uses one fewer bond. Use the
submitted test widths and an unchanged rate per wafer.

| Yield per join | Remaining USD vs prior | Remaining USD vs #474 |
| ---: | ---: | ---: |
| 95% | 33.33 | 41.43 |
| 97% | 25.80 | 32.83 |
| 98% | 22.61 | 29.17 |
| 99% | 19.76 | 25.87 |
| 99.5% | 18.45 | 24.36 |
| 100% | 17.20 | 22.91 |

Let x be extra USD per wafer set specific to this design and
f an additional probability of losing a completed stack. Replace
W by W + x and G by G × (1 − f). Solving for x gives the
following break-even values. The last column instead sets x to
zero. A cooling cost charged per finished card would consume
the dollar differences above directly.

| Reference | Extra USD/set at f = 0 | At f = 1% | f at x = 0 |
| --- | ---: | ---: | ---: |
| Seven-plane #455 | 7,553.69 | 6,965.64 | 12.85% |
| #474 at 16 ports | 9,972.51 | 9,360.28 | 16.29% |

At zero extra loss those amounts give $7,250.95 and $7,654.08
per DRAM wafer. Neither is a price prediction.

## Test time

Use [the earlier tester rate](https://github.com/strongkeep-debug/lamport/blob/e534ed4bc629380349e01ad874328aaa990c28d6/experiments/split_rows/README.md#testing-the-selected-card)
of 0.0382 × 321.943 / 218.056 dollars per second. At six seconds
per 50 mm², one interval on this die is 2.18285568 s.
Reserve one logic interval plus 1.8% per interface. Keep the
seven-plane array allowance of 14 intervals divided by eight.
Charge the larger of each allowance and its enumerated work.

~~~text
Array = max(14 × 2.18285568 / 8, 3.930936048) = 3.930936048 s
Links = max(6 × 0.018 × 2.18285568, 0.2296236) = 0.23574841344 s
Total = 2.18285568 + 3.930936048 + 0.23574841344 = 6.34954014144 s
6.34954014144 × 0.0382 × 321.943 / 218.056 = 0.358110... USD
~~~

Round up to **$0.36 per stack** before yield. The [raw
controller](screen/README.md) issues 16,888,344 commands with
342 refresh requests. The tester extends two requests for the
[retention test](screen/README.md#holding-both-values), giving
344 sweeps and both polarities at 32 ms. Bypass the normal codec
to see all 1,036 bits. Array commands take 3.6431872 s with holds.

Next use the normal codec and check the [queue at 1 GHz](screen/README.md#service-rate-burst).
Count all live and replacement groups. Allow 4 µs of control work
per 2,048 ns program, 1 ms of setup per plane and 512 MB/s
effective transfer. This adds 0.287748848 s for the array program.
The separate interface test takes 0.199032 s raw and 0.0305916 s at
full rate. At 20 MB/s charge the extra time in both buckets, which
gives $0.41 per stack or $129.28 per card at the same tester rate.

| Policy | USD per stack | USD per card |
| --- | ---: | ---: |
| All ports together | 0.26 | 127.96 |
| Eight rotating, every command opens the page | 0.36 | 128.84 |
| Eight, add same-value writes, reuse open page for writes at 100 ns | 0.37 | 128.93 |
| Same, reopen after each write | 0.40 | 129.19 |
| Eight, add same-value writes, open for every command | 0.44 | 129.54 |
| Eight, bank-selective, 80 ns internal reads | 0.36 | 128.84 |
| Same, 100 ns internal reads | 0.38 | 129.02 |
| Same, open for every command | 0.52 | 130.25 |
| Four at a time | 0.57 | 130.69 |
| Repeat the selected test in full | 0.72 | 132.01 |
| Serial allowance, 13 intervals | 1.61 | 139.85 |

The all-active control saves $0.8809. Its tester time includes the
full-rate work, but its March passes cannot expose disturbances
that require a different port to be idle at the same address.
The eight-port sequencer has two programs. The [extended one](screen/README.md#same-value-writes)
also checks repeated writes of the original value. It costs
$0.7047 more if every command opens the row. Quicker cases require
an open row, an actual intermediate write and sufficient recovery
time. The [bank-selective option](screen/paired/README.md)
also gates half the bank pairs in selected passes and changes
global order across planes. Its shortest setting also depends
on preserving a row across eight accesses. The scored program
pays for every opening. Four ports may help with current limits.
Only the eight-port versions have RTL. The serial allowance is
one interval each for logic, six wafers and six joins.

For a stack with an alarm, [diagnostics](screen/README.md#locating-an-error)
can identify a suspect group. Reject the stack under the scored
policy. A separate recovery option would inspect the fault, qualify
a spare, program the [lookup](control/README.md#replacing-damaged-groups)
and retest. At a repeat fraction f the extra test alone costs
8 × $0.36 × f / G per card. The cost of diagnosis, supplying the
map, confirmation, recovery yield and any warranty benefit are unknown.
No recovery assumption enters either price comparison.

As an illustration, at $150 of incremental cost per failed card,
the rotating test pays for itself over the all-active case if it
avoids 5.87 incidents per 1,000 cards. Compared with the rotating
test, the extended test with cold opens needs another 4.70 per
1,000 and the selective test with cold opens needs 9.40 per 1,000.
Those thresholds ignore scrap and repair costs. The simulations give no field
failure probabilities. More screening can reduce the fraction shipped
by finding failures the factory cannot repair. Choosing a production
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
to a seven-wafer cut. That extrapolation needs demonstration.

At 4.4885 × 4.0765 mm pitch, a five-by-eight field occupies
22.4425 × 32.7145 mm, within a [26 × 33 mm reticle](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Use x₀ = 1,860 and y₀ = 13,050 µm in the map. Require
all four corners of each site, including its adjacent half streets,
to lie at least 200 µm inside a 148 mm usable radius. Count
only complete sites on partial shots. With ordinary cuts in x
and 102.5 µm extra per field in y, there are 73 full shots and
34 partial shots, 3,612 usable sites and minimum clearance
of 203.258 µm. The scorer charges 3,607.

| Extra x / y per field, µm | Whole sites at this offset |
| --- | ---: |
| 0 / 0 | 3,619 |
| 0 / 102.5 | 3,612 |
| 0 / 150 | 3,604 |
| 0 / 200 | 3,597 |
| 102.5 / 102.5 | 3,591 |

Wider marks on both axes would fall short at this origin. No
extra sites from the map are credited in the price.

Reserve up to 30 µm for films and other depth in the pre-opened
cut. Six signed offsets of 0.20 µm and two inward errors of
0.30 µm leave at least 10.7 µm common opening and 22.5 µm of
rim. Exhaust all 64 sign patterns per axis. A strict ratio below
10:1 requires depth below 107 µm. Leave 2 µm for variation,
then allocate 60 µm to six memory layers, 30 µm as above, and
**15 µm to logic**. This adds 5 µm of silicon for spreading over
the previous version. See [Jourdain et al., p. 1](https://www.set-sas.fr/wp-content/uploads/electricallyyieldingcollectivehybridbondingfor3dstackingofics.pdf)
for thinning context on a different process. The 105 µm depth
is a design requirement. It gives a ratio of 9.813 at 200 nm
offset. At 233 nm the common opening is 10.502 µm. At 234 nm
the target fails.

A 15 µm street gives 13.2 µm of opening and costs **$129.01**
at unchanged yield. With 105 µm extra per field, x₀ = 1,920 µm
and y₀ = 7,500 µm there are 3,605 sites at 200 µm margin, three
above the 3,602 charged. With 12.5 µm streets and a 3 mm edge
the price is $130.55. At 5 mm it is $134.06. Bow, residual films,
transfer and edge damage require physical verification.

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

Reserve edge space for the thermal grid at each port. Use 618
columns and 571 rows at 1.75 µm pitch. Across 16 ports those
5,646,048 pitch cells cover 95.055% of the die. Allow 94%
effective area. Treat the face as parallel
conductances between isothermal surfaces.

~~~text
R = 1 / (0.94/0.80 + 0.06/1.20) = 0.81633 mm² K/W
~~~

Round up to 0.82 at each of six interfaces. A measured
result of 0.88 on the filled part would instead need about
0.90 effective. The [thermal limits](README.md#thermal-limits)
show both. The uniform comparison puts all heat at the logic side
and adds a 10 K local allowance. It omits fine-scale spreading,
temperature-dependent material properties, process yield
of the added contacts and flow variation. Maintaining 17 °C
at the cold plate could require a chiller and condensation
control. There is no supplier quote for these steps.

### Local heating

The simple 10 K allowance misses the hottest columns in a spatial
check. [spreading.py](spreading.py) solves a steady conduction
problem at the same nominal power without assuming that the
power is uniform. Keep the cooler, plate joint, pitch and 17 °C
inlet above. The 14-panel case gives **81.31 °C** rounded up
at 95.092816 W, leaving **3.69 K** of margin. With the same
heat pattern, constant material properties and linear transfer,
the limit is 95.092816 × 68 / 64.31 = **100.54 W** rounded down.
Use this in the price file. Fifteen panels at 99.516496 W give
81.37 °C rounded up and a higher proportional limit. The common
cap is a screen for the sizer. Neither limit guarantees operation
under a different distribution of power.

Use 120 W/(m K), the [350 K value for high-purity silicon,
Table I-10](https://ntrs.nasa.gov/api/citations/19660014513/downloads/19660014513.pdf#page=40).
It is a bulk reference. Doping, thin layers, temperature gradients
and interconnect can all change the result. Also check 130 as in
the simple model and 100 as a stress value. The filled region
uses either 0.80 or 0.88 mm² K/W, with 1.2 elsewhere. Scale the
rectangular pad coverage down from 95.055% to 94%.

Use the [panel dimensions and fast corner power ratios](dot/README.md#switching-power).
Place one centered panel per active port. Leave port 0 empty for
15 panels and both 0 and 15 empty for 14. Count from zero in
row-major order. Allow four rows of stagger blocks on the first
eight panels, one on the others. Spread all 312 blocks' switching
power over these rows even when one path is idle. Split SRAM,
rotators, steering and interface registers into two bands per port.
Use the codec and selector outlines on each port, one link budget
on each of fourteen and the duplicate wire draw on the landing
strips. Charge the idle density over the full die. Assign residual
logic power to remaining bank area. The script checks rectangle
bounds, intersections, remaining area and power conservation.
These are area allocations for heat sources. No full-chip
placement or external routing has been demonstrated.

Split the memory term equally between logic and memory by
default, distributing the latter across the six planes. This
split is uncertain. Place the entire term on logic in a separate
control. **Stress** keeps all panel and logic loads, 2.048 TB/s
at 0.88 pJ/bit and the [48-refresh program at 6 nJ per extra
row](ARRAY.md#row-energy). It draws 102.14 or 106.62 W. Both
exceed the common power screen. They are off-design checks.
The counts include extra opens averaged over a step. This
combines sustained raw traffic with the overhead of the actual
schedule. It is not a command-by-command power trace.

| 14 panels, °C | Nominal | Stress | Stress, memory heat on logic | Stress, moved bands |
| --- | ---: | ---: | ---: | ---: |
| 130 W/(m K), 0.80 | 80.56 | 83.60 | 85.05 | 82.79 |
| **120 W/(m K), 0.80** | **81.31** | **84.36** | **85.82** | **83.59** |
| 120 W/(m K), 0.88 | 84.43 | 87.62 | 89.21 | 86.79 |
| 120 W/(m K), 0.80, 10 µm logic | 82.28 | 85.34 | 86.80 | 84.62 |
| 120 W/(m K), 0.88, 25 µm logic | 82.73 | 85.92 | 87.51 | 84.97 |
| 120 W/(m K), 0.88, 40 µm logic | 80.90 | 84.08 | 85.67 | 83.02 |
| 100 W/(m K), 0.88, 40 µm logic | 82.66 | 85.87 | 87.48 | 84.87 |

At 15 panels, the 120 W/(m K), 0.80 case gives 81.37 °C
nominal and 84.45 °C under stress. Raising the filled region
to 0.88 gives 84.50 and 87.71 °C. At 25 °C inlet **add 8 °C**
to every peak in this model. Even the nominal points fail there.

The last column moves one eighth of the band area and power
per vacant port into its unused panel space. Longer paths need
timing and power checks. The thickness alternatives keep the
active logic at the first bond, adding lateral conduction on its
back side. Keep 10 µm on each memory wafer throughout.
[Thinning trials on older DRAM](https://doi.org/10.1109/ECTC32696.2021.00185)
found a process-dependent standby current penalty at 4 µm.
A different final thickness needs its own leakage, retention,
via and stress checks. At 40 + 6 × 10 µm plus 30 µm of other
depth, 130 µm exceeds the cut limit at the selected street.
The [15 µm alternative](#field-and-cut-checks) gives a 13.2 µm
opening and a ratio of 9.85. That option prices at $129.01
excluding changes in thinning, via or transfer cost. At 120 W/(m K)
it brings the 0.88 stress peak down from 87.62 to 84.08 °C.
It needs a new power qualification. Neither the wider street nor
the 40 µm thickness is in the submitted design.

### Conduction check

Use zero flux on the four edges and the back of logic. Apply
the cooler and joint resistance at the top face. Model each
memory plane as a 10 µm slab with its devices on the lower face
unless changing thickness explicitly. Logic is 15 µm by default.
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

Run with SciPy from the project's reference extra. Scale 1 uses
150 × 128 cells. Scale 2 doubles both dimensions and scale 4
gives the 600 × 512 results above. The largest change between
the last two meshes is below 0.02 °C. This checks discretization
of the proposed maps. It cannot resolve microscopic hot spots,
thermal transients, coolant warming along a channel, material
variation or a different floorplan.

~~~sh
uv run --no-sync python experiments/split_rows/spreading.py
uv run --no-sync python experiments/split_rows/spreading.py --scale 2
uv run --no-sync python experiments/split_rows/spreading.py --scale 4
~~~
