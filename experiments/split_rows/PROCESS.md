# Cost and process limits for four memory planes

[Design](README.md) · [Prices](../../silicon/etched-rows.yaml) · [Field placement](singulation.py) · [Recompute](replay.py)

## Price per card

The price is per eight-stack card in the [challenge model](../../docs/design/silicon-cost.md).
The primary sources and classifications are in the [silicon file](../../silicon/etched-rows.yaml).
Use an equal-area square for gross sites in the engine, then check
the actual rectangles against a [field map](singulation.py).

~~~text
A = 3.456 × 4.848 = 16.754688 mm²
r = (150 − 2) / (√A + 0.0125)
N = floor(π r (r − √2)) = 3,921 sites per 300 mm wafer
W = 8576 + 4 × (7190.40 + 1285) = 42,477.60 USD per wafer set
G = 0.969 × 0.99 × 0.995⁴ × (1 + 0.09 A/1000)⁻²⁰ = 0.912354286
P = 8 × 0.025253 × A = 3.384849 USD
C = 8 × (W/N + 0.36) / G + P = 101.534079 USD
~~~

At the same area, rates and test time, perfect yield gives
**$92.93**. These are recurring silicon, test and package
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
charges gives $97.70. Adding just vias gives $100.25. Including
both gives $101.53. Doubling both gives $105.37. These cases
keep geometry and yield fixed. Routing failure cannot be repaired
by adding a dollar surcharge to an otherwise unchanged stack.

### The risk of a later node

[Tokyo Electron, p. 65](https://www.tel.com/ir/library/investors-guide/hq95qj0000000734-att/InvestorsGuide_E20261109_rev02.pdf#page=65) shows F = 10 nm for D1d and
a 24 nm capacitor pitch for 4F² vertical-channel cells at F = 12 nm.
Use this forward-looking geometry in **both** directions. At
25 nm the same [packing calculation](ARRAY.md#how-sensitive-is-the-area)
already gives **$110.12**. Scaling, isolation, sensing and
storage are separate constraints. This is a proposed custom
process. The roadmap does not establish availability.

Proxy the relative manufacturing effort with the
[Applied Materials equipment intensity comparison, p. 16](https://ir.appliedmaterials.com/static-files/2e2e3831-97bb-439c-a469-14b855b6d4f0#page=16).
Use the full 1.8 / 1.5 ratio between the two classes on the
[AccelStack 10 nm rate](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini) of $5,992 from the previous
study. This gives **$7,190.40**. Equipment spending per start
does not establish total wafer price, utilization or the cost
of this particular transistor. The comparison presumes a mature
process. As a separate check, interpreting the 24 nm spacing
with the 2.79F convention in [Lee et al.](https://doi.org/10.1109/JXCDC.2026.3704358) gives F = 8.60 nm.
Linear interpolation between $9,346 at 7 nm and $5,992 at 10 nm
then gives $7,554.80. Neither conversion is a vendor quote.

| USD per memory wafer | USD per card | Extra 1% stack loss | Extra 5% |
| ---: | ---: | ---: | ---: |
| 5,992 | 90.81 | 91.70 | 95.42 |
| 7,110 | 100.81 | 101.80 | 105.94 |
| 7,190.40 | 101.53 | 102.53 | 106.70 |
| 7,554.80 | 104.79 | 105.82 | 110.13 |
| 8,000 | 108.78 | 109.84 | 114.32 |
| 9,346 | 120.82 | 122.00 | 127.00 |

If each plane needs **another** $5,992 wafer, $1,000 join
and $285 via process, charging four additional bond losses
alone brings the total to **$169.93**. Any added device loss,
heat or thickness would need further changes.

### Common inputs

[replay.py](replay.py) starts by reproducing the submitted
prices from the following snapshots. They differ in the number
of planes, geometry, rates, test program and features.

| Snapshot | mm × mm | Memory planes | Test per stack | USD per card |
| --- | --- | ---: | ---: | ---: |
| [Earlier #455](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows) | 4.476 × 4.064 | 6 | $0.36 | 128.84 |
| [#505](https://github.com/inferphysics/lamport/pull/505/commits/fb2c4002b2c7b09876f6b26f4b277b2a1cd06e61) | 3.944 × 4.968 | 4 | $0.28 | 112.62 |
| [#474](https://github.com/inferphysics/lamport/pull/474/commits/a4f83c97a1caf49a35e2ecefbd068fba5edc98bb) | 3.844 × 4.960 | 4 | $0.26 | 109.34 |
| Here | 3.456 × 4.848 | 4 | $0.36 | 101.53 |

Next vary *only the area* among the four-plane layouts. Apply
our prices including the two wiring charges, loss model and
test policy to each footprint. Scale the interval allowances
with area. These controls isolate the area effect. They do
not assign our process or screening needs to the other authors,
or verify either of their schedules.

| USD per card | Here | Area of #505 | Area of #474 |
| --- | ---: | ---: | ---: |
| Before test | 98.38 | 115.91 | 112.64 |
| All ports together | 100.66 | 118.20 | 114.93 |
| Selected partition | 101.53 | 119.08 | 115.81 |
| Four ports | 103.55 | 121.11 | 117.84 |
| Selected partition, all cold opens | 103.20 | 120.76 | 117.48 |
| $10 per stack | 186.06 | 204.05 | 200.69 |
| Selected, 95% per join | 121.49 | 142.50 | 138.58 |
| Selected, independent DRAM loss per wafer | 116.25 | 137.36 | 133.40 |
| Both loss changes | 139.20 | 164.49 | 159.74 |
| Shared substrate and doubled substrate rate | 111.84 | 124.23 | 120.62 |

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
| 8 | 3.456 × 4.848 | 3,921 | 98.38 | 9.627486 |
| 4 | 6.864 × 4.848 | 1,945 | 101.99 | 9.410123 |
| 2 | 6.864 × 9.648 | 955 | 109.89 | 9.107397 |

Combining stacks saves time in the engine, even as gross sites
per card and yield decline. The larger stacks have no physical
link layout, thermal analysis or detailed timing check here.

## How much can the process and cooler cost?

Keep the other submissions fixed at their actual snapshot prices.
Let x be extra dollars per wafer set specific to this design and
f an additional probability of losing a completed stack. Replace
W by W + x and G by G × (1 − f). The table gives the break-even
x at two loss rates, then the break-even loss at no extra charge.

| Reference | Extra USD/set at f = 0 | At f = 1% | f at x = 0 |
| --- | ---: | ---: | ---: |
| Earlier #455 | 12,210.35 | 11,649.36 | 21.77% |
| #505 | 4,958.24 | 4,469.77 | 10.15% |
| #474 | 3,490.48 | 3,016.68 | 7.37% |

Against the $109.34 reference, extra spending only on DRAM
allows $8,063.02 per memory wafer at zero additional loss.
A cooler premium on finished cards instead consumes the $7.81
difference directly.

## Test time

Use [Taouil et al., sections III and IV-A](https://pure.tue.nl/ws/portalfiles/portal/114339147/ats10.pdf#page=6)
at 0.0382 × 321.943 / 218.056 dollars per second, with
[CPI-U for 2010 and 2025](https://www.bls.gov/regions/northeast/data/consumerpriceindex_us_table.htm).
At six seconds per 50 mm², one interval on this die takes
2.01056256 s. Keep the [prior allowances](https://github.com/strongkeep-debug/lamport/blob/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/PROCESS.md#test-time)
of one logic interval, fourteen array intervals divided by
eight and 10.8% of a logic interval for links. Raise the array
floor when the transfer time exceeds that for 88 cold passes.
For each bucket charge at least the time for enumerated work.

~~~text
Array = max(14 × 2.01056256 / 8, 4.099855168) = 4.099855168 s
Links = max(0.108 × 2.01056256, 0.17379312) = 0.21714075648 s
Total = 2.01056256 + 4.099855168 + 0.21714075648 = 6.32755848448 s
6.32755848448 × 0.0382 × 321.943 / 218.056 = 0.356870... USD
~~~

Round up to **$0.36 per stack** before yield. The [bank-selective
program](screen/paired/README.md) has 29,338,640 commands with
22,830,080 page hits. Bypass the normal codec to check all
1,036 bits. The raw interval of 3.96898656 s includes refresh,
[both retention holds](screen/README.md#holding-both-values)
and 0.15339872 s of link work. Next use the normal codec and
check the [queue at 1 GHz](screen/README.md#service-rate-burst).
Allow 4 µs of control per 2,048 ns trip, 1 ms setup per plane
per test and 512 MB/s effective transfer. This adds 0.284267328 s
for the array and 0.0203944 s for links. At 20 MB/s the same
sequences give $0.40 per stack or $101.88 per card.

| Program | USD per stack | USD per card |
| --- | ---: | ---: |
| All 16 ports together | 0.26 | 100.66 |
| Eight rotating ports, always reopen | 0.37 | 101.62 |
| Eight rotating, add same-value writes and always reopen | 0.45 | 102.32 |
| Eight, bank-selective, 80 ns inside a read burst | 0.36 | 101.53 |
| Same, 100 ns inside a read burst | 0.38 | 101.71 |
| Same, always reopen | 0.55 | 103.20 |
| Four ports, always reopen | 0.59 | 103.55 |

The all-active option saves $0.8769 per card. It misses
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
8 × $0.36 × f / G per card. Diagnosis, map programming, recovery
yield and warranty effects are unknown.

For illustration, at $150 incremental cost per failed card,
the selected test pays for itself over the all-active case if
it avoids 5.85 incidents per 1,000 cards. That threshold ignores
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

At 3.4685 × 4.8605 mm pitch, a seven-by-six field occupies
24.2795 × 29.2655 mm with the added strip, within a
[26 × 33 mm reticle](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Use x₀ = y₀ = 0 in the [map](singulation.py). Require all
four corners of each site including adjacent half streets
at least 200 µm inside a 148 mm usable radius. Count only
complete sites on partial shots. With the monitor strip in y,
68 full shots and 40 partial shots give 3,932 usable sites
and minimum clearance of 220.147 µm. The scorer charges 3,921.

| Extra x / y per field, µm | Whole sites at this offset |
| --- | ---: |
| 0 / 0 | 3,936 |
| 0 / 102.5 | 3,932 |
| 0 / 150 | 3,916 |
| 0 / 200 | 3,904 |
| 102.5 / 102.5 | 3,904 |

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

A 15 µm street gives 13.6 µm opening and costs **$101.63**
at unchanged yield. With 105 µm extra per field, x₀ = 0 and
y₀ = 9,870 µm the map gives 3,922 sites at 200 µm margin.
With 12.5 µm streets and a 3 mm edge the price is $102.84.
At 5 mm it is $105.58. Bow, residual films, handling and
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

Use 474 columns and 683 rows at 1.75 µm pitch per port.
Across 16 ports the 5,179,872 pitch cells cover 94.68% of
the die. Allow 94% effective area. As a simple check use
parallel conductances between isothermal surfaces.

~~~text
R = 1 / (0.94/0.80 + 0.06/1.20) = 0.81633 mm² K/W
~~~

Round up to 0.82 at each of four interfaces. A measured
0.88 on the filled part would instead need about 0.90
effective. A uniform estimate with 130 W/(m K) silicon,
17 °C coolant, all heat at logic, 10 K local allowance
and an 85 °C ceiling gives 58 × A / (3.6 + 0.20 + 4 × 0.82
+ 58 / 130) = 129.11 W. Maintaining 17 °C could require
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
Leave 5 and 10 vacant for 14 panels, just 5 for 15. Put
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
| 120 W/(m K), filled 0.80 | 71.64 | 75.12 | 76.53 |
| 120 W/(m K), filled 0.88 | 73.80 | 77.40 | 78.94 |
| 100 W/(m K), filled 0.88 | 75.21 | 78.84 | 80.39 |
| 120 W/(m K), filled 0.88, logic 15 µm and memory 10 µm | 76.01 | 79.67 | 81.24 |

At 0.88 and 120 W/(m K), include [the DC grid and via losses](ARRAY.md#current-and-temperature-limits).
Use the peak over 24, 12 and 8 µm meshes. At the engine's
97.8525 W the coupled model gives 75.72 °C. Stress at
107.03241 W includes the higher row energy and refresh budget
at the shorter engine time. With local storage, 5.06 W extra
delivery heat and all sources at logic the peak stays below
82.19 °C. Raising the filled resistance to 1.2 gives **92.13 °C**
in the 24 µm control.

For a fixed map, scale even the nonresistive heat quadratically
above the stress point. With fixed resistances and current
proportional to power this overstates the rise of the linear
terms. The temperature screen gives 107.03241 × √(68 /
(82.19 − 17)) = 109.31 W. The busiest pillar comparison gives
110.78 W. Round down to **109 W of internal loads**, excluding
delivery loss at the package input. At 15 panels the engine
gives 102.28 W but the stress check needs 111.61 W. Use 14.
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
~~~
