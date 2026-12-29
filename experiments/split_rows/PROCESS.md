# Singulation and wafer costs

At **$173.83**, the question for this revision is whether it is worth
using a different process to cut the stacks apart. The [machine](machine.yaml)
still has eight stacks, each with a 5.732 mm square logic die and
four DRAM planes. The 14 FP8 panels, bank map, ring, paired vertical
paths and [test schedule](screen/README.md) are unchanged. The two
process choices that add sites are a 2 mm trim and an aligned etch
through metal-free streets. Neither changes the number of memory bits
or the work per token.

## Cost bridge

Use the same engine point, 99.5% per bond and $0.46 test per stack
throughout. USD denotes recurring modeled cost. Each row changes a
single input from the row above it.

| Logic wafer | Edge mm | Cut µm | Matched sites | USD/card | Saving |
| --- | ---: | ---: | ---: | ---: | ---: |
| [N7 reference](https://github.com/strongkeep-debug/lamport/tree/a353f4e4c0ac62b3d1f7c0792b6cd9babff364ef/experiments/split_rows) | 3 | 80 | 1,897 | 187.34 | |
| SF7 | 3 | 80 | 1,897 | 180.27 | 7.07 |
| [SF7, #474](https://github.com/sdwous/lamport/tree/f4dd412d82e479b8dd6b137b54307f998e8becc7/experiments/sf7_split_rows) | 2.25 | 80 | 1,917 | 178.51 | 1.77 |
| SF7 | 2 | 80 | 1,924 | 177.90 | 0.61 |
| **SF7, etched** | **2** | **10** | **1,972** | **173.83** | **4.07** |

Savings are computed before rounding. Credit to @sdwous for the SF7
comparison and for revisiting the edge in [#474](https://github.com/inferphysics/lamport/pull/474#issuecomment-8192306514).
That study repriced the previous revision of #455. The added saving
here is **$4.68**, of which $4.07 comes from internal streets. With
their edge left at 2.25 mm the 10 µm case costs **$174.41**.

For [the new prices](../../silicon/etched-rows.yaml), use the
[stock equations](../../docs/design/silicon-cost.md) with
`r = 148 / (5.732 + 0.010)`. The matched count is
`floor(π r (r − √2))`. The set costs `8000 + 4 × (5992 + 1000) = 35968`.
After the combined yield of about 0.89476 and eight stacks, the
[breakdown](replay.py) gives $33.30 for logic, $133.89 for memory
including bonding and screening, and $6.64 for package. Use the
matched count for the cost calculation. The breakdown also prints
a die-only count that does not include streets.

## Why these dimensions

* **Edge.** [Bensalem and Chabourel, pp. 2–4, Figs. 3, 6 and 7](https://nccavs-usergroups.avs.org/wp-content/uploads/2023/01/P26-SBensalem.pdf#page=2)
  used a 2 mm exclusion with a trim before bonding. They describe
  about 70 µm of Si removal, cleaning, bonding, grinding and an
  acoustic inspection. Use that specific process width on every
  wafer, including front-end exclusion. This asks the front end to
  deliver good circuits out to the same radius and the bonding flow
  to maintain it four times. Measure both on product wafers. The
  2.25 mm midpoint from #474 and the 3 mm control remain below.
* **Cut.** Use the 10 µm example in [imec EP 3171399 B1, §0012](https://data.epo.org/publication-server/rest/v1.2/publication-dates/20200603/patents/EP3171399NWB1/document.pdf#page=4).
  There the substrate and functional dielectric are 100 and 3.5 µm.
  Open the dielectric before mating the faces, align successive
  openings (§0014 and Fig. 15), line up the upper opening, thin the
  remaining substrate with support and etch through to tape
  (§§0017–0018). Keep metal and bumps out of the cuts on every layer.
  The paper [Wafer Dicing Using Dry Etching, Fig. 13](https://imapsource.org/api/v1/articles/56056-wafer-dicing-using-dry-etching-on-standard-tapes-and-frames.pdf#page=6)
  shows 10 µm streets etched through 100 µm of Si on a **single**
  200 mm wafer. The five-wafer extension is a design proposal.
* **Monitors.** Group the dies on a mask, moving metrology to the
  outside as in [US 2026/0305210 A1, Figs. 3 and 6](https://patents.justia.com/patent/20260305210).
  Each internal boundary has a single 10 µm cut. At a field edge,
  use two 10 µm cuts flanking a 90 µm strip for marks, electrical
  structures and metrology. Keep mark metal within that strip.
  This adds 100 µm to each field pitch. The strip width is a layout
  budget. Check the foundry's mark set before committing masks.

### Field and edge check

[singulation.py](singulation.py) counts complete squares at integer
half-micron precision. It puts a field crossing at the center of
every wafer and steps 4 × 5 fields at **23.068 × 28.810 mm**,
within [26 × 33 mm](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Include half the cut around each die. Keep its farthest corner at
least 100 µm inside the trimmed radius. Only count the dies that
pass this check on a common grid. The outermost counted square
actually clears the radius by 253.3 µm.

| Added field pitch in both axes | Full shots | Partial shots with sites | Complete sites |
| ---: | ---: | ---: | ---: |
| 0 µm | 84 | 32 | 1,984 |
| 100 µm | 84 | 28 | 1,976 |
| 150 µm | 84 | 28 | 1,964 |
| 200 µm | 80 | 32 | 1,956 |

Thus the **1,972** sites charged by Lamport fit with room to drop
four additional stacks for notch or process losses. The scorer
models a uniform street. It has no field-edge parameter. This
separate shot map checks that its count fits even after charging
the wider outer streets. The margin is small. A requirement for
wider monitor strips, no partial shots, or appreciably different
relative edge locations could invalidate this count.

### Through-opening and seal check

Budget 10 µm of silicon on each level and up to 30 µm combined for
the remaining films along the cuts. This requires thinning even the
logic wafer and handling the stack on a carrier. The
[10 µm via process](https://doi.org/10.1557/mrc.2020.77) is a
three-wafer reference. The 80 µm total path is a design limit.
The separate thermal check keeps the higher 300 µm Si allowance.

After bonding, allow 0.20 µm relative offset along either axis at
each join. Allow 0.30 µm of local pattern and etch error per edge,
including the outer mask. Apply the bound everywhere, so distortion,
rotation and local variation must all fit within it. For perspective
[imec and EVG](https://www.imec-int.com/en/press/imec-and-ev-group-demonstrate-wafer-wafer-hybrid-bonding-200nm-interconnect-pitch-and-record)
report a vector below 40 nm across a 300 mm test pair. The allowances
here are engineering targets for singulation. Fine-pitch contacts
still need their own overlay and reliability tests.

Enumerate both signs of each of the four offsets per axis, accumulate
the five center positions and intersect all openings. Either axis
may attain its worst case independently. The minimum clear width is
`10 − 4 × 0.20 − 2 × 0.30 = 8.60 µm`. Even the opposite outward
errors leave `24 − 0.80 − 0.30 = 22.90 µm` for a 20 µm seal.
The depth-to-width ratio is at most 9.31. Use a strict limit below
10 from the single-wafer etch-rate discussion on p. 3 of the dicing
paper. At 0.35 µm per join or 86 µm depth the check already fails.
This is a geometric check. It cannot establish that scallops, etch
stops, plasma damage, mask erosion, sidewall contamination, wafer
bow or bond voids will be acceptable. Section and inspect the
perimeter and center after all four bonds and after singulation.

## How much margin is left

[replay.py](replay.py) prints the alternatives below. The price file
has one charge for a processed wafer and one per bond. It has no
separate trim or dicing price. The nominal change **assumes no net
surcharge** beyond those budgets. I have no vendor quote for extra
masks, trimming, carriers, cleaning, etch or throughput loss.

For a quote, let C be the $173.83 result before rounding, P the
$6.64 package term, Q the comparison cost, G the combined yield,
L the extra fraction lost and D the extra dollars per five-wafer
set. Charge the extra cost to all sites and take the loss even on
stacks that have already been tested. The new cost is

~~~text
P + ((C − P) + 8 D / (1972 G)) / (1 − L)
~~~

| Comparison | Max D at zero loss | Max D at 1% loss | Max loss at zero D |
| --- | ---: | ---: | ---: |
| 80 µm and 2.25 mm | $1,031.95 | $652.88 | 2.72% |
| 80 µm and 2 mm | $897.33 | $519.61 | 2.38% |

For instance, $500 extra and 1% additional loss together give
**$177.81**. The narrow cut barely pays for itself in the second
comparison at that point. These are break-even calculations.

### Alternatives at the same test settings

| Edge | 10 µm | 20 µm | 80 µm |
| --- | ---: | ---: | ---: |
| 2 mm | 173.83 | 174.41 | 177.90 |
| 2.25 mm | 174.41 | 174.99 | 178.51 |
| 3 mm | 176.09 | 176.69 | 180.27 |
| 5 mm | 180.81 | 181.44 | 185.15 |

These are price sensitivities. Only the selected case has the field
and through-opening checks above. At 3 mm with a 20 µm cut there
is still a modeled saving of $1.82 against #474.

| Test per stack | Here | #474 | Here, 95% per bond | #474, 95% per bond |
| --- | ---: | ---: | ---: | ---: |
| Subtotal before test | 169.71 | 174.39 | 202.88 | 208.51 |
| Eight active ports, $0.46 | 173.83 | 178.51 | 207.83 | 213.46 |
| Four active ports, $0.68 | 175.79 | 180.47 | 210.19 | 215.82 |
| Full serial allowance, $2.01 | 187.69 | 192.36 | 224.50 | 230.13 |
| Flat $10 | 259.12 | 263.80 | 310.47 | 316.10 |

The selected test still rotates the active ports, exercises every
array twice and includes the logic and walking checks. Serial
testing leaves more time for measurements. Neither program predicts
outgoing defects. See [test limits](README.md#test-policy-and-risk).

### Shared risks across both designs

* At the [SF7 midpoint](https://siliconanalysts.com/data/wafer-pricing)
  of $8,000 for a $7,000–9,000 range, the discount is a market
  estimate. At a common $9,500 logic wafer, the prices become
  $180.63 and $185.50. Hold the generic defect estimate fixed. Keep
  the same area, power and clock targets as in #455.
  [The 7LPP density comparison](https://www.eetimes.com/apple-huawei-use-tsmc-but-their-7nm-socs-are-different/3/)
  distinguishes high-density and high-performance cells. A 0.0262 µm²
  SRAM bitcell does not demonstrate that a routed 2 GHz datapath
  fits. Slack is only **0.421 mm²** on 31.887 mm² active. Growing
  active logic by 2%, 5%, 10% or 20%, rounding up to a whole µm
  and rebilling test gives $175.10, $180.69, $189.92 or $208.56.
  These cases still need physical design and power checks.
* Treating the four DRAM yields as independent instead of one
  systematic stack factor gives $201.80 and $207.26.
* The scored package rate is per stack. For an eight-device organic
  substrate, [AccelStack OS.cost_raw_package and OS.cost_RE](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/cost_model/package.py)
  also support a more expensive scenario. Four times the total die
  area is 1,051 mm², above 900. Apply its 2× substrate multiplier,
  keep C4 unchanged and discard everything if any attach fails.
  Undo the original package charge and single attach factor first.
  With A the area per stack, use
  `((C − P) × 0.99 + 8 A × (4 × 0.005 × 2 + 0.005)) / 0.99⁸`.
  The prices become $192.19 and $197.21. The change affects both.
