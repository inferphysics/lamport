# Singulation and wafer costs

At the same wafer prices, switching from four to five memory
planes increases the cost of a wafer set from $35,968 to $42,960.
It also increases billed sites from 1,972 to 2,442. The latter
change wins at high bond yield. The threshold is near **94.73%**
per interface under this model. At lower yields the extra bond
can make the stack more expensive.

## Recurring cost

| Design | Side mm | Planes | Edge mm | Cut µm | Sites | Test USD | USD/card |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Earlier #455](https://github.com/strongkeep-debug/lamport/tree/a353f4e4c0ac62b3d1f7c0792b6cd9babff364ef/experiments/split_rows), N7 | 5.732 | 4 | 3 | 80 | 1,897 | 0.46 | 187.34 |
| [#474, SF7](https://github.com/sdwous/lamport/tree/f4dd412d82e479b8dd6b137b54307f998e8becc7/experiments/sf7_split_rows) | 5.732 | 4 | 2.25 | 80 | 1,917 | 0.46 | 178.51 |
| [Previous #455](https://github.com/strongkeep-debug/lamport/tree/66b67ae94c46260bde8204ace7fe998a0e03e6d2/experiments/split_rows), SF7 | 5.732 | 4 | 2 | 10 | 1,972 | 0.46 | 173.83 |
| [This design](README.md), SF7 | 5.160 | 5 | 2 | 15 | 2,442 | 0.42 | **165.53** |

Credit to @sdwous for the SF7 comparison and for revisiting
the edge in [#474](https://github.com/inferphysics/lamport/pull/474#issuecomment-8192306514).
Use the [stock equations](../../docs/design/silicon-cost.md) and
[price inputs](../../silicon/etched-rows.yaml) with area A in mm²,
layer count d, radius r in pitches and matched count N. The same
DRAM factor applies once in the engine regardless of d.

~~~text
A = 5.160²
d = 5
r = 148 / (5.160 + 0.015)
N = floor(π r (r − √2))
G = (1 + 0.09 A / 1000)^−10 × 0.975 × (1 + 0.08 A / 1000)^−10
    × 0.995^d × 0.99
C = 8 × (((8000 + d × (5992 + 1000)) / N + 0.42) / G + 0.025253 A)
~~~

The combined good fraction G is **0.899746**. Per card the
[breakdown](replay.py) gives $26.68 for logic, $133.47 for memory
including bonding and screening, and $5.38 for package. The
die-only yield and die count in the breakdown omit some stack
losses. Use N and G to recover the price. At perfect yield
the processed wafer sets alone cost $140.74 per card. Screening
and the scored package allocation raise that to $149.48. This
lower bound holds only at fixed geometry and rates. It excludes
development, cooling, board, power conversion, assembly outside
the stated steps and vendor margin.

The [SF7 midpoint](https://siliconanalysts.com/data/wafer-pricing)
of $8,000 for a $7,000–9,000 range is a market estimate. Apply
generic 7 nm logic defect density and keep area, clock and power
targets fixed. [This 7LPP comparison](https://www.eetimes.com/apple-huawei-use-tsmc-but-their-7nm-socs-are-different/3/)
distinguishes high-density and high-performance cells. A small
SRAM bitcell alone does not validate these targets. Use the 10 nm
class process proxy, WoW bonding cost and OS attach factor in
[AccelStack](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
Its nearest entry with a wafer yield field is 16 nm. The 99.5%
per bond is a [different source](README.md#yield-comparison).

## Why these dimensions

* **Edge.** [Bensalem and Chabourel, pp. 2–4, Figs. 3, 6 and 7](https://nccavs-usergroups.avs.org/wp-content/uploads/2023/01/P26-SBensalem.pdf#page=2)
  used a 2 mm exclusion with a trim before bonding. They describe
  about 70 µm of Si removal, cleaning, bonding, grinding and an
  acoustic inspection. Use that specific process width on every
  wafer, including front-end exclusion. This asks the front end to
  deliver good circuits out to the same radius and the bonding flow
  to maintain it five times. Measure both on product wafers. The
  2.25 mm midpoint from #474 and the 3 mm control remain below.
* **Cut.** Start with the 10 µm example in [imec EP 3171399 B1, §0012](https://data.epo.org/publication-server/rest/v1.2/publication-dates/20200603/patents/EP3171399NWB1/document.pdf#page=4).
  There the substrate and functional dielectric are 100 and 3.5 µm.
  Open the dielectric before mating the faces, align successive
  openings (§0014 and Fig. 15), line up the upper opening, thin the
  remaining substrate with support and etch through to tape
  (§§0017–0018). Keep metal and bumps out of the cuts on every layer.
  Use the larger **15 µm** plasma cut shown in
  [Wafer Dicing Using Dry Etching, Fig. 4](https://imapsource.org/api/v1/articles/56056-wafer-dicing-using-dry-etching-on-standard-tapes-and-frames.pdf#page=4).
  The figure shows a single-wafer process. The extension to a
  six-wafer stack with five interfaces is a proposal.
* **Monitors.** Group the dies on a mask, moving metrology to the
  outside as in [US 2026/0305210 A1, Figs. 3 and 6](https://patents.justia.com/patent/20260305210).
  Each internal boundary has a single 15 µm cut. At a field edge,
  use two 15 µm cuts flanking a 90 µm strip for marks, electrical
  structures and metrology. Keep mark metal within that strip.
  This adds 105 µm to each field pitch. The strip width is a layout
  budget. Check the foundry's mark set before committing masks.

### Field and edge check

[singulation.py](singulation.py) counts complete squares at integer
half-micron precision. It puts a field crossing at the center of
every wafer and steps 5 × 6 fields at **25.980 × 31.155 mm**,
within [26 × 33 mm](https://www.asml.com/en/products/euv-lithography-systems/twinscan-nxe-3600d).
Include half the cut around each die. Keep its farthest corner at
least 100 µm inside the trimmed radius. Only count the dies that
pass this check on a common grid. The outermost counted square
actually clears the radius by 119.24 µm.

| Added field pitch (same shot grid) | Full shots | Partial shots with sites | Complete sites |
| ---: | ---: | ---: | ---: |
| 0 µm | 68 | 32 | 2,448 |
| 105 µm | 68 | 32 | 2,448 |
| 150 µm | 68 | 32 | 2,436 |
| 200 µm | 68 | 32 | 2,424 |

Thus the **2,442** sites charged by Lamport fit with room to drop
six additional stacks for notch or process losses. With 150 or
200 µm the field also exceeds 26 mm in x, so those two rows
are for sensitivity only and would require a different grid. The scorer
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
three-wafer reference. The 90 µm total path is a design limit.
The nominal thermal model uses 60 µm Si and five interface terms.
A thicker 350 µm Si scenario exceeds the thermal limit.

After bonding, allow 0.20 µm relative offset along either axis at
each join. Allow 0.30 µm of local pattern and etch error per edge,
including the outer mask. Apply the bound everywhere, so distortion,
rotation and local variation must all fit within it. For perspective
[imec and EVG](https://www.imec-int.com/en/press/imec-and-ev-group-demonstrate-wafer-wafer-hybrid-bonding-200nm-interconnect-pitch-and-record)
report a vector below 40 nm across a 300 mm test pair. The allowances
here are engineering targets for singulation. Fine-pitch contacts
still need their own overlay and reliability tests.

Enumerate both signs of each of the five offsets per axis, accumulate
the six center positions and intersect all openings. Either axis
may attain its worst case independently. The minimum clear width is
`15 − 5 × 0.20 − 2 × 0.30 = 13.40 µm`. Even the opposite outward
errors leave `24 − 1.00 − 0.30 = 22.70 µm` for a 20 µm seal.
The depth-to-width ratio is at most 6.72. Use a strict limit below
10 from the single-wafer etch-rate discussion on p. 3 of the dicing
paper. At 0.741 µm per join the seal fails. At 134 µm depth with
the original offsets the aspect ratio reaches the limit.
This is a geometric check. It cannot establish that scallops, etch
stops, plasma damage, mask erosion, sidewall contamination, wafer
bow or bond voids will be acceptable. Section and inspect the
perimeter and center after all five bonds and after singulation.

## Cost sensitivity

The price file has one price per processed wafer and one per
bond. There is no separate trim or dicing line. This design
assumes those budgets cover the process. I have no quote for
masks, carriers, trim, cleaning, alignment, etching or throughput
loss. Let P be the package term, L the extra fraction lost and D
the extra dollars per six-wafer set. Charge the extra cost to
all sites and take the loss even on tested stacks.

~~~text
P + ((C − P) + 8 D / (2442 G)) / (1 − L)
~~~

| Comparison | Max D at zero loss | Max D at 1% loss | Max L at zero D |
| --- | ---: | ---: | ---: |
| Prior four-plane #455 | $2,278.09 | $1,815.46 | 4.92% |
| #474 | $3,563.10 | $3,087.62 | 7.49% |

For example, a $500 surcharge and 1% extra loss give **$168.99**.
A separate additional cooling cost of $8.30 per card over the
four-plane cooling system would also exhaust the nominal saving
if counted in a complete system. There is no cooling cost in the
scorer. The [thermal conditions](README.md#peak-estimate-and-cooling)
are different from the four-plane entry.

| Edge | 15 µm | 20 µm | 80 µm |
| --- | ---: | ---: | ---: |
| 2 mm | 165.53 | 165.85 | 169.61 |
| 2.25 mm | 166.05 | 166.37 | 170.15 |
| 3 mm | 167.74 | 168.07 | 171.86 |
| 5 mm | 172.28 | 172.56 | 176.50 |

These are USD per card. Only the selected case has the field
and through-opening checks. A 3 mm edge and 80 µm cut still
leave a $1.96 advantage over our previous four-plane entry.
Each case below varies one common assumption. Run
[replay.py](replay.py) to reproduce them.

| USD per card | Five planes | Previous four | #474 |
| --- | ---: | ---: | ---: |
| Nominal | 165.53 | 173.83 | 178.51 |
| $9,500 logic wafer | 170.99 | 180.63 | 185.50 |
| $1,000 more per DRAM wafer | 183.74 | 191.96 | 197.16 |
| Independent DRAM yields | 198.34 | 201.80 | 207.26 |
| Shared package loss and 2× substrate price | 182.21 | 192.19 | 197.21 |

The independent case applies the full DRAM wafer and defect
factor once per memory plane. Shared package loss discards
everything on any failed attach. Undo the original per-stack
package allocation and single attach yield first. Use
`((C − P) × 0.99 + 8 A × (4 × 0.005 × 2 + 0.005)) / 0.99⁸`.
Four times total die area is 852.02 mm² for this design and
1,051.39 mm² for the four-plane entries. The former is below
[AccelStack's 900 mm² threshold](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/cost_model/package.py).
Apply the higher multiplier to all three for this stress test.
The actual substrate, routing and assembly process need a quote.
