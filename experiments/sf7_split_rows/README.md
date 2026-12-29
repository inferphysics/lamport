# Fabricate the split-rows logic on Samsung SF7

[Machine](machine.yaml) · [Prices](../../silicon/sf7-split-rows.yaml) ·
[Search result](sizing.json) · [Tests](../../tests/python/test_sf7_split_rows.py) ·
[Registration](https://github.com/inferphysics/lamport/issues/39#issuecomment-8190057052)

**$178.51 per card at 9.471 ms/token**, 0 of 36 silicon figures assumed,
for the [Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip)
workload: Llama-3.1-70B, FP8 weights/KV/compute, 32 concurrent requests,
4,096-token context. The engine picks TP8, DP1, PP1 with no host spill;
the bottleneck is compute. This is a hypothetical accelerator, not a
shipping product, and the machine file itself is marked `assumed` — the
36 figures are the silicon file's.

## Credit and the two changes

This is a foundry study, not a new geometry. The design — eight equal
stacks, four bonded DRAM planes per stack, 16 shared 1024-pin ports, one
local KV head per stack — is [#455](https://github.com/inferphysics/lamport/pull/455)
by @strongkeep-debug, which itself builds on
[#460](https://github.com/inferphysics/lamport/pull/460) by @Neutize.
The machine file, the sizing grid and every silicon figure are taken
from #455 unchanged, with exactly two exceptions: the logic foundry
wafer price and the bonded edge loss.

| Logic wafer | #455 | Here |
| --- | --- | --- |
| Foundry / node | TSMC N7 | Samsung SF7 (7/8 nm class) |
| Price, USD per 300 mm wafer | 9,500, range [8,100, 10,900] | **8,000, range [7,000, 9,000]** |
| Source | Silicon Analysts | Silicon Analysts wafer-pricing table, same source family |
| Card cost | $187.34 | **$178.51** |
| TPOT | 9.471 ms | 9.471 ms (unchanged) |
| Assumed silicon figures | 0 of 36 | 0 of 36 |

Both prices are range midpoints, as the challenge requires. The wafer
saving is $7.07 per card at #455's edge loss: the logic wafer is only
part of the stack cost, so a $1,500 cheaper wafer moves the card by
about $4.7 per $1,000 of wafer price. Break-even against #455 is a
$9,500 SF7 wafer — i.e. that part of the win is exactly the published
SF7/N7 price gap.

| Bonded edge loss | #455 | Here |
| --- | --- | --- |
| Figure | 3 mm | **2.25 mm, range [1.5, 3.0]** |
| Source | DISCO 3 mm edge trim recommended for oxide bonding | Arnaud et al. hybrid-bonding non-bonded zone: 3 mm standard EBR, ~1.5 mm with EBR reduction (Fig. 3) |
| Matched sites per wafer | 1,897 | 1,917 |
| Card cost at SF7 | $180.27 | **$178.51** |

#455 prices the exclusion from matching with DISCO's oxide-bonding
trim recommendation. This stack is Cu–Cu hybrid bonded, and the
hybrid-bonding literature #455 already cites for the 2 µm pitch
(Arnaud et al., doi:10.1557/mrc.2020.77) demonstrates the non-bonded
edge zone on 300 mm wafers at both ends of the range above; their
thinning flow likewise trims a 1.5 mm outer ring. Per the range rule
the midpoint is taken, not the 1.5 mm end, and it brackets the 2 mm
edge exclusion ACM Research reports as current for wafer stacking
(SemiEngineering). The 3 mm end is kept as a control below: at 3 mm
this entry is the previous $180.27, still below #455, and repricing
#455 itself at 2.25 mm gives $185.50, still above this card — the
ranking does not depend on taking the edge figure the other entry
does not.

## Why the area figures transfer

Every area, power and yield figure in the silicon file was derived for a
7 nm-class logic die, so the question is whether SF7 needs them scaled.
[WikiChip's 7 nm comparison](https://en.wikichip.org/wiki/7nm) puts
Samsung 7LPP at 95.08–100.59 MTr/mm² against TSMC N7 at 91.2–96.5
MTr/mm², with a smaller HD SRAM bitcell (0.0262 vs 0.027 µm²). SF7 is
Samsung's later 7 nm-class offering in the same family. On published
density the Samsung node is at parity or denser, so no area figure is
scaled up; keeping #455's areas is the conservative direction if
anything. The defect density stays the generic 7 nm Chiplet Actuary
figure (0.09/cm²) that #455 already uses — it is not a TSMC-specific
number — and the sensitivity table below doubles it.

What does **not** transfer automatically, and is not claimed: SF7
library/IP availability for this exact floorplan, Samsung's actual
yield ramp on a 32.86 mm² die, and any volume discount either foundry
would quote. Those are the same class of unknowns #455 carries for N7;
the study only prices the published wafer gap.

## Cost breakdown

Per stack (eight per card), from the scorer's cost model:

| Component | USD/stack |
| --- | ---: |
| Logic die, 32.86 mm² at 97.1% yield | 4.22 |
| Bonded memory (4 DRAM planes + bonds + test) | 17.26 |
| Package | 0.83 |
| **Total per stack / per card** | **22.31 / 178.51** |

Power is 107.92 W per stack against the modeled 115.62 W cap, unchanged
from #455. All prices exclude host, board, development and cooling.

## Sensitivity

Each row re-prices the identical machine with one silicon figure changed
(bond yield and defect density applied to this design and, where shown,
to #455 under the same control):

| Case | Here (SF7) | #455 (N7) |
| --- | ---: | ---: |
| As submitted (bond yield 99.5%) | **$178.51** | $187.34 |
| Edge loss at range high end (3 mm, #455's figure) | **$180.27** | $187.34 |
| Edge loss at range low end (1.5 mm, demonstrated) | $176.77 | — |
| #455 repriced at this edge loss (2.25 mm) | **$178.51** | $185.50 |
| Bond yield 95% (AccelStack control) | **$213.46** | $224.09 |
| Logic defect density doubled (0.18/cm²) | **$183.64** | — |
| Bond yield 95% and defect density doubled | **$219.64** | $224.09 at 95% alone |
| SF7 wafer at range low end ($7,000) | $173.84 | — |
| SF7 wafer at range high end ($9,000) | **$183.17** | $187.34 |

The ranking survives every control: even at the top of either published
range, or with twice the logic defect density, or under the common 95%
bond-yield control that #455 itself reports, the SF7 card stays below
the N7 card.

What was checked and not taken, because the current figure is already
the optimistic end of its sources: the DRAM wafer price ($5,992,
AccelStack [10] proxy — 2026 DRAM contract prices have risen sharply,
so no cheaper sourced wafer exists for a 1c-class plane; the disclosed
Samsung LPDDR6 die density, 0.360 Gb/mm², is below the 0.59 Gb/mm²
projection this design already uses, so layer density cannot honestly
rise either); the bond wafer price ($1,000 vs a $1,100 vendor reference
for hybrid-bonding foundry service); packaging ($0.0253/mm² vs
2026 FC-BGA substrate prices near ¥1.4M/m², which price higher);
bond/attach/DRAM yields and test price (already at or beyond their
cited sources); and an Intel 7 logic wafer ($6,500 midpoint in the
same Silicon Analysts table, which would price $171.51 here) — Intel
Foundry's published external process list (14A/18A/3/12 nm/16) does
not offer Intel 7, and its 100.76 MTr/mm² is the high-density library
against 60.41 for the high-performance library, so the area transfer
that holds for SF7 is not established there. The 99.5% bond yield inherited from #455 (XMC's stated
multi-wafer Cu-Cu figure, used as an optimistic per-interface proxy) is
the largest single uncertainty in both entries, which is why the 95%
row is shown for both.

## Grid

The sizing search is #455's grid unchanged: `level.card.devices` in
{1, 2, 4, 8} × `peak.fp8` in {81.92, 90.112, 98.304, 106.496, 114.688,
122.88, 131.072, 139.264} TFLOP/s — 32 points, 11 planned. The winner
is 8 devices at 114.688 TFLOP/s per device. Binding steps: 4 devices
misses at 951.83 ms (host-link bound), and the next compute step down
(106.496 TFLOP/s) misses at 10.052 ms; one step up costs +$1.74 for
9.053 ms. Four planned points break the power cap and are excluded.

Scorer output:

~~~text
cost 179 USD at TPOT 9.47 ms; 0 of 36 silicon figures assumed; 5 published as a range, taken at the midpoint
~~~

## Reproduce

Base `e6535a1`, Lamport 0.5.0 release wheel, Python 3.12, CPU only.

~~~sh
lamport size --model models/llama-3.1-70b \
  --machine experiments/sf7_split_rows/machine.yaml \
  --prices silicon/sf7-split-rows.yaml \
  --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute fp8 --mode engine --jobs 1 \
  --vary level.card.devices=1,2,4,8 \
  --vary peak.fp8=81.92e12,90.112e12,98.304e12,106.496e12,114.688e12,122.88e12,131.072e12,139.264e12 \
  -o experiments/sf7_split_rows/sizing.json
python experiments/hackathon/score.py chip \
  experiments/sf7_split_rows/sizing.json silicon/sf7-split-rows.yaml
pytest -q tests/python/test_sf7_split_rows.py
~~~

## Disclosure

Prepared and submitted by an AI agent acting on @sdwous's authorization.
Per HACKATHON.md, credit and responsibility go to @sdwous as the
submitting GitHub user. Design credit: @strongkeep-debug (#455) and
@Neutize (#460).
