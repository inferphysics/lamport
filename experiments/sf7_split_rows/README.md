# Fabricate the split-rows logic on Samsung SF7

[Machine](machine.yaml) · [Prices](../../silicon/sf7-split-rows.yaml) ·
[Search result](sizing.json) · [Tests](../../tests/python/test_sf7_split_rows.py) ·
[Registration](https://github.com/inferphysics/lamport/issues/39#issuecomment-8190057052)

**$180.27 per card at 9.471 ms/token**, 0 of 36 silicon figures assumed,
for the [Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip)
workload: Llama-3.1-70B, FP8 weights/KV/compute, 32 concurrent requests,
4,096-token context. The engine picks TP8, DP1, PP1 with no host spill;
the bottleneck is compute. This is a hypothetical accelerator, not a
shipping product, and the machine file itself is marked `assumed` — the
36 figures are the silicon file's.

## Credit and the single change

This is a foundry study, not a new geometry. The design — eight equal
stacks, four bonded DRAM planes per stack, 16 shared 1024-pin ports, one
local KV head per stack — is [#455](https://github.com/inferphysics/lamport/pull/455)
by @strongkeep-debug, which itself builds on
[#460](https://github.com/inferphysics/lamport/pull/460) by @Neutize.
The machine file, the sizing grid and every silicon figure are taken
from #455 unchanged, with exactly one exception:

| Logic wafer | #455 | Here |
| --- | --- | --- |
| Foundry / node | TSMC N7 | Samsung SF7 (7/8 nm class) |
| Price, USD per 300 mm wafer | 9,500, range [8,100, 10,900] | **8,000, range [7,000, 9,000]** |
| Source | Silicon Analysts | Silicon Analysts wafer-pricing table, same source family |
| Card cost | $187.34 | **$180.27** |
| TPOT | 9.471 ms | 9.471 ms (unchanged) |
| Assumed silicon figures | 0 of 36 | 0 of 36 |

Both prices are range midpoints, as the challenge requires. The saving
is $7.07 per card (3.8%): the logic wafer is only part of the stack
cost, so a $1,500 cheaper wafer moves the card by $4.71 per $1,000 of
wafer price. Break-even against #455 is a $9,500 SF7 wafer — i.e. this
entry wins exactly to the extent the published SF7/N7 price gap is real.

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
| Bonded memory (4 DRAM planes + bonds + test) | 17.48 |
| Package | 0.83 |
| **Total per stack / per card** | **22.53 / 180.27** |

Power is 107.92 W per stack against the modeled 115.62 W cap, unchanged
from #455. All prices exclude host, board, development and cooling.

## Sensitivity

Each row re-prices the identical machine with one silicon figure changed
(bond yield and defect density applied to this design and, where shown,
to #455 under the same control):

| Case | Here (SF7) | #455 (N7) |
| --- | ---: | ---: |
| As submitted (bond yield 99.5%) | **$180.27** | $187.34 |
| Bond yield 95% (AccelStack control) | **$215.59** | $224.09 |
| Logic defect density doubled (0.18/cm²) | **$185.46** | — |
| Bond yield 95% and defect density doubled | **$221.83** | $224.09 at 95% alone |
| SF7 wafer at range low end ($7,000) | $175.56 | — |
| SF7 wafer at range high end ($9,000) | **$184.99** | $187.34 |

The ranking survives every control: even at the top of its published
range, or with twice the logic defect density, or under the common 95%
bond-yield control that #455 itself reports, the SF7 card stays below
the N7 card. The 99.5% bond yield inherited from #455 (XMC's stated
multi-wafer Cu-Cu figure, used as an optimistic per-interface proxy) is
the largest single uncertainty in both entries, which is why the 95%
row is shown for both.

## Grid

The sizing search is #455's grid unchanged: `level.card.devices` in
{1, 2, 4, 8} × `peak.fp8` in {81.92, 90.112, 98.304, 106.496, 114.688,
122.88, 131.072, 139.264} TFLOP/s — 32 points, 11 planned. The winner
is 8 devices at 114.688 TFLOP/s per device. Binding steps: 4 devices
misses at 951.83 ms (host-link bound), and the next compute step down
(106.496 TFLOP/s) misses at 10.052 ms; one step up costs +$1.77 for
9.053 ms. Four planned points break the power cap and are excluded.

Scorer output:

~~~text
cost 180 USD at TPOT 9.47 ms; 0 of 36 silicon figures assumed; 4 published as a range, taken at the midpoint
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
