# Five protected planes with common address pins

[Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip) · **$117.31 per card** in the silicon model,
**9.627486 ms/token** in the engine and **9.885053 ms** in an independent
issue schedule. Llama 3.1 70B with FP8 weights, KV and compute, context
4096, 32 simultaneous decodes and eight identical stacks. Each stack has
one logic die, five bonded memory planes, fourteen compute panels and
sixteen ports. Each beat still carries twelve check bits per 1024 data bits.

The important constraint is that the ports already have to open and restore
rows together. Broadcast one address and qualify it with one of five
registered selects. This removes a column of vertical contacts. Repair
a complete group of four wordlines, including both sides of a shared
end, if any of the four fails. Retain one such spare group per strip.

## Where the saving comes from

The [earlier five-plane version](https://github.com/yonabeya/lamport/tree/62015222542c7383a229bc772a5e2adba0ec5889/experiments/plane_balance)
cost $119.24. [#474's five-plane estimate](https://github.com/sdwous/lamport/tree/f2cdee39965a41d11e9dc26d2c927602820bb25e/experiments/sf7_split_rows)
subsequently used the same area and charged $0.26 per stack to screen
sixteen ports. At the same tester price the protected version also
costs $118.19. The extra check bits fit in that footprint.

| Protected implementation | Test USD/stack | Model USD/card |
| --- | ---: | ---: |
| Separate commands, eight spare rows, eight ports tested at once | 0.38 | 119.24 |
| Same, sixteen ports tested at once | 0.26 | 118.19 |
| Share commands only, sixteen ports | 0.26 | 117.97 |
| Reduce spare rows only, sixteen ports | 0.26 | 117.55 |
| **Both changes, sixteen ports** | **0.26** | **117.31** |
| Both, every test page needs a fresh activation | 0.28 | 117.48 |
| Both, keep the old eight-port charge | 0.38 | 118.36 |

[The new test schedule](FACTORY.md) accounts for the holds, probes and
service trips that cannot simply be halved. A slower paired write or a
smaller tester can raise the bill. Whether all ports can be powered at
once on the fixture is open.

* A **0.5844% relative loss** of good stacks erases the row saving vs
  eight spares. There are no defect counts for these arrays.
* At a 25 °C inlet the estimated peak is **84.67 °C**. Leaving two
  interior positions free of panels cuts that peak by 0.24 °C relative
  to the earlier corner arrangement on this site. An inlet 2 °C
  warmer fails. Cooling and power delivery hardware are outside the bill.
* The 30 nm spacing is a roadmap target. At 30.5 nm the estimate rises
  to $121.29. A separate DDR5 density control gives $129.99.

## Reproduce

Follow [CONTRIBUTING](../../CONTRIBUTING.md) for the compiled extension.
Run from the repository root with the development dependencies, including
SciPy for the thermal experiment.

~~~sh
uv run lamport check experiments/plane_balance/machine.yaml
uv run lamport size --model models/llama-3.1-70b \
  --machine experiments/plane_balance/machine.yaml \
  --prices silicon/plane-balance.yaml --tpot-target-ms 10 --concurrency 32 \
  --context 4096 --weights fp8 --kv fp8 --compute fp8 --mode engine --jobs 1 \
  --vary level.card.devices=1,2,4,8 \
  --vary peak.fp8=81.92e12,90.112e12,98.304e12,106.496e12,114.688e12,122.88e12,131.072e12,139.264e12 \
  -o experiments/plane_balance/sizing.json
uv run python experiments/hackathon/score.py chip \
  experiments/plane_balance/sizing.json silicon/plane-balance.yaml
uv run python -m experiments.plane_balance.report
uv run python -m experiments.plane_balance.replay
uv run pytest -q tests/python/test_plane_balance.py
~~~

[Saved grid](sizing.json) · [Machine](machine.yaml) ·
[Silicon figures and primary references](../../silicon/plane-balance.yaml) ·
[Controller simulation and mapping](CIRCUIT.md) ·
[Physical, timing and thermal checks](CHECKS.md)

The scorer counts zero `assumed` out of 28 silicon inputs. Three use
explicit range midpoints. This counts labels. Many inputs are sourced
**estimates** transferred between products, nodes and processes.
The machine itself is hypothetical and labeled `assumed`. The silicon
file covers this bonded device only. There is no HBM, LPDDR, off-chip
chiplet tier or energy purchase in this bill.

## What changes

Credit to [@strongkeep-debug in #455](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows)
for the wide mats, split banks, 16 protected ports, 8-way partition,
FP8 block studies, input banking, attention pipeline, arithmetic and
process budgets. The ring, vector accounting and test comparisons also
draw on [@Neutize in #460](https://github.com/inferphysics/lamport/pull/460).
Credit to [@sdwous in #474](https://github.com/sdwous/lamport/tree/11a52df2d9fb67d804647daab4310158412d822a/experiments/sf7_split_rows)
for the SF7 proxy, street midpoint, wafer-edge work and alternative
test policy. The price references pin those baselines. I retain the
#455 panel and protection estimates, including the cost of simultaneous
queue traffic, and rederive the following changes.

1. Separate scales and short append runs from the block streams. The
   packed side region includes 64 extra positions per request, down
   from 80 in the first entry. All timing assumes **4096 cached positions**.
   The reserve still fits with 580 live wordlines per half.
2. Restrict four ports in a column to common row commands and share their
   internal ends. Reduce redundancy by one whole 16-column group per
   mat. Check the adjacent-bit interleave including remapped lines.
   Keep the 12 check bits per 1024 data bits, even on the side stream.
3. Stage the next block's side and leading matrix reads during one ring
   interval. Use the other for appends. Charge two 500 MHz control cycles
   per opening. Check the new counter, strobes and masks in RTL and gates.
4. Share address wires, time the tester program and check what fewer
   spare rows cost in repair capacity. Enumerate all 120 pairs of panel
   vacancies. [CHECKS.md](CHECKS.md) includes adverse cases.

## Price bridge

These screens use the same wafer and bond rates. Each row below the
selected design changes one input unless specified. Only the selected
design is submitted to the sizer. The earlier six-plane control and
its original price bridge are still available in [report.py](report.py).

| Configuration | Site mm² | USD/card |
| --- | ---: | ---: |
| First version, six planes, 80 appends, 800 nm² cell | 17.554560 | 124.24 |
| First version's five-plane alternative, 64 appends | 20.408 | 125.46 |
| **Five, 64, staggered 30 nm, one spare group per axis, ≥1.8 µm sense** | **19.305120** | **117.31** |
| Keep 80 appends | 19.409472 | 117.97 |
| Keep two column repair groups | 19.571520 | 119.06 |
| Keep ≥2 µm sense | 19.513824 | 118.61 |
| Keep both two column groups and ≥2 µm | 19.783104 | 120.40 |
| Independent ends for every port | 19.513824 | 118.61 |
| At most 83% cells in a local array | 19.861664 | 120.88 |
| 30.25 nm pitch | 19.622400 | 119.38 |
| 30.50 nm pitch | 19.924992 | 121.29 |
| 31 nm pitch | 20.590528 | 125.56 |

The sizer varies device count and FP8 peak for a fixed memory geometry.
At 13 panels the engine takes 10.208 ms. At 15, the area still fits but
peak power exceeds the 14-panel limit. The 15-panel replay in CHECKS.md
assumes a separately evaluated power map. Four stacks cannot serve the
same resident model in budget. Varying the memory geometry separately
gives the following first-pass costs.

| Planes, 64 appends | Memory mm² | Logic mm² at 14 panels | USD at larger area |
| --- | ---: | ---: | ---: |
| 4 | 24.061 | 18.095 | 124.55 |
| 5 | 19.305 | 17.595 | 117.31 |
| 6 | 16.583 | 17.343 | 121.76 |
| 7 | 14.620 | 17.138 | 137.09 |
| 8 | 13.140 | 16.984 | 152.52 |

This holds test policy fixed and ignores refloorplanning costs. Taller
stacks and longer bitlines would need their own physical checks. There
is no claim of global optimality.

## Card bill

~~~text
A = 4.348 × 4.440 = 19.305120 mm²
r = 148 / (√A + 0.0125)
gross = floor(π r (r − √2)) = 3395
wafer set = 8000 + 5 × (5992 + 1000) = 42960 USD
G = 0.99 × 0.995⁵ × (1 + 0.09 A / 1000)⁻¹⁰ × 0.975 × (1 + 0.08 A / 1000)⁻¹⁰
  = 0.91099072
card = 8 × ((42960 / 3395 + 0.26) / G + 0.025253 A) = 117.305448 USD
~~~

The first five-plane write-up transcribed G incorrectly. The formula,
calculation in [economics.py](economics.py) and saved cost use one
attach factor. The test now checks both displayed numbers.

| Adverse change | USD/card |
| --- | ---: |
| Each join succeeds at 95% | 146.83 |
| Memory loss on every plane | 137.38 |
| Eight attaches required on a common substrate | 128.37 |
| All three together | 187.19 |
| Repeat full test | 119.59 |
| Serialize the old eight-port memory test | 132.41 |
| Full controller area per port | 134.47 |
| 10% extra logic | 117.62 |
| 0.35 mm²/MB SRAM | 117.31 |

The sizer applies the memory factor once. In the independent-loss
control, raise the entire `0.975 × (1 + 0.08 A / 1000)⁻¹⁰` term to
the plane count. The shared-package control uses
[AccelStack OS.cost_RE](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/cost_model/package.py)
at 4× combined area, the 1.75 substrate multiplier and eight successful
attaches required. It replaces the simpler per-stack package allowance.
No repair or parallel-contact yield uplift is taken. Use the price
book for the original source of each rate, including the Samsung logic
price midpoint and 10 nm class proxy for a future DRAM wafer.

For the selected test charge, use the two maxima in [factory.py](factory.py)
plus one logic interval, 4.581090976 s in total. Multiply by $0.0382/s
and 321.943/218.056. Round up to cents. The first six-plane design
retains the longer [#455 test](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/screen)
or 14/8 logic intervals, whichever takes longer, as its memory allowance.
All costs here exclude redesign, routing, licensing, masks, host and
cooling. They are projections for comparison within this model.
