# Five protected memory planes with shared boundary rows

[Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip) · **$119.24 per card**
in the silicon model, **9.627486 ms/token** in the engine and **9.885053 ms**
in a separate issue schedule. Llama 3.1 70B with FP8 weights, KV and
compute, context 4096, 32 simultaneous decodes and eight identical stacks.
Each stack has one logic die, five bonded memory planes, fourteen compute
panels and sixteen protected ports.

The first version of [#505](https://github.com/yonabeya/lamport/tree/81cd65368524d64c7290bde5bd787bb41b7fda25/experiments/plane_balance)
used six planes and cost $124.24. [#474's later version](https://github.com/sdwous/lamport/tree/741fd5936b9ef6d33f3fc434c9c6e6ecbc65a98e/experiments/sf7_split_rows)
shares boundaries too, omits in-service ECC and screens all sixteen ports
together for $121.80. Here I keep correction and eight-port screening.
A smaller array pitch and one spare mux group per mat move the cost
minimum to **five**. The sixth plane now runs into a logic area floor.

[#474's subsequent five-plane estimate](https://github.com/sdwous/lamport/tree/f2cdee39965a41d11e9dc26d2c927602820bb25e/experiments/sf7_split_rows)
uses the same area and charges $0.26 per stack to screen all sixteen ports.
Applying just that tester price here gives $118.19 too.
Removing check bits makes no difference to the footprint in that
comparison. The two retention holds and the final all-port service test
do not halve when going from eight ports to sixteen.

Other sensitivities relative to the earlier $121.80 design follow.

* The 30 nm spacing is a roadmap target. At 30.5 nm this card costs
  $123.48. A separate DDR5 density check puts it at $132.26.
* Compared to an otherwise matched design with two spare groups, a
  1.63% relative loss of good stacks erases the saving. There are no
  measured fault counts for this design.
* At 25 °C inlet, the peak thermal estimate is 84.81 °C against an
  85 °C limit. Just 2 °C more at the inlet fails. No cooler or power
  delivery equipment is priced in the challenge bill.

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
4. Re-evaluate placement, power, timing, yield sensitivity and thermal
   behavior. [CHECKS.md](CHECKS.md) includes adverse cases.

## Price bridge

These screens use the same wafer and bond rates. Each row below the
selected design changes one input unless specified. Only the selected
design is submitted to the sizer. The earlier six-plane control and
its original price bridge are still available in [report.py](report.py).

| Configuration | Site mm² | USD/card |
| --- | ---: | ---: |
| First version, six planes, 80 appends, 800 nm² cell | 17.554560 | 124.24 |
| First version's five-plane alternative, 64 appends | 20.408 | 125.46 |
| **Five, 64, staggered 30 nm, one spare group, ≥1.8 µm sense** | **19.445184** | **119.24** |
| Keep 80 appends | 19.584576 | 120.13 |
| Keep two repair groups | 19.748352 | 121.15 |
| Keep ≥2 µm sense | 19.689120 | 120.78 |
| Keep both two groups and ≥2 µm | 19.960320 | 122.57 |
| Independent ends for every port | 19.689120 | 120.78 |
| At most 83% cells in a local array | 20.037600 | 123.06 |
| 30.25 nm pitch | 19.763552 | 121.26 |
| 30.50 nm pitch | 20.102656 | 123.48 |
| 31 nm pitch | 20.771008 | 127.78 |

The sizer varies device count and FP8 peak for a fixed memory geometry.
At 13 panels the engine takes 10.208 ms. At 15, the area still fits but
peak power exceeds the 14-panel limit. The 15-panel replay in CHECKS.md
assumes a separately evaluated power map. Four stacks cannot serve the
same resident model in budget. Varying the memory geometry separately
gives the following first-pass costs.

| Planes, 64 appends | Memory mm² | Logic mm² at 14 panels | USD at larger area |
| --- | ---: | ---: | ---: |
| 4 | 24.165 | 18.107 | 126.43 |
| 5 | 19.445 | 17.646 | 119.24 |
| 6 | 16.719 | 17.389 | 123.06 |
| 7 | 14.752 | 17.180 | 138.30 |
| 8 | 13.294 | 17.050 | 154.04 |

This holds test policy fixed and ignores refloorplanning costs. Taller
stacks and longer bitlines would need their own physical checks. There
is no claim of global optimality.

## Card bill

~~~text
A = 4.356 × 4.464 = 19.445184 mm²
r = 148 / (√A + 0.0125)
gross = floor(π r (r − √2)) = 3370
wafer set = 8000 + 5 × (5992 + 1000) = 42960 USD
G = 0.99 × 0.995⁵ × (1 + 0.09 A / 1000)⁻¹⁰ × 0.975 × (1 + 0.08 A / 1000)⁻¹⁰
  = 0.91077419
card = 8 × ((42960 / 3370 + 0.38) / G + 0.025253 A) = 119.239299 USD
~~~

The first five-plane write-up transcribed G incorrectly. The formula,
calculation in [economics.py](economics.py) and saved cost use one
attach factor. The test now checks both displayed numbers.

| Adverse change | USD/card |
| --- | ---: |
| Each join succeeds at 95% | 149.26 |
| Memory loss on every plane | 139.71 |
| Eight attaches required on a common substrate | 130.46 |
| All three together | 190.36 |
| Repeat full test | 122.58 |
| Serialize the memory test | 133.38 |
| Full controller area per port | 135.94 |
| 10% extra logic or 0.35 mm²/MB SRAM, separately | 119.24 |

The sizer applies the memory factor once. In the independent-loss
control, raise the entire `0.975 × (1 + 0.08 A / 1000)⁻¹⁰` term to
the plane count. The shared-package control uses
[AccelStack OS.cost_RE](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/cost_model/package.py)
at 4× combined area, the 1.75 substrate multiplier and eight successful
attaches required. It replaces the simpler per-stack package allowance.
No repair or parallel-contact yield uplift is taken. Use the price
book for the original source of each rate, including the Samsung logic
price midpoint and 10 nm class proxy for a future DRAM wafer.

Use one logic test interval of 6 A / 50 seconds. Count 1.8% per join
in addition. For memory, take the longer of 14 intervals divided by
eight and [#455's 3.930936048 s screen](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows/screen).
This retains two 32 ms holds, 200 ns raw commands and the service-rate
queue pass. Test two **complete columns** of four ports together.
At 44 accesses per physical page address with eight ports, 11,600
groups require 16,332,800 raw commands vs 16,490,496 in that allowance.
The area term of 4.083489 s exceeds the 3.930936048 s floor. Use
2.333422 s for logic and 0.210008 s for five joins. At $0.0382 per
second × 321.943/218.056 round the sum up to $0.38 per stack. Coverage
of shared edges and remapped columns needs verification on silicon.
All costs here exclude redesign, routing, licensing, masks, host and
cooling. They are projections for comparison within this model.
