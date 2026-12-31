# Four protected memory planes on an eight-stack accelerator

[Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip) ·
**$112.62/card** · **9.212098 ms/token** in the engine · **9.852313 ms**
in a second schedule with explicit queues and refresh. FP8 Llama 3.1 70B,
32 simultaneous decodes at context 4096. The scorer reports **113 USD,
0/28 assumed, 3 range midpoints**. It counts source labels. This is
a projected design with many transferred estimates.

The main risk is the price of obtaining a 27 nm capacitor pitch.
At 30 nm the previous **five** planes cost less than four.
At 27 nm the four-plane design gets just enough area to put 15
compute panels under the memory. Its card price beats the previous
$117.31 only below **$7,555.82** per memory wafer. Against
[#474's $113.60 unprotected design](https://github.com/inferphysics/lamport/pull/474#issuecomment-8267322933)
the threshold is **$7,203.08**, just **1.31%** above the estimate.
There is no vendor quote to establish that small an advantage.

* Keep twelve check bits per 1024 data bits, a spare column group per
  mat and a spare wordline quartet per strip. Take no yield credit.
  [Packing](CHECKS.md) includes the wafer map, repair crossovers and
  the consequences of losing density or extending a bus transfer.
* Fewer planes lengthen the bitlines. Increase the opening from 104
  to **132 ns**. Four planes allow [direct bit selection](CIRCUIT.md)
  in the packed-address path. They also remove one join. Turn the
  arithmetic panels through 90° to fit. At 25 °C inlet the modeled
  peak falls from 84.67 to **79.26 °C** despite higher total power.
* At the [tester](FACTORY.md), the old schedule exceeds the refresh
  interval. Split at a read/write pair boundary and replay every raw
  address. Screening now costs $0.28 per stack. Reopening even for
  the paired writes gives $112.71/card.

## Reproduce

Follow [CONTRIBUTING](../../CONTRIBUTING.md) for the compiled extension.
Use the development dependencies, including SciPy, at the repository root.

~~~sh
uv run lamport check experiments/plane_balance/machine.yaml
uv run lamport size --model models/llama-3.1-70b --machine experiments/plane_balance/machine.yaml \
  --prices silicon/plane-balance.yaml --tpot-target-ms 10 --concurrency 32 \
  --context 4096 --weights fp8 --kv fp8 --compute fp8 --mode engine --jobs 1 \
  --vary level.card.devices=1,2,4,8 \
  --vary peak.fp8=122.88e12,131.072e12 \
  -o experiments/plane_balance/sizing.json
uv run python experiments/hackathon/score.py chip experiments/plane_balance/sizing.json silicon/plane-balance.yaml
uv run python -m experiments.plane_balance.four
uv run python -m experiments.plane_balance.replay
uv run pytest -q tests/python/test_plane_balance.py
~~~

[Machine](machine.yaml) · [Silicon inputs with sources](../../silicon/plane-balance.yaml)
· [Saved grid](sizing.json) · [Prior five-plane snapshot](https://github.com/yonabeya/lamport/tree/3469dcf9a2e537184ce5772019fd28df9dfe986b/experiments/plane_balance).
`python -m experiments.plane_balance.report` retains the older controls.
[Optional circuit reproduction](CIRCUIT.md#reproduce-the-optional-circuit-checks)
uses Icarus, Yosys, the ASAP7 predictive libraries and OpenSTA.
No weights, network calls or GPU are needed for sizing.

## Which design to submit

Each stack has sixteen 4 KiB ports. Broadcast one row and a private
plane select. Put layer scales and 64 future KV positions in a compact
side stream so every 2144-stripe block begins on a group boundary.
The [array calculation](layout.py) rounds rows and interface sites
to whole units. [four.py](four.py) takes the larger of memory and
logic area with 15 panels, recalculates the test charge and uses the
respective process prices below. Rows where logic sets the area are
price screens only. They would need new port and field maps.

| Capacitor pitch | Memory planes | Array site mm² | Logic mm² | Open ns | Test USD | Card USD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 30 nm | 3 | 31.745 | 19.477 | 280 | write phase too long | — |
| 30 nm | 4 | 24.061 | 18.670 | 162 | 0.32 | 124.55 |
| 30 nm | 5 | 19.305 | 18.169 | 104 | 0.26 | 117.31 |
| 30 nm | 6 | 16.583 | 17.917 | 104 | 0.26 | 125.98 |
| 27 nm | 3 | 25.799 | 18.852 | 228 | write phase too long | — |
| **27 nm** | **4** | **19.594** | **18.231** | **132** | **0.28** | **112.62** |
| 27 nm | 5 | 15.998 | 17.843 | 104 | 0.25 | 121.96 |
| 27 nm | 6 | 13.777 | 17.633 | 104 | 0.26 | 140.40 |

The three-plane cases fail even the first whole-plane write within
the 15 ms test window. Neither case has the 1600 GB/s path at the
tabulated opening. Different test or port schedules could change this.

Keep the four-plane memory fixed and test 12 through 16 panels,
8.192 TFLOP/s each. There is room for one panel per port. The more
detailed timing check is stricter than the engine here.

| Panels | Engine ms | [Schedule](timeline.py) ms |
| ---: | ---: | ---: |
| 12 | 10.885810 | 10.975093 |
| 13 | 10.208251 | 10.527745 |
| 14 | 9.627486 | **10.012885** |
| **15** | **9.212098** | **9.852313** |
| 16 | 9.205991 | 9.787499 |

Take 15 as the lower bound on the sizer grid because 14 fails the
schedule. The 16-panel point ties in price because memory still sets
the area. Take the smaller peak, with less switching power. Only the
selected map gets a thermal, scratch and port audit. A 34 ns transfer
in place of 32 ns makes the selected schedule miss by 0.066 ms.

## Card bill

Use [Tokyo Electron, p. 65](https://www.tel.com/ir/library/investors-guide/hq95qj0000000734-att/InvestorsGuide_E20261109_rev02.pdf#page=65)
for two generic roadmap points. The previous 1d control uses F = 10 nm
and a 30 nm pitch. Here 0a uses F = 9 nm and a 27 nm pitch. Keep the
staggered capacitor model and the same sense, driver and fill limits.
No vertical-channel density bonus. For cost, map F onto the generic
[AccelStack inputs](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/parameter.ini).
This mapping from a memory half-pitch to process labels is a proxy.

Interpolate linearly between the adjacent nodes supplying each datum.
The labels indicate separate processes. They are not a published
low/high estimate for 0a. Show the old global factor separately.

~~~text
wafer at 9 = (2 × 5992[10] + 9346[7]) / 3 = 7110 USD
D = (2 × 0.08[10] + 0.09[7]) / 3 = 1/12 per cm²
Y = (7 × 0.969[5] + 4 × 0.975[16]) / 11 = 0.971181818…
A = 3.944 × 4.968 = 19.593792 mm²
r = 148 / (√A + 0.0125)
gross = floor(π r (r − √2)) = 3344
wafer set = 8000 + 4 × (7110 + 1000) = 40440 USD
G = 0.99 × 0.995⁴ × (1 + 0.09 A / 1000)⁻¹⁰ × Y × (1 + D A / 1000)⁻¹⁰
  = 0.91094222
card = 8 × ((40440 / 3344 + 0.28) / G + 0.025253 A) = 112.622182 USD
~~~

In this model each extra dollar per memory wafer costs
`8 × 4 / (3344 × G)` dollars per card. This gives the two break-even
prices above. The fixed-cost term for the package is per unit area.
The shared-package control uses
[AccelStack OS.cost_RE](https://github.com/baichen318/accel-stack/blob/77f0b31c3ad843460f0c2ec1019294529057ba33/cost_model/package.py)
at 4× combined area, a 1.75 substrate multiplier and eight required
attaches. The baseline takes one global memory yield, one defect
charge on memory and four separate join losses.

| Isolated price sensitivity unless specified | USD/card |
| --- | ---: |
| Keep previous 0.975 global yield | 112.20 |
| Log F interpolation for wafer price only | 111.29 |
| Log USD interpolation for wafer price only | 110.93 |
| Apply [10] or [7] price only | 100.88 / 136.11 |
| Wafer price +1% / +2% / +10% | 113.37 / 114.12 / 120.09 |
| Double memory D | 114.41 |
| Each bond at 95% | 134.72 |
| Global and defect losses per plane | 128.54 |
| One shared package | 123.38 |
| Previous three together | 167.63 |
| Keep eight spare wordlines | 113.20 |
| Two spare column groups per mat | 114.35 |
| Sense bands at least 2 µm | 113.00 |
| Cell fraction at most 83% locally | 116.20 |
| Pitch 27.1 or 27.5 nm | 113.37 / 117.02 |
| Older DDR density projection | 155.35 |
| Controller allowance from 0.625 to 5 mm² | 130.75 |
| Logic area +10% | 115.37 |
| Repeat all testing | 115.08 |

These are model comparisons, with no claim that a changed layout
retains the same clocks. The estimates exclude redesign, masks, host,
board, cooling and operating costs. Physical validation of a 27 nm
array, a 2 µm bond grid and an active cooler on the same stack is open.

## Prior work

Credit to [@strongkeep-debug in #455](https://github.com/strongkeep-debug/lamport/tree/cbc8b84b3e0532b9eca5c4fe45999ddc8b734f6c/experiments/split_rows)
for the wide mats, split banks, 16 protected ports, 8-way partition,
FP8 block studies, input banking, attention pipeline, arithmetic and
process budgets. The ring, vector accounting and test comparisons also
draw on [@Neutize in #460](https://github.com/inferphysics/lamport/pull/460).
Credit to [@sdwous in #474](https://github.com/sdwous/lamport/tree/11a52df2d9fb67d804647daab4310158412d822a/experiments/sf7_split_rows)
for the SF7 proxy, street midpoint, wafer-edge work and alternative
test policy. Also credit [their later sixteen-port test](https://github.com/sdwous/lamport/tree/f2cdee39965a41d11e9dc26d2c927602820bb25e/experiments/sf7_split_rows).
The four-plane design changes the process, number of joins, controller,
panel placement, timing budget, test schedule and wafer map together.
The previous five-plane results and their sources remain available
[at the earlier revision](https://github.com/yonabeya/lamport/tree/3469dcf9a2e537184ce5772019fd28df9dfe986b/experiments/plane_balance).
