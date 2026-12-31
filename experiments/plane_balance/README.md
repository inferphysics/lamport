# Six planes with shared boundary rows

For [Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip), a projected
**$124.24 per card** with 9.627486 ms/token in engine mode. The independent
issue schedule takes **9.885053 ms**. Llama 3.1 70B, FP8 weights, KV and
compute, context 4096, 32 simultaneous decodes, TP8. Eight identical stacks.
This is a design study. The dollar figure covers the silicon model's
recurring items. Manufacturing, system power delivery and cooling feasibility
remain open.

**The layer count depends on yield.** A fifth memory interface costs less
than a sixth. The larger footprint needed with only five memory wafers costs
more at the selected yield. At 98.53% success per join the two designs break
even, allowing a smaller append buffer on five planes. With equal append
depth the crossing is 97.82%. If memory defects compound independently on
every wafer, five already wins at the nominal join yield.

| Same 32 requests | Six, 80 extra slots | Five, 64 extra slots | Five, 80 extra slots |
| --- | ---: | ---: | ---: |
| Footprint per stack, mm² | 17.555 | 20.408 | 20.550 |
| Panels per rank | 14 | 15 | 15 |
| Price at 99.5% per join | $124.24 | $125.46 | $126.37 |
| Price at 95% | $162.87 | $157.05 | $158.19 |
| Memory loss on each plane at 99.5% join | $150.49 | $147.45 | $148.58 |
| Eight attaches on one substrate | $135.58 | $137.26 | $138.25 |
| All three adverse changes together | $214.20 | $200.89 | $202.43 |

Only the first column enters the scorer. A longer append allocation
reserves space for later tokens. All timing here is at **4096 cached
positions**. The five-plane replay with 64 slots uses the same rate and
hop targets on longer wires. In exchange it has much more logic space.
Its projected 9.674241 ms/token and 25 °C inlet make it a useful fallback.
Even a $1.22 differential in cooler cost per card can reverse this choice.
No price is known for such a cooler.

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

1. Separate all layer scales and short append runs from the block streams.
   Pack side stripes across layer boundaries. This saves 25 activation
   groups and removes four logical wordlines per half after the 5% reserve.
2. Fold the last group of electrical landings and share the end mats
   between ports on one vertical line. Restrict row commands accordingly.
   Validate the new command path in RTL and with mapped gates.
3. Prefetch the next block's side stripe and leading matrix pages while
   the preceding collective finishes. Use the other communication
   interval for appends. Charge two extra 500 MHz control cycles per
   opening after a 1 GHz setup failure.
4. Use an independent finite-volume thermal calculation, count complete
   rectangles on partial fields and reprice both five and six planes.

### Matched price bridge

Same wafer, bond and substrate rates. Dollar values from
[economics.py](economics.py), including yield.

| Change in sequence from #455 | Area mm² | Test per stack | Card |
| --- | ---: | ---: | ---: |
| Reference with protection | 18.190464 | $0.36 | $128.84 |
| Pack side region, keep absolute sense width and 22 µm strip | 18.083040 | $0.36 | $128.09 |
| Fold landings into 18 µm | 18.018400 | $0.36 | $127.60 |
| Share internal ends, still at prior minimum sense width | 17.840000 | $0.36 | $126.31 |
| Also target at least 2 µm for sensing | 17.554560 | $0.36 | $124.24 |
| Separate control, 2 µm with independent ends | 17.732960 | $0.36 | $125.55 |
| #474, no SECDED, all ports under test | 18.001537 | $0.25 | $126.52 |
| #474 at our test charge | 18.001537 | $0.36 | $127.49 |

At the wider sense pitch the difference from #474 is only $0.21.
The last $2.07 in the bridge requires tighter sense and local routing
bands. A complete DDR5 die comparison misses the array area target by
4.42%. These margins are smaller than the process uncertainty.

### Card bill

The unchanged sizer searches device count and FP8 peaks for this memory
geometry. Thirteen panels miss at 10.208 ms in the engine. Fifteen
would require 18.026 mm² plus a higher power ceiling. Its grid point
is excluded. The model's fixed per-stack memory for four devices
also fails the latency target. Separately vary plane count and
rebuild the footprint in [report.py](report.py).

| Planes, 80 append slots | Memory area mm² | 14-panel logic mm² | USD at larger area |
| --- | ---: | ---: | ---: |
| 4 | 25.161 | 18.212 | 131.96 |
| 5 | 20.550 | 17.768 | 126.37 |
| 6 | 17.555 | 17.452 | 124.24 |
| 7 | 15.541 | 17.270 | 139.03 |
| 8 | 13.990 | 17.107 | 154.57 |

This first pass holds unit prices and test policy fixed. It is optimistic
for long bitlines and taller stacks. Only the two populated floorplans
above have timing, contact and thermal checks. There is no proof of a
global minimum.

~~~text
A = 4.460 × 3.936 = 17.55456 mm²
r = 148 / (√A + 0.0125)
gross = floor(π r (r − √2)) = 3740
wafer set = 8000 + 6 × (5992 + 1000) = 49952 USD
G = 0.99 × 0.995⁶ × (1 + 0.09 A / 1000)⁻¹⁰ × 0.975 × (1 + 0.08 A / 1000)⁻¹⁰
  = 0.90913305
card = 8 × ((49952 / 3740 + 0.36) / G + 0.025253 A) = 124.242965 USD
~~~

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
At 44 accesses per physical page address on eight ports, the 11,616
groups require 16,355,328 raw commands vs 16,490,496 in that allowance.
The 5-plane controls stay within that count too. This assumes equal
test time per command and no extra patterns needed at shared boundaries.
At $0.0382 per second × 321.943/218.056 the six-plane test rounds up
to $0.36. Repeating the whole test costs $127.41 per card. Serializing
the memory program costs $137.88. Fault coverage at the seams needs
actual verification on silicon.

The narrow logic margin matters. At 0.35 mm² per decimal MB of SRAM
the selected price rises to $125.66. With a dedicated controller per
port at the ATLAS comparison area it reaches $156.05. Adding 10% to
total logic area brings the price to $136.34. None of these area
sensitivities includes redesign, re-routing, mask costs, licensing,
the host system, external power hardware or cooling.
