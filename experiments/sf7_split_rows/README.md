# Seven split-row planes on Samsung SF7, banks sized to the density limit

[Machine](machine.yaml) · [Prices](../../silicon/sf7-split-rows.yaml) ·
[Search result](sizing.json) · [Tests](../../tests/python/test_sf7_split_rows.py) ·
[Registration](https://github.com/inferphysics/lamport/issues/39#issuecomment-8190057052)

**$153.20 per card at 9.627 ms/token**, 0 of 36 silicon figures assumed,
for the [Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip)
workload: Llama-3.1-70B, FP8 weights/KV/compute, 32 concurrent requests,
4,096-token context. The engine picks TP8, DP1, PP1 with no host spill;
the bottleneck is compute. This is a hypothetical accelerator, not a
shipping product, and the machine file itself is marked `assumed` — the
36 figures are the silicon file's.

## Credit and what changed

This entry iterates in the open, as the competing entries have:

- The seven-plane design — 832 rows per bank, narrower FP8 panels,
  two shared control domains, three BoW slices per neighbor, the
  thermal path and the page ledger — is
  [#455](https://github.com/inferphysics/lamport/pull/455) by
  @strongkeep-debug at $155.63, building on
  [#460](https://github.com/inferphysics/lamport/pull/460) by @Neutize.
  Its explicit finite-queue schedule (9.968 ms) is adopted unchanged:
  peak, topology and capacity are identical, so the schedule carries
  over; only the test width, bank height and SRAM path rate change.
- The Samsung SF7 logic wafer ($8,000, range [7,000, 9,000], Silicon
  Analysts midpoint), the 12.5 µm scribe midpoint and the all-active
  test stance came from this entry (#474); #455 adopted the first two
  with credit. This update applies the third at seven planes and
  takes two geometry figures #455 tables but does not take.

| Figure | #455 | Here |
| --- | ---: | ---: |
| Planes / rows per bank | 7 / 832 | **7 / 832** |
| Bank size | 135.625 × 132.875 µm | **135.625 × 131.683 µm** |
| Plane footprint | 4.388 × 4.388 mm | **4.388 × 4.350 mm** |
| Test program | $0.38 (8 ports/command) | **$0.26 (16 ports/command)** |
| SRAM path | 8,192 GB/s | **4,096 GB/s** |
| Power per stack | 102.76 W | **95.59 W** |
| Card cost | $155.63 | **$153.20** |

### Banks: the density limit #455 tables

#455 sizes each bank at 135.625 × 132.875 µm = 18,021.17 µm² against
a density requirement of 832 × 2,048 × 8 × 0.83 × 10⁶ / (0.59 × 2³⁰)
= 17,859.51 µm², a 0.91% margin it flags as sensitive to subarray
granularity, and tables a "bank area limit only" geometry at
$154.49 (eight-port test). This design takes that limit in
rectangular form: bank height 131.683 µm at the same width, port
1085 × 1075.464 µm, plane 4.388 × 4.349856 mm, `layer_per_area`
recomputed from that rectangle. The margin is spent, not hidden:
the minimum effective density is now the full 0.59 Gb/mm²
projection at the 83% bank fraction, where #455 needs 0.58471.
At #455's square geometry the identical machine is $154.57, so the
ranking does not rest on this figure alone. Fixed area follows the
rectangle (non-core and rim terms), and two rounding allowances in
#455 are taken at 0.001 mm² instead of 0.01 mm² (test logic
0.040576 → 0.041, distribution stages 0.035831 → 0.036, interface
registers 0.238879 → 0.239 mm²); total logic is 19.079 mm² on the
19.087 mm² site, a 0.04% area margin, stated rather than rounded
away. There is no full-chip place and route, as in #455.

### Test: broadcast to all sixteen ports

The $0.38 program budgets two array checks per plane at eight
ports per command in rotating masks, which can exercise an idle
neighbor. The sixteen ports are identical and independent, each
with its own comparator in the BIST budget, so one broadcast
command can run all sixteen — the stance this entry priced at five
planes, and the all-active row in #455's own table ($154.66 at its
geometry). Planes stay serial because they share wires vertically.
Same Taouil et al. tester-second formula:
(1 + 14/16 + 7 × 0.018) × 19.087169 × 6/50 × 0.0382 × 321.943/218.056
= $0.2585, rounded up to $0.26. At eight ports per command the
identical machine is $154.26 (sensitivity table), so the ranking
does not rest on this figure either. What is lost is exactly what
#455 says: the idle-neighbor checks. No shipped defect rate is
inferred.

### SRAM path: sized to the schedule peak

#455 reserves 8,192 GB/s (2,048 writes + 2,048 FIFO reads + 4,096
local) but its own schedule peaks at 3,792 B/ns of local traffic
including instruction reads. A 4,096 GB/s path covers that peak
with an 8% margin; the planner's TPOT is unchanged. This changes
no footprint; it cuts power, which is what moves the thermal
margin below. If the reserves must all peak simultaneously, the
8,192 GB/s path costs the same $153.20 and only power rises.

## Thermal constraint

Power is 95.59 W per stack against the modeled 109.01 W cap at a
17 °C inlet (85 °C limit, 10 K hotspot reserve, thermal path as
#455 prices it, rescaled to the 19.087 mm² site). The same cap
formula at a 25 °C inlet gives 93.97 W, so this design still fails
a standard inlet, by 1.62 W — where #455 at 102.76 W fails it by
about 12.5 W on its site. Extra cooling cost is outside the score,
as in #455. Peak stays at 14 panels (114.688 TFLOP/s): 13 panels
miss the engine target at 10.208 ms and the explicit schedule
with it, so no half-panel step is taken here.

## Cost breakdown

Per stack (eight per card), from the scorer's cost model:

| Component | USD/stack |
| --- | ---: |
| Logic die, 19.09 mm² at 98.3% yield | 2.356 |
| Bonded memory (7 DRAM planes + bonds + test) | 16.312 |
| Package | 0.482 |
| **Total per stack / per card** | **19.149 / 153.20** |

## Sensitivity

Each row re-prices the identical machine with one silicon figure changed:

| Case | USD/card |
| --- | ---: |
| As submitted (bank-limit rectangle, 16-port test) | **153.20** |
| Test at #455's eight ports per command ($0.38) | 154.26 |
| Banks at #455's square geometry | 154.57 |
| Scribe at 17.5 µm (range [15, 20] midpoint) | 153.54 |
| Edge loss 3 mm (DISCO control) | 155.24 |
| Bond yield 95% (AccelStack control) | 210.33 |
| Logic defect density doubled (0.18/cm²) | 155.78 |
| SF7 wafer at range high end ($9,000) | 155.78 |

Checked and not taken, with the model run for each: six planes
($157.82 — the footprint grows faster than the wafer bill falls);
eight or nine planes ($171.99 / $191.06 — the footprint is
logic-bound, so extra wafers buy no sites); a 20 µm rim at the
Dialog seal example (would give about $152.74, but #455's rim
budget carries alignment offsets that leave 22.3 µm, so the
example point does not transfer); plane-parallel test (the planes
share wires vertically, so it is not available on a shared path);
831 rows (the page ledger would keep only about 300 pages of
reserve and breaks the multiple-of-32 row addressing); a cheaper
logic node, DRAM/bond prices and yields (already at or beyond the
optimistic end of their sources, as in the previous revisions).
The 99.5% bond yield remains an optimistic proxy, as #455 states;
at 95% per join every seven-plane design loses to the five-plane
one, this included.

## Grid

`level.card.devices` in {1, 2, 4, 8} × `peak.fp8` in {81.92,
90.112, 98.304, 106.496, 114.688, 122.88, 131.072, 139.264}
TFLOP/s (panel steps, as #455) — 32 points, 11 planned. The winner
is 8 devices at 114.688 TFLOP/s per device. Binding steps: 4
devices misses at 938.38 ms (host-link bound), and the next
compute step down (106.496 TFLOP/s) misses at 10.208 ms; one step
up costs +$4.72 because the logic outgrows the memory footprint.

Scorer output:

~~~text
cost 153 USD at TPOT 9.63 ms; 0 of 36 silicon figures assumed; 4 published as a range, taken at the midpoint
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

Prepared by an AI agent acting on @sdwous's authorization. Per
HACKATHON.md, credit and responsibility go to @sdwous as the
submitting GitHub user. Design credit: @strongkeep-debug (#455) and
@Neutize (#460).
