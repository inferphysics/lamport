# Five split-row planes on Samsung SF7, sized to the byte ledger

[Machine](machine.yaml) · [Prices](../../silicon/sf7-split-rows.yaml) ·
[Search result](sizing.json) · [Tests](../../tests/python/test_sf7_split_rows.py) ·
[Registration](https://github.com/inferphysics/lamport/issues/39#issuecomment-8190057052)

**$161.43 per card at 9.751 ms/token**, 0 of 36 silicon figures assumed,
for the [Challenge 8](../../HACKATHON.md#8-design-the-cheapest-chip)
workload: Llama-3.1-70B, FP8 weights/KV/compute, 32 concurrent requests,
4,096-token context. The engine picks TP8, DP1, PP1 with no host spill;
the bottleneck is compute. This is a hypothetical accelerator, not a
shipping product, and the machine file itself is marked `assumed` — the
36 figures are the silicon file's.

## Credit and what changed

This entry iterates in the open, as the competing entries have:

- The design — eight equal stacks, 16 shared 1024-pin ports, one local
  KV head per stack — is [#455](https://github.com/inferphysics/lamport/pull/455)
  by @strongkeep-debug, building on
  [#460](https://github.com/inferphysics/lamport/pull/460) by @Neutize.
- The Samsung SF7 logic wafer ($8,000, range [7,000, 9,000], Silicon
  Analysts midpoint) came from this entry (#474); #455 adopted it with
  credit, together with a five-plane layout, shared row-command
  control, a 2 mm bonded edge loss and a $0.42 test program, reaching
  $165.53. Pricing the scribe street at its published midpoint
  (12.5 µm, range [10, 15] µm) gave $165.40.
- This update sizes the planes to the workload instead of rounding
  them up, and right-sizes two rates the planner does not bind on.
  No wafer, bond, yield or density figure changes.

| Figure | #455 / $165.40 | Here |
| --- | ---: | ---: |
| Rows per bank | 1,168 | **1,148** |
| Plane footprint | 5.160 × 5.160 mm | **5.160 × 5.074 mm** |
| Capacity per stack | 12,247,367,680 B | **12,037,652,480 B** |
| Test program | $0.42 (8 ports/command) | **$0.30 (16 ports/command)** |
| Peak FP8 per stack | 114.688 TFLOP/s | **110.592 TFLOP/s** |
| SRAM path | 10,240 GB/s | **4,096 GB/s** |
| Power per stack | 107.74 W | **94.69 W** |
| Card cost | $165.53 / $165.40 | **$161.43** |

### Rows: the byte ledger

Per stack at TP8, FP8: weights 8,820,359,168 B (the planner's
inventory) plus KV 80 layers × 1 head × 128 × 2 × 32 requests ×
4,096 tokens = 2,684,354,560 B, total 11,504,713,728 B. Five planes
of 16 ports × 64 banks × R rows × 2 KiB hold 10,485,760·R bytes.
The planner spills to host at R = 1,141 (TPOT 18.29 ms) and fits
with no spill at R = 1,142; that cliff is 4.0% above the raw ledger.
This design takes R = 1,148: 12,037,652,480 B, a 532,938,752 B
(4.63%) reserve over the ledger and 62,914,560 B above the cliff.
FP8 scales fit inside the over-cliff reserve alone: per-token-head
BF16 KV scales are 80 × 32 × 4,096 × 2 × 2 = 41,943,040 B and
128×128-block weight scales 1,076,704 B, together 43,019,744 B.
Bank height scales at #455's row pitch (157.5 µm × 1148/1168 =
154.803 µm); pad field, rim and bank width are unchanged, so the
plane is 5.160 × 5.073699 mm and `layer_per_area` is recomputed
from that rectangle, not held at the square's density. The die
stays memory-footprint-bound: 26.180 mm² against 25.561 mm² of
logic. Taking R = 1,142 would give $160.57 with the test program
below; the extra six rows are reserve, priced in.

### Test: broadcast to all sixteen ports

The $0.42 program budgets two array checks per plane at eight
ports per command. The sixteen ports on a plane are identical and
independent, each with its own comparator in the BIST budget, so
one broadcast command can run all sixteen; results still read out
over the serial link, whose 1.2%-per-plane budget is unchanged.
Wang et al. parallelize BIST across stacked layers as well
(Sec. 4.2); this budget keeps the planes serial and only widens
the port broadcast. Same Taouil et al. tester-second formula:
(1 + 10/16 + 5 × 0.012) × 26.180285 × 6/50 × 0.0382 × 321.943/218.056
= $0.299, rounded up to $0.30. At eight ports per command the
identical machine is $162.40 (sensitivity table), so the ranking
does not rest on this figure alone.

### Peak and SRAM path: rates the planner does not bind on

Peak is 13.5 of the 8.192 TFLOP/s panels (512 dot-product patches
each) instead of 14; compute area and power scale linearly with
panel count in the silicon file. TPOT is 9.751 ms, a 2.5% margin;
one half-panel down (106.496 TFLOP/s) misses at 10.052 ms, and one
up costs +$0.00 because the footprint is memory-bound, so the
grid step is binding on time only. The SRAM scratch path drops
from 10,240 to 4,096 GB/s: activation traffic is tens of GB/s
(256 KiB tensors per layer at batch 32), and even if the port
queues refill and drain through SRAM that traffic is bounded by
twice the 1,600 GB/s stack rate. The planner's TPOT is unchanged
from 10,240 down to 1,920 GB/s; 4,096 keeps a 28% margin over
the queue bound. Neither rate changes the footprint; both cut
power, which is what fixes the thermal constraint below.

## Thermal constraint (now passes at a 25 °C inlet)

Power is 94.69 W per stack against the modeled 111.96 W cap at a
17 °C inlet (W17 cold-plate target, 85 °C limit, 10 K hotspot
reserve, as #455 prices it). The same cap formula at a 25 °C inlet
gives 96.52 W, so this design passes at a standard inlet where
the $165.40 design (107.74 W against a 98.16 W cap) fails. Extra
cooling cost is outside the score, as in #455; the margin at
25 °C is 1.83 W, stated rather than rounded away.

## Cost breakdown

Per stack (eight per card), from the scorer's cost model:

| Component | USD/stack |
| --- | ---: |
| Logic die, 26.18 mm² at 97.7% yield | 3.276 |
| Bonded memory (5 DRAM planes + bonds + test) | 16.241 |
| Package | 0.661 |
| **Total per stack / per card** | **20.178 / 161.43** |

## Sensitivity

Each row re-prices the identical machine with one silicon figure changed:

| Case | USD/card |
| --- | ---: |
| As submitted (1,148 rows, 16-port test broadcast) | **161.43** |
| Test at #455's eight ports per command ($0.41) | 162.40 |
| Scribe at #455's 15 µm figure | 161.61 |
| Edge loss 3 mm (DISCO control) | 163.55 |
| Edge loss 1.5 mm (Arnaud low end, shown not taken) | 160.63 |
| Bond yield 95% (AccelStack control) | 202.08 |
| Logic defect density doubled (0.18/cm²) | 165.14 |
| SF7 wafer at range high end ($9,000) | 165.00 |

Checked and not taken, with the model run for each: six planes
($183.61 — the footprint is logic-bound at 25.56 mm², so the sixth
wafer and bond buy no sites; even with an unrealistic 3.5 mm² of
logic cuts it is $159.25 but fails the thermal cap, 93.84 W
against 87.18 W); four planes ($176.47 at the previous rates);
twelve or sixteen stacks ($171.67 / $185.60 in the cost model, and
TP16 does not fit the planner at 17.53 ms; six or seven stacks
cannot split 8 KV heads); further row-command sharing, supervisor
node scaling and fixed-area cuts ($0.00 each — logic is already
below the memory footprint); a cheaper package (the AccelStack
organic-substrate rate is already the cheapest packaging figure
among the entries, against $0.0306/mm² FC-BGA and $0.38/mm² CoWoS
precedents); a cheaper logic node, DRAM/bond prices and yields
(already at or beyond the optimistic end of their sources, as in
the previous revision).

## Grid

`level.card.devices` in {1, 2, 4, 8} × `peak.fp8` in {98.304,
102.4, 106.496, 110.592, 114.688, 118.784, 122.88, 126.976}
TFLOP/s (half-panel steps) — 32 points, 10 planned. The winner is
8 devices at 110.592 TFLOP/s per device. Binding steps: 4 devices
misses at 952.02 ms (host-link bound), and the next compute step
down (106.496 TFLOP/s) misses at 10.052 ms; one step up costs
+$0.00 for 9.471 ms, because the footprint is memory-bound.

Scorer output:

~~~text
cost 161 USD at TPOT 9.75 ms; 0 of 36 silicon figures assumed; 4 published as a range, taken at the midpoint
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
  --vary peak.fp8=98.304e12,102.4e12,106.496e12,110.592e12,114.688e12,118.784e12,122.88e12,126.976e12 \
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
