# Five split-row planes on Samsung SF7, scribe at the published midpoint

[Machine](machine.yaml) · [Prices](../../silicon/sf7-split-rows.yaml) ·
[Search result](sizing.json) · [Tests](../../tests/python/test_sf7_split_rows.py) ·
[Registration](https://github.com/inferphysics/lamport/issues/39#issuecomment-8190057052)

**$165.40 per card at 9.471 ms/token**, 0 of 36 silicon figures assumed,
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
  Analysts midpoint) came from this entry (#474); #455 has since adopted
  it with credit, together with a five-plane layout, shared row-command
  control, a 2 mm bonded edge loss and a $0.42 eight-port test program,
  reaching $165.53.
- This update adopts that five-plane geometry unchanged (side
  5.160 mm, five 1168-row planes, fixed area 9.377 mm², stacked
  interface 1.50 mm², test $0.42) and changes exactly one figure: the
  singulation street.

| Scribe street | #455 | Here |
| --- | ---: | ---: |
| Figure | 15 µm (Fig. 4 example) | **12.5 µm, range [10, 15] µm** |
| Source | Lishan & Lazerand, IMAPS 2014 | same paper: "typical widths of 10-15 µm" |
| Card cost | $165.53 | **$165.40** |

The paper publishes the street width as a range; per the challenge
range rule the midpoint is taken, not the 15 µm end shown in its
figure and not the 10 µm end either. The 15 µm control reproduces
#455's $165.53 exactly, so the whole $0.13 gap is this one figure
priced the way the rules price ranges. Aligned multi-level streets
follow IMEC EP 3 171 399 B1 as in #455; extending plasma singulation
to a six-wafer stack remains an assumption of the design, disclosed
in the silicon file.

## Thermal constraint (unchanged, material)

Power is 107.74 W per stack against the modeled 113.87 W cap. That cap
requires a **17 °C cooler inlet** (W17 cold-plate target, 85 °C limit,
10 K hotspot reserve); at a 25 °C inlet the cap falls to about 98 W
and the design fails. Extra cooling cost is outside the score, as in
#455. The smaller footprint raised power density: this is the binding
physical risk of the five-plane layout, not a solved problem.

## Cost breakdown

Per stack (eight per card), from the scorer's cost model:

| Component | USD/stack |
| --- | ---: |
| Logic die, 26.63 mm² at 97.6% yield | 3.335 |
| Bonded memory (5 DRAM planes + bonds + test) | 16.668 |
| Package | 0.672 |
| **Total per stack / per card** | **20.676 / 165.40** |

## Sensitivity

Each row re-prices the identical machine with one silicon figure changed:

| Case | USD/card |
| --- | ---: |
| As submitted (scribe 12.5 µm midpoint) | **165.40** |
| Scribe at #455's 15 µm figure | 165.53 |
| Edge loss 3 mm (DISCO control) | 167.54 |
| Edge loss 1.5 mm (Arnaud low end, shown not taken) | 164.57 |
| Bond yield 95% (AccelStack control) | 207.07 |
| Logic defect density doubled (0.18/cm²) | 169.27 |
| SF7 wafer at range high end ($9,000) | 169.04 |

Checked and not taken, because the current figure is already at or
beyond the optimistic end of its sources: a cheaper logic node (no
published midpoint below SF7's $8,000 with SF7-class density and
external availability — Intel 7, SF8, GF 12LP+ and SMIC N+2 all fail
on density, availability or yield); DRAM and bond wafer prices
(AccelStack proxies, already below 2026 market); bond yield above
XMC's 99.5% proxy; supervisor-area node scaling (the die is
memory-footprint-bound at 26.63 mm² against 25.93 mm² of logic, so it
saves nothing until the port grid itself shrinks).

## Grid

`level.card.devices` in {1, 2, 4, 8} × `peak.fp8` in {81.92, 90.112,
98.304, 106.496, 114.688, 122.88, 131.072, 139.264} TFLOP/s — 32
points, 11 planned. The winner is 8 devices at 114.688 TFLOP/s per
device. Binding steps: 4 devices misses at 934.19 ms (host-link
bound), and the next compute step down (106.496 TFLOP/s) misses at
10.052 ms; one step up costs +$0.14 for 9.053 ms. Four planned points
break the power cap and are excluded.

Scorer output:

~~~text
cost 165 USD at TPOT 9.47 ms; 0 of 36 silicon figures assumed; 4 published as a range, taken at the midpoint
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
