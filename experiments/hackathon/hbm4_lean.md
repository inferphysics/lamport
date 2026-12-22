# One HBM4 die with the ATLAS non-core residual as fixed area

This is a variant of #266's `silicon/n7-hbm4.yaml` (a88132100). Read
[hbm4.md in #266](https://github.com/inferphysics/lamport/pull/266) for the
HBM4 addressing, stack count, footprint and package derivation. All of that
is kept. The [price file](../../silicon/n7-hbm4-lean.yaml) changes one sourced
figure and recomputes what depends on the die area.

This is a sizing estimate for Challenge 8. It does not establish a supplier
price, achievable clock, floorplan, thermal design or serving result.

## What changed

| | #266 | this file |
|---|---|---|
| `area.fixed` | 382.44 mm², 12 clusters x 31.87 (`estimate`) | 73.12 mm², ATLAS full-chip non-core residual, 800 - 16 x 45.43 (`paper`), as in #252 and the merged `n7-3ddram-tpuv4i-fcbga.yaml` |
| arrays at the winning point | 24 (825.7536 TFLOP/s, 9.449 ms) | 23 (791.3472 TFLOP/s, 9.814 ms) |
| logic die | 792.009 mm² | 471.719 mm² |
| interposer | 1,490.730 mm² | 1,138.411 mm² |
| `packaging.per_device` | 602.00 | 579.49 |
| `packaging.per_mm2` | 0.3315 | 0.2567 |
| `power.static_w` | 108.91 | 64.87 |
| total | 2,742.17 | 2,402.10 |

The fixed area is the open question. #266 keeps the vector unit, private
SRAM, NoC, control and residual of twelve ATLAS clusters, one per ~1 TB/s of
memory rate. This file charges only the full-chip residual and lets the
model's own compute and memory-interface terms scale with the design, which
is what the merged 3D-DRAM entries do at 10 TB/s. If per-cluster NoC and
control (6.60 + 3.67 mm² x 12) must be kept on top of the residual, the fixed
area is 196.36 mm² and the same method gives about USD 2,514 with 23 arrays.

## Reproduce

```sh
lamport size --model models/llama-3.1-70b --machine machines/h100-host.yaml \
  --prices silicon/n7-hbm4-lean.yaml --tpot-target-ms 10 --concurrency 32 --context 4096 \
  --weights fp8 --kv fp8 --compute bf16 --mode engine \
  --vary tier.hbm.capacity_bytes=96GiB \
  --vary tier.hbm.read_bytes_per_s=11980.8GB/s \
  --vary peak.bf16=756.9408e12,791.3472e12,825.7536e12 \
  -o experiments/hackathon/ch8_n7_hbm4_lean_sizing.json
python experiments/hackathon/score.py chip experiments/hackathon/ch8_n7_hbm4_lean_sizing.json silicon/n7-hbm4-lean.yaml
python -m pytest -q tests/python/test_silicon_n7_hbm4_lean.py
```

The grid is 22, 23 and 24 arrays of 34.4064 BF16 TFLOP/s (#266's array).
22 arrays take 10.211 ms and miss. 23 take 9.814 ms. The package rates and
idle power are sized for the 23-array die and held for the other two points.

## Package bill for the 471.719 mm² die

Same Chiplet Actuary Eq. 4 chip-last model and parameters as #266.
Top area 1,034.919 mm², interposer 1,138.411 mm², 38.359 gross sites,
interposer yield 50.80%. Interposer, substrate and bumps cost 180.91, or
0.174804 per mm² of top area. Logic costs 126.47 and HBM 1,575.05 before
attachment. Scrap at 0.95^5 x 0.99 is charged to each part. Unrounded total
2,402.09. The [test](../../tests/python/test_silicon_n7_hbm4_lean.py)
rebuilds this bill and replays every grid point with an all-HBM plan, with
zero host and NVMe bytes, as #266's test does.
