# Challenge 8: the #276 CoWoS-R HBM4 design with the HBM4 stacks run at 10.1 Gb/s per pin

This entry is the design of #276 (lyjlcbhtq): one 7 nm logic die with 23 BF16 arrays, four 8-high
24 GiB HBM4 stacks, a fan-out organic RDL interposer. The design, its package model, and the
interface-area figure and die method used here are #276's work, and its notes are in
`hbm4_cowos_r.md` in that pull request. This file differs from #276's current file in one thing,
the HBM4 operating point.

## History

This entry was first filed on the HBM4 price. Silicon Analysts prints two factory-gate estimates
for the same HBM4 stack (36 GB, 12-high), on two pages that are both dated November 2026:

| page | text | per GiB |
|---|---|---|
| [cost guide](https://siliconanalysts.com/guide/semiconductor-costs), FAQ | "approximately $500 per 36GB 12-high stack" | 13.8889 |
| [HBM pricing](https://siliconanalysts.com/data/hbm-pricing) | "~$550 per 36GB stack (12-hi)", "$15.28/GB" | 15.2778 |

The maintainer chose the cost guide's USD 500 on #290 (USD 13.89/GiB after rounding up), and #276
has since adopted the same price. #276 also lowered the HBM4 rate from 11.7 to 10.3 Gb/s per pin
and moved the interface area to Das Sharma et al.'s 10.0 mm2 per TB/s (20 mm2 bump map per 2 TB/s
stack at the JEDEC 8 GT/s standard speed). This file takes both of those from #276.

The cost guide's memory table also lists HBM4 at $500 against a 48 GB stack. That is a different
capacity from the FAQ's 36 GB 12-high stack, and that row is not used.

## What differs from #276

Only the per-pin rate: 10.1 Gb/s where #276 runs 10.3 Gb/s. Four 2048-bit stacks at 10.1 Gb/s
read 4 x 2048 x 10.1e9 / 8 = 10.3424 TB/s. On a 0.1 Gb/s grid this is the lowest rate at which the
23-array design still meets the 10 ms target; 10.0 Gb/s (10.24 TB/s) gives 10.011 ms and misses.

| figure | #276 | this file |
|---|---|---|
| HBM4 rate per pin | 10.3 Gb/s | 10.1 Gb/s |
| HBM4 read rate, four stacks | 10.5472 TB/s | 10.3424 TB/s |
| interface area per stack at 10.0 mm2/(TB/s) | 26.368 mm2 | 25.856 mm2 |
| logic die | 430.905 mm2 | 428.857 mm2 = 73.12 + 252.313 + 103.424 |
| `packaging.per_device` | 220.58 | 220.52 = 0.113418 x 563.2 + 0.117466 x 1,333.44, rounded up |
| `packaging.per_mm2` | 0.1436 | 0.1434 |
| `power.static_w` | 59.25 | 58.97 |
| TPOT | 9.814 ms, compute-bound | 9.924 ms, bound by the HBM read rate |
| cost | 1,726.13 | 1,724.91 |

The package rates and the idle power are recomputed for the smaller die with #276's formulas and
rounding (rebuilt in the test file). The trade is plain: this file gives up 0.11 ms of TPOT, and
the margin to the 10 ms target falls from 1.9% to 0.8%, for USD 1.22 of die and package.

## Scorer output

```text
cost 1,725 USD at TPOT 9.92 ms; 0 of 15 silicon figures assumed; 1 published as a range, taken at the midpoint
```

The range in that line is the 7 nm wafer price, as in #276; the HBM4 price is a single published
figure.
