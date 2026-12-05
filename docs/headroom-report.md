# Headroom report

Status: **in progress** (Phase 1 due 2026-12-26). Spec: `headroom-test.md`. Reproduce with `uv run python experiments/headroom/checks.py`.

All numbers are predictions of the uncalibrated NumPy reference model (`cost-model.md` §14 lists its defaults). Nothing here was tuned to make a check pass.

## Trust checks (§3)

### A. SN40L, 16 chips, Llama-3.1-8B decode
Reference: ~1,100 tok/s per user. This is SambaNova's Hot Chips 2024 measurement; DFModel models 1,188. Batch 1 is assumed (not stated). The band is ±15%.

| Calibration | Best split | tok/s | Error | Pass |
|---|---|---|---|---|
| Default (host 0.5 ms per step) | TP 16 | 884 | −20% | no |
| No host overhead | TP 16 | 1,597 | +45% | no |

- The result is bracketed by the host overhead per step, which is unknown for SN40L. About 0.25 ms per step would match.
- Fitting it from this same figure would make the check circular, so A stays **"consistency only"** until the vendor calibration kit (`machine-file.md` §5) supplies a measured host overhead.
- The chip-to-chip link (25 GB/s, 150 ns) is a DFModel modelling input and adds 0.32 ms of TP all-reduce per token. It is the second-largest unknown.

### B. Corsair, Llama-3-70B, ~2 ms/token
The claim doesn't state the card count, so it **can't be checked as specified**. The model's best split per card count (MXINT4 weights, FP8 KV, weights filled fastest-first):

| Cards | Split | TPOT | Bottleneck |
|---|---|---|---|
| 1 | TP 8 | 89 ms | LPDDR |
| 2 | TP 16 | 47 ms | LPDDR |
| 4 | TP 32 | 28 ms | LPDDR + 7 ms of all-reduce |
| 16 | TP 32 × PP 4 | 15 ms | LPDDR (25% of weights outside SRAM) |
| 32 | TP 8 × PP 32 | 2.6 ms | LPDDR (1%) |
| 64 (one rack) | TP 8 × PP 64 | 1.3 ms | compute |

- The 2 ms figure needs all weights in SRAM: about 32–64 cards.
- At 64 cards the model is 37% faster than the claim. This is consistent with a vendor figure measured at batch > 1, or with per-layer overheads above the 5 µs default. It is marked **"uncalibrated"**.
- Cards beyond 4 use experiment-only scale-out levels: 8 cards per PCIe switch (650 ns); racks through 400 Gb/s NICs (2 µs), with the NIC bandwidth assumed.
- Placement here is the uniform fill-fastest-first baseline (every layer gets the same tier fractions). Whole-layer placement from the planner will change the 8–32-card rows.

### C, C-MoE. GPU
Phase 2.

### D. Search
Week 2 (with the placement solver and split search).

### E. Machine files
**Pass.** All 9 files reproduce their vendor totals and pass validation. Every file has at least one `assumed` figure, and reports show this as the weakest source.
