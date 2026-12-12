# Hackathon leaderboard

Scores come from `python experiments/hackathon/score.py`, re-run by a maintainer on each merged pull request. Challenges 3 and 4 are re-scored after the end date on published runs that nobody saw during the hackathon. Rules, challenges and the ₹5,00,000 prize pool: [HACKATHON.md](../../HACKATHON.md). The hackathon runs from 13 December 2026 to 10 January 2027.

## Baselines (main at 6864c14)

| # | Challenge | Baseline | Direction |
|---|---|---|---|
| 1 | Measure it for real | none measured yet | any honest result counts |
| 2 | Calibrate your GPU | H100 public calibration on NVIDIA NIM: 9.2% (uncalibrated 35.9%) | lower |
| 3 | TTFT under load | 29.0% (throughput guard 13.8%) | lower |
| 4 | Model transfer, B200 and AMD | 29.4% (held-out-run guard 16.4%) | lower |
| 5 | New hardware | MI355X file: 75% of figures not assumed | higher, plus a trust check |
| 6 | New models | parameter count exact | pass |
| 7 | Grow the corpus | no SGLang calibration yet | ship one, with its held-out error |
| 8 | Cheapest chip | 11,889 with 13 assumed figures (illustrative file, fractile-like grid) | fewest assumed figures, then lowest cost |
| 9 | Planner speed | `cargo bench -p lamport-core` on CI | lower, results unchanged |

## Entries

| Challenge | Who | Score | Notes | PR |
|---|---|---|---|---|

## Good first issues

Smaller tasks for a first pull request, each labelled `good first issue`:

- Machine files for 8× L40S and 8× H100 PCIe hosts, built from the shipped datasheet figures the way the H200 and B200 files were.
- `lamport calibrate public --list`: list the shipped public calibrations with their measured accuracy, read from `calibrations/public/index.json`.
- A worked guide: plan Qwen3-30B-A3B on 2× H100 with `--calibration public`, then check it with `lamport bench ab`.
- A JSON output option for `lamport calibrate public`, so the fit can be scripted.
- NVIDIA's NIM page has A100 rows. Add them as an external check for an `a100x8-nvlink` calibration, once one exists.
