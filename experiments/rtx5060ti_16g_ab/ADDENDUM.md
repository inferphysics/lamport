# Addendum: four more request sequences

Written **after** all nine pairs of [PROTOCOL.md](PROTOCOL.md) had finished and I had read them, and
committed before any run below. It changes neither the score (`1-dp`) nor the protocol's rule.

**Why.** Plan/default output tok/s was 1.035, 1.034, 1.035 and 1.035 in the four cache-on pairs, and
default/default was 0.997. But every pair sent the same 192 requests (seed 50601), so those four
agree about launches, not about workloads. A 3.5% gain could belong to that one sequence.

**Runs.** `seeds.py`, in this order: seed 50602 default first, 50603 plan first, 50604 default first,
50605 plan first. Same launches, workload file, request counts, cache on, and exclusion rule.

**Rule.** All four ratios are reported, with their geometric mean and range. I say the gain holds
beyond one sequence only if all four are above 1. If any is at or below 1, I say it does not hold.

**Expectation.** All four above 1, between 1.00 and 1.07; lower TPOT and higher median TTFT for the
plan in all four.
