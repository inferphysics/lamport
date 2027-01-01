# Addendum 2: the same KV cache in both arms

Written **after** the nine pairs of [PROTOCOL.md](PROTOCOL.md) and the four of
[ADDENDUM.md](ADDENDUM.md) had finished and I had read them, and committed before any run below. It
changes neither the score (`1-dp`) nor the earlier rules.

**Why.** I missed a second difference between the arms. A lower `--max-num-seqs` makes vLLM capture
fewer CUDA graphs and reserve less for activations, and it gives the memory to the KV cache. In the
server logs of all 13 pairs the default has 1,192 blocks (76,288 tokens) and the plan 1,256 (80,384),
5.4% more. So the 1.02-1.04 measured so far is the cap *and* a larger cache.

**Runs.** `equal_kv.py`: `k1-dp` (default first), then `k2-pd` (plan first), with
`--num-gpu-blocks-override 1192` in both arms. Seed 50601, cache on, everything else as in `1-dp`. I
check in the log that both servers report 76,288 tokens.

**Rule.** If both ratios are on the same side of 1 and their geometric mean is further from 1 than the
`3-dd` ratio (0.997), the cap has an effect of its own, in that direction. Otherwise I say the gain
can't be separated from the larger cache. Either way I report the logarithm of this geometric mean as a
share of the logarithm of the four-pair one (1.035).

**Expectation.** Above 1 and below 1.035: part of the gain is the cap, part is the cache.
