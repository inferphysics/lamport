# Does counting prompt reading pick the faster split?

`lamport plan` ranks splits by one decode step, which leaves out the time a server spends reading prompts. `--rank-by serving` adds it ([cost model §12](../../docs/design/cost-model.md#12-accuracy-and-ties)). This replays both rankings on every shipped study I found that measured two or more splits of the same GPUs.

```sh
python experiments/rank_by_serving/check.py   # no GPU, about a second
```

## Result

| Cases | Ranking | Fastest split picked, or within 3% | Slower | Pick not measured | Worst loss |
|---|---|---|---|---|---|
| 2x L40S, uncalibrated | one decode step | 3 of 8 | 5 | 0 | 45.7% |
| 2x L40S, uncalibrated | **serving** | **7 of 8** | 1 | 0 | 4.9% |
| 2x L40S, calibrated | one decode step | 3 of 8 | 5 | 0 | 45.7% |
| 2x L40S, calibrated | **serving** | **6 of 8** | 2 | 0 | 12.5% |
| Other studies, uncalibrated | one decode step | 6 of 8 | 1 | 1 | 12.1% |
| Other studies, uncalibrated | **serving** | **6 of 8** | 1 | 1 | 12.1% |
| Other studies, calibrated | one decode step | 5 of 6 | 1 | 0 | 7.1% |
| Other studies, calibrated | **serving** | **5 of 6** | 0 | 1 | 0.0% |

"Loss" is output tokens/s below the fastest measured split, over the picks that were measured. In the three L40S misses the faster split is listed as a tie.

**What this supports.** The option fixes most of the wrong picks on the two L40S. On the other studies it is no better and no worse: most of their picks were already right.

## How independent the evidence is

- **2x L40S** ([`two_gpu_split`](../two_gpu_split/README.md)) is where the rule was proposed. It was written down before that study ran, after a pilot had shown two of the eight points.
- **2x Tesla T4** ([`t4x2_ab`](../t4x2_ab/README.md), by Swastidp) and **4x H100** ([`hardware`](../hardware/README.md)) were not used to build it.
- **4x RTX 4090** ([`rtx4090x4_ab`](../rtx4090x4_ab/README.md), by Miniswarm) **changed the rule, so it is no longer a test of it.** My first version treated the data-parallel ranks of an MoE model as independent servers and picked `dp=4` for gpt-oss-20b, which nobody measured. vLLM aligns those ranks' forward passes, so each waits for every rank's prompts. I corrected that from vLLM's documentation, then ran the check again.

## Limits

- **Llama-3.1-8B on four H100, calibrated:** it picks `tp=2 dp=2`, which was not measured, 0.4% ahead of `tp=4`. They are listed as a tie. Of the splits measured, `tp=4` was fastest, and one decode step picks it.
- **gpt-oss-20b at 32 users:** both rankings pick `tp=2 dp=2`, which measured 12% slower than `tp=4` (not significant in that study).
- It ranks by throughput. In the RTX 4090 study the picked split's median time to first token was more than twice as long ([#225](https://github.com/inferphysics/lamport/issues/225), [#245](https://github.com/inferphysics/lamport/issues/245)).
- On two T4 it gets the direction right and the size too large: it predicts 1.45x to 1.54x for two replicas uncalibrated, where 1.08x to 1.23x was measured.
- **Large MoE models with many ranks are untested.** Prompts of ranks that share a step are charged one by one, which is an upper bound that grows with `dp`, so the option leans against many ranks. For DeepSeek-V3 on 72 GB200 GPUs it moves the pick from `dp=36` to `dp=3`, and I have no measurement to say which is faster.
- **Planning can take longer.** The wider search places more splits. The slowest case I timed (Llama-3.1-70B on 16 SN40L, `--mode engine --groups 1,2,4`) took 39 s instead of 12 s on an Apple M6. The GPU cases here take well under a second.
- Pipeline splits are priced with one batch in flight unless `--groups` says otherwise.
