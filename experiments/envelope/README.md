# Physics envelope audit (issue #359)

A vendor's tokens/s per user doesn't state its precision, speculation or mapping. Before fitting a machine to such a figure, `audit.py` asks which of Lamport's assumptions blocks reaching it.
1. It evaluates the batch-1 plan as the machine file stands.
2. It moves each assumption to its physical best on its own.
3. It moves all of them at once.

A claim that no scenario reaches points at a missing cost term, not at a parameter to fit.

```sh
uv run --no-sync python experiments/envelope/audit.py            # every claim in claims.yaml
uv run --no-sync python experiments/envelope/audit.py sn40l-deepseek-r1
```

The scenarios work through `calib-v1` overrides, so they never edit the machine file:

| Scenario | What it changes |
|---|---|
| host | No per-step or per-layer host overhead |
| links | No hop latency, and 4x each level's link bandwidth |
| compute | Compute efficiency 1.0 |
| fp8 | FP8 weights and KV |
| mtp | One MTP draft token per step at 0.8 acceptance (models with MTP layers) |
| envelope | Host, links and compute together, at BF16 |

## Results (26 December 2026, `results.json`)

**SambaNova DeepSeek-R1, one SN40L-16** ([press release](https://www.businesswire.com/news/home/20250213759244/en/SambaNova-Launches-the-Fastest-DeepSeek-R1-671B-with-the-Highest-Efficiency): 198 tok/s per user, 5.05 ms/token; precision, speculation and batch not stated; Artificial Analysis measured over 195):

| Scenario | ms/token | tok/s per user | Reaches 198? |
|---|---|---|---|
| Machine file as published | 5.575 | 179 | 10.4% short |
| host | 5.070 | 197 | 0.4% short |
| links | 4.928 | 203 | yes |
| compute | 5.575 | 179 | no: the step is memory-bound |
| fp8 | 2.658 | 376 | yes |
| mtp | 5.866 | 171 | no: slower |
| envelope (BF16) | 4.423 | 226 | yes |

**The gap is a parameter, not a missing term.** Three single assumptions reach the claim. Two of them are marked `assumed` in [sn40l-16.yaml](../../machines/sn40l-16.yaml): the socket-to-socket link (25 GB/s, unpublished) and the host overhead per step. At BF16 the model's 1.34 TB of weights exceed the 16 sockets' 1.02 TB of HBM, so 0.9 GB per step comes from DDR. FP8 removes that spill and nearly halves the time.

**Speculation doesn't help at batch 1 in this model.** It makes the step slower, because the draft and the verified token route to different experts. Verifying them reads close to twice the expert weights.

**Read the direction too.** Uncalibrated, the model is optimistic on every GPU check in [accuracy.md](../../docs/accuracy.md), 20–36% fast at batch 1. A vendor figure that beats the uncalibrated BF16 physics is therefore a strong sign that the deployment differs from the machine file's BF16-only assumption, through precision or link speed. It is not a sign that the model understates the chip.

**Control: NVIDIA NIM, Llama-3.1-70B BF16 TP8 on 8x H100, concurrency 1** ([NIM benchmarks](https://docs.nvidia.com/nim/benchmarking/llm/1.0.0/performance.html): 10.25 ms/token):

| Scenario | ms/token | Reaches 10.25? |
|---|---|---|
| Machine file as published | 6.445 | yes (optimistic, as uncalibrated GPU models are) |
| Publicly calibrated (vLLM fit) | 11.886 | 16.0% short |
| envelope | 5.181 | yes |

The audit doesn't call this measured point unreachable. The calibrated model is 16% pessimistic against NIM, consistent with the H100 NIM check in accuracy.md: the calibration is fitted to vLLM, and NIM runs its own engine.

## Not covered

The SN40L paper's speculative Llama-3.1-70B and 405B rows (arXiv 2405.07518) need a separate draft model, which isn't in `claims.yaml` yet. Add one with `--draft-model` and its stated acceptance, and the same scenarios apply.
