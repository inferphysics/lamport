# Sixteen clients, fifteen or sixteen streams

**On 5,760-token prompts at the KV capacity boundary, median time to first token
fell (`×0.73`), with no end-to-end gain.** On one RTX 3090 with Qwen3-4B, the
[primary pair](ab.json) cut median TTFT from 2.556 s to 1.866 s, while mean
arrival-to-completion time stayed unchanged (16.723 s vs 16.718 s) and output
throughput was inconclusive: 55.650 output tokens/s by default and 56.091 with
Lamport's launch (official ratio 1.008, 95% interval 0.722–1.377; 5,120 counted
tokens in 92.004 and 91.279 seconds respectively). At 512-token prompts, TTFT
p50 ratios were 1.00 and 0.95 with no significant difference; at an equal KV
budget and on the default-vs-default restart control, TTFT p50 ratios were 1.00.
TTFT was not a pre-stated outcome in [PROTOCOL.md](PROTOCOL.md); the protocol
pre-registered throughput and capacity checks only.

The only change in the engine arguments was `--max-num-seqs 16`. With 16
closed-loop clients, a seventeenth request was already impossible. The two
engines nevertheless reported different memory budgets. A separate check
found an extra simultaneous stream. **That observation passes the corrected
monitor rule only.** The original rule rejects six launch records across
five pairs, including both confirmations. Neither rule supports a throughput
claim.

## Where the time went

| Primary client measurement | Default | Plan |
|---|---:|---:|
| Median time to first token | 2.556 s | 1.866 s |
| 99th percentile time to first token | 3.471 s | 2.308 s |
| Mean time per output token after the first | 223.591 ms | 235.214 ms |
| Mean arrival to first token | 2.636 s | 1.899 s |
| Mean first token to last | 14.086 s | 14.819 s |
| Mean arrival to completion | 16.723 s | 16.718 s |

For the same 80 requests in each arm, the 737 ms mean saving before the
first token was almost entirely spent after it, leaving arrival-to-completion
time unchanged. Like the server queue diagnostic below, TTFT was not a
pre-stated outcome in [PROTOCOL.md](PROTOCOL.md). The scorer calls the median
first-token time better and the mean time per subsequent token inconclusive.
The last three rows use means so the first two durations add to the third
before rounding. See [CPU replay](REPRODUCE.md#cpu-replay).

The server provides a second view. For completions 17–80 in the primary
pair, mean queue time fell from 761 ms to 24 µs. Prefill went from 1.519
to 1.555 s and decode from 15.351 to 16.186 s. Queue time was also shorter
and decode longer in each of the other five long-prompt comparisons at
native capacity. I added this diagnostic after seeing the first three
pairs and fixed the boundaries before the fourth. Its server completion
order can differ from the client indices. The counters cannot link the
two populations request by request.

## What fits

The [four pilot launches](pilot.tsv) reported 1,400 blocks by default and
1,472 with the plan, 64 tokens per block. Graph capture was 0.54 and 0.10
GiB respectively. I selected the input from those capacities before the
timed comparisons, using the [pilot rule](PROTOCOL.md#capacity-first).
The vLLM [block pool](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/block_pool.py#L912-L923)
excludes a null block from usable capacity. A 5,760-token prompt needs 90
blocks. A further 64 output tokens bring that to 91. Assume distinct,
resident sequences with no shared prefix.

The pilot subtracted 16 from the **raw** block count. At 16 × 91 blocks,
the plan leaves 16 raw blocks, of which 15 are usable. Requiring 16
*usable* blocks in reserve would have selected 90 blocks per sequence
and 5,696 input tokens. All measurements keep the original rule. The
common override is also a raw count of 1,384. Its 1,383 usable blocks
leave 18 free after 15 full sequences. The table uses usable counts
throughout.

| Native or controlled budget | Usable blocks | Free after 15 × 91 | Peak occupied blocks | Peak running / streaming |
|---|---:|---:|---:|---:|
| Default | 1,399 | 34 | 1,365 | 15 / 15 |
| Plan | 1,471 | 106 | 1,456 | 16 / 16 |
| Equal budget, both arms | 1,383 | 18 | 1,365 | 15 / 15 |

Only the middle row can fit another full prompt at that point.
In this vLLM release, [the scheduling default](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/config/scheduler.py#L202)
reaches [the allocation call](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/sched/scheduler.py#L1511)
and [checks enough room for the input](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/v1/core/kv_cache_manager.py#L552-L570)
even when the next chunk is small. The 91-block calculation bounds full
residency. It does not assume the scheduler allocates the output in advance.

For this [model](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json),
two BF16 tensors × 2 bytes × 36 layers × 8 KV heads × 128 elements give
147,456 bytes per token. The 72 extra blocks correspond to 648 MiB of
logical payload. That is larger than the reported change in graph size.
[Memory accounting](kv_account.py) checks the logged budget, rounding and
block override separately. The logs cannot assign the entire difference
to graph capture or measure the exact time of each allocation.

## Every comparison

D means the engine default. P means the plan. Order gives the actual start
order. Each metric pair always shows D then P, even on PD runs (for DD, the
first and second default). Ratios are the second arm divided by the first.
Throughput is output tokens/s and TTFT p50 is in seconds. The last column
identifies arms rejected by the original memory check.

| Seed | Test | Order | Rate D | Rate P/D2 | Rate ratio [95% CI] | TTFT p50 D (s) | TTFT p50 P/D2 (s) | TTFT ratio | Original reject |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| [320301](ab.json) | Primary | DP | 55.650 | 56.091 | 1.008 [0.722, 1.377] | 2.556 | 1.866 | 0.730 | — |
| [320302](pairs/320302.json) | Repeat | PD | 55.554 | 56.282 | 1.013 [0.726, 1.383] | 2.559 | 1.857 | 0.726 | Both |
| [320303](pairs/320303.json) | Repeat | PD | 55.554 | 56.267 | 1.013 [0.727, 1.382] | 2.556 | 1.860 | 0.728 | P |
| [320304](pairs/320304.json) | Repeat | DP | 55.728 | 56.098 | 1.007 [0.722, 1.374] | 2.550 | 1.863 | 0.731 | — |
| [320305](pairs/320305.json) | Restart | DD | 55.580 | 55.430 | 0.997 [0.712, 1.362] | 2.560 | 2.563 | 1.001 | — |
| [320311](pairs/320311.json) | 512 input | DP | 486.709 | 486.499 | 1.000 [0.696, 1.394] | 0.641 | 0.639 | 0.998 | — |
| [320312](pairs/320312.json) | 512 input | PD | 486.104 | 482.522 | 0.993 [0.697, 1.382] | 0.627 | 0.594 | 0.948 | — |
| [320321](pairs/320321.json) | Equal budget | DP | 55.542 | 55.358 | 0.997 [0.712, 1.361] | 2.559 | 2.569 | 1.004 | D |
| [320322](pairs/320322.json) | Equal budget | PD | 55.590 | 55.644 | 1.001 [0.713, 1.369] | 2.550 | 2.557 | 1.003 | — |
| [320401](pairs/320401.json) | Confirmation | PD | 55.416 | 56.258 | 1.015 [0.729, 1.386] | 2.565 | 1.861 | 0.725 | D |
| [320402](pairs/320402.json) | Confirmation | DP | 55.613 | 56.011 | 1.007 [0.722, 1.375] | 2.559 | 1.866 | 0.729 | D |

The first four ratios have a geometric mean of 1.0101, with 1.0073 in DP
order and 1.0130 in PD order. Both confirmations point the same way. The
[scorer](../../python/lamport/bench.py) resamples ten windows within each
launch, spreading generated tokens evenly over each decode. It uses 2,000
draws. All eleven throughput intervals include one. Related windows and
requests share a server. These intervals do not quantify variation between
starts. One DD pair is a limited check.

On all six long-prompt comparisons at native capacity, D showed 15 and P
showed 16 both in sampled server concurrency and in overlapping counted
streams after first token. P spent 3.019–3.094 seconds at 16 in each run.
Both defaults peaked at 15 in DD. Both arms reached 16 with short prompts
and 15 at the equal budget. This is consistent with the capacity boundary.
No sampled prefix hits or preemptions were reported. Sampled peaks are
lower bounds. The last poll sometimes preceded the last completions.

## What failed

The original monitor treated a memory gauge just after the client returned
as if it represented the whole preceding CPU interval. The
[correction after two pairs](PROTOCOL.md#correction-after-the-first-two-pairs)
retains both verdicts. For example, the default arm of the
[final confirmation](observations/320402-device.tsv) recorded 21,727 MiB
at its last in-call poll and 0 MiB at a reading 354 ms beyond return. I kept
the run and the rejection. The last two pairs were reserved until the
analysis was fixed. The corrected overlap check is descriptive.

The secondary queue calculation requires two agreeing samples at both
boundaries. The default arm of [320322](observations/320322-phases.tsv)
has only one at 16 completions. Its phase means are unavailable. No
interpolation or replacement run was used.

The [attempt ledger](attempts.tsv) includes all 72 measurement-runner
attempts. Of those, 27 started no arm, 34 were interrupted after at least
one arm started and 11 completed. Checks for an available slot before the
runner started are outside this count. No partial pair contributed
requests. [Reproduction and evidence layout](REPRODUCE.md) give the
commands, limitations and environment.

AutoclickerI is responsible for this Challenge 1 submission. OpenAI Codex
conducted the experiments and prepared the code and report. DeepSeek
assisted with design and review, and Gemini assisted with the provenance-check
and report updates.
