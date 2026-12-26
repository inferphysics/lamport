# Six slots, twelve clients

**At the planned load, the official A/B detected no throughput change.**
With six clients serving 96-token prompts, changing vLLM's sequence limit
from 256 to 6 yielded 261.38 → 262.63 output tokens/s. The 1.004815× ratio
has a 95% interval of 0.999647 to 1.010644. Rounding the lower end to 1.00
hides which side of parity it falls on.

**At twice the intended load, token spacing and throughput moved in opposite
directions.** For short prompts the new cap cut mean time per output token
by 17.3% within a response. Median time to first text rose
to 4.10× and output rate fell by 38.1%.
For long prompts the corresponding throughput loss was 25.6%.
These are separate stress tests of the frozen launch. The planner was
never asked to optimize for twelve clients.

[Protocol](https://github.com/Neutize/lamport/blob/ba1485edfe3258f595fd8241654b6acd80c6980e/experiments/m4_pro_prompt_mix/PROTOCOL.md) ·
[Training records](https://github.com/Neutize/lamport/tree/31fab03a41aaa271886905e960880ba3f4353625/experiments/m4_pro_prompt_mix) ·
[Launch freeze](https://github.com/Neutize/lamport/tree/92f6643ec8f792b58f7f1f2d0a9a9f072007053d/experiments/m4_pro_prompt_mix) ·
[Reproduction](REPRODUCE.md) · [Plan](plan.json) · [Official pair](ab.json) · [Reverse pair](reverse.json)

## What changed

One 20-core Apple M4 Pro, 48 GiB unified memory, macOS 27.2.1 (26B131).
Qwen3-1.7B-Base BF16 on vLLM 0.35.0 with vLLM Metal 0.35.0 and MLX
0.32.5. The serving wheel carries a `+cpu` tag. All 21 retained starts reported
MLX GPU execution and the Metal attention kernel. Each launch used one device for weights
and KV. Tensor, pipeline and data parallelism
were all one. See [machine](m4-pro-20.yaml), [scheduler](scheduler.json)
and [server evidence](server.json).

`bench.baseline_launch` generates the default from the [plan launch](plan.vllm.json).
The resolved configurations agree except for `--max-num-seqs`. Both have
2,048 context tokens, 2,048 scheduled tokens per step, chunked prefill,
prefix caching, asynchronous scheduling and a fixed 2 GiB BF16 KV budget.
Both report 18,720 available KV tokens. The largest outstanding set
uses at most 12 × (1,152 + 128) = 15,360 tokens before block rounding.
The 2 GiB budget is a common experimental control. Default here means
the stock baseline under those same controls.

## Official result and order reversal

Both runs use the unchanged `lamport bench ab`, seed 32000, 120 measured
requests per arm after six warm-ups, fresh servers and exactly 128 output
tokens. Only the first default-first pair is scored. In the reverse file,
the CLI's labels follow execution slots. [audit.py](audit.py) independently
reruns `bench.compare` with the actual default first in the argument list.
All ratios divide plan by default. Higher output rate and lower times win.

| Run | Metric | Default | Plan | Ratio | 95% interval | Stock verdict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Primary | Output tok/s | 261.376 | 262.635 | 1.004815 | [0.999647, 1.010644] | no significant difference |
| Primary | TTFT p50, ms | 319.720 | 319.519 | 0.999371 | [0.995254, 1.001406] | no significant difference |
| Primary | Mean TPOT, ms | 20.589 | 20.460 | 0.993728 | [0.989875, 0.997677] | better |
| Primary | TTFT p99, ms | 383.885 | 399.692 | 1.041176 | [0.981244, 1.103524] | no significant difference |
| Reversal | Output tok/s | 260.334 | 262.394 | 1.007912 | [1.003577, 1.012513] | better |
| Reversal | TTFT p50, ms | 342.519 | 337.798 | 0.986217 | [0.978893, 0.999079] | better |
| Reversal | Mean TPOT, ms | 20.498 | 20.365 | 0.993513 | [0.989287, 0.997896] | better |
| Reversal | TTFT p99, ms | 417.192 | 373.392 | 0.895013 | [0.872295, 0.945613] | better |

The stock bootstrap uses ten equal time windows for throughput and
individual requests for latency. It resamples the two arms separately
2,000 times. It cannot measure variation across freshly started servers.
The small reverse-order advantage is a check of one different start order.

## Independent restart pairs

![Plan divided by default for every matched restart, split by launch order](pairs.svg)

Each row below combines seven complete pairs of fresh servers. Every server ran
all four conditions, in the same order and with the same prompt seeds as
its partner. Each condition had 72 timed requests and one untimed request per
client. The original balanced design lost its last default-first pair. Three pairs
started with default and four with plan. These results describe completed
pairs only and may underrepresent problems under the heaviest load.
The three absolute columns average the seven within-launch statistics
(default → plan). The changes use the geometric mean of paired ratios,
so they need not equal the ratio of those averages.

| Clients × input tokens | Output tok/s | TTFT p50, ms | Mean TPOT, ms | Rate | TTFT | TPOT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 6 × 96 | 254.68 → 252.28 | 399.5 → 406.2 | 20.60 → 20.75 | -1.0% | +2.0% | +0.7% |
| B · 6 × 1,152 | 108.44 → 106.57 | 2002.8 → 2048.9 | 40.07 → 40.55 | -1.7% | +2.4% | +1.2% |
| C · 12 × 96 | 377.75 → 233.65 | 821.6 → 3364.0 | 25.59 → 21.15 | -38.1% | +309.6% | -17.3% |
| D · 12 × 1,152 | 131.63 → 97.96 | 2671.3 → 8607.2 | 66.82 → 45.44 | -25.6% | +221.8% | -32.1% |

TTFT measures request start to the first nonempty text chunk. TPOT divides the
remaining client duration by 127. Throughput uses the whole wall interval,
including admission waits. The same client immediately submits new work
when a slot frees up. The different measurements describe different parts
of a request.

The planned interaction in output ratios, `(D/B)/(C/A)`, was
**1.2110×** with paired interval **[1.1748, 1.2448]**.
The relative effect of doubling the client count on the capped arm was
less severe with long prompts. This does not imply that long prompts
reduced the absolute wait. Two 1,152-token prompts already exceed the
2,048-token step budget. We measured queue duration. The per-step
scheduler decisions remain unobserved.

<details>
<summary>Every ratio, interval, paired range and launch-order split</summary>

Resample seven whole pairs with replacement 20,000 times using seed 32.
Keep the same indices across metrics and conditions. The interval uses the
2.5th and 97.5th percentiles. The last two columns split by which arm ran
first. These are descriptive intervals on one host. Startup order, other
processes and thermal conditions can influence the timings.

| Workload | Metric | Geomean | 95% interval | Min to max | Default first | Plan first |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | Output tok/s | 0.9904 | [0.9585, 1.0180] | [0.9138, 1.0427] | 0.9880 | 0.9921 |
| A | TTFT p50 | 1.0195 | [0.9454, 1.1326] | [0.8939, 1.3622] | 1.0567 | 0.9925 |
| A | Mean TPOT | 1.0069 | [0.9879, 1.0280] | [0.9713, 1.0555] | 1.0050 | 1.0084 |
| B | Output tok/s | 0.9829 | [0.9395, 1.0130] | [0.8652, 1.0285] | 0.9581 | 1.0020 |
| B | TTFT p50 | 1.0245 | [0.9780, 1.1063] | [0.9559, 1.2770] | 1.0673 | 0.9935 |
| B | Mean TPOT | 1.0120 | [0.9916, 1.0427] | [0.9813, 1.0999] | 1.0298 | 0.9988 |
| C | Output tok/s | 0.6186 | [0.6089, 0.6280] | [0.5967, 0.6380] | 0.6289 | 0.6111 |
| C | TTFT p50 | 4.0964 | [3.9972, 4.2068] | [3.8843, 4.3415] | 3.9635 | 4.1990 |
| C | Mean TPOT | 0.8266 | [0.8136, 0.8385] | [0.7959, 0.8456] | 0.8147 | 0.8357 |
| D | Output tok/s | 0.7435 | [0.7219, 0.7644] | [0.6944, 0.7666] | 0.7406 | 0.7457 |
| D | TTFT p50 | 3.2182 | [3.1188, 3.3390] | [3.0896, 3.5212] | 3.2097 | 3.2245 |
| D | Mean TPOT | 0.6795 | [0.6633, 0.6970] | [0.6617, 0.7207] | 0.6806 | 0.6786 |
| All | Rate interaction | 1.2110 | [1.1748, 1.2448] | [1.1301, 1.2632] | 1.2146 | 1.2083 |

</details>

## Where the wait appears

Server timer deltas divided by request counts, averaged over restarts,
in milliseconds per request (default → plan). These include warm-ups.
They should not be added to client medians.

| Workload | Queue | Prefill | Decode |
| --- | ---: | ---: | ---: |
| A | 0.01 → 0.01 | 336.44 → 342.99 | 2617.74 → 2633.45 |
| B | 62.56 → 63.06 | 1396.34 → 1434.48 | 5024.91 → 5086.28 |
| C | 0.02 → 2578.87 | 728.67 → 345.31 | 3254.90 → 2685.14 |
| D | 342.30 → 6196.90 | 1986.26 → 1434.55 | 8489.33 → 5698.55 |

The auxiliary launches counted 0 preemptions
and 0 prefix-cache hits. Training counted
0 and 0 respectively. Those counters were
not collected for the four stock CLI launches. In the retained training,
primary, reversal and replication runs, 4,932 timed requests and
612 warm-ups were issued. Every retained measured output reached its
target length. The [log reduction](server.py) also checks 5,544
HTTP 200 statuses, model loading, resolved non-default flags and cache size.

**Missing pair.** The planned eighth pair (zero-based index 7, order
BCAD, default first) failed three times. Each attempt reached D, where
the stock client flagged one error among 72 timed requests. Each server
logged 324 HTTP 200 responses including warm-up. Two full restarts with
unchanged settings, order and seeds produced the same failure count. We
then stopped short of the target of eight complete pairs. No new seed
was substituted. None of the three partial pairs contributes to the
estimates, counts or intervals. [All failure summaries](retry.json).

### Why a successful HTTP response can still be untimed

On the third failure we recorded the error index after the stock client
returned. Timed request 59 (index 58, seed 4031) reported 128 generated
tokens but *no text*. The client starts its first-token clock only on a
nonempty text chunk. Neither latency metric is defined in that case.
We have no per-request detail from the first two failures.

Two post-hoc [single-request probes](stream_probe.py) replayed that prompt
on fresh default servers, outside the paired analysis. Both reproduced the
stock error. With the same streaming body the server sent HTTP 200, usage
128 and the final DONE marker with no text. Asking for token IDs showed
one non-special ID repeated 128 times, including with special-token
filtering turned off. See the [first probe](stream-probe.json) and
[decoder replay](decode-probe.json).

[Decoding the returned IDs](decode_probe.py) together with tokenizers
0.23.3 produced 512 Unicode replacement characters (U+FFFD). Incremental
decoding emitted zero characters with either the original prompt or empty
context. This reproduces the absence of text without concurrent traffic.
It does not establish the precise decoder path taken by the original
server. Counting HTTP status or generated tokens alone would miss this
failure. No diagnostic data enters the scored file, intervals or fit.

## Prediction and limits

[Calibration](FIT.md) used three independent launches at two, four and
eight clients on six shapes per launch. A single bandwidth fit used all
18 mean TPOTs and no comparison data. The private fitter copy recognized
LPDDR via [#285](https://github.com/inferphysics/lamport/pull/285).
Planner, benchmark and scorer used the unmodified base. Leaving out one
launch at a time, median absolute error rose from 14.96% to 17.23%.
The [estimated bandwidth](fit.json) of 243.55 GB/s did not improve that
check. The frozen plan kept the fit. On this GPU calibration changed
the prediction while leaving the split and the launch unchanged.

At six clients and mean context 160 the planner predicted 15.251 ms per
token (-25.5% vs observed) and 393.42 tok/s (+49.8% vs observed).
The primary plan measured 20.460 ms and 262.63 tok/s. The steady decode
model does not capture a whole finite run with prefills, admission,
request drain and client overhead. In particular, a faster observed
decode gap alone is a poor way to choose an admission limit. Check
arrival pressure, first-token latency and sustained throughput together.

This is one checkpoint, one physical host, one backend and one fixed KV
budget. The twelve-client observations test load mismatch. They cannot
predict the effect of replanning at twelve clients, other architectures,
parallel layouts or traffic with different arrival patterns.

OpenAI Codex designed, executed and analysed this experiment as an
authorized agent for Neutize.
