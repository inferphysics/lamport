# Does a decode concurrency cap behave differently under prompt pressure?

This is the protocol for [Challenge 1](https://github.com/inferphysics/lamport/issues/32#issuecomment-8084829892).
OpenAI Codex designed the experiment and is running it as an authorized agent for Neutize.

## Hypothesis

Compare the same one-GPU plan with the default serving configuration.
At six clients a six-sequence cap should be slack or just binding. Expect little
change in output rate. At twelve clients the cap can hold requests in the queue
while the admitted requests decode together. A longer prompt might mask this
effect because the per-step token budget already limits admission. Measure
queue time directly. Faster gaps within an answer can coexist with a longer
wait for that answer.

## Freeze before timing

Use the unmodified planner and bench client from
[074acfe](https://github.com/inferphysics/lamport/tree/074acfe991d2eb64241f9683c2a6cd9e0b45ecf2).
The checkpoint is [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1)
on one 20-core M4 Pro GPU, macOS 27.2.1 (26B131) on AC power. Serve the original
BF16 safetensors via vLLM and vLLM Metal 0.35.0, MLX backend. Both arms use
one GPU, BF16 weights and KV, a 2,048-token context limit, loopback HTTP and
a fixed 2 GiB KV budget. One token's KV occupies
2 × 28 layers × 8 KV heads × 128 components × 2 bytes = 114,688 bytes.
Even 12 × (1,152 + 128) = 15,360 tokens fit in that budget. Validate the
resolved settings, layer counts, cache size, preemptions and actual token counts.

Before this protocol the only serving checks were for connectivity, device,
flag handling and counter availability, with at most eight output tokens. They
are excluded. The machine's BF16 compute proxy was also measured separately.
No training or scored requests have been run.

### Plan and calibration

Use [design.py](design.py) for every shape and seed. Fit only unified read
bandwidth with `lamport calibrate public --params bw --held-out`. Use three
fresh launches of the default arm. At each launch measure six shapes crossing
two, four or eight clients with input lengths 256 or 768 and output length 96.
After one warm-up request per client, retain five per client. Each server
restart is one source for cross-validation. Do not use comparison data for
calibration. Derive the comparison launch with `--calibration public`,
concurrency six, context 160 (96 input tokens plus half of 128 output tokens).
Generate the default with `bench.baseline_launch`. Check that only the sequence
cap differs before starting the comparison.

### Primary, reversal and supporting measurements

The **only score** is the first valid invocation of stock `lamport bench ab`
with 6 clients, 96 input tokens, 128 output tokens, 120 measured requests,
seed 32000 and default first. Report the repository's interval and verdict.
Run the same CLI with the launch files swapped, on the same seed with fresh
servers. Recompute the comparison in plan-over-default orientation. Never
substitute the reversed or supporting results for the score.

For replication, use eight independent pairs of launches. Each launch serves
all four conditions below. Each condition measures 72 requests after one
warm-up request per client. Force 128 output tokens and use the stock client's
random prompt IDs. Use a distinct seed per condition and pair, matched across
arms. Restart the server between arms. The only additional requests fetch
server metrics outside the client timing window.

| Condition | Clients | Prompt tokens | Purpose |
| --- | ---: | ---: | --- |
| A | 6 | 96 | Replicate the design point |
| B | 6 | 1,152 | Increase prompt work |
| C | 12 | 96 | Exceed the planned concurrency |
| D | 12 | 1,152 | Increase both |

Orders are ABDC, BCAD, CDBA, DACB, CDBA, DACB, ABDC, BCAD. Start with
default for pairs 1, 4, 5 and 8. Each order occurs once in each arm order.
Every directed transition occurs twice. The combined prompts of six short
requests fit within 2,048 scheduled tokens. Even two long prompts exceed it.
The client keeps a fixed number of requests outstanding, so prompt phases will
not stay synchronized.

### Analysis and exclusions

For each condition, report paired geometric mean ratios for output rate,
client median time to first text and client mean time per subsequent token.
Use plan divided by default. Give the range across paired restarts and split
by launch order. For uncertainty, resample the eight whole pairs with
replacement 20,000 times using Python's `random.Random(32)`. Reuse the sampled
pair indices across conditions and report 2.5th and 97.5th percentiles. Treat
these as descriptive intervals for repeated starts on one host. The
interaction of interest is the ratio of throughput ratios (D/B)/(C/A).
Server-side queue, prefill and decode means include warm-up requests.
Keep them separate from the stock client statistics, which exclude warm-up.
Queue time alone cannot identify the source of a throughput difference.

Stop at the fixed counts regardless of the result. If a server fails, the
client reports an error or short output, a counter is missing or incomplete,
or an external interruption prevents completion, preserve the reason and
restart that whole pair with the same settings. Report retries. Keep slow
runs, preemptions and unexpected cache hits. Publish no raw prompts, model
weights, host identifiers or unsanitized service logs.
