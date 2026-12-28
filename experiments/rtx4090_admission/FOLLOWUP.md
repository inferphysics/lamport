# Exploring a second effect

After scoring I noticed a smaller, consistent service-time difference
with a spare slot. The original 20 launch logs show different CUDA graph
grids. This is a **post hoc** test of a possible cause, separate from the
registered comparison. It cannot change the first-pair score.

Keep the plan's eight slots, its default decode grid, BF16, 0.32 memory,
one GPU and the same server/measurement path. Test three prefill grids.

* A has 1, 2, 4, 8, 16 (the observed plan).
* B adds 64 and 70. This should cover the short prompt with six busy
  streams (64+6), but miss it with seven (64+7).
* C adds 72 to B. This should help at seven. Six already fits. At eight
  the short request should still have to queue, even if service gets faster.

Use six fresh processes, ABC then CBA. Compare C minus B on the
server's schedule-to-first-token time at seven, subtracting the same
change at six. Report the raw medians of that time, client wait, and queue
at six, seven and eight in both blocks. Count actual CUDA graph dispatches.
The plan's slot limit must be checked separately from a graph's token
capacity. All output lengths stay fixed. No changed Lamport export.

Each process starts with one warm-up cycle at all three loads, then
six measured cycles, rotating through the six permutations of 6/7/8.
Every trial starts 192-token generations, adds the 64/16 newcomer after
32 tokens, and includes all responses. Match seeds across grids within
a block. No simultaneous servers. Keep all timing observations. A new
process has a separate request cache. Like the earlier runs, all processes
reuse disk caches. Wait for the aggregate graph log to flush. Keep only
numeric configuration, dispatch counts and the request records.

## Results

At seven streams, adding 72 lowered the median time from scheduling
to first token by 4.750 ms in the first block and 4.293 ms in the second.
At six, the medians increased 0.756 and 1.109 ms. Using the unrounded
measurements, the seven-minus-six contrasts were **−5.507 and −5.402 ms**.

Each entry below is the median **service / time to first text / queue** in
ms for six trials. The order of rows is chronological, 10:34–10:40 UTC.
Service and queue are measured separately on the server. The client time
also includes transport and processing.

| Block and grid | 6 active | 7 active | 8 active |
| --- | ---: | ---: | ---: |
| 1 A | 12.263 / 14.703 / 0.005 | 13.358 / 15.867 / 0.006 | 12.724 / 419.999 / 404.647 |
| 1 B | 7.535 / 9.963 / 0.005 | 12.287 / 14.932 / 0.006 | 7.576 / 415.854 / 405.537 |
| 1 C | 8.291 / 10.751 / 0.006 | 7.537 / 10.012 / 0.005 | 7.772 / 415.615 / 404.873 |
| 2 C | 8.540 / 11.094 / 0.005 | 8.307 / 10.867 / 0.005 | 8.129 / 416.346 / 405.824 |
| 2 B | 7.431 / 9.957 / 0.006 | 12.600 / 15.131 / 0.007 | 8.729 / 416.657 / 404.959 |
| 2 A | 11.678 / 14.209 / 0.006 | 13.117 / 15.503 / 0.006 | 12.206 / 419.564 / 404.429 |

### Did the engine use the new sizes?

Yes. With grid B, all seven dispatches at 70 tokens in each block were
piecewise CUDA graphs. All seven at 71 ran without graphs. With C, all
seven at 71 padded to 72 and ran piecewise. With A neither size used a
graph. See line 1 of each [file](grids), including the warm-up. Each
configuration had the same decode grid and 56,832 KV tokens.

The 64-token dispatches were also exact, seven per launch. They used
graphs on B and C. At eight the original streams finish together or close
enough that the short prefill can run by itself. The six queue medians at
eight ranged from 404.429 to 405.824 ms. Enabling the graph did little to
that wait. At six and seven the queue medians stayed below 0.01 ms.

These are aggregate counts. vLLM exposes no link from these log entries
to a particular request in the data here. The long prompts take at least
128 tokens each, ordinary decode takes at most eight and each trial has
one short prompt. The counts in the 64–72 token window match one short
prefill per trial exactly, in both blocks.

### Checks and limits

* [Collector](prefill_grid.py) and [audit](grid_audit.py). The six launches
  recorded 1,008 successes, 120,960 prompt tokens and 171,360 generated,
  including warm-ups. Zero prefix hits, cached IDs or preemptions. All
  108 measured arrivals found the intended number of streams still active.
  Maximum measured send lag from the trigger was 0.075 ms.
* [Grid definitions](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/vllm.py#L2821-L2828),
  [sizing](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/config/vllm.py#L3045-L3065) and
  [dispatch](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/worker/gpu/cudagraph_utils.py#L286-L310)
  in vLLM 0.36.0. The [primary logs summary](settings.jsonl) gives the
  original resolved grids. Only this follow-up enabled dispatch metrics.
* Two launches per setting on one GPU. Metrics, scheduler timing,
  graph capture and cache state can affect timing. This intervention
  locates one service cost. I would test a larger model and different
  prompt lengths before recommending a grid or changing an export.
