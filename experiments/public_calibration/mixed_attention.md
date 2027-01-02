# When a one-token query shares a step with a long prompt

A prompt makes every decoder in the same batch wait. In addition,
**the work of the prompt need not be the entire delay**. As each
decoder's cache grows, its attention query can also get more expensive
than the single row of useful arithmetic suggests.

A vLLM [variable-length attention call](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/v1/attention/backends/flash_attn.py#L789-L818)
accepts separate query boundaries with a common maximum query length.
For example [FlashAttention on Hopper](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/hopper/tile_size.h#L14-L42)
can use 128 rows at head dimension 128. One valid row can leave a lot
of tile capacity unused. Head packing, split kernels and different
backends can reduce or avoid that cost. See [packing](https://github.com/Dao-AILab/flash-attention/blob/v2.8.3/hopper/heuristics.h)
and [FlashInfer's separate decode and prefill paths](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/v1/attention/backends/flashinfer.py).
We have no traces identifying the kernel selected in each public run.

## A time estimate in the shared layer calculation

The vLLM profiles use the regular equal-width, two-byte
[FA3 SM90 query tile](https://github.com/vllm-project/flash-attention/blob/f5bc33cfc02c744d24a2e9d50e6db656de40611c/hopper/tile_size.h#L9-L51)
as a proxy for a shared call. The generic profile assigns a tile per
query head. For `vllm_marlin` assume that FA3 packs the queries sharing
a KV head, as in its [variable-length heuristic](https://github.com/vllm-project/flash-attention/blob/f5bc33cfc02c744d24a2e9d50e6db656de40611c/hopper/heuristics.h#L13-L21).
The public exporter selects this profile from [reviewed SM90 launch
metadata](../../python/lamport/public.py). Marlin handles projections.
Its presence alone cannot prove which attention kernel ran.

| Head width d | Query rows M | Full tile FLOP equivalents at one prior position per head |
| --- | ---: | ---: |
| 1–96 | 192 | 49,152 at d = 64 |
| 97–256 | 128 | 65,536 at d = 128 |

For Q query heads, K KV heads and tensor parallelism T, let
g = 1 for the generic profile. For the packed profile, use the local
group size g = (Q / T) / max(1, K / T) = Q / max(K, T). When T exceeds
K, each rank still has one KV head. For a prompt chunk of n tokens add

~~~text
max(visible decode positions - decode count, 0)
  × (min(max(1, M / g), n) - 1) × decode FLOPs per position
~~~

The last factor is 4 × d × Q. Recover d from KV elements per token
divided by 2K. For the two H100 models here g = 8, so the tile covers
16 rows per head at d = 128 and 24 at d = 64. The eight heads occupy
eight rows, reducing the per-head tile charge by a factor of eight
before capping. A model with one query per KV head has g = 1.

The ordinary attention term covers the first query row. Subtract one
position per decoder to keep the unit context used by a pure prefill
neutral. The cap also covers the [64-row short-query specialization](https://github.com/vllm-project/flash-attention/blob/f5bc33cfc02c744d24a2e9d50e6db656de40611c/hopper/heuristics.h#L10-L13),
which requires at most 64 query rows after packing.
The prompt's own queries and prefix reads retain their prices.

Apply the TP divisor and attention rate as usual, before comparing
with memory time. Memory can hide the whole increment. Traffic, sync,
capacity and scheduled tokens are unchanged. Local attention stops
growing when its window fills. This feeds placement, step timing,
the planner and the serving simulator. It uses no request ID, corpus
key, model name, device name or completion-length forecast.

No change without an active profile, for another source engine, on
a rank without a prompt, for one prompt token, speculative decoding,
layers without separate KV heads, or widths outside the table. An
explicit fitted prefill efficiency already supersedes the profile.

## Historical timing estimate for comparison

The previous proposal used one fixed price of 79,000 per query head
and prior key position, with the same cap. **No fitted price enters
the planner now.** A tail-latency slope can include scheduling, stalls
and other context-dependent work. Separating these from idle tile
capacity requires a kernel trace.

[Recompute from the public InferenceX archive](mixed_attention.py) from
the repository root with a built checkout.

~~~sh
uv run --no-sync python experiments/public_calibration/mixed_attention.py
~~~

1. Use single-node, single-turn, TP-only vLLM sweeps at nominal output
   length 1,024, no offload or speculation. A replacement can interrupt
   the other streams. At 16 clients, about 15 / 922 of their intervals
   could see such a step in a saturated queue. At 8 clients it is only
   about 7 / 922. Use concurrency 16 and up and require a positive ITL
   median below the 99th percentile. The 99th percentile is a noisy
   proxy. Host stalls, chunking, different batch sizes and multiple
   arrivals can all move it.
2. Match machine, model, precision, TP, image and concurrency. At
   concurrency C let D(C) be p99 ITL for the long prompts minus p99 ITL
   for the short prompts, in seconds. Within a group use the median
   over all distinct pairs of (D(b) − D(a)) / (b − a). This cancels a
   fixed prompt cost and a per-decoder cost independent of prompt length.
   A change in engine or prompt mix can still confound the comparison.
3. The two mean prompt lengths differ by 7,373 − 922 = 6,451 tokens.
   The expected generated suffix is common. Count the full-attention
   query heads across layers (80 × 64 for Llama, 18 × 64 for gpt-oss).
   In gpt-oss the local layers already saturate at 128 positions.
   Divide the slope by 6,451 and by the head count per TP rank.
   Multiply by the device's nominal BF16 peak times its attention
   efficiency. The units are now effective work per query head per
   visible position.
4. Take the median across groups, including negative estimates. Round
   the first pair of snapshots to two significant figures. The second
   pair checks stability. No TTFT, TPOT or throughput values enter the
   estimator. A sweep can contain several launch runs. Missing image
   tags (Llama) preclude checking image stability in those groups.

| Model | Estimate date | Groups | Median | Later date | Groups | Median |
|---|---|---:|---:|---|---:|---:|
| Llama 70B FP8 family | 2025-10-15 | 31 | 90,609 | 2025-10-22 | 31 | 70,398 |
| gpt-oss 120B | 2026-02-01 | 12 | 66,251 | 2026-04-01 | 12 | 72,240 |
| Pooled | | 43 | **78,569** | | 43 | 72,002 |

The sign was positive in 40/43 and 39/43 groups. Excluding each device
in turn from the first estimate gives 76,167 to 85,474. The script prints
source Actions URLs and SHA-256 of the selected observations. First pair
of input hashes in table order

~~~text
a3a8a55e90338b5f20da5e38d5ff471484826a1b3eb5e9335103f81ea8799481
ec6de7c55eb16a93fb5e41582010526a9081d18be44b3da3e73c0e44e329ba5d
~~~

The public replay and earlier experiments helped identify the problem.
I explored both KV traffic and effective attention work on historical
data. The later archive is a diagnostic check on visible data.
The public decode calibration has its usual exposure to TPOT. This
experiment makes no claim of independence from that calibration.
Raw rows stay with InferenceX.

## The same 192 serving runs

Mean of six device medians of absolute percentage error. Both
models occur on every device. Zero skips. The predictions without
calibration and all published values match across builds. The inputs
are the same ones used in the public leaderboard. These are visible
development results, not an independent validation of the mechanism.

| Assumption in active profiles | TTFT | TPOT | Throughput/GPU |
| --- | ---: | ---: | ---: |
| Base, no extra charge | 16.145 | 7.977 | 8.002 |
| Previous pooled price, 79,000 | 15.692 | 8.078 | 7.965 |
| Fixed M = 128 for both widths | 15.782 | 7.701 | 7.462 |
| FA3 reference M by width, unpacked | 15.740 | 7.896 | 7.721 |
| **Pack the SM90 profile only, this revision** | **14.980** | **8.205** | **7.934** |
| Same reference with eight heads packed | 16.068 | 7.864 | 7.850 |
| AITER 2-D shape on every active row | 16.075 | 7.856 | 7.846 |

Only the 22 H100 rows change from the unpacked rule. The other 170
predictions agree exactly. The shipped H100 calibration selects
`vllm_marlin`. H200 has no active profile in this replay. No cost
code checks the machine name. The change was suggested in
[review](https://github.com/inferphysics/lamport/pull/502#issuecomment-8287960163)
after seeing the H100 regression. Keep the unpublished evaluation separate.

| H100 TTFT error | Runs | Base | Unpacked | Packed |
| --- | ---: | ---: | ---: | ---: |
| Llama 3.1 70B | 12 | 13.561 | 23.211 | 13.786 |
| gpt-oss 120B | 10 | 32.886 | 28.501 | 32.368 |
| All | 22 | 19.691 | 24.487 | 19.928 |

Packing removes 95% of the increase in the H100 median. It helps
the Llama slice but gives up most of the gpt-oss improvement. Overall
TPOT error increases by 0.228 points from base. Throughput error
increases from the unpacked rule but stays below base. At d = 128
the excess of 79,000 over the unpacked 65,536 is 20.5%. At d = 64
the excess over 49,152 is 60.7%.
There is no measured, constant 20% overhead. A literal multiplier
would hide the different widths and kernel choices.

### Leave one family out of the historical price

Use only the first archival date for the source family and the same
two-significant-digit rounding as for 79,000. Score **only** the
target family's rows. For the last line, concatenate both sets of
predictions by ID and compute device medians again. There is no
family switch in the cost model.

| Fit → target | Runs | No charge | 79,000 | Other family only | Without rounding | This revision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Llama (91,000) → gpt-oss | 68 | 20.931 | 17.612 | 17.510 | 17.514 | 19.185 |
| gpt-oss (66,000) → Llama | 124 | 14.842 | 15.248 | 15.110 | 15.112 | 13.535 |
| Pooled predictions | 192 | 16.145 | 15.692 | 15.546 | 15.551 | 14.980 |

Transferring the historical price from Llama to gpt-oss improves on
base. The reverse regresses, especially on H100. Only the extra
price is held out by family. All production
calibration inputs stay fixed. The pooled transfer result combines
two fits and cannot be quoted as a single deployable rule. Exact
source medians were 90608.56293693051 and 66250.89648529486.

### What if the launch used a different attention backend?

The public [InferenceX reproduction metadata](https://inferencex.semianalysis.com/api/v1/reproduce?id=419961)
takes the numeric part of the replay ID. The 32 active gpt-oss rows
have engine arguments. Of those, ten H100 rows use vLLM 0.21.0,
sixteen B200 rows use 0.22.0 and six MI355X rows use ROCm 0.22.0.
Only the six explicitly select an attention backend in those
arguments. For the 76 active Llama rows, a sample of one ID per
device, launch run and precision (ten groups) had no engine logs.
Launch scripts alone cannot establish the kernels that ran.

- H100 can [select FA3](https://github.com/vllm-project/vllm/blob/v0.21.0/vllm/v1/attention/backends/fa_utils.py#L56-L97).
  [Variable-length GQA](https://github.com/vllm-project/flash-attention/blob/f5bc33cfc02c744d24a2e9d50e6db656de40611c/hopper/heuristics.h#L16-L24)
  can pack eight query heads per KV head here. That reduces the
  row count per head to 16 or 24.
- B200 can [prefer FlashInfer](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/platforms/cuda.py#L130-L144),
  with [separate prefill and decode paths](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/v1/attention/backends/flashinfer.py#L894-L934).
  The separate-call scenario adds zero mixed tile work.
- MI355X gpt-oss specifies [ROCM_AITER_UNIFIED_ATTN](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/v1/attention/backends/rocm_aiter_unified_attn.py#L209-L242).
  Its [2-D kernel](https://github.com/ROCm/aiter/blob/v0.1.13/aiter/ops/triton/attention/unified_attention.py#L16-L62)
  on CDNA uses 128 rows for n ≥ 256, otherwise 16, divided by
  the query-to-KV head ratio. [2-D selection](https://github.com/ROCm/aiter/blob/v0.1.13/aiter/ops/triton/attention/unified_attention.py#L98-L112)
  itself depends on the launch. Treat this as a sensitivity check.

Using the AITER 2-D assumption just for those six rows and the
current rule elsewhere leaves TTFT at 14.980% and moves throughput
error to 7.570%. Extending the three scenarios above across *both*
families gives 16.296% TTFT with packed H100 and 17.056% with
unpacked H100. To reproduce, take the corresponding rows from
the packed or regular reference, base and AITER replays before
forming the medians. These alternatives weaken the interpretation
as literal padding. They do not establish actual dispatch. The profile supplies an
execution assumption for the elapsed-time estimate.

### Reproducing the comparison

Run the [Challenge 3 replay](../../HACKATHON.md#3-fix-ttft-under-load)
in separate release builds. Keep the generated input identical for all
builds. The local file `calibrations/public/corpus/inferencemax.yaml`
had SHA-256
`44c972753c986285162a0e25dd364fe2043c36e29fefa56ea87a6ea4ce393213`.
Keep `results/public_calibration/serving.json` from each build.

- Use [the base](https://github.com/inferphysics/lamport/commit/023d9a9f98adaa254d6fbec25b0dac2abccb7363)
  and [the previous fit](https://github.com/yonabeya/lamport/commit/9a649e2369de8c82c603efeb9262d673e6f275ec).
  In copies of the latter, set `MIXED_HEAD_WORK` in
  `crates/lamport-core/src/cost/step.rs` to either family's estimate.
  Use all 192 rows in each build, retaining the other family's rows
  for the transfer check. Only the Rust core runs the replay.
- For the unpacked control use the [preceding revision](https://github.com/yonabeya/lamport/commit/543243c6d31c7ec292f1c56dba6364571a5715d8).
  For the fixed-height control use 128 in both width buckets there.
  For the all-packed variant divide the height by eight before capping
  by n. In these runs both models have eight query heads per KV head
  at every TP used. To check this revision independently, substitute
  only the 22 H100 rows of the all-packed run into the unpacked run
  by ID. For the AITER scenario use (128 if n >= 256 else 16) / 8
  before capping.
- Check the row IDs, machines, models, published measurements and
  uncalibrated values agree. To reproduce the cross-family column
  from two files, put the Llama-derived price in `llama.json` and
  the gpt-oss-derived price in `gpt.json`. Pass one file twice to
  evaluate a single rule.

~~~python
import json
from pathlib import Path
from statistics import mean, median


def rows(path):
    data = json.loads(Path(path).read_text())
    assert not data["skipped"] and len(data["rows"]) == 192
    return {r["id"]: r for r in data["rows"]}


a, b = rows("llama.json"), rows("gpt.json")
assert a.keys() == b.keys() and len(a) == 192
test = []
for key, row in a.items():
    for col in ("machine", "model", "published", "uncalibrated"):
        assert row[col] == b[key][col]
    test.append(b[key] if row["model"].startswith("llama") else row)
for model in ["llama-3.1-70b", "gpt-oss-120b", ""]:
    for metric in ["ttft", "tput_per_gpu"]:
        groups = {}
        for r in test:
            if not model or r["model"] == model:
                e = r["calibrated_plus_overhead"][metric] / r["published"][metric] - 1
                groups.setdefault(r["machine"], []).append(100 * abs(e))
        assert len(groups) == 6
        print(model or "pooled", metric, mean(map(median, groups.values())))
~~~
