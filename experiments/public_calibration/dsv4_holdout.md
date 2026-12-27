# DeepSeek-V4-Pro on three held-out InferenceX runs

These 36 mean TPOT measurements test the shipped SGLang and TensorRT-LLM calibrations.
Each engine and machine has one held-out source run. DeepSeek-V4-Pro is also absent
from both fitting files. No refitting is involved.

## Replay

From the repository root with Lamport installed, fetch the training corpus once if
it is missing. The second command reads one [public snapshot][snapshot] and writes
three strict files under the ignored `calibrations/public/corpus/dsv4-holdout/`.
For offline replay use `--snapshot path/to/response.json` in place of `--download`.
The source has no stated redistribution licence, so keep both downloads local.

```sh
python experiments/public_calibration/fetch_inferencemax.py
python experiments/public_calibration/dsv4_holdout.py --download
for pair in h200x8-nvlink.sglang mi355x8-xgmi.sglang b200x8-nvlink.trtllm
do
  python experiments/hackathon/score.py calibration \
    "calibrations/public/$pair.calib.yaml" \
    "calibrations/public/corpus/dsv4-holdout/$pair.yaml"
done
```

The loader rejects incomplete or repeated grid cells, checks a SHA-256 digest of
the sorted (ID, input length, concurrency, mean TPOT in seconds) tuples for each
launch and checks the split against `inferencemax.yaml` and `sglang.yaml`.
Reusing a training model, measurement ID or workflow run, even on another attempt,
invalidates the comparison. Each point links its run and its individual reproduction
record. The normal fit and evaluation scripts do not read this directory.

## What was measured

All three runs use the [DeepSeek-V4-Pro checkpoint][checkpoint] with FP8 dense weights
and FP4 experts. Use Lamport's `fp8` / `mxfp4` representation from the
[existing model check](../../tests/python/test_model.py) and FP8 KV. In particular,
the H200 grid's `fp8` label alone cannot describe the mixed checkpoint. The run
loads the original checkpoint with Marlin. The formats describe stored weights,
without making assumptions about internal kernel arithmetic.

| Source and shape | Client concurrency C | Server setting | Primary evidence |
| --- | --- | --- | --- |
| [H200, SGLang, TP8][hopper-grid] | 1, 4, 8, 16, 32, 64 | max running requests = max(8, floor(1.5 C)), 4096-token prefill chunks | [server][hopper-server], [engine arguments][hopper-row], [client][hopper-client], [range][hopper-range], [flags][hopper-common] |
| [MI355X, SGLang, TP4][amd4-grid] | 1, 2, 4, 8, 16, 32 | max running requests = C, 1024-token prefill chunks | [server][amd4-server], [engine arguments][amd4-row], [client][amd4-client], [range][amd4-range], [flags][amd4-common] |
| [B200, TensorRT-LLM, TP8][trt-grid] | 1, 2, 4, 8, 16, 32 | max batch size = max(16, C), block reuse off, stream interval 100 | [server and config][trt-server], [run metadata][trt-row], [client][trt-client], [range][trt-range], [flags][trt-common] |

- The 24 SGLang engine argument records show DP1, PP1, EP1, DP attention off,
  radix cache disabled and `fp8_e4m3` KV. A separate MI355X TP8 launch is excluded.
  Its [server][amd-server] and [runtime arguments][amd-row] enable DP attention
  despite the benchmark list reporting it off.
- The B200 reproduction metadata exposes the image and topology. The pinned launcher
  passes the generated FP8 KV configuration to `trtllm-serve` via `--config`.
  Its batch limit is taken from the command because the parsed server arguments
  are unavailable. Streaming policy can affect client-observed token timing.
- Each grid uses single-turn, single-node serving, no speculation, disaggregation
  or offload, and ten times C random requests with `--ignore-eos`. C is the client
  limit. The effective decode batch and queueing time are unknown. Following
  [the existing importer](fetch_inferencemax.py), use the midpoint of the 0.8–1.0
  range for each nominal 1024/1024 and 8192/1024 token pair. These are estimates.

## Replay results

With the files at `7f0de2a`, the unmodified calibration scorer reports the median of
`abs(predicted / measured - 1)` across both lengths. Every point was feasible.

| One held-out run per row | Points | Uncalibrated | Calibrated |
| --- | ---: | ---: | ---: |
| H200 SGLang | 12 | 73.5% | 39.5% |
| MI355X SGLang | 12 | 74.7% | 9.2% |
| B200 TensorRT-LLM | 12 | 78.1% | 51.4% |

The largest remaining error is on B200. Configurations within a run share the
same server stack. The table describes transfer to this one unseen model on those
three launches and cannot isolate hardware or engine effects.

[snapshot]: https://inferencex.semianalysis.com/api/v1/benchmarks?model=DeepSeek-V4-Pro&date=2026-12-12
[checkpoint]: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json
[amd-server]: https://github.com/SemiAnalysisAI/InferenceX/blob/8505ad068af61ec40cbec17a6500ddd593475848/benchmarks/single_node/dsv4_fp8_mi355x.sh#L54-L85
[amd-row]: https://inferencex.semianalysis.com/api/v1/reproduce?id=202173
[amd4-grid]: https://github.com/SemiAnalysisAI/InferenceX/blob/32feb7d82f44d87fddf3fffc4716474b564d6b04/configs/amd-master.yaml#L1738-L1759
[amd4-server]: https://github.com/SemiAnalysisAI/InferenceX/blob/32feb7d82f44d87fddf3fffc4716474b564d6b04/benchmarks/single_node/fixed_seq_len/dsv4_fp4_mi355x_sglang.sh#L39-L86
[amd4-client]: https://github.com/SemiAnalysisAI/InferenceX/blob/32feb7d82f44d87fddf3fffc4716474b564d6b04/benchmarks/single_node/fixed_seq_len/dsv4_fp4_mi355x_sglang.sh#L91-L102
[amd4-common]: https://github.com/SemiAnalysisAI/InferenceX/blob/32feb7d82f44d87fddf3fffc4716474b564d6b04/benchmarks/benchmark_lib.sh#L514-L524
[amd4-range]: https://github.com/SemiAnalysisAI/InferenceX/blob/32feb7d82f44d87fddf3fffc4716474b564d6b04/.github/workflows/benchmark-tmpl.yml#L95
[amd4-row]: https://inferencex.semianalysis.com/api/v1/reproduce?id=434988
[trt-grid]: https://github.com/SemiAnalysisAI/InferenceX/blob/45126b036efafc9d7ecee0f242ebab9790ba887c/configs/nvidia-master.yaml#L1803-L1823
[trt-server]: https://github.com/SemiAnalysisAI/InferenceX/blob/45126b036efafc9d7ecee0f242ebab9790ba887c/benchmarks/single_node/fixed_seq_len/dsv4_fp4_b200_trt.sh#L69-L141
[trt-client]: https://github.com/SemiAnalysisAI/InferenceX/blob/45126b036efafc9d7ecee0f242ebab9790ba887c/benchmarks/single_node/fixed_seq_len/dsv4_fp4_b200_trt.sh#L146-L159
[trt-common]: https://github.com/SemiAnalysisAI/InferenceX/blob/45126b036efafc9d7ecee0f242ebab9790ba887c/benchmarks/benchmark_lib.sh#L361-L371
[trt-range]: https://github.com/SemiAnalysisAI/InferenceX/blob/45126b036efafc9d7ecee0f242ebab9790ba887c/.github/workflows/benchmark-tmpl.yml#L91
[trt-row]: https://inferencex.semianalysis.com/api/v1/reproduce?id=422333
[hopper-grid]: https://github.com/SemiAnalysisAI/InferenceX/blob/1ce6f5be2c2247aa49c29ce768134666ccc9bf93/configs/nvidia-master.yaml#L3144-L3164
[hopper-server]: https://github.com/SemiAnalysisAI/InferenceX/blob/1ce6f5be2c2247aa49c29ce768134666ccc9bf93/benchmarks/single_node/fixed_seq_len/dsv4_fp8_h200_sglang.sh#L35-L47
[hopper-client]: https://github.com/SemiAnalysisAI/InferenceX/blob/1ce6f5be2c2247aa49c29ce768134666ccc9bf93/benchmarks/single_node/fixed_seq_len/dsv4_fp8_h200_sglang.sh#L54-L64
[hopper-common]: https://github.com/SemiAnalysisAI/InferenceX/blob/1ce6f5be2c2247aa49c29ce768134666ccc9bf93/benchmarks/benchmark_lib.sh#L519-L529
[hopper-range]: https://github.com/SemiAnalysisAI/InferenceX/blob/1ce6f5be2c2247aa49c29ce768134666ccc9bf93/.github/workflows/benchmark-tmpl.yml#L120
[hopper-row]: https://inferencex.semianalysis.com/api/v1/reproduce?id=435170
