# Dense compute peaks for one RTX 5060 Ti 16GB

[Protocol](PROTOCOL.md) · [Capture](capture.py) · [Replay](replay.py) · [Machine file](../../machines/rtx5060ti-16g-1.yaml)

Measured dense rates replace the derived `peak_flops_per_s` in the machine file. They are 9 to 11% higher because this card ran at about 2.86 GHz, above its 2.57 GHz boost clock. The derived figures hold at the boost clock: rescaled to 2.57 GHz, the measured rates come within 2% of them.

## Results

TFLOP/s, FP32 accumulation. A run is one fresh process, and its figure is the fastest of 11 checked samples. The file gets the median of the five runs, to three significant figures.

| Format | Run 0 | Run 1 | Run 2 | Run 3 | Run 4 | Now in the file | Derived before |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fp16 | 52.54 | 52.51 | 52.53 | 52.53 | 52.49 | **52.5** | 47.4 |
| bf16 | 52.54 | 52.50 | 52.50 | 52.47 | 52.51 | **52.5** | 47.4 |
| fp8 | 105.01 | 105.33 | 105.06 | 104.99 | 105.04 | **105** | 94.9 |
| fp4 | 413.83 | 412.98 | 413.27 | 413.43 | 412.13 | **413** | 379.5 |

For the median run, the SM's own cycle counter separates work per clock from clock speed:

| Format | FLOP per SM and clock | From the whitepaper | Clock (MHz) | At 2.57 GHz (TFLOP/s) |
| --- | ---: | ---: | ---: | ---: |
| fp16 | 510.4 | 512 | 2,859 | 47.2 |
| bf16 | 510.5 | 512 | 2,857 | 47.2 |
| fp8 | 1,021.1 | 1,024 | 2,858 | 94.5 |
| fp4 | 4,030.0 | 4,096 | 2,849 | 372.9 |

The clock is SM cycles over event time. Event time includes the launch overhead, so it reads slightly low. `nvidia-smi` gave 2,850 to 2,865 MHz right after these kernels.

As a check on the timing, the memory read gave 416.2 GB/s (413.3 to 416.4 across runs), 92.9% of the 448 GB/s in the file, which stays.

## Runs

31 December 2026, 08:43 to 08:45 UTC. Driver 610.88, WSL2 (kernel 6.6.114.1) on Windows 11, Python 3.14.4, NumPy 2.5.5, 180 W power limit, automatic clocks. The protocol and both scripts were committed before the first sample and have not changed since.

One attempt stopped. The first try at run 4 read 38% GPU utilization in one of its ten idle checks, above the protocol's 30% limit, so it timed nothing and wrote no file. The second try completed. No completed run was dropped or repeated, and every timed launch gave the exact expected output.

## Effect on a plan

`lamport plan` for Qwen3-4B in BF16 with a 4,096-token prompt, uncalibrated, with the old and the new file:

| | Before | After |
| --- | ---: | ---: |
| Unloaded TTFT | 1.109 s | 1.001 s |
| Decode, 1 request | 19.991 ms/token | 19.991 ms/token |
| Decode, 8 requests | 29.463 ms/token | 29.463 ms/token |

Decode is limited by memory bandwidth here, so it does not move. These are predictions. No model was run, so this does not show which TTFT is closer to a real one.

```sh
lamport plan --model models/qwen3-4b --machine machines/rtx5060ti-16g-1.yaml --weights bf16 --kv bf16 --compute bf16 --context 4096 --concurrency 1 -o plan.json
```

## Reproduce

Recompute the figures without a GPU, from the repository root with the Lamport environment active:

```sh
python experiments/rtx5060ti_16g/replay.py
python -m pytest -q tests/python/test_rtx5060ti_16g.py
```

Measure again on the same card model, on Linux or WSL2, with the NVIDIA driver, `nvidia-smi` and NumPy:

```sh
for i in 0 1 2 3 4; do python experiments/rtx5060ti_16g/capture.py "$i" new-runs || break; done
python experiments/rtx5060ti_16g/replay.py --runs new-runs
```

The last command prints the new rates, then exits with an error if they round differently from the machine file.

## Limits

* One card. The rates follow its clock, and another board, driver or cooler may run at another one.
* Each run keeps a format busy for about 1.5 s (0.8 s for FP4), with the display on. Clocks under a long, hot load were not measured.
* These are peak instruction rates with operands in registers. They are not matrix-multiply library rates or inference speed.
* `efficiency` was not measured. It stays 0.7, 0.75 and 0.6, so the compute block stays `assumed`.
* FP4 is NVFP4 only. MXFP4 and FP8 with FP16 accumulators were not timed.

Prepared and run with Claude Code (Anthropic) for the submitting account.
