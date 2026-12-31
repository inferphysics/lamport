# Dense compute peaks for one RTX 5060 Ti 16GB

[Protocol](PROTOCOL.md) · [Capture](capture.py) · [Replay](replay.py) · [Machine file](../../machines/rtx5060ti-16g-1.yaml)

Measured dense rates, rescaled to the card's 2.57 GHz boost clock, replace the derived `peak_flops_per_s` in the machine file: 47.2, 47.2, 94.5 and 373 TFLOP/s. They are 0.4 to 1.7% below the derived figures. The card itself ran at about 2.86 GHz and measured 52.5, 52.5, 105 and 413.

## Results

TFLOP/s, FP32 accumulation. A run is one fresh process, and its figure is the fastest of 11 checked samples. The measured rate is the median of the five runs, to three significant figures.

| Format | Run 0 | Run 1 | Run 2 | Run 3 | Run 4 | Measured |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fp16 | 52.54 | 52.51 | 52.53 | 52.53 | 52.49 | 52.5 |
| bf16 | 52.54 | 52.50 | 52.50 | 52.47 | 52.51 | 52.5 |
| fp8 | 105.01 | 105.33 | 105.06 | 104.99 | 105.04 | 105 |
| fp4 | 413.83 | 412.98 | 413.27 | 413.43 | 412.13 | 413 |

Taking each run's median sample instead of its fastest gives 52.5, 52.5, 105 and 411.

For the median run, the SM's own cycle counter separates work per clock from clock speed. The file gets the work per clock times 36 SMs and 2.57 GHz, to three significant figures:

| Format | FLOP per SM and clock | Implied by the whitepaper | Clock (MHz) | At 2.57 GHz, now in the file | Derived before |
| --- | ---: | ---: | ---: | ---: | ---: |
| fp16 | 510.4 | 512 | 2,859 | **47.2** | 47.4 |
| bf16 | 510.5 | 512 | 2,857 | **47.2** | 47.4 |
| fp8 | 1,021.1 | 1,024 | 2,858 | **94.5** | 94.9 |
| fp4 | 4,030.0 | 4,096 | 2,849 | **373** | 379.5 |

The whitepaper has no row for this card. The implied figures are its RTX 5090 rates divided by that card's 170 SMs and 2,407 MHz boost clock.

FP4 falls 1.6% short of its implied figure. The shortfall is in the SM cycle count itself, which is 4,263,011 to 4,263,054 in all 55 samples against an ideal 4,194,304. Launch overhead is outside that count, so it does not explain the gap. The cause is unknown.

The clock is SM cycles over event time. Event time includes the launch overhead, so it reads slightly low. `nvidia-smi` gave 2,850 to 2,865 MHz right after these kernels.

As a check on the timing, the memory read gave 416.2 GB/s (413.3 to 416.4 across runs), 92.9% of the 448 GB/s in the file, which stays.

## Clock basis

The protocol put the measured rate in the file, at the clock the card ran at. The first version of this change did that, with 52.5, 52.5, 105 and 413. After the measurement, the maintainer chose the boost clock in [PR 499](https://github.com/inferphysics/lamport/pull/499), so the file departs from the protocol here. The samples and the choice of sample are unchanged.

The reasons given there are that the board model and its factory clock are not known, that kernels this short can catch opportunistic boost, and that sustained prefill on a 180 W card is more likely to sit near the rated boost. Sustained load was not measured here.

The files of two other desktop cards are also at or near their boost clocks. `rtx4090x4.yaml` uses NVIDIA's whitepaper rate, which is stated at the boost clock. The measured 30.0 TFLOP/s in `rtx4060-1.yaml` implies about 2.44 GHz at 512 FLOP per SM and clock, and that card's [boost clock](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/) is 2.46 GHz.

## Runs

31 December 2026, 08:43 to 08:45 UTC. Driver 610.88, WSL2 (kernel 6.6.114.1) on Windows 11, Python 3.14.4, NumPy 2.5.5, 180 W power limit, automatic clocks. The protocol and both scripts were committed before any sample was recorded. The protocol and `capture.py` have not changed since. `replay.py` changed once, after the measurement: it now compares the machine file with the rates at 2.57 GHz instead of the measured ones, and still prints both. Setup checks before the protocol commit ran the kernels but printed and stored no times.

The method is that of the [rtx4060 probe](../rtx4060/probe.py), with the changes listed at the top of [capture.py](capture.py). It also uses 512 warm-up launches instead of 4, 4,096 loop iterations instead of 2,048, and five processes instead of one.

After the protocol commit, one attempt stopped. The first try at run 4 read 38% GPU utilization in one of its ten idle checks, above the protocol's 30% limit, so it timed nothing and wrote no file. The second try completed. No completed run was dropped or repeated, and every timed launch gave the exact expected output. Shortly before the commit, the idle check had also stopped a rehearsal of the scripts at 78%. That rehearsal used invented numbers in place of the kernels.

## Effect on a plan

`lamport plan` for Qwen3-4B in BF16 with a 4,096-token prompt, uncalibrated, with the old and the new file:

| | Before | After |
| --- | ---: | ---: |
| Unloaded TTFT | 1.109 s | 1.114 s |
| Decode, 1 request | 19.991 ms/token | 19.991 ms/token |
| Decode, 8 requests | 29.463 ms/token | 29.463 ms/token |

Decode is limited by memory bandwidth here, so it does not move. With the measured rates in the file, TTFT would be 1.001 s. These are predictions. No model was run, so this does not show which TTFT is closest to a real one.

```sh
git show b2ba104:machines/rtx5060ti-16g-1.yaml > before.yaml
for file in before.yaml machines/rtx5060ti-16g-1.yaml; do
  for n in 1 8; do
    lamport plan --model models/qwen3-4b --machine "$file" --weights bf16 --kv bf16 --compute bf16 --context 4096 --concurrency "$n" -o plan.json
  done
done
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

The last command prints the new measured rates and the same rates at 2.57 GHz, then exits with an error if the latter round differently from the machine file.

## Limits

* One card. The measured rates follow its clock, and another board, driver or cooler may run at another one. The board model and its factory clock were not recorded.
* Nothing was timed at 2.57 GHz. The figures in the file assume the same work per clock there as at about 2.86 GHz.
* All operands are 1.0 and stay in registers, which may draw less power than real data and so allow a higher clock. Board power read right after the MMA kernels was 53 to 65 W of the 180 W limit. Power under load was not recorded.
* Each run keeps a format busy for about 1.5 s (0.8 s for FP4), with the display on. Clocks under a long, hot load were not measured.
* These are peak instruction rates. They are not matrix-multiply library rates or inference speed.
* `efficiency` was not measured. It stays 0.7, 0.75 and 0.6, so the compute block stays `assumed`.
* FP4 is NVFP4 only. MXFP4 and FP8 with FP16 accumulators were not timed.

Prepared and run with Claude Code (Anthropic) for the submitting account.
