# SmolLM3 decode on a desktop RTX 4090

**One calibration predicted eight unseen workloads to a median absolute error of 1.20%. At 16 sequences it overpredicted by about a millisecond.** The eight workloads interpolate in batch size and prompt length. Four more test the same fit two sequences outside either end of the training range. Including all twelve gives 1.69%.

The main question was how the fit would cross the batch size at which CUDA kernel options change. The signed time error at 16 was larger than at 32 for both prompt lengths in every evaluation process. This persisted despite rotating which shape came first. A direct trace of kernel selection would be needed to distinguish dispatch from other batch effects.

## What the score covers

Each row is one generation step for the full batch. It advances every sequence by one token. This is the time per output token for a sequence in synchronous decode. Prefill, network service, queueing and token sampling are outside the timer.

| Predetermined split | Shapes | Uncalibrated median | Calibrated median | Calibrated worst |
| --- | ---: | ---: | ---: | ---: |
| [Test](heldout.yaml) | 8 | 33.8643% | 1.2008% | 2.5620% |
| Boundary | 4 | 29.5488% | 6.7094% | 9.3503% |
| [All evaluation cases](combined.yaml) | 12 | 33.6746% | 1.6933% | 9.3503% |

[Protocol](https://github.com/strongkeep-debug/lamport/commit/5a93bea09ed9773d2bca0988cbada00accd94f61) → [collector and CPU replay](https://github.com/strongkeep-debug/lamport/commit/d28b6bdaaf46a672307003f9c39b285cfca5df0a) → [frozen fit](https://github.com/strongkeep-debug/lamport/commit/f0e149a7c02a6f969e671f76b8a9f33266f5de8c) → [evaluation](https://github.com/strongkeep-debug/lamport/commit/4479f70db3f866a895988ef66c5bbf97e408230f). These local commits record the sequence on the collection machine. They share one push. Their timestamps are not independent proof of when the split was chosen. The [manifest](freeze.json) covers the training material, code, model configuration, machine and fitted calibration.

The last fit block ended at 08:19:09 UTC on 28 December 2026. I committed the fit at 08:19:19 UTC and checked the same bytes with a separate Linux build before starting evaluation at 08:19:44 UTC. All 12 evaluation processes ran to completion by 08:29:36 UTC. No shapes were removed or chosen after scoring.

## Results by batch size

C is the number of sequences, ISL the prompt length in tokens. The median and median absolute deviation (MAD) use all 12 measurements of each shape. Times are milliseconds. A positive error means the prediction was slower than the measurement.

| Split | C | ISL | Measured | MAD | Base | Fit | Base error | Fit error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| boundary | 16 | 640 | 10.3208 | 0.0242 | 7.6853 | 11.2858 | -25.536% | 9.350% |
| boundary | 16 | 1152 | 10.9707 | 0.0154 | 8.2844 | 11.9398 | -24.486% | 8.833% |
| test | 20 | 640 | 11.6533 | 0.0363 | 7.9112 | 11.9518 | -32.111% | 2.562% |
| test | 20 | 1152 | 12.6262 | 0.0671 | 8.6602 | 12.7693 | -31.411% | 1.133% |
| test | 22 | 640 | 12.2919 | 0.0145 | 8.0242 | 12.2848 | -34.719% | -0.058% |
| test | 22 | 1152 | 13.2424 | 0.0257 | 8.8481 | 13.1840 | -33.184% | -0.441% |
| test | 26 | 640 | 12.7739 | 0.0425 | 8.2502 | 12.9508 | -35.414% | 1.384% |
| test | 26 | 1152 | 13.9308 | 0.0521 | 9.2239 | 14.0134 | -33.788% | 0.593% |
| test | 28 | 640 | 13.0230 | 0.0357 | 8.3632 | 13.2837 | -35.782% | 2.002% |
| test | 28 | 1152 | 14.2474 | 0.0236 | 9.4118 | 14.4282 | -33.941% | 1.268% |
| boundary | 32 | 640 | 13.3381 | 0.0611 | 8.5891 | 13.9497 | -35.604% | 4.585% |
| boundary | 32 | 1152 | 14.7317 | 0.0609 | 9.7875 | 15.2576 | -33.561% | 3.570% |

### What moves with the batch

At 16 sequences the fitted time exceeds the measured median by 0.965 ms at 640 tokens and 0.969 ms at 1,152. At 32 the corresponding gaps are 0.612 and 0.526 ms. The [protocol](PROTOCOL.md) explains the 16-column limit in one CUDA path and the matching positions of the two boundary batches relative to training. The error on **both** sides points to a limit of linear extrapolation here.

As a descriptive check after scoring, subtract the signed time residual at 32 from the signed time residual at 16 **within each process**. The median difference was +0.3594 ms at 640 tokens and +0.4580 ms at 1,152. Both sets contain 12 positive values. The two lengths share a process, so counting them as 24 independent replicates would overstate the evidence. At 22 the predicted step was slightly faster at both lengths. A constant offset could not remove the error at 16 without making those points worse.

### Sensitivity to the measurement session

- The training run stopped before launching block six because the pre-launch memory check failed. It resumed with the same grid and the first five blocks intact. All nine processes returned valid rows. The first was unusual. Across its nine shapes the median deviation from each shape's training median was +4.488%. The other block medians ran from −0.197% to +0.511%.
- Refit nine times, removing a different training block each time. Median error on the eight test shapes ranged from 1.1374% to 1.2470%. Keeping the original fit and omitting one evaluation block at a time gave 1.1123% to 1.2895%. These ranges describe dependence on individual blocks. They do not estimate uncertainty across machines.
- The GPU had at least 21,049 MiB free at launch for the 21 training and evaluation processes. The highest post-process reading was 51 °C. Reads at the endpoints cannot exclude interference during a run.

Reproduce the additional paired comparison and training deviations from the repository root.

```python
import statistics as st
import sys

sys.path.insert(0, "experiments/rtx4090_smol")
import replay_smol as r
import smol_design as d

root = d.HERE
batches, _ = r.blocks(root, "evaluation", None)
p = {
    (v.concurrency, v.isl): r.predict(root / d.CAL, v)[1]
    for v in r.public.load_corpus(root / "combined.yaml")
}
for n in (640, 1152):
    gap = [1000 * ((p[16, n] - row[16, n]) - (p[32, n] - row[32, n])) for row in batches]
    print(n, sum(x > 0 for x in gap), round(st.median(gap), 4))
tr, _ = r.blocks(root, "fit", None)
print(
    [
        round(100 * st.median(block[k] / st.median(x[k] for x in tr) - 1 for k in block), 3)
        for block in tr
    ]
)
```

## How the fit was made

One desktop RTX 4090, Windows x64, driver 616.92, Python 3.11.9, llama.cpp b13708 CUDA 12.4, SmolLM3-3B F16 with F16 KV and Flash Attention. All 37 layers were offloaded to the GPU. See [versions, setup, checks and sources](PROTOCOL.md). The [single-card machine](../../machines/rtx4090-1.yaml) describes resident weights and KV. It leaves out the host tier and links of the four-card profile. Its nominal 1,008 GB/s differs from the measured read rate.

1. [Pilot](pilot.json) at three sequences, then [45 verified reads](bandwidth.json) with the stream probe from [#393](https://github.com/inferphysics/lamport/pull/393). The 33 timed reads gave 923.573 GB/s on average, spanning 866.995 to 945.231 GB/s.
2. [Fit](fit.json) at 18, 24 and 30 sequences with 384, 896 and 1,408 tokens. Each of the nine shapes visited each measurement position exactly once. Each row records the total time for 128 synchronized steps. The [kit](measurements.yaml) uses the median step time for each shape and the device prediction at mean context with only the read-rate calibration loaded.
3. The stock fitter gives a [step correction](rtx4090-1.calib.yaml) of **1.782864 ms + 0.110291 ms × C**. Both terms load without clamping. They absorb execution overhead and device prediction error together. We cannot identify either component from this fit alone.
4. [Evaluation](evaluation.json) uses different prompts and different batches throughout. Each process contributed six 32-token warm-ups and twelve measurements, including four boundary shapes. All 144 evaluation timings and all 81 fit timings are present, plus warm-ups. The JSON files preserve benchmark rows, arguments, pre/post readings and selected engine log fragments.

This follows the synchronized CUDA measurements in [#356](https://github.com/inferphysics/lamport/pull/356). The desktop board, model, grids, read measurements and engine runs are separate. The Windows fit used the checkout at `1198dde` with a Rust extension built at `98a99b1`. No Rust sources changed between those revisions. I verified the fit and scores against a Linux build of [Lamport 0.4.0](https://github.com/inferphysics/lamport/tree/1198ddefbe1135c75baa8cd9220eac2bf94471db).

## Repeat the checks on CPU

Use the checkout containing this experiment. Build Lamport and its development dependencies as in [CONTRIBUTING.md](../../CONTRIBUTING.md).

```sh
e=experiments/rtx4090_smol
uv run --no-sync python "$e/replay_smol.py" fit
uv run --no-sync python "$e/replay_smol.py" evaluate
uv run --no-sync pytest -q "$e"
for split in heldout combined; do
  uv run --no-sync python experiments/hackathon/score.py calibration \
    "$e/rtx4090-1.calib.yaml" "$e/$split.yaml"
done
```

The replay checks the CUDA read measurements, benchmark flags, row order, device, timing consistency and required engine log fragments. It regenerates the inputs to the fitter and the calibration in a temporary directory and checks them against the committed bytes. The `evaluate` phase also verifies the evaluation records, reconstructs both scoring files and reports the four boundary points separately. You can also run the fitter directly.

```sh
tmpdir=$(mktemp -d)
uv run --no-sync lamport calibrate fit "$e/measurements.yaml" -o "$tmpdir/check.calib.yaml"
cmp "$tmpdir/check.calib.yaml" "$e/rtx4090-1.calib.yaml"
```

The code and these observations are separate from the public calibration. No server launch or model download is needed for replay.

## Measure a fresh session

Read [the protocol](PROTOCOL.md) for versions, source links, hashes and the split. Use a new, empty directory outside the checkout. Put the verified `SmolLM3-f16.gguf` at its root. In the `engine` subdirectory place `llama-batched-bench.exe` and `llama-batched-bench-impl.dll` from the program archive, along with `llama.dll`, `llama-common.dll`, `mtmd.dll`, `libomp.dll` and all `ggml*.dll` except `ggml-rpc.dll`. Add the three DLLs from the CUDA runtime archive. The collector checks both the model and a digest of the engine filenames and hashes. The other executables in the release should stay out of this directory.

Use a Windows x64 Python environment with Lamport built. From the repository root, point `SMOL_DATA` to that directory.

```powershell
$e = 'experiments/rtx4090_smol'
$dir = $env:SMOL_DATA
$receipts = Join-Path $dir 'receipts'
lamport calibrate kit machines/rtx4090-1.yaml
python "$e/collect_smol.py" pilot $dir
python "$e/collect_smol.py" bandwidth $dir
python "$e/collect_smol.py" fit $dir
python "$e/replay_smol.py" fit --data $receipts --write
```

Run one command at a time and stop on errors. Archive the fit, source digest manifest and observation files before continuing. Keep `*.local` private. They include raw logs and may include local paths. A stopped collection can resume by running the same phase again. It checks existing records and never overwrites an attempted block.

```powershell
python "$e/collect_smol.py" evaluation $dir
python "$e/replay_smol.py" evaluate --data $receipts --write
```

The public source links in the generated corpus identify this experiment. Change them to your own published records before sharing a different session. Exact reproduction of the recorded measurements is a software check. A fresh run on another board will have different timings.
