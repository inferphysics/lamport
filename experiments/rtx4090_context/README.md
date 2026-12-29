# A step fit on a desktop RTX 4090 loses accuracy past the fit range

A constant plus a per-sequence term helped in all eight held-out cases.
The gain hides a systematic miss. At 384 input tokens, signed errors change
direction with batch size. At 1,536, every prediction is low. At batch 10,
quadrupling prompt length raises measured time by 5.591 ms. The prediction
increases by 1.311 ms because the fitted correction cancels in the difference.
This is a useful limit on applying a short-context step calibration to longer
prompts. It does not identify the kernel responsible.

## CPU replay

From the repository root with Lamport built, no model download or GPU is needed.

```sh
d=experiments/rtx4090_context
python "$d/replay.py"
python -m pytest -q "$d"
python experiments/hackathon/score.py calibration "$d/step.calib.yaml" "$d/heldout.yaml"
```

The replay checks the plan digests, model identity, sequence geometry,
order, all 140 timed blocks and both disjoint axes. It rebuilds the measurements,
fit and held-out corpus byte for byte. The table gives median time per output
token in milliseconds, the full seven-round range, and prediction / median − 1.

```text
ISL  B    observed ms [min, max]     default    fitted    signed error
 384  2    2.849 [ 2.789,  2.939]     1.944     2.653     -6.85%
 384  3    3.084 [ 2.970,  3.119]     1.996     2.979     -3.41%
 384  6    3.728 [ 3.579,  3.784]     2.153     3.956     +6.12%
 384 10    4.453 [ 4.400,  4.601]     2.363     5.258    +18.08%
1536  2    3.628 [ 3.527,  3.650]     2.206     2.915    -19.64%
1536  3    4.252 [ 4.143,  4.309]     2.390     3.372    -20.69%
1536  6    6.169 [ 6.158,  6.375]     2.940     4.742    -23.13%
1536 10   10.044 [ 9.961, 10.154]     3.673     6.569    -34.60%
384: median signed +1.35%, median absolute 6.49%
1536: median signed -21.91%, median absolute 21.91%
all: median signed -13.25%, median absolute 18.86%
```

The [unmodified scorer](../hackathon/score.py) gives **18.9%** median absolute
relative error versus **43.0%** by default. Each shape has one vote.
The [kit output](step.calib.yaml) gives 0.663 ms per step plus 0.278 ms per
sequence. Neither coefficient was clipped. The intercept interval includes
zero. The slope is on top of device time at the scorer's midpoint. Lamport's
uncalibrated cycle already includes a host term. This calibration replaces
that term. It does not measure pure CPU dispatch time.

## Chronology and scope

- [Protocol](PROTOCOL.md) and grids committed at `56ac891` before timing.
  The first two container attempts stopped during archive extraction and
  shared-library loading, respectively. Neither ran inference. A separate
  [smoke block](smoke.jsonl) at (5, 256) then passed. It contributes no data
  to training or scoring.
- [84 training blocks](fit.jsonl) across 12 shapes. The fit was committed
  at `21a3a88` before the held-out process was launched. Its file SHA-256 is
  `9ac61969a29706bee42507fbcb14dcbf4a99a6423b489a4c066dda132881e236`.
- [56 held-out blocks](heldout.jsonl) at eight shapes committed at `13e4d1c`.
  No discarded observations. The GPU and the process are shared within
  each split. Each block has a fresh context and each sequence owns its KV.
  The range covers within-process variation only.

`rtx4090x4` is the existing machine definition used for the per-device roofline,
as in [the vLLM study](../rtx4090x4_calib/README.md). This experiment used a
single physical card. No vLLM coefficients were reused. The synchronized
llama.cpp calls include logits transfer, runtime overhead, and any graph
setup after prefill. Prompt processing, sampling and input array construction
are out of the timed region. Synthetic forced tokens and a single resident
model limit what this says about application serving.

## Repeating the measurement

[Model and engine sources](PROTOCOL.md). The installed Linux x86-64
`ghcr.io/ggml-org/llama.cpp:server-cuda` image had local config ID
`sha256:9fc5d9d600536164b454a6594d0444b5264c7fadf97950df5023e78455419f01`,
Python 3.12.3, NVIDIA 621.24. The C structs are specific to the linked
revision. Check a matching source checkout before loading the libraries.

```sh
python3 check_abi.py | clang -std=c11 -x c -I"$LLAMA/include" -I"$LLAMA/ggml/include" -fsyntax-only -
```

For each split, copy only the GGUF, capture script and corresponding plan
into a fresh container with one visible card, three CPUs, 5 GiB memory and
no network. Keep new results outside the submitted directory. With
`split=smoke`, then `split=fit`, then (only after freezing) `split=heldout`:

```sh
export LD_LIBRARY_PATH=/app:$LD_LIBRARY_PATH
export CUDA_CACHE_DISABLE=1
model=Qwen3-0.6B-Base-BF16.gguf
timeout 150s python3 capture.py --model "$model" --plan "$split-plan.json" > "$split.jsonl" 2> "$split.log"
```

Run the following on the capture host or copy the log and trace back to a
machine with the matching plan, model and checks. The checker reads raw
stderr or a gzip copy. The submitted JSONL files contain the complete
measurements. Verbose native diagnostics stay outside the repository.

```sh
python3 check_capture.py "$split.jsonl" --plan "$split-plan.json" --model "$model" --stderr "$split.log"
```

The native checks passed on all three captures. There were 197 BF16 and
113 FP32 tensors. All 29 layer assignments including the output went to
CUDA0 with 1,137 MiB of model buffers. The shared input embedding also used
a 296.75 MiB CPU mapping. BF16 K and V consumed 224 MiB per sequence on CUDA0.
Flash Attention was enabled. The checks cover placement and settings,
without asserting where every operation executed.

To refit from the training trace alone, from the repository root:

```sh
d=experiments/rtx4090_context
out=$(mktemp -d)
lamport calibrate kit machines/rtx4090x4.yaml
python "$d/replay.py" --measurements "$out/measurements.yaml"
lamport calibrate fit "$out/measurements.yaml" -o "$out/step.calib.yaml"
cmp "$d/step.calib.yaml" "$out/step.calib.yaml"
```
