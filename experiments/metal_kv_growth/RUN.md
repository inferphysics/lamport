# Reproduction

## Check the submission on CPU

Run at the repository root after building Lamport from this checkout.
These commands use the checked-in model configuration, the new machine
file and the raw JSON. They never load weights or import MLX.

```sh
uv sync --locked
uv run --no-sync maturin develop --uv --release --locked
e=experiments/metal_kv_growth
uv run --no-sync lamport check machines/m5-ultra-80.yaml
uv run --no-sync python experiments/hackathon/score.py calibration \
  "$e/frozen/m5-ultra-80.calib.yaml" "$e/heldout.yaml"
uv run --no-sync python -m pytest -q "$e"
uv run --no-sync python "$e/growth_report.py"
```

The following commands rebuild the intermediate files in the same shell.

```sh
o=$(mktemp -d)
uv run --no-sync lamport calibrate kit machines/m5-ultra-80.yaml > "$o/template.yaml"
uv run --no-sync python "$e/growth_replay.py" fit --out "$o" \
  --rev 6824c1445f38252a97c2dbb08aebe0309663ac24
uv run --no-sync lamport calibrate fit "$o/measurements.yaml" -o "$o/m5-ultra-80.calib.yaml"
uv run --no-sync python "$e/growth_replay.py" freeze --out "$o"
uv run --no-sync python "$e/growth_replay.py" test --out "$o" \
  --rev f9a318c89fb67a91057764311bb84ba2747918fc
for f in fit.yaml measurements.yaml m5-ultra-80.calib.yaml predictions.json; do
  diff -u "$e/frozen/$f" "$o/$f"
done
diff -u "$e/heldout.yaml" "$o/heldout.yaml"
```

`growth_report.py` validates chronology, order, raw windows, input hashes,
model digest, capacities and block counts. It rebuilds both corpora, kit,
calibration and predictions, then reports residuals and refits. The
predictions are made with `_FilePredictor` from the official scorer.
The refits run only in temporary directories. No GPU results are
regenerated during replay. The output hashes are for **equality** checks
between matched runs. Reproducing the outputs themselves requires weights
and a GPU.

## Independent capture on matching hardware

This produces **new measurements** in a fresh folder. Each split takes 12
fresh Python processes. Use the [protocol](PROTOCOL.md) and keep new
captures separate from this submission. The collection machine had one
M5 Ultra with 80 GPU cores, 96 GiB LPDDR5, macOS 27.3 (26C62) and Python
3.12.13. The GPU environment was the [existing Metal environment](../metal_arrivals/metal.txt).
The relevant direct dependencies are reproduced below. Neither vLLM nor
an HTTP server is in the timed path.

```sh
root=$PWD
E="$root/experiments/metal_kv_growth"
D=$(mktemp -d)
uv venv --python 3.12.13 "$D/engine"
G="$D/engine/bin/python"
uv pip install --python "$G" 'mlx==0.32.5' 'mlx-metal==0.32.5' \
  'mlx-lm @ git+https://github.com/ml-explore/mlx-lm@4cfc6478473b0668ede3eb0cc93f2a9181a15052' \
  'transformers==5.25.1' 'numpy==2.4.6' 'safetensors==0.8.0'
W="$D/Qwen3-0.6B-Base"
"$D/engine/bin/hf" download Qwen/Qwen3-0.6B-Base \
  --revision da87bfb608c14b7cf20ba1ce41287e8de496c0cd --local-dir "$W" \
  --include LICENSE config.json generation_config.json merges.txt model.safetensors \
  tokenizer.json tokenizer_config.json vocab.json
cd "$D"
for i in 0 1 2; do "$G" "$E/growth_device.py" "$i" || break; done
"$root/.venv/bin/python" "$E/growth_device.py" build
for i in $(seq 0 11); do
  "$G" "$E/growth_capture.py" fit "$i" --weights "$W" || break
done
```

Check `memory_pressure -Q` before each process. Stop below 30% free,
resume with the next missing index when the host is ready. Each process
verifies the [checkpoint files](../metal_arrivals/checkpoint.json) and
the repository configuration, checks BF16 parameters, and limits cached
free allocations in MLX to 2 GiB. Timing of a decode step starts before
the model call and ends after `mx.eval` of the new argmax token. The
interval excludes array hashing and bookkeeping. The token fingerprint
covers the first input to the timed loop and the 64 subsequent selections.

To score a **new** run, work in a disposable checkout. Use its own newly
built machine in `machines/` and supply `--raw "$D"` to `growth_replay.py`.
Use the actual revision of the new raw data for `--rev` and a new empty
output directory. Fit and freeze before collecting `test` (replace `fit`
with `test` in the last capture loop). Then build the held-out file and
run the stock scorer with the new files. `growth_report.py` and the
archive tests target this submission.
