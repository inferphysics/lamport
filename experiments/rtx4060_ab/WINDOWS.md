# Reproduce the RTX 4060 experiment

Use the [offline checks](README.md#recheck-in-a-lamport-development-environment)
to review the recorded measurements. The following steps are for regenerating
the files. Use a fresh working directory **outside** the checkout, short paths
and PowerShell 7.4+ (7.7.0 here, including native stdout redirection). Stop on
any failed command. Keep the recorded runs for comparison.

## Host and inputs

- Windows x64, one NVIDIA GeForce RTX 4060, 8,188 MiB visible, driver 610.88,
  CUDA capability 8.9, 24 SMs reported by PyTorch. The Lamport side used Python
  3.13.3 and NumPy 2.5.5. Build the development environment as in
  [CONTRIBUTING.md](../../CONTRIBUTING.md).
- `lamport detect` lacked this GPU in its table at the tested revision.
  [card.py](card.py) passes the captured `nvidia-smi` row (GPU 0, Gen4 ×8)
  and 16,908,730,368 bytes of detected host memory through the same builder,
  with an in-process spec. The [machine](machines/desktop-rtx4060-1.yaml)
  labels the derived rates and efficiencies as assumptions.
- Dense BF16 and FP16 with FP32 accumulation use an estimate of 24 SM ×
  512 FLOP per SM cycle × 2.46 GHz = 30.23 TFLOP/s. FP8 is double that.
  See the [RTX 4060 boost clock](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4060-4060ti/)
  and [NVIDIA Ada white paper, Table 2](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-v2.1.pdf#page=29).
  The latter's 4090 rows imply roughly 512 from 165.2 TFLOP/s at 128 SM and
  2.52 GHz. The [MSI reference for 17 Gbit/s and 128 bits](https://storage-asset.msi.com/datasheet/vga/us/GeForce-RTX-4060-VENTUS-2X-BLACK-8G.pdf)
  gives 272 GB/s. These are estimates for the desktop SKU.
- Put the files from [Qwen/Qwen3-0.6B-Base at da87bfb](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd)
  under `models/Qwen3-0.6B-Base/` inside the working directory. For refitting
  from the published measurements, only `config.json` is needed (SHA-256
  `504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59`).
  To serve, also add `merges.txt`, `tokenizer.json`, `tokenizer_config.json`,
  `vocab.json` and `model.safetensors` (weights SHA-256
  `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba`).

## Work directory and CPU refit

Start in the repository root in an x64 VS 2022 Developer PowerShell with the
Lamport environment active. Set `$work` to the fresh directory above.

```powershell
$root = $PWD.Path
$src = "$root/experiments/rtx4060_ab"
$py = (Get-Command python).Source
$lp = (Get-Command lamport).Source
$model = 'models/Qwen3-0.6B-Base'
Set-Location $work
Copy-Item "$src/*.py","$src/windows-cu132.txt" .
Copy-Item "$src/serve" . -Recurse
$env:PYTHONUTF8 = '1'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
& $py card.py
Copy-Item "$src/training.jsonl" .
```

For a new GPU collection, skip the last line and follow the next section
before the refit. With the supplied data, the following regenerated the
machine, fit report, calibration, plan and two launch files byte for byte
in a separate directory on this host.

```powershell
& $py assemble.py
& $lp calibrate public corpus.yaml --machine desktop-rtx4060-1 --engine vllm `
  --params bw --held-out --json -o calibrations/public/desktop-rtx4060-1.vllm.calib.yaml > fit.json
& $lp plan --model $model --machine machines/desktop-rtx4060-1.yaml --concurrency 8 `
  --context 256 --engine vllm --calibration public --max-model-len 512 -o plan.json
& $py -c "import json,pathlib; from lamport import serve,bench; b=bench.baseline_launch(serve.load('plan.vllm.json')); serve.validate(b); pathlib.Path('baseline.vllm.json').write_bytes((json.dumps(b,indent=2,sort_keys=True)+'\n').encode())"
```

The message `no measured accuracy recorded` concerns the project-wide
index. The CLI loads the local file from the working directory. Verify
the calibration SHA-256 in both plan files and see `fit.json` for errors.
The public URLs in [assemble.py](assemble.py) identify the submitted
training file. For a new collection, point that constant to your published
copy before sharing your own results.

## Windows engine for fresh GPU measurements

Use a **separate** Python 3.12.12 environment. The engine is the
[community Windows port of vLLM 0.34.0+cu132](https://github.com/SystemPanic/vllm-windows/releases/tag/v0.34.0).
The launch profile in Lamport describes upstream v0.34.0. The port, driver
and operating system are relevant to transfer of this result.

[windows-cu132.txt](windows-cu132.txt) records the installed versions with
hashes for the direct wheel URLs. The final package, the Windows QuACK
port, was built separately. Review these external packages before use. This
is the environment used for one specific text-generation path. It leaves
eight declared dependencies of the port unsatisfied (`uv pip check`):
opentelemetry-exporter-otlp, torchcodec, pynvvideocodec, flashinfer-jit-cache
and its sm120f variant, fastsafetensors, humming-kernels and xformers.
The runs below succeeded without them. No model weights or third-party
wheels are in this submission.

```powershell
# uv 0.9.22, MSVC tools 14.44.35207
uv venv --python 3.12.12 --managed-python --no-project env
$engine = (Resolve-Path 'env/Scripts/python.exe').Path
uv pip install --python $engine --no-deps --only-binary :all: -r windows-cu132.txt
Invoke-WebRequest 'https://codeload.github.com/SystemPanic/quack-windows/zip/d2b80b4ba690217bc17a1f21a797301341f5b119' -OutFile q-port.zip
if ((Get-FileHash q-port.zip).Hash -ne 'E874AC481971DF58C34469D41D349A93B9B18149FCF5A9EDBD0FC8914FA081AB') { throw 'QuACK source changed' }
uv pip install --python $engine --no-deps --no-build-isolation ./q-port.zip

# Local runtime layout for this host without a system CUDA toolkit.
$sp = "$PWD/env/Lib/site-packages"
$rt = "$sp/triton/backends/nvidia"
$cuda = "$PWD/cuda"
New-Item -ItemType Directory -Force "$cuda/bin","$cuda/lib/x64" | Out-Null
Copy-Item "$sp/torch/lib/cudart64_13.dll","$rt/bin/ptxas.exe" "$cuda/bin"
Copy-Item "$rt/lib/x64/cuda.lib" "$cuda/lib/x64"
Copy-Item "$rt/include" "$cuda/include" -Recurse
$env:CUDA_HOME = $env:CUDA_PATH = $cuda
$env:CUDA_LIB_PATH = "$cuda/lib/x64"
$env:CC = (Get-Command cl.exe).Source
$env:CL = '/utf-8'
$env:VSLANG = '1033'
$env:VIRTUAL_ENV = "$PWD/env"
$env:PATH = "$env:VIRTUAL_ENV/Scripts;" + $env:PATH
$env:CUDA_VISIBLE_DEVICES = '0'
$env:HF_HUB_OFFLINE = $env:TRANSFORMERS_OFFLINE = '1'
$env:HF_HUB_DISABLE_TELEMETRY = $env:DO_NOT_TRACK = '1'
$env:VLLM_NO_USAGE_STATS = $env:VLLM_DO_NOT_TRACK = '1'
$env:VLLM_HOST_IP = $env:VLLM_LOOPBACK_IP = '127.0.0.1'
$env:VLLM_WORKER_MULTIPROC_METHOD = 'spawn'
$env:VLLM_USE_FLASHINFER_SAMPLER = '0'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:NO_PROXY = '127.0.0.1,localhost'
$env:VLLM_CACHE_ROOT = "$PWD/vllm-cache"
$env:VLLM_CONFIG_ROOT = "$PWD/vllm-config"
$env:TRITON_CACHE_DIR = "$PWD/triton"
$env:CUDA_CACHE_PATH = "$PWD/cu"
$env:FLASHINFER_WORKSPACE_BASE = $PWD.Path
$env:FLASHINFER_CACHE_DIR = "$PWD/fi"
$env:TORCH_HOME = "$PWD/torch-cache"
$env:TORCHINDUCTOR_CACHE_DIR = "$PWD/torch-build"
```

Lamport calls `<engine-bin> serve ...`. With the engine Python as that
binary, [serve/__main__.py](serve/__main__.py) invokes the vLLM CLI with
the same arguments and keeps descendants in a Windows Job Object. This
allows Lamport to terminate the server tree between arms when a virtual
environment redirects Python to another process. Use port 23617 only if
free and run from the experiment directory.

Startup probes exposed problems with the Win32 job name, missing FlashInfer
and QuACK imports, cache paths, CUDA runtime discovery and the default
host compiler for Triton. The optional FlashInfer sampler warm-up also
tried to use an unavailable CUDA compiler. These failures preceded server
readiness. After the [compatibility note](PROTOCOL.md#windows-compatibility-note-before-measurement)
the sampler stayed disabled throughout. A short, separate C=2 pilot with
57 input and 13 output tokens does not enter any estimate.

### Collect a fresh training file

In the fresh directory, use the machine from `card.py` and **no existing**
`training.jsonl`. The dry launch supplies the default flags for calibration.

```powershell
& $lp plan --model $model --machine machines/desktop-rtx4060-1.yaml --concurrency 8 `
  --context 256 --engine vllm --max-model-len 512 -o dry.json
& $py capture.py --engine-bin $engine
```

Run the refit commands above. To repeat just the A/B, use the published
training file and refit or copy the two frozen launch files instead.

### Primary pair, then the reverse pair

```powershell
$common = @('--host','127.0.0.1','--gpu-memory-utilization','0.50','--enforce-eager','--attention-backend','TRITON_ATTN')
$opts = @('--model',$model,'--engine-bin',$engine,'--port','23617','--concurrency','8',
          '--requests','256','--prompt-tokens','192','--output-tokens','64','--seed','40608','--startup-timeout','600')
if ((Test-Path ab.json) -or (Test-Path reverse.json)) { throw 'Keep earlier measurements' }
& $py -c "from capture import check_port; check_port()"
& $lp bench ab plan.vllm.json @opts -o ab.json '--' @common
& $py "$root/experiments/hackathon/score.py" bench ab.json
& $py -c "from capture import check_port; check_port()"
& $lp bench ab baseline.vllm.json --baseline plan.vllm.json @opts -o reverse.json '--' @common
& $py replay.py
```

The score uses only the first pair. The second command exchanges the launch
files. [replay.py](replay.py) puts both ratios back in the same direction.
