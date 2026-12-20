# Single RTX 3090, resident BF16

[Machine](../../machines/rtx3090-bf16-1.yaml) · [Raw samples](raw/raw.json) · [Capture](capture.py) ·
[Replay](replay.py) · [Replay output](replay-output.txt) · [Session log](capture.log)

Use this single-card profile for memory fit and an optimistic device time. A desktop application,
the CUDA context and an engine need their own memory. The single GDDR tier excludes host offload;
PCIe, peer links, quantized weights and engine calibration are outside the measurement.

This card is not hardware Lamport has: there is no `machines/*3090*` file, no issue or pull request
in this repository mentions a 3090 (GitHub search, 2026-12-19 20:10Z, 0 results), and
`lamport detect` 0.4.0 has no datasheet entry for the RTX 3090. The file is therefore written by
hand from the capture below.

```sh
uv run --no-sync lamport check machines/rtx3090-bf16-1.yaml
uv run --no-sync python experiments/rtx3090_bf16/replay.py
uv run --no-sync python experiments/hackathon/score.py machine machines/rtx3090-bf16-1.yaml
```

`replay.py` is CPU-only: no GPU, no download. It re-derives every summary figure from
`raw/raw.json` (`raw/raw.json` next to itself, so it runs from the repository root) and its output
is the committed `replay-output.txt`. A fresh capture needs one CUDA GPU and PyTorch; give it an
output directory so it cannot overwrite the committed evidence:

```sh
python experiments/rtx3090_bf16/capture.py /tmp/rtx3090-raw
python experiments/rtx3090_bf16/replay.py /tmp/rtx3090-raw/raw.json
```

## What was measured

One rented host, 2026-12-19 19:48:42-19:49:55Z, no capture errors (`capture.log`): AMD Ryzen 7
5800XT, 8 cores / 16 threads, one NUMA node, MemTotal 65770428 kB, one RTX 3090 24576 MiB, driver
620.70.06, CUDA 13.2 runtime (torch 2.16.0+cu132), `lamport` 0.4.0. `torch.cuda.device_count()` is
1. The card is x16; `nvidia-smi` reports link gen 1 at idle with a maximum of 4, and the measured
25.4 GB/s shows the link is at Gen4 under load.

| Figure in the machine file | Value | Method (raw.json section) |
|---|---|---|
| `device.paths[local].read_bytes_per_s` | 863.5 GB/s (821.5 at 256 MiB, 743.0 at 128 MiB) | FP32 `torch.sum` input-read rate, 512 MiB, 21 samples, median (`gddr_read_sum`) |
| `device.tiers[vram].capacity_bytes` | 25316556800 | device properties and `mem_get_info` both 25316556800 B = 23.58 GiB; `nvidia-smi` 24576 MiB (`capacity`) |
| `topology[node]` | 1 device, no hop | one visible CUDA device, `gpu_count: 1`; no inter-device traffic inside the allocation (`capacity`, `peer_access`) |
| `device.compute` | 71 TFLOP/s bf16, `vendor_doc` | Ampere GA102 whitepaper v2.1 Table 7, dense tensor with FP32 accumulate, unchanged; no measured-compute claim |

Also measured, not used as file figures: on-device copy 419.4 GB/s copied (each byte read once and
written once); 4 KiB host->GPU 6.61 us, GPU->host 6.39 us, 64 KiB 10.86 / 9.79 us; pinned host->GPU
25.31-25.43 GB/s and GPU->host 25.60-25.62 GB/s at 128/256/512 MiB; host memcpy 13.2 GB/s on one
thread down to 11.5 GB/s on twelve; STREAM 5.10 Triad, 3 x 6.0 GiB arrays, 28.05 GB/s at 4 threads;
dense BF16 8192^3 matmul 60.5 TFLOP/s.

## Independent checks against published numbers

- **GDDR6X.** 936 GB/s published (19.5 Gbps over 384 bits). The measured 512 MiB sum-read rate is
  863.5 GB/s, 92.3% of it, which is what a real read stream against a peak number looks like. The
  256 and 128 MiB medians are lower (821.5 and 743.0 GB/s, 87.8% and 79.4%); the file uses the
  512 MiB median, the size the shipped class files and the earlier P97 measurement use.
- **Dense BF16 compute.** The whitepaper's 71 TFLOP/s against 60.5 TFLOP/s measured on 8192^3:
  85.2%. A real square GEMM does not reach the datasheet peak, so the file keeps the vendor figure
  as `vendor_doc` instead of fitting a measured peak.
- **PCIe Gen4 x16.** The published rate is 31.51 GB/s; the measured 25.4 GB/s is 80.7% of it. PCIe
  appears here as a cross-check only; the machine file has no PCIe path.
- **Memory capacity.** The card is sold as 24 GB; the driver reports 25316556800 B (23.58 GiB).

## What is not claimed

- No host tier and no host-DRAM rate: the machine file is device-only. The 64 GB of RAM on this
  rental is not in it.
- No PCIe path, no peer link, no offload entry.
- No GDDR write rate, no measured compute peak, and no calibrated decode/prefill/attention
  efficiencies: `compute.efficiency` keeps the schema defaults.
- No FP8 claim: only BF16 was exercised, so `kv_formats` lists BF16 alone.
- Clocks were not locked, the session was six minutes, and this is one rented host.

## Evidence

- `raw/raw.json`: every sample, by section, with `started_utc`, `finished_utc`, torch and CUDA
  versions, `gpu_count` and per-section seconds.
- `raw/asrun/capture.py.txt`, `raw/asrun/replay.py.txt`: the two script files exactly as they were
  on the rented host, byte for byte, with a `.txt` suffix so the linter leaves them alone.
- `raw/nvidia-smi-q.txt`, `raw/nvidia-smi-topo.txt`, `raw/nvidia-smi-pcie.txt`,
  `raw/lspci-nvidia.txt`: card, topology and PCIe link state. `lspci` shows no `LnkSta`, `dmidecode`
  is empty and `/sys/fs/cgroup/memory.max` is not readable: the host is an unprivileged container.
- `raw/lscpu.txt`, `raw/meminfo.txt`, `raw/free.txt`, `raw/numa.txt`, `raw/cgroup-memory-max.txt`:
  the host, for context only.
- `raw/stream.txt`, `raw/lamport-detect.txt`, `raw/uname.txt`, `raw/pip-freeze.txt`.
- `capture.log`, `replay-output.txt`: the session log and the replay's output.

## Notes on the harness

`capture.py` is the session's script, reformatted for the repository's lint rules (one import per
line, `functools.partial` instead of closures over loop variables, explicit file encodings). The
sections, the `raw.json` keys and the operations timed are the same, and the reformatted copy has
not been re-run on the GPU; the files exactly as they were on the host are in `raw/asrun/`.
`replay.py` is the same replay with the same reformatting: it reads `raw/raw.json` next to itself,
so it runs from the repository root, and its output is the committed `replay-output.txt` byte for
byte. No section was added, skipped or defaulted, and `raw/raw.json` records `errors: {}` and
`gpu_count: 1`. Two fixed strings still refer to the four-card run these scripts come from: the
`capture.py` docstring ("4x RTX 4090 host") and one replay label ("h2d 4 cards concurrent"), which on
this host is a single transfer of 512 MiB. `lamport detect` has no datasheet entry for the RTX 3090,
which is why the machine file was written by hand from the captured numbers.