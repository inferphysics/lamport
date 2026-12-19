# 4x RTX 4090 in one PCIe Gen4 host, measured

[Machine](../../machines/rtx4090x4-measured.yaml) · [Raw samples](raw/raw.json) ·
[Capture](capture.py) · [Replay](replay.py) · [Replay output](replay-output.txt) ·
[Session log](capture-log.txt)

A measured instance of the shipped `rtx4090x4` class: four RTX 4090 24GB in one host, no P2P, host
DRAM shared by the four cards. Use it for memory fit, for the PCIe and node rates, and for the host
tier. It is one host, not a class: `machines/rtx4090x4.yaml` keeps its own class figures (256 GB
class host tier, assumed link rates).

```sh
uv run --no-sync lamport check machines/rtx4090x4-measured.yaml
uv run --no-sync python experiments/rtx4090x4_measured/replay.py
uv run --no-sync python experiments/hackathon/score.py machine machines/rtx4090x4-measured.yaml
```

`replay.py` is CPU-only: no GPU, no download. It re-derives every summary figure from
`raw/raw.json` (its own default, so it runs from the repository root) and its output is the
committed `replay-output.txt`. A fresh capture needs four CUDA GPUs and PyTorch; give it an output
directory so it cannot overwrite the committed evidence:

```sh
python experiments/rtx4090x4_measured/capture.py /tmp/rtx4090x4-raw
python experiments/rtx4090x4_measured/replay.py /tmp/rtx4090x4-raw/raw.json
```

`capture.py` is the session's script reformatted for the repository's lint rules (one import per
line, `functools.partial` instead of closures over loop variables, explicit file encodings). The
sections, the `raw.json` keys and the operations timed are the same; the reformatted copy has not
been re-run on the GPUs.

## What was measured

One rented host, 2026-12-19 08:07-08:11Z, no capture errors (`capture-log.txt`): AMD EPYC 9255 24-core
(48 threads, one NUMA node), 373 GiB DRAM, 4x RTX 4090 24564 MiB, driver 595.112.07, CUDA 13.0,
torch 2.14.0+cu130, `lamport` 0.4.0. Each card is x16; `nvidia-smi` reports link gen 1 at idle with
a maximum of 4, and the measured 26.8 GB/s shows the link is at Gen4 under load.
`torch.cuda.can_device_access_peer` is `False` for all 12 ordered pairs, so no GPU-to-GPU path
bypasses the host.

| Figure in the machine file | Value | Method (raw.json section) |
|---|---|---|
| `device.paths[gddr].read_bytes_per_s` | 921.3 GB/s (885.7-940.7) | FP32 `torch.sum` input-read rate, 128/256/512 MiB on each card, 21 samples each; median of the 12 medians (`gddr_read_sum`) |
| `device.paths[pcie].read_bytes_per_s` | 26.83 GB/s | pinned host->GPU copy, 128/256/512 MiB per card, 21 samples each (`pcie_h2d_d2h`) |
| `device.paths[pcie].write_bytes_per_s` | 26.35 GB/s | pinned GPU->host copy, same sizes (`pcie_h2d_d2h`) |
| `device.paths[pcie].latency_ns` | 6270 ns | median 4 KiB pinned host->GPU copy, driver call included (`pcie_h2d_d2h`) |
| `device.tiers[gddr].capacity_bytes` | 25757220864 | `nvidia-smi` 24564 MiB on 4/4 cards; torch `mem_get_info` 25252724736 B (`capacity`) |
| `device.tiers[host].capacity_bytes` | 50066510848 | `/proc/meminfo` MemTotal 391144616 kB = 400532086784 B, 50% of it over the 4 GPUs (the convention `lamport detect` writes on this host) |
| `topology[node].bytes_per_s` | 22.13 GB/s | `cuda:i->cuda:j` copy, 256 MiB, all 12 ordered pairs, every result verified equal (`d2d_pairs`) |
| `topology[node].hop_ns` | 13120 ns | median 4 KiB copy over the same 12 pairs, host staging included (`d2d_pairs`) |
| `shared_nodes[host_dram].bytes_per_s` | 300.5 GB/s | STREAM 5.10 Triad, 800,000,000-element arrays (6.0 GiB each), OMP 24 of 48 threads (`raw/stream.txt`) |
| `device.compute` | 165.2 TFLOP/s bf16 | Ada whitepaper v2.1 App. A, unchanged; no measured-compute claim |

Also measured, not used as file figures: on-device copy 456.7 GB/s copied (each byte read once and
written once); 4 KiB GPU->host copy 5.86 us; 64 KiB host->GPU 8.73 us; four cards receiving pinned
host data at once 107.4 GB/s aggregate (so the host is not the limit at 4 x 26.8 GB/s); dense BF16
8192^3 matmul 160.4-161.9 TFLOP/s per card.

## Independent checks against published numbers

- **GDDR6X.** The Ada whitepaper v2.1 Table 1 gives 1008 GB/s, and the shipped class file uses it.
  The measured sum-read rate is 921.3 GB/s, 91.4% of the published figure, which is what a real
  read stream against a peak number looks like.
- **PCIe Gen4 x16.** The published rate is 31.51 GB/s (32 GB/s decimal). The measured 26.83 GB/s is
  85% of it. The shipped class file assumed 23.5-26 GB/s from forum copies on other Gen4 cards; this
  host lands at the top of that band, so the assumption was close.
- **Dense BF16 compute.** The whitepaper's 165.2 TFLOP/s against 160.4-161.9 TFLOP/s measured on
  8192^3 per card: 97-98%. The vendor figure is not optimistic for a real GEMM, so the file keeps it
  as `vendor_doc`.
- **Node level.** The shipped class file assumes 12 GB/s. The measured staged peer copy is
  22.13 GB/s, 1.84x the assumption, and an explicit two-leg relay (GPU i -> pinned host -> GPU j)
  measures 13.29 GB/s and 14.9 us. A planner that charges a peer copy as two PCIe legs should use
  the relay figure.

## What is not claimed

- No full-duplex claim: one direction at a time was measured, so `duplex` stays at the schema
  default.
- No GDDR write rate, and no measured compute peak.
- `hop_ns` is a copy latency including the driver call and host staging, not a raw link latency.
- The host tier's per-device share follows `lamport detect`'s convention; the OS does not partition
  DRAM that way.
- Clocks were not locked, and this is one rented host. Each figure's range is in the machine file
  or in `raw/raw.json`.

## Evidence

- `raw/raw.json`: every sample, by section, with `started_utc` and `finished_utc`.
- `raw/nvidia-smi-q.txt`, `raw/nvidia-smi-topo.txt`, `raw/nvidia-smi-pcie.txt`,
  `raw/lspci-nvidia.txt`: cards, topology, PCIe link state.
- `raw/lscpu.txt`, `raw/meminfo.txt`, `raw/free.txt`, `raw/numa.txt`, `raw/cgroup-memory-max.txt`:
  the host. `raw/dmidecode-memory.txt` is the failed attempt (`/dev/mem` is not readable in the
  container), which is why the host memory figure comes from `/proc/meminfo`.
- `raw/stream.txt`, `raw/lamport-detect.txt`, `raw/uname.txt`, `raw/pip-freeze.txt`.
- `capture-log.txt`, `replay-output.txt`: the session log and the replay's output.
