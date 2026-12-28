# RX 9070 XT read bandwidth and power

[Machine file](../../machines/rx9070xt-1.yaml) · Raw: `raw-0.json` `raw-1.json` `raw-2.json` ·
Capture: `capture.py` · Probe: `probe.cpp` · Replay: `replay.py`

One AMD Radeon RX 9070 XT (Navi 48, `gfx1201`, 16 GB GDDR6) in this workstation, measured
2026-12-28. It measures the card's sustained read bandwidth over a 1 GiB buffer and its power
draw at idle and under that read load. It does not measure compute rates; the compute figures
in the machine file are AMD's published dense matrix rates.

## What was measured

Environment (from each raw file): Linux 7.4.0-5-cachyos, ROCm 10.2.0, Mesa 26.3.3, one
`gfx1201` device (PCI 1002:7550), amdgpu `power1_average` in µW.

| Figure | Value | Method |
|---|---|---|
| Read bandwidth | median of 20 × 1 GiB read passes = **632.9 GB/s** | `probe.cpp` read kernel, 1024×256 threads, `hipEventElapsedTime` per pass, last 15 of 20 passes (first passes are warm-up) |
| Idle power | median of 30 × 1 Hz samples = **27 W** | `power1_average` before any load |
| Sustained-read power | median **180 W** (max 181 W) | `power1_average` sampled every 0.25 s during a 20 s continuous read loop |
| Memory capacity | 16 GB (decimal) | AMD product page; the driver exposes 16.0 GiB of VRAM |

AMD's product page lists memory bandwidth "up to 640 GB/s". The measured 632.9 GB/s is 1.1% below
it — consistent with the page, and the reason the machine file's `gddr` path reads 632.9 GB/s
(`measured`) with the vendor figure recorded in the comment. Board power is AMD's "Typical
Board Power 304 W"; the measured 180 W is a memory-bound load, not the card's power limit.

## Trust check

The one published number this profile can be checked against directly is AMD's "Memory
Bandwidth up to 640 GB/s": the measured 1 GiB streaming read is **632.9 GB/s** (median of the
three captures, range 632.7–633.6), 1.1% below the published figure. No published vLLM or
SGLang measurement for this SKU with a configuration the planner models was found, so the
compute rates stay as AMD's published dense matrix rows and are not independently checked here.

## Reproduce

```sh
hipcc -O3 --offload-arch=gfx1201 experiments/rx9070xt/probe.cpp -o experiments/rx9070xt/probe
python experiments/rx9070xt/capture.py --out /tmp/raw.json     # ~55 s: 30 s idle + 20 s load
python experiments/rx9070xt/replay.py /tmp/raw.json            # the summary lines below
```

`capture.py` finds the card by PCI ID 1002:7550 and reads only its hwmon `power1_average`; it
does not change clocks, power limits or any other device setting.

## Replay output (CPU only, no GPU)

`replay.py raw-0.json raw-1.json raw-2.json` re-derives the numbers above from the committed raw
files and writes the same lines the scorer reads:

```text
read GB/s: 632.9 (median of 20 passes, last 15)
idle W: 28.0
load W median: 180, max: 183
```

## Limits

- Read-only streaming only: writes, mixed traffic, latency, and the 64 MB Infinity Cache's
  effect on small working sets are not measured.
- One clock/power state per run; the card was idle before each capture and the display is not
  driven by it (it is headless on this box).
- Power is board input (`power1_average`), not per-rail, and the 20 s read load is not the card's
  maximum.
