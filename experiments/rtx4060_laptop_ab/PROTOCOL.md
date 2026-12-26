# Challenge 1 (`₹2,00,000`) — Pre-Registered A/B Protocol: Weight-to-Host Offload vs Resident KV Admission on 1× RTX 4060 Laptop (8 GB)

## Why This Experiment Matters

Existing single-card Challenge 1 entries (`experiments/rtx4060_ab` #204 and
`experiments/m1_max_ab`) tested `Qwen3-0.6B-Base` well below VRAM capacity,
where Lamport's plan differed from `bench.baseline_launch` only by
`--max-num-seqs 8` (a no-op under an 8-client closed loop).

In contrast, when we model the real host hardware of this laptop — **8 GB GDDR6
(`256 GB/s`) + 16 GB host RAM over PCIe Gen4 ×8 (`15.75 GB/s`, `uses: [weights]`
matching vLLM's `--cpu-offload-gb`)** — Lamport's planner produces a **100%
realisable (`realisable: true`, `unrealised: []`)** architectural split at the
KV-capacity boundary of `Qwen3-0.6B-Base` (`BF16` weights + `BF16` KV):

- **Model**: `Qwen/Qwen3-0.6B-Base` (pinned commit `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`)
- **Planned workload**: `C = 28`, `context = 2048` (`--max-model-len 2048`, e.g., `--prompt-tokens 1920 --output-tokens 128`)
- **Lamport plan (`plan.vllm.json`)**:
  `--tensor-parallel-size 1 --max-num-seqs 28 --max-model-len 2048 --dtype bfloat16 --kv-cache-dtype bfloat16 --cpu-offload-gb 0.56`
  (uncalibrated prediction: **49.31 ms/token**, **568 tok/s**)
- **Vendor baseline (`bench.baseline_launch`)**:
  `--tensor-parallel-size 1 --max-model-len 2048 --dtype bfloat16 --kv-cache-dtype bfloat16`
  (keeps all weights resident in VRAM; relies on vLLM's default scheduler and paged-attention KV admission/preemption)

This directly tests an **unmeasured Lamport planner mechanism**: static
weight-to-host offload (`--cpu-offload-gb`) to guarantee worst-case `C × L` KV
residency vs vLLM's dynamic resident-weight serving on an 8 GB GPU.

## Pre-Registered Hypotheses & Honesty Rule

1. **Primary hypothesis (stated before any GPU run)**:
   - Under realistic closed-loop serving (`--prompt-tokens 1920 --output-tokens 128`,
     `C = 28`), Lamport's `--cpu-offload-gb 0.56` trades per-step PCIe weight
     streaming overhead (~0.56 GiB / 15.75 GB/s ≈ 35+ ms/step) for guaranteed
     28-sequence KV residency.
   - If vLLM's vendor baseline (`--gpu-memory-utilization` fixed identically on
     both arms, determined in a pre-scored startup-only compatibility probe so
     both arms boot cleanly on Windows desktop without OOM) can serve `C = 28`
     via dynamic batch admission without catastrophic KV thrashing, **we expect
     Lamport's `--cpu-offload-gb` plan to be substantially SLOWER than the
     resident vendor baseline** (a genuine, actionable finding against static
     weight offloading on single-GPU KV-pressure workloads!).
   - Conversely, if the vendor baseline suffers severe KV preemption stalls
     under 28 concurrent 2k-token requests, `--cpu-offload-gb` could stabilize
     tail latency or throughput.
2. **No cherry-picking / no re-rolling**: Whatever sign or magnitude emerges
   (gain, null, or large loss), the first valid primary run is reported verbatim
   as the scored Challenge 1 entry (`ab.json`).

## Experimental Design (Balanced Order + Repeatability Controls)

- **Shared Windows serving constraints** (identical on both arms, matching
  `experiments/rtx4060_ab/PROTOCOL.md` where needed for `vllm-windows 0.34.0+cu132`):
  - Loopback only (`--host 127.0.0.1`), `VLLM_USE_FLASHINFER_SAMPLER=0`
  - Same `--gpu-memory-utilization` (recorded before any scored run; target `0.78–0.82`
    so the ~6.2–6.5 GB budget is physically realistic for an 8 GB Windows laptop),
    same `--enforce-eager`, same `--attention-backend TRITON_ATTN`.
  - AC power enforced (`Win32_Battery.BatteryStatus != 1`) and GPU thermal
    cooldown (`<= 68 C`) before every server launch.
- **Scored workload**:
  - `C = 28` closed-loop clients, `--prompt-tokens 1920 --output-tokens 128`,
    28 warm-ups + `140` measured requests (`5 × C`, CLI default) per arm,
    fixed seed `406028`.
- **Pre-registered run sequence** (all on AC power with fresh server restarts
  and logged GPU telemetry):
  1. **Primary (`ab-dp.json`)**: Default first, Plan second (`DP`) — scored
     directly by `python experiments/hackathon/score.py bench ab-dp.json`.
  2. **Reversed control (`ab-pd.json`)**: Plan first, Default second (`PD`) —
     reported alongside primary to separate true config effect from run-order
     or thermal drift.
  3. **Null/order control (`ab-dd.json`)**: Default vs Default (`DD`) — directly
     measures restart variance and bootstrap CI calibration on this laptop.

## Void Rules (Fixed in Advance)

A run is void ONLY if `comparison.warnings` is non-empty (HTTP errors,
`ended_short > 0`), the server fails to start/load the pinned checkpoint,
AC power disconnects mid-run, or the output JSON is malformed. A slow or losing
plan is NEVER void.
