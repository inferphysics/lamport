# 0009: Narrow Lamport to a deployment planner and sizer

- **Status:** accepted, 2026-12-05. Supersedes the runtime parts of 0004, 0005 and 0006.
- **Context:** the Phase 1 headroom test (`headroom-report.md`, pre-registered in `headroom-test.md`) measured each part of Lamport against strong baselines.

| Part | Result | Bar |
|---|---|---|
| Split and card-count search vs vendor rules | 1.58× median; ≥ 1.3× in every sensitivity sample; grows with link latency | — |
| MoE expert placement | 1.18–2.40× (memory-centric); 1.76–2.06× on 8× H100 (EP/DP vs TP=8) | 1.15× |
| Tier placement for dense models, vs a good uniform split | 1.01× | 1.15× |
| Runtime re-planning on memory-centric chips (Q3-HAL, L2) | 1.00–1.06× at valid loads | 1.15× |
| Routing, admission and CPU-tier KV on PCIe GPUs (Q3-GPU) | capacity 0.06× / 0.34× / 1.00×; GDSF 11–54% fewer hits than ARC | 1.3× (N9) |

- **Decision:** Lamport is a **deployment planner and sizer**: given a model, a machine and a workload, it chooses the split, the card count and the expert placement, sizes hardware before silicon, and exports the plan as engine or vendor settings. Applying a plan stays static (launch settings through documented controls).
- **Kept:** specs and machine files; the cost model; split search; the placement MILP (its value is MoE expert placement); ties and shape buckets; plan IR and vendor-neutral export; `lamport plan`, `lamport size`, `lamport calibrate`; the HAL at L0 (and L1 as compiler hints if a pilot asks); the GPU validation backend for measuring the cost model; `lamport serve` as a launcher that writes engine config from a plan.
- **Dropped:**
  - The runtime layer: controller, pool sizing at runtime, workload estimation, table publishing, re-plan worker (`runtime-deployment.md`).
  - llm-d plugins and the Lamport router: admission, TPOT scorer, rendezvous affinity, pools and sessions (`kv-policy.md` §3–5, decision 0006).
  - The engine CPU-tier KV policy (GDSF, `kv-policy.md` §2) and the upstream `req_context.tags` PR that served it. The code moved to `experiments/headroom/gdsf.py` so the results reproduce.
  - HAL L2 (moves, collectives, migrate) and runtime moves (`hal.md` §1, `kv-policy.md` §6).
  - Claims of gain from dense-model memory-budget placement.
  - Machine-file `move_windows` and the cost model's restore-vs-recompute choice: both only serve runtime moves (requirements P1, P19).
- **Not removed:** the cost model's static modelling of cold-expert tiers, KV in slower tiers and restore costs. It's part of evaluating a static plan, and the MoE results depend on it.
- **What would reopen a dropped part.** Each needs a new pre-registered test that passes its bar:
  - Runtime re-planning: a vendor workload with large, slow batch swings on an SRAM-scarce chip (the one direction that reached 1.06×).
  - Routing: a load bound in predicted prefill tokens and candidates scored by predicted TTFT/TPOT, beating least-loaded routing on capacity by ≥ 1.3×.
  - CPU-tier policy: a trace where it beats ARC on hits and on capacity.
- **Consequences:**
  - Lamport becomes a compile-time and capacity-planning tool, not "orchestration under vLLM/SGLang". Positioning, README and architecture change accordingly.
  - Buyers are deployment and platform engineers choosing configurations, and accelerator vendors sizing silicon and customer deployments.
  - The GPU MoE split gain is uncalibrated (checks C-70B and C-MoE fail) until the GPU validation run.
