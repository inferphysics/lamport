# Cost model

Version 2, 2026-12-05. Fixes review findings F1, F2, F4, F5, F7 and F8.

The cost model is the single source of truth for the planner, admission tables and the simulator.
- **Production implementation:** `lamport-core` (Rust).
- **Test oracle:** the NumPy reference model (`python/lamport/reference/`). Both must agree on the golden vectors.

## 1. State and notation
A **state** is:
- the decode batch: requests `i` with contexts `c_i`;
- the prefill tokens in the step;
- expert popularity `p_e` per MoE layer (Σ_e p_e = k for top-k routing);
- the speculative settings (draft length `k_s`, acceptance rate `a`).

Per device, after the split:
- `b(class)`: bytes of a tensor class;
- `f_t(class)`: fraction in tier `t` (realisable granularity from the machine file and target);
- `path(t)`: the access path of tier `t` (local memory bus, PCIe, C2C, network);
- `bw_path`, `lat_path`: path bandwidth (per direction if full duplex) and latency.

## 2. Bytes read per step depend on the state (F1)

```
read(dense weights)        = b
read(MoE expert e)         = b_e · P(e touched) ,  P(e touched) = 1 − (1 − p_e/k)^(k·T)
                             T = tokens in the step routed through the layer (decode B·(1+k_s) + prefill n)
read(shared expert)        = b
read(KV, full attention)   = Σ_i kv_tok · c_i
read(KV, sliding window w) = Σ_i kv_tok · min(c_i, w)
read(KV, sparse top-k_a)   = Σ_i kv_tok · min(c_i, k_a)  + index/selector bytes
read(KV, MLA)              = Σ_i latent_tok · c_i
```

- **Uniform routing** is the default when no popularity is given. **Skewed routing** comes from the workload (EPLB statistics or traces).
- **Placement weights each byte by its access probability.** The tier objective is Σ_bytes P(access)·b/bw. So hot experts go to fast tiers and cold experts to slow ones; dense bytes have P = 1.

## 3. Time per layer group, per device

**Reads.** Tiers that share a path add; different paths run in parallel:
```
t_path   = Σ_{t on path} read_t / bw_path(direction)   + lat_path · dependent_round_trips
t_read   = max_path t_path
```
This replaces the global `parallel_reads` flag. One GPU reading HBM and host memory over PCIe = two paths. A chip whose SRAM and DRAM share one port = one path.

**Compute.** FLOPs use **active** parameters:
```
flops = 2 · active_params · T + attention_flops({c_i}, n)
t_comp = Σ_kind flops_kind / (peak[fmt] · eff_kind(shape))   kind ∈ {decode, prefill, attention}
```
Attention efficiency depends on the context **distribution** (split-KV kernels), not only Σc. `eff_attention` is calibrated as a function of (max c, mean c, batch).

**Layer:**
```
t_layer = max(t_read, t_comp) + overhead_layer
```

## 4. Step, pipeline and speculative decode (F5, F8)
```
t_stage(s) = Σ_{l in s} (t_layer + t_sync_l)                 # per pipeline stage
t_cpu(B)   = c0 + c1·B                                       # scheduler, sampler, detokenise (calibrated)
```
**Pipeline parallel**, with `G ≥ 1` in-flight groups of `B_g` requests:
```
cycle      = max( pp · max_s t_stage(s) ,  Σ_s t_stage(s) + Σ hops ) + t_cpu
TPOT       = cycle / tokens_per_step
throughput = G · B_g · tokens_per_step / cycle
```
- With `pp = 1`: `cycle = t_stage + t_cpu`.
- Latency and throughput are separate objectives; the planner optimises the one the goal asks for (P4).

**Speculative / MTP decode.** One verify step processes `1 + k_s` tokens per request. `tokens_per_step = (1 − a^(k_s+1)) / (1 − a)` accepted tokens on average. Draft model cost is added as its own layer groups.

## 5. Sync
```
t_sync = Σ_ops  α_level · hops(alg) + bytes_msg / β_level · factor(alg)
```
- EP all-to-all uses the **max** over devices of the routed tokens (skew), not the mean.
- The algorithm is chosen per level and message size.

## 6. Moves and contention (F8)
- Every transfer has a **deadline**:
  - demand reads: now;
  - prefetch for layer l+k: the start of layer l+k;
  - offload and promotion: none.
- Bandwidth on a path goes to the earliest deadline first, and best-effort traffic uses the remainder. So "prefetch" and "demand" are deadline classes, not separate priorities.
- Prefetch staging buffers take fast-tier capacity, which couples prefetch depth to placement. Both are decided together.
- Full-duplex links have separate read and write budgets.
- **Restore vs recompute** for a prefix of `c` tokens: restore if `t_move(kv(c))` < prefill time of `c` tokens.

## 7. Feasibility bound for streaming (F2)
Bytes that can stream over a path per decode step, with perfect overlap:
```
X_max = bw_path · (TPOT_target − t_fast_reads − t_comp − t_cpu)
```
- Reported in every plan and checked before placement.
- **Example:** an H100 over PCIe Gen5 (~50 GB/s achieved) at a 20 ms target streams ≤ ~1 GB per step. One Llama-3.1-8B request at 32k context has 4 GiB of KV.
- So on PCIe, streaming decode of dense KV is infeasible at interactive targets, and Lamport's PCIe value is **capacity tiering**. Streaming is evaluated for NVLink-C2C (~450 GB/s per direction on GH200), sparse attention and memory-centric chips.

## 8. Time to first token and tail latency (F7)
```
TTFT = t_queue + t_restore + Σ_chunks t_step(chunk with concurrent decode) + t_first_decode
t_restore = (prefix bytes in slow tiers) / bw_path · (1 − overlap)
```
- **p99 is not a multiplied mean.** p50 and p99 TTFT/TPOT come from the **event simulator**, run on the engine's scheduling rules (token budget per step, chunk size, preemption, restores) with `t_step` from §3–4.
- **Admission tables** are built from simulation, and include the cost a new request's prefill imposes on running decodes.
- The **per-step token budget** is derived from TPOT slack: chunk tokens allowed = the largest `n` with `t_step(B, n) ≤ target`.

## 9. Lower bounds (F4)
Bounds are **per objective**, and valid for every plan in the declared space.
- **Throughput** on N devices:
  ```
  t_tok ≥ max( Σ read_bytes(state) / Σ_devices Σ_paths bw_path ,  Σ flops / (N · peak) ) / tokens_in_step
  ```
- **Latency per user:** the minimum over feasible device counts `n ≤ N` of `max(read_bytes / Σ_paths bw (n devices), flops / (n·peak))`. Sync is added only when `n > 1`, and then at the minimum single-hop latency of the smallest group that fits.
- Bounds use state-dependent bytes (§2), so MoE bounds use expected touched experts.

## 10. Calibration parameters

| Parameter | Fitted from | Notes |
|---|---|---|
| `eff_decode`, `eff_prefill`, `eff_attention(shape)` | microbenchmarks over batch × context × chunk grids | separate per kind |
| `overhead_layer`, `c0`, `c1` (CPU per step) | small-batch decode traces | dominant at small batch (TaxBreak 2026) |
| α/β per level, EP skew factor | ping-pong, collective sweeps, routed-token traces | |
| path bandwidth per direction, contention curves | concurrent copy + compute runs | |
| restore `overlap` | engine restore traces | 0 by default |
| speculative acceptance `a` | engine metrics | per model and workload |

- **Damping:** online recalibration uses exponential smoothing, changes each parameter by at most 10% per minute, and freezes when measured error exceeds 25% (O5).
- **Uncertainty:** each calibrated value has a confidence interval. The planner uses it for robustness tie-breaking (P17).

## 11. Accuracy targets
- TPOT ≤ 15% error for dense and MoE; TTFT ≤ 20% in v0.1, ≤ 15% in v0.2.
- Ranking ≥ 95% correct for pairs with a predicted gap > 20%.
- Plans within the error band are ties (P17).

## 12. Properties tested (N14)
- Monotone: time doesn't decrease with B, c or bytes in slow tiers, and doesn't increase with bandwidth.
- Bound ≤ prediction for every plan.
- Rust = reference within 1e-9 relative on the golden vectors.
