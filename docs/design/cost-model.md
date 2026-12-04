# Cost model: decode, prefill, mixed batches, KV moves

Status: draft, 2026-12-05. Extends `architecture.md` §3.2 with prefill, time to first token and mixed batches.

## 1. Notation
- `P_l`: weight bytes of layer group `l` per device (after split).
- `kv_l(c)`: KV bytes per request at context `c`, per device.
- `B`: decode requests in the step, with contexts `c_i`.
- `n`: prefill tokens in the step (one chunk or several).
- `f_tier`: fraction of a tensor class in each tier.
- `bw_t`, `share_t`: tier bandwidth and the share left after other traffic.
- `peak[fmt]`, `eff_dec`, `eff_pre`: peak compute and calibrated efficiencies (separate for decode and prefill).

## 2. One step, per device, per layer group

```
bytes_t   = Σ_class f_t(class) · P_l(class)                       # weights in tier t
          + Σ_i kv_on_t(i)                                         # decode KV in tier t
          + kv_read_prefill_t                                      # prefix KV read by prefill chunks
t_read    = max_t ( bytes_t / (bw_t · share_t) )   if tiers are read in parallel
          = Σ_t ( bytes_t / (bw_t · share_t) )     if they share one path (machine-file flag)
flops     = 2 · params_l · (B + n)                                 # linear layers
          + attn_flops(B decode tokens over c_i, n prefill tokens over their contexts)
t_comp    = flops_dec / (peak · eff_dec) + flops_pre / (peak · eff_pre)
t_layer   = max(t_read, t_comp) + overhead_l
t_step    = Σ_l (t_layer + t_sync_l) + bubble(pp, microbatches)
```

- **Decode-only step** (`n = 0`): memory-bound in almost all cases, as in v0.1.
- **Mixed step** (chunked prefill alongside decode): the chunk's linear-layer FLOPs reuse the weights already read for decode, so they are nearly free until `t_comp` exceeds `t_read`. The model shows the chunk size where prefill starts to slow decode. That size is a planner output (engine flag `max_num_batched_tokens` / chunk size).
- **Prefill-only step:** compute-bound for long prompts; weights read once per chunk.

## 3. Time to first token

```
TTFT = t_queue + t_restore + Σ_chunks t_step(chunk) + t_first_decode
t_restore = bytes of reused prefix KV in slow tiers / (bw_link · share) · (1 − overlap)
```
- `overlap` = 0 when the engine restores the whole prefix before compute (vLLM/SGLang today, capacity tiering). It is calibrated above 0 when layer-wise loading overlaps compute.
- Prefix-cache hits subtract the cached tokens from the chunks.
- **Disaggregated prefill/decode** (v0.3): TTFT adds `t_transfer = KV bytes / link bandwidth` (minus layer-wise overlap).

## 4. Queueing
- **Fixed cells** (planner, admission tables): no queue; steady state at a given batch and context mix.
- **Traces:** an event simulator steps the engine's scheduling rules (token budget per step, chunk size, preemption) with `t_step` from §2. TTFT and TPOT distributions come from the simulation, not from a formula.
- **Admission table:** precomputed `t_step(B, Σc)` on a grid, with p99 from a calibrated spread factor.

## 5. KV moves
```
t_move(bytes, src→dst) = latency_link + bytes / (bw_link · share_link)
```
- Moves share links with demand reads. `share` comes from the contention model: demand first, prefetch gets the rest, calibrated per machine.
- **Restore vs recompute** of a prefix of `c` tokens: restore if `t_move(kv(c))` < prefill time for `c` tokens.

## 6. Calibration parameters

| Parameter | Fitted from | Notes |
|---|---|---|
| `eff_dec`, `overhead_l` | Decode microbenchmarks (batch × context grid) | Overhead dominates at small batch |
| `eff_pre` | Prefill runs at several chunk sizes | Separate from decode |
| α/β per topology level | Ping-pong and collective sweeps | |
| `share_t` contention curves | Concurrent copy + compute runs | |
| `overlap` for restore | Engine restore traces | 0 by default |
| p99 spread factor | Measured TPOT distributions | Per machine and engine |

Calibrations are stored as in `machine-file.md` §4.

## 7. Accuracy targets
- Decode TPOT ≤ 15% error (N4).
- Prefill/TTFT ≤ 20% error in v0.1, ≤ 15% by v0.2.
- Ranking of plans correct in ≥ 80% of pairs.
