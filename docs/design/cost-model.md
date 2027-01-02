# Cost model

Version 3, 2026-12-05.

The cost model is the single source of truth for the planner, admission tables, sizing and the simulator.
- **Production implementation:** `lamport-core` (Rust).
- **Test oracle:** the NumPy reference model (`python/lamport/reference/`). Both must agree on the golden vectors.
- **Monte-Carlo checks:** formulas marked † are also checked against Monte-Carlo simulation in the tests.

## 1. State and notation
A **state** is:
- the decode batch: requests `i` with contexts `c_i`, in `G` in-flight groups of `B_g` requests;
- the prefill tokens per step;
- expert popularity `p_e` per MoE layer: the per-token probability that expert e is selected, with Σ_e p_e = k for top-k routing;
- the speculative settings: draft length `k_s`, per-position acceptance rates `a_1..a_ks`.

Per device, after the split:
- `b(class)`: bytes of a tensor class;
- `f_t(class)`: fraction in tier `t`, rounded to what the target can realise;
- `path(t)`: the path tier `t` is read through.

Paths form a **tree with capacities**: per-device paths, plus shared nodes such as host DRAM, a PCIe switch, or a NIC (`machine-file.md` §2).

## 2. Bytes read per step (state-dependent)

```
read(dense weights)        = b
read(MoE expert e)         = b_e · P(e touched)                                 †
    P(e touched)           = 1 − (1 − p_e)^T_eff
    T                      = tokens reaching this EP group in the step
                           = Σ over DP-attention ranks feeding the group of (B_r · (1 + k_s) + n_r)
    T_eff                  = ρ · T,  ρ ∈ (0, 1] calibrated from routed-token traces
                             (tokens of one request and draft tokens route in correlated ways)
read(shared expert)        = b
read(KV, full attention)   = Σ_i kv_tok · c_i
read(KV, sliding window w) = Σ_i kv_tok · min(c_i, w)
read(KV, sparse top-k_a)   = Σ_i (kv_tok · min(c_i, k_a) + idx_tok · c_i)       # the indexer reads every token's index key
read(KV, MLA)              = Σ_i latent_tok · c_i
```

**Slowest EP device:** the step waits for the device with the most touched-expert bytes:
- per-device bytes come from the expert-to-device map;
- step time uses `E[max_d bytes_d]`, computed by a normal approximation of each device's sum (mean and variance from `P(e touched)`), with a Monte-Carlo check †.

**Placement weights each byte by its access probability.** The tier objective is Σ_bytes P(access)·b/bw.

**Cold experts in slow tiers:**
- Which experts a layer needs is known only after its gate runs, so a fetch of a cold expert **can't be prefetched**.
- Each layer adds `P(any miss in layer) · (lat_path + E[missed bytes]/bw_path)` to the critical path, where `P(any miss) = 1 − Π_{e cold}(1 − P(e touched))`.
- Cold-expert tiering is realisable **only in HAL mode**. The plan IR marks it `realisable: false` for vLLM/SGLang. On GPUs, the planner decides EP degree and hot-expert replication only.
- Popularity uses the same window as the engine's runtime rebalancing (EPLB), so the tier map is consistent with expert moves.

## 3. Time per layer group, per device (layerwise kind)

**Reads.** Tiers on the same path add; different paths run in parallel; shared nodes cap the sum over all devices that use them:
```
t_path = Σ_{t on path} read_t / bw_path(direction) + lat_path · dependent_round_trips
t_read = max over paths and shared nodes of (bytes through it / its bandwidth)
```

**Compute** uses active parameters:
```
flops  = 2 · active_params · T + attention_flops({c_i}, n)
t_comp = Σ_kind flops_kind / (peak[fmt] · eff_kind(shape))     kind ∈ {decode, prefill, attention}
```
Attention efficiency depends on the context distribution (max c, mean c, batch).

**Layer:**
```
t_layer = max(t_read, t_comp) + overhead_layer + t_cold_miss
```

## 4. Memory-centric semantics
The machine file's `cost_kind` selects the step model.

| Kind | Chips | Step model |
|---|---|---|
| `layerwise` | GPUs, most accelerators | §3: layers run one after another on each device |
| `dataflow` | SambaNova SN40L-style spatial pipelines | Layers are mapped to on-chip stages that run concurrently. Per stage: `max(t_read, t_comp)`; per step: `max_stage` + fill/drain. Reconfiguration between graphs is costed from the machine file (`reconfig_ns`) |
| `in_memory_compute` | d-Matrix Corsair-style (`weights_bound_to_compute: true`) | Weights in compute memory have **no read cost**; their time is compute at array efficiency. Weights that don't fit stream from the next tier into compute memory (a read cost on that path). KV is read normally |

These are added to every kind:
- **Shape buckets and padding:** if the machine declares `shape_buckets` (compiled batch × sequence shapes), every state is rounded up to its bucket. Time is computed at the padded shape, and admission uses buckets. Waste from padding is reported.
- **Static move windows:** *dropped by decision 0009.* They constrained when runtime moves start; static plans make none.
- **Multi-model residency** (SN40L's main use case; `lamport pd --mix`, `lamport plan --mix`; code in `residency.py` and `polling.py`). Several models share one machine, so they share its time, not just its memory.
  - **Machines.** Only a machine whose device declares `device.multi_model` (`hot_tier`, `store_tier`, `source`; SN40L: HBM and DDR, arXiv 2405.07518v2) can be sized for a mix: the hot tier holds the active model, the store tier holds every model. A machine without it is refused, since nothing says how it holds several models.
  - **Each model alone.** It is sized on a copy of the machine whose store tier may hold neither weights nor KV (the vendor rule is "KV cache always in HBM"), so its plan keeps everything in the hot tier, as it does while active. Its footprint is read from that plan (`capacity_used` with one token in flight), not taken as an even share of the devices. A model that has no layout meeting the targets there, or whose weights do not fit the store tier beside the others, is reported `DOES NOT RUN` with the reason, and the other shares are renormalised. If the model being sized does not run, the command fails.
  - **Switching.** Making a model active copies its per-device weights from the store tier to the hot tier at the slower of the two tiers' read bandwidth, plus `reconfig_ns`. `--reconfig-ms` tries another value (printed as assumed); with neither, reconfiguration is costed as zero and the output says so.
  - **One server, many models.** The machine serves one model at a time, everything queued for it (exhaustive service), then switches. With total rate `R`, shares `p_i` and `mu_i` the rate model *i*'s pools sustain within its targets, `rho_i = p_i R / mu_i` and the cycle is `C = S / (1 - rho)` with `S` the switch-in times. The weighted sum of mean waits `sum rho_i W_i` is exact (pseudo-conservation law; `polling.py`). A single model's wait follows by taking the others' waits as at least their own M/D/1 wait plus half the time the server is away; this is an estimate, checked against a simulated server in `tests/python/test_polling.py` (1.0x to 2.0x the simulated mean across seven load shapes, 0.985x in one gated-service case). The simple readings `W <= C` and `W <= intervisit` are false at high load and are not used.
  - **TTFT.** A model's wait for the server, less its own M/D/1 queue (the pools' queueing already counts that), is taken off its TTFT target before its pools are sized; because that shrinks what the pools sustain, which raises `rho`, which lengthens the wait, the two are solved together, and the largest total rate with a solution is found by bisection. The target is reported as given, and the wait is shown next to it.
  - **Not covered.** No `--tail`, `--simulate`, `--engine`, `--deployment`, `--target-rps` or `--decode-machine` with `--mix` (they are refused). Waits are means, not P99. Exhaustive service means a decode is not paused mid-request, so there is no TPOT stall; a machine that switches per batch would pause decodes, and is not modelled. The estimate was within 1.5% on gated service in one case and is not a proven bound. `plan --mix` does not size the mix: it plans each model on the hot tier and gives its footprint, switch-in time and cold-start TTFT, and writes `<plan>.mix.json`.

## 5. Step, pipeline and speculative decode

**Per stage and CPU:**
```
t_stage(s, B_g) = Σ_{l in s} (t_layer(B_g) + t_sync_l(B_g))
t_cpu(B_g)      = c0 + c1·B_g        # per micro-batch: schedule, sample, detokenise (serial in the engine)
```

**Pipeline parallel.** `pp` stages; `G` in-flight groups of `B_g` requests:
```
cycle = max( G · (max_s t_stage(s, B_g) + c_stage),                       # device stage bottleneck
             G · t_cpu(B_g),                                              # host scheduler as its own stage
             Σ_s t_stage(s, B_g) + Σ_{s<pp} hop_s + hop_return + t_cpu(B_g)
               + (pp − 1) · c_stage )                                     # one group's autoregressive loop
c_stage = c0 in engine mode with pp > 1, on non-dataflow machines; else 0
TPOT_mean  = cycle / tokens_per_step
throughput = G · B_g · tokens_per_step / cycle
```
- Each stage, and the engine's serial scheduler, serves all G groups per cycle. The last term is the loop that one group must complete before its next token.
- With `pp = 1` and `G = 1`, this reduces to `t_stage + t_cpu`.
- **Per-stage engine overhead** (`c_stage`, decision 0013). An engine runs every pipeline stage as its own worker step: in vLLM v1 each PP rank runs `execute_model` and waits for the previous stage's tensors. So every extra stage pays the engine's fixed step overhead in series. HAL backends and dataflow machines, whose stages aren't engine workers, don't pay it. Measured on 4× H100 SXM (vLLM 0.32, Gemma-3-1B), each extra stage cost about 2.2 ms against a calibrated `c0` of 1.2 ms, so the term is still optimistic.
- `G` and `B_g` are **decision variables**, constrained by per-stage KV capacity (each stage holds the KV of all `G·B_g` requests for its layers).
- Property test: throughput is non-decreasing in G until the stage bound binds.

**KV capacity with a probability** (`lamport plan --workload W --kv-probability p`).
- **Why it's needed.** A workload's steady-state batch is `B` stratified quantiles of one request's context, so its total KV is the *mean*. A real batch is `B` requests drawn independently, and its KV fluctuates around that mean. A plan sized to the mean overflows on about half its steps, and the engine then preempts and recomputes.
- **What changes.** With `p`, each rank's stored KV for each layer is the `p`-quantile of the sum of `eff(C)` over its `n` requests, where `C` is one request's steady-state context. Read time stays at the mean: the reserve is capacity, not bandwidth.
- **The quantile.** The normal approximation with the second-order Cornish-Fisher correction for the sum's skewness and excess kurtosis.
  - **Full-attention layers** use the exact moments of `C = P + U·O`. `C` is length-biased by `O`, because a request holds its slot while it decodes, and `U` is uniform over the decode. The moments come from the raw moments of the prompt and output lengths: closed form for a lognormal, exact for samples and observed pairs. No binning is involved, so a heavy tail keeps its variance.
  - **Windowed and chunked layers** store at most the window, so they use 256 equal-mass quantiles of `C`, with the quantile clamped to `[n·min, n·max]`.
- **It flows everywhere.** The placement MILP's capacity rows use the same stored bytes, so placement, feasibility and the split search all respect it.
- **Checked against the workload's own sampler** (`tests/python/test_kv_reserve.py`). Requests are drawn by output length, each at a uniform point of its decode, and summed over `n`. The 99% quantile covers:

  | Workload | n = 4 | n = 64 |
  |---|---|---|
  | Azure conversation and code | 0.991–0.995 | 0.991 |
  | Mooncake conversation and tool-agent | 0.999 | 0.993 |

  At 90% every case is within about two Monte Carlo standard errors.
- **A heavier tail needs more.** KV held above the mean at 64 requests:

  | Workload | p = 0.9 | p = 0.99 | p = 0.999 |
  |---|---|---|---|
  | Azure conversation | 9% | 18% | 26% |
  | Azure code | 13% | 26% | 36% |
  | Mooncake tool-agent | 22% | 49% | 77% |
  | Mooncake conversation | 28% | 69% | 118% |
- **The bins understated the tail.** An earlier version took the moments from binned lengths, which understates a heavy tail's variance by about 5%; on Mooncake, 99% then covered only 98%.
- **Assumption:** requests are independent. Bursts of correlated long requests (one user's session) are not modelled.

**Speculative / MTP decode.**
```
tokens_per_step = 1 + Σ_{j=1..k_s} Π_{i≤j} a_i          # per-position acceptance, no i.i.d. assumption
t_draft         = k_s · t_step(draft or MTP module, B)   # k_s sequential draft passes
```
- The verify step processes `B·(1+k_s)` tokens. On MoE models the verify tokens route to more experts, so at small batch the step grows faster than with dense models.
- **Acceptance is an input** (`--spec-k`, `--acceptance` on `plan`, `pd` and `size`), reported as given in the plan IR's `speculative` block. It depends on the drafter and the traffic; Lamport doesn't predict it.
- **Drafter (#271):** a separate draft model (`--draft-model`, same vocabulary), else the model's MTP layers; with neither, speculation is refused rather than costed with a head-only draft. A draft pass costs the draft model's layers and its own head at the plan's TP and DP, or the MTP layers and the shared head. Both run on the last pipeline stage.
- **Drafter memory:** with speculation on, the last stage stores the drafter's weights, its KV for every request, and a draft model's embedding and head. It is one placement unit, `placement["draft"]`: the placement MILP chooses its tier (one that takes both weights and KV), and charges `k_s` passes of `max(compute, reads per path and node)` with the drafter's layers summed first. That makes the MILP's draft term a lower bound on the evaluated draft time (the step costs each layer exactly), so the objective no longer equals `cycle − t_cpu` when speculating. The split search's lower bounds leave the drafter out, which keeps them valid.
- **Not yet:** engine launch flags (vLLM `--speculative-config`, SGLang `--speculative-*`), and the request simulator and P99 tail planner, which emit one token per step (`pd --spec-k` refuses `--simulate`, `--tail` and `--mix`).
- **Validation** (`experiments/speculative/`): DeepSeek-V3 MTP on H200 at a published acceptance length predicts 1.33–1.49× against 1.60–1.61× measured; Llama 70B with 1B/3B/8B drafts reproduces published speed-ups at implied acceptance 0.78–0.85, rising with draft size.
- The SLO metric is stated explicitly: mean TPOT per request, and p99 **inter-token latency**. The simulator emits token bursts.

## 6. Sync
```
t_sync = Σ_ops  α_level · hops(alg) + bytes_msg / β_level · factor(alg)
```
- EP all-to-all uses the **maximum** routed tokens over devices (skew).
- The algorithm is chosen per level and message size.

## 7. Moves and contention
- Transfers carry deadlines:
  - demand reads: now;
  - prefetch for layer l+k: the start of layer l+k;
  - offload and promotion: best effort.
- Bandwidth on each path and shared node goes earliest-deadline-first; best-effort traffic gets the rest.
- Prefetch staging buffers consume fast-tier capacity, plus a **staging write** on the fast tier's path.
- Full-duplex links have separate read and write budgets.
- **Format conversion** between tiers with different `kv_formats` costs `bytes / conv_rate` (calibrated), on compute or a copy engine.
- **Restore vs recompute is a split point.** For a prefix of `c` tokens, choose `m` tokens to restore and `c − m` to recompute, minimising `max(t_move(kv(m)), t_prefill(c − m))`. The two use different resources (link vs compute), and recompute slows co-running decodes, which is charged to them.

## 8. Streaming bounds
Bytes a path can stream per decode step:
```
X_max^overlap = bw_path · (TPOT_target − t_cpu − t_fill)     # copies overlap fast reads and compute; used for pruning
X_max^serial  = bw_path · (TPOT_target − TPOT_fast)   # no overlap; reported as the pessimistic case
```
- `t_fill` is the time of the first `k` layers before the prefetch pipeline is full.
- `TPOT_fast` is the TPOT of the same split with everything in the first tier (capacity ignored): every term streaming can't overlap with (reads, compute, sync, per-layer overhead, LM head, host). *Corrected 2026-12-05:* the earlier `t_fast_reads + t_comp + t_cpu` left out sync, overhead and the head, so on in-memory-compute chips (fast reads ≈ 0) the "pessimistic" bound exceeded the overlap bound.
- **PCIe example:** an H100 over PCIe Gen5 (~50 GB/s per direction achieved) at a 20 ms target gives X ≤ ~1 GB per step under either bound. One Llama-3.1-8B request at 32k context has 4 GiB of KV. So streaming dense KV is infeasible at interactive targets on PCIe (decision 0003).
- **Memory-centric chips and NVLink-C2C:** the overlap bound applies. Plans are pruned only by `X_max^overlap`.

## 9. TTFT and tail latency
```
TTFT      = t_queue + t_restore(split point, §7) + Σ_chunks t_step(chunk with concurrent decode)
```
The first token is sampled at the end of the last chunk, so there is no extra decode step.
- p50 and p99 TTFT, TPOT and inter-token latency come from the **event simulator** (engine scheduling rules, token budget, chunking, restores, bucket padding). It does not model preemption: it admits a request only when its full length (prompt plus output) fits, as SGLang's conservative admission does, so its admission is the same as vLLM's or later (vLLM admits on current need and preempts on overflow).
- Admission tables come from simulation and include a new request's prefill interference.
- The per-step token budget comes from TPOT slack.

## 10. Lower bounds
Every bound is stated at a defined state and recorded in the plan IR's provenance.
- **Throughput bound,** at the largest batch capacity allows, weights counted once (no replication):
  ```
  B_max   = (Σ_devices Σ_tiers capacity − unique weight bytes) / kv_bytes_per_request(c)
  t_tok  ≥ max( read_bytes(B_max) / Σ_paths bw , flops(B_max) / (N · peak) ) / (B_max · tokens_per_step)
  ```
  For MoE, `read_bytes` uses touched experts at `T(B_max)`.
- **Latency bound,** at a fixed concurrency (B = 1, or the target concurrency):
  - the minimum over device counts `n` whose tiers **above a stated bandwidth floor** hold the weights plus KV;
  - of `max(read_bytes / Σ_paths bw (n devices), flops / (n · peak))`;
  - plus the minimum single-hop sync latency when `n > 1`.
- MoE bounds are bounds on the expectation, and are labelled as such.

## 11. Calibration

| Parameter | Fitted from |
|---|---|
| `eff_decode`, `eff_prefill`, `eff_attention(shape)` | microbenchmark grids |
| `overhead_layer`, `c0`, `c1` | small-batch decode traces |
| `expert_slot`, `expert_active` (per MoE layer: per routed-expert slot the device holds, per active expert; zero by default and for indexed kernels, #358) | MoE decode traces on engines whose expert kernel visits every slot (tt-metal's dynamic-count `sparse_matmul`) |
| α/β per level, EP skew, `ρ` (routing correlation) | collective sweeps, routed-token traces |
| path and shared-node bandwidths, contention | concurrent copy + compute runs |
| restore overlap, `conv_rate` | engine restore traces |
| acceptance vector `a_j` | engine speculative metrics |
| dataflow `reconfig_ns`, padding behaviour | vendor calibration kit (`machine-file.md` §5) |

- **Damping:** exponential smoothing; each parameter moves ≤ 10% per minute.
- **Freeze and recovery:**
  - if measured error exceeds 25% for 5 minutes, automatic plan changes freeze and an alert fires;
  - calibration keeps fitting on a shadow copy;
  - when the shadow fit's error has been < 10% for 30 minutes, an operator (or an auto-approve setting) promotes it and the freeze lifts.
  - This handles real shifts such as driver upgrades.
- **Uncertainty:** each value carries a confidence interval, used for robustness tie-breaking.

## 12. Accuracy and ties
- Absolute: TPOT ≤ 15% error (dense and MoE); TTFT ≤ 20% in v0.1, ≤ 15% in v0.2.
- **Paired error:** the error of the *ratio* between two plans on the same machine, measured on validation pairs.
  - Ties (P17) and the headroom verdict use the paired error, which is smaller than the absolute error because bias is shared.
  - The band is 10%. Measured on GPUs: 1,280 pairs of tensor-parallel sizes from published InferenceMAX runs, each predicted by a public calibration that never saw its run ([public calibration](public-calibration.md#ranking-and-choices)). Predicted gaps of 10% or less are ordered correctly 79% of the time (43 pairs); gaps above 10%, 98.9% (1,237 pairs). Memory-centric chips are not yet measured.
- Ranking ≥ 95% correct for pairs with a predicted gap > 20%: measured 98.8% on the same GPU pairs (1,086 pairs).

**Ranking by serving speed** (`lamport plan --workload W --rank-by serving`). By default the search ranks splits by one decode step. A server that also reads its own prompts stops decoding while it reads, so this option ranks by

  TPOT_serving = TPOT + n · t_read / E[output]

- `t_read` is the extra cycle time of reading the mean prompt beside the server's decodes, in 2,048-token chunks (`cost/serving.rs`).
- `n` is the requests one server holds: each finishes once per `E[output]` tokens and is replaced by a new prompt (a closed loop). Independent replicas of a dense model (decision 0012) are `dp` servers. The DP ranks of an MoE model are one: [vLLM aligns their forward passes](https://github.com/vllm-project/vllm/blob/v0.11.0/docs/serving/data_parallel_deployment.md), so each rank waits for every rank's prompts. With `G` groups in flight, `n` counts one group's requests.
- No new constants. Each split keeps its TPOT-optimal placement. Reading only adds time, so a search by TPOT with a wide enough tie band returns every plan that can win, and the result matches scoring all splits.
- It counts throughput, not queueing or time to first token; `--sim-requests` simulates those. Prompts of different ranks that share a step are charged separately: an upper bound that grows with `dp`, so MoE splits with many ranks look slower than they may be (measured only at `dp = 2`). Workloads with a prefix cache are refused.
- Evidence and limits: [`experiments/rank_by_serving`](../../experiments/rank_by_serving/README.md).

## 13. Properties tested
- At a **fixed placement**: time is non-decreasing in B, c and slow-tier bytes, and non-increasing in bandwidth. Re-placement may legitimately break monotonicity.
- Lower bound ≤ prediction for every plan.
- † formulas match Monte-Carlo within tolerance.
- Rust = reference within 1e-9 relative on the golden vectors.

## 14. Interpretations fixed by the reference implementation (v0.1)
The NumPy reference (`python/lamport/reference/costmodel.py`) settles these points. The Rust core must match them.
- **Selected generation logits.** The opt-in `sampled_step` for public calibration uses plain tensor parallelism without padding, speculative decoding or prompt logprobs. A step with D decodes and P scheduled prompts projects D + P hidden states. Each prompt contributes its last scheduled position, even on an intermediate chunk. Transformer layers still process every token. The embedding and output tables use activation precision and each stores V × H / TP elements per rank, counted once if tied. The head reads its shard once and competes with 2 × (D + P) × V × H / TP operations at the activation peak times decode efficiency. With TP = n > 1, charge one embedding all-reduce (§6) on all input tokens × H × activation bytes, and one logits ring all-gather on the selected rows only. The latter costs (n − 1) × (α + (D + P) × V × activation bytes / (n × β)). These are once per step, outside the layers, even with tied tables. Ordinary `step`, HAL, placement and search bounds keep their full-projection convention. See [public calibration](../../experiments/public_calibration/README.md#which-positions-reach-the-vocabulary-projection).
- **Device layout:** TP innermost, then attention-DP, then PP outermost. A group of `n` consecutive devices uses the innermost topology level that holds `n`: α = the largest hop latency crossed, β = the lowest per-device bandwidth crossed. On a mesh level (`link_bytes_per_s`), the level's bandwidth for a group spanning `k` of its units is `min(bytes_per_s, (k − 1) · link_bytes_per_s)`.
- **Sharding** (`reference/layers.py`):
  - query heads, MLP intermediate and the LM head split by `tp`;
  - **GPT-2** (`gpt2`) uses separate token and absolute position lookups. The input stage stores `vh/tp + ph` elements for vocabulary `v`, width `h` and `p` learned positions. Each TP rank holds the whole position table, as in [vLLM](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/models/gpt2.py#L204-L235) and [SGLang](https://github.com/sgl-project/sglang/blob/168f85b3a1d85935da845cef2dd7fdd777329db1/python/sglang/srt/models/gpt2.py#L194-L217). The output projects `vh/tp` elements. A tied head on the same stage shares the token table. The first block holds the separate `position_embedding` tensor with exactly `p` rows. When stages differ, the last stage holds its own output matrix. The model sizes logical stage storage at the selected weight precision, excluding runtime-specific padding and idle copies. Like token lookups, one position row per token is outside the dense read term. Size requests within the config's position limit.
  - **GPT-J** (`gptj`) has a biased LM head. For vocabulary `v` and hidden width `h`, store `vh/tp` input elements and `v(h+1)/tp` output elements. The bias follows the output rows and their format. Like other projection biases it contributes to active parameters and the two-FLOPs-per-parameter estimate. The GEMM input dimension remains `h`. The shared affine pre-norm costs one pass per block. Attention and the two-projection MLP use the regular decoder costs without assuming overlap.
  - **OPT** (`opt`) uses token width `d = word_embed_proj_dim` (default `h`) in both vocabulary matrices and the embedding all-reduce, including `sampled_step`. Only the vocabulary matrices share storage when tied on one stage. The learned position table has `(max_position_embeddings + 2) × h` elements on each first-stage rank. Like token lookups, it costs capacity without a full-table read or matmul. For `d ≠ h`, the first and last blocks each carry a separate replicated `d × h` projection, charged on every token before logit selection. These rules follow [vLLM v0.11.0](https://github.com/vllm-project/vllm/blob/v0.11.0/vllm/model_executor/models/opt.py#L190-L225). OPT has a final affine norm only when `do_layer_norm_before` is true and `_remove_final_layer_norm` is false.
  - KV heads split by `tp` and are replicated once `tp` exceeds the KV-head count;
  - **Gemma 4** (`gemma4_text`, #136): sliding layers use `head_dim` and `num_key_value_heads`; full-attention layers use `global_head_dim` and, with `attention_k_eq_v`, `num_global_key_value_heads`. Such a layer's checkpoint has no value projection, but vLLM fills its fused QKV's value half with the key weights and caches K and V, so it is costed as ordinary GQA (weights, FLOPs and KV both halves). The 26B-A4B MoE layer runs the dense MLP on every token beside its routed experts, as an always-on shared expert; the router's input and per-expert scales and the three branch norms are vectors, costed with norms;
  - **GLM-4 MoE** (`glm4_moe` and `glm4_moe_lite`): `glm4_moe` (GLM-4.5, GLM-4.5-Air, GLM-4.6, GLM-4.7) pairs GQA (Q/K/V biases only when `attention_bias` is set, no `o_proj` bias, optional per-head QK RMSNorm via `use_qk_norm`) with a `first_k_dense_replace` dense prefix, routed MoE plus shared experts, a per-expert router bias (`e_score_correction_bias`), and DeepSeek-style MTP layers (`num_nextn_predict_layers`); `glm4_moe_lite` (GLM-4.7-Flash) uses the same dense-prefix MoE and MTP layout with MLA attention;
  - **MiniMax-M2** (`minimax_m2`): GQA with full-width Q/K RMSNorms (split with their heads across TP), then MoE on every layer with no shared expert and a per-expert router bias. The checkpoint holds no MTP layer despite `use_mtp`, so none is costed;
  - **ERNIE 4.5 MoE** (`ernie4_5_moe`): GQA without biases or QK norm. Layer `i` is MoE when `moe_layer_start_index <= i <= moe_layer_end_index` (`-1` = the last layer) and `(i + 1)` is a multiple of `moe_layer_interval`, as Transformers 5.0.0 and vLLM select it; SGLang 1.0.0 counts the interval from the start index, which differs only at intervals above 1. MoE layers have a router bias and one shared MLP `moe_num_shared_experts` experts wide. MTP layers are dense and carry two norms outside the block (`mtp_emb_norm`, `mtp_hidden_norm`), not DeepSeek's three. `use_bias`, a vision tower and list-valued MoE fields are refused; ERNIE-4.5-VL (`ernie4_5_moe_vl`, with per-modality lists) is unsupported. The checkpoint stores the router (gate weights and score bias) in F32, while the cost model charges it at the plan's weight format, as for other models: at BF16 that is 8.85 MB, 0.02% of the weights, less than stored;
  - MLA down-projections and latent caches are replicated across TP;
  - with expert parallelism, whole experts split over the `tp·dp` devices of a stage; without it, each expert splits by intermediate.
  - **Split legality** (#163): `tp` must split every whole-unit dimension of every layer group, decoder and MTP: query heads (GQA and MLA), KV heads (or a whole number of their copies), linear-attention key and value heads, the dense-MLP and shared-expert intermediates, and, without expert parallelism, the routed-expert intermediate (`Inventory::tp_units`, `layers.tp_units`). These are the sizes vLLM's layer constructors `divide()` by TP. Engine-specific rules come from the engine's profile (`engines/vllm/0.34.0.yaml`, `crate::profile`; `docs/design/engine-profiles.md`): vLLM's 64-padded vocabulary, gpt-oss's world size, FP8 block shapes and vision towers, among others, each with its source in vLLM's code. SGLang keeps a hand-coded check (`engine::refusals`: expert slots dividing over EP) until it has a profile. `plan --engine` searches only splits every listed engine accepts, and the launch settings report the same refusals.
  - **Expert placement over EP devices** (P18): contiguous blocks by default (vLLM's `linear`). With `redundant_experts = R > 0`, EPLB-style balancing (`balanced_experts`): `R` times, one more replica for the expert with the highest load per replica; then replicas, largest load first, to the least-loaded device with a free slot and no copy of that expert; `(E + R)/ep` slots per device, which must divide evenly. A replica with share `s` of expert `e` is touched with probability `1 − (1 − s·p_e)^(ρT)`; busiest-device load, EP dispatch and stored bytes (`(E+R)/ep` copies) follow. Not combinable with per-expert tiers. The search tries `R = r·ep` for `r` in `--redundant-experts-per-rank`.
- **DP ranks:** requests are spread longest-first, round-robin. The busiest rank sets the step.
- **Serving time per token** (§12, `reference/search.py` `serving_tpot`): one read per request of a server, each chunk timed beside the full decode batch. Dense DP replicas are separate servers; an MoE model's DP ranks are one.
- **Cold experts:** with per-expert tiers, experts outside the first tier are read **only** in `t_cold_miss`, on the critical path after the gate. They are not also counted in `t_read`.
- **Dataflow kind:** for one in-flight batch the step is `Σ_layers max(t_read, t_comp)` with no per-layer overhead (fused kernels). Concurrency across batches comes from the PP/G formula (§5).
- **Collectives:** the cheaper of ring and one-shot all-reduce. EP dispatch and combine are charged to the most-loaded device.
- **Uncalibrated defaults** (labelled `assumed` until §11 calibration):
  - `overhead_layer` = 5 µs; `c0` = 0.5 ms; `c1` = 5 µs per request; `ρ` = 1;
  - capacity reserve: 10% on HBM/GDDR, 5% on SRAM and stacked DRAM.
- **Shape buckets (§4), as implemented:**
  - The bucket is the smallest compiled `(batch, seq)` covering the batch and the longest context (by padded tokens, then batch). No covering bucket is an error.
  - The step runs at the padded shape: every slot at the bucket's sequence length, for time, reads and KV capacity.
  - Throughput counts only real requests. Host time is charged at the padded batch (conservative).
  - `padding_waste` is the padded share of token positions.
  - Prefill chunks are not bucketed in v0.1.
- **Ties (§12), as implemented:**
  - `lamport plan` returns every plan whose prediction is within the paired-error band (10%, measured on GPUs; §12) of the best.
  - Pruning compares bounds with `best·(1 + band)` so tied splits aren't skipped.
  - The CLI reports ties as no difference.
- **Uneven pipeline stages** (P13, `balance_stages`): every placed candidate with `pp > 1` is rebalanced from its own per-layer times, with the LM head on the last stage, by an exact min–max contiguous partition (dynamic programming, O(pp·L²)), then re-placed; up to three rounds; kept only if TPOT drops. It's a refinement after placement: the exact-pruning guarantee (check D) covers even splits, and pruned splits aren't refined. Measured on six Phase 1 cells: partitions move by a layer or two, gain < 0.1% (15+ layers per stage dwarf the head). `--even-stages` turns it off.
- **Exact uneven stages** (`--exact-stages`, `CostModel::exact_stages`): every contiguous division of the layers among `pp` stages, jointly with placement.
  - **Why it's exact.** Stages share no capacity and no placement rows. So a stage's optimum is its own one-stage placement (`Inventory::stage`: its layers, the embedding if first, the LM head if last), shared by every stage of the same layer composition. The step time (`pipeline_bound`, the cycle formula above) never decreases as a stage gets slower.
  - **Lazy search:**
    1. Every stage starts at a lower bound: the larger of its layers' roofline bounds and the capacity-forced read bound (dense bytes the tiers off a path can't hold, over that path's bandwidth).
    2. A dynamic programme finds the best partition under the current costs: min-sum for one group, every distinct stage cost tried as the largest for `G` groups.
    3. The stages it uses are placed exactly, and this repeats until it uses exact costs only.
    4. It stops early once its lower bound reaches the even placement or the incumbent.
  - **Pruning** uses a partition-free bound: the slowest stage is bounded by the mean stage, and the even split's LP bound is skipped.
  - **Checked** equal to brute force over every partition, for one and two groups (`crates/lamport-core/tests/stages.rs`).
  - **Results:** on Llama-3.1-8B over two Corsair cards it finds 17/15 layers at 3.962 ms, against the heuristic's 16/16 at 4.138 ms (4.3%). It costs seconds there and about 11 minutes on Qwen3-30B-A3B over SN40L, which is why it isn't the default.
- **Per-stage and subset-aggregated placement** (`crates/lamport-core/src/cost/placement.rs`):
  - **Why it's exact.** Pipeline stages share neither tier capacity nor placement rows, so the monolithic placement MILP decomposes identically into independent per-stage subproblems, deduplicated within a split by `(layer-type counts, has_emb, has_head)` (`StageMilpCache`, reused across stage-rebalancing rounds). In `Mode::Hal`, identical layers assigned the same non-zero-latency path mask $u \in \{0, 1\}^{|P_{\text{lat}}|}$ face the same convex feasible set and a convex max-of-linear per-layer cost; averaging their continuous tier fractions preserves feasibility and cannot raise the objective. Replacing $N \cdot |P_{\text{lat}}|$ per-layer binaries with at most $2^{|P_{\text{lat}}|}$ integer subset counts $m_{k,\text{mask}}$ per layer type yields the exact same optimal objective. In `Mode::Engine` (whole layers per tier) the per-layer MILP has a binary per layer, class and tier, so identical layers make its canonical pass slow (#365). The stage is first solved grouped: per layer type, one integer count per whole-layer choice (weights tier, expert tier, paths), with the group's KV shares summed; by the same convexity argument its time optimum is the per-layer one. Its weights and expert tiers are then laid out in the order the per-layer symmetry rows already enforce, and fixed in the per-layer MILP, whose path and KV choices stay free. Within each run of interchangeable layers (same type and fixed tiers), rows hold the base canonical cost nondecreasing: the position premium $(1 + \epsilon \cdot \text{from\_end})$ is larger for earlier layers, so the canonical optimum is already in that order (rearrangement inequality), and the rows only remove its symmetric copies. They are dropped once the integers are fixed: a tight row can carry a dual and narrow the time-optimal face, which would change the canonical vertex. Stages with more than one layer type keep the per-layer MILP alone, because there the position premium can break a tie between types (which type's layers get the fast tier) that per-type counts cannot see. Within one type the premium can still break a tie between two count choices, for example one more layer's weights or the same bytes of KV cache on the fast tier. So further grouped MILPs, each with time held at the optimum, canonical cost within the premium's largest share $\epsilon \cdot (\text{layers} + 1)$ of the best and every earlier choice excluded, list each other choice that differs in a count or in the head, embedding or drafter tier and could still win with the premium. Each is solved per layer with its tiers fixed, and the one with the lowest canonical cost, premium included, is kept: the per-layer optimum is among them (#479). After the first, a candidate is checked before its canonical MILP (#546): with time held at its optimum and the canonical cost capped just above the best so far, with the symmetry rows dropped, a proof that no placement fits the cap means it can neither win nor tie, and it is skipped. Anything short of that proof solves it in full. The stage keeps the per-layer MILP if there are more than seven, if two come out equal, or if a fixed solve finds no placement, as when a capacity row holds only within the solver's tolerance. `LAMPORT_ENGINE_COUNTS=0` solves the per-layer MILP alone everywhere.
  - **Canonical, exact solve** ([decision 0017](../decisions/0017-canonical-placement.md)). Each stage problem is solved lexicographically:
    1. time to optimality (no MIP gap);
    2. then the canonical weight among time-optimal placements: read time, tier rank, latency paths used, and a 10⁻⁷ premium so that later layers, and groups with more paths, spill first.

    The time MILP sets the optimum, and the canonical MILP with time held there chooses the integer columns. With those fixed, the time LP's duals give the face of time-optimal solutions, the canonical LP picks its vertex, and the vertex is recomputed from its tight rows (`exact_vertex`), so no solver noise reaches the plan. An LP relaxation that is already integral is taken as the MILP's optimum.

    In the aggregated HAL solve, two checks can avoid integer searches while leaving both objectives intact.

    - **Time.** Each type has a lower bound on time per layer from compute and from its minimum total read time divided by the number of paths. If the larger bound covers every path's startup, combine all masks for that type into its full mask. A newly enabled path has zero read traffic in a group that excluded it, so the new startup row already holds. Summing groups preserves the rows and the objective. The full count is integral. Apply this reduction only when it works for every type.
    - **Canonical counts.** Hold time as above. Try just the full mask per type, optionally adding the mask without the first path for a single type with at least three latency paths. Every solution using a different mask has at least one layer outside this list. One LP with that constraint bounds all such solutions. With two remaining counts summing to the layer count, split the free count into two intervals at an LP estimate. A candidate at one interval's endpoint must also beat the bound for the remainder of that interval and the opposite interval. If the original canonical relaxation meets the integer tolerance, respect its rounded choice.

    For any row multipliers $y$, bound $c^T x = y^T A x + (c - A^T y)^T x$ from below using the row bounds and then column bounds, rounding outwards. Time columns are bounded by the held time. The same multipliers still give a bound after excluding an endpoint. Check both the fixed-count canonical LP solution and its reconstructed vertex, including residuals and a strict cost margin over the other counts. These checks use a constant number of extra LPs on the existing mask model. They rely on the solver's infeasibility decisions. An error, an unresolved tie or an inconclusive check sends the original problem to the usual solve.

    Rust can sometimes rule out an auxiliary LP using the full-mask time LP's dual. Both checks use the same outward-rounded bound above, with time as the objective. They require a finite lower bound strictly above the held time $T$ plus the row tolerance $\mathrm{TIGHT}\,(1+T)$.

    - **Omitted masks.** Merge a smaller mask's traffic into the full mask. In a read row whose nonzero traffic columns are all absent from the smaller mask, each layer in that group contributes at least $L-d$ slack, where $L$ is the time floor above and $d$ is the row's startup. A shared node can still carry traffic via another path, so check the actual class and tier columns. For each omitted mask take the largest such slack times a positive row multiplier, or zero if none applies. Slack adds across groups. Since at least one layer lies outside the shortlist, the smallest of these contributions can be added to the time bound, even for fractional counts.
    - **Two masks.** Suppose the full count is at most $k$. Any share missing from the other mask then totals at most $k$ after merging, because each layer contributes at most one. Tighten those column bounds and set the affected capacity multipliers to zero. If the resulting time bound excludes this interval, solve just the interval starting at $k+1$. The endpoint, competing counts, original rounding rule and both vertex checks still have to pass. Otherwise use the ordinary solves.

    In the aggregated model, groups that use the first slow path take a type's latest layers, slower groups later. `python/lamport/reference/stage_placement.py` independently solves the same placement problem, and the parity test compares fractions.
  - **When each solve path runs:**
    1. *Aggregated* (`solve_stage_milp_hal_aggregated`): `Mode::Hal` stages where every active layer type has $|P_{\text{lat}}| \le 5$ non-zero-latency paths (all shipped machines).
    2. *Per-stage standard* (`solve_stage_milp_standard`): `Mode::Engine`, which requires per-layer integer tier choices, and any `Mode::Hal` stage with $|P_{\text{lat}}| > 5$. Identical layers are ordered so that the later layer takes the slow path or the slower tier, as the canonical weight prefers. After vertex recomputation, engine layers of one type in a stage that share the same weight and expert tiers are interchangeable. Order their assignments by increasing KV read and rank cost plus the path charge, using the KV fraction vector in tier order for exact ties. This resolves permutations the positional premium can miss in the solver while preserving the time objective.
- **Plan analysis** (`analysis.rs`, P6/P7): the breakdown is of the slowest stage; unloaded TTFT is one prompt of the workload's mean context prefilled alone in 2,048-token chunks; goodput is the throughput if TPOT meets the target, else 0 (a static model has no per-request distribution). p50/p99 TTFT under load need the trace simulator (P9).
- **Sliding-window attention** (§2, P3): a layer with window `w` stores and reads `min(c, w)` tokens per request and attends over as many (decode FLOPs ∝ `min(c, w)`). A prefill chunk of `n` tokens after `c0` costs `∫₀ⁿ min(c0 + x, w) dx` query-key pairs (`n·c0 + n²/2` without a window). Stored KV also uses `min(c, w)`, because vLLM and SGLang free blocks outside the window. Which layers are windowed follows Hugging Face's own model code: `layer_types` when the config has it; otherwise Mistral/Mixtral window every layer by `sliding_window`, Qwen2/Qwen3 window layers `≥ max_window_layers` only when `use_sliding_window` is set (Qwen2.5 ships a window with the flag off), Gemma 2 windows the even layers, and Gemma 3 all but every `sliding_window_pattern`-th (default 6). Other layer types are refused. Lower bounds (§10) use the same caps, so they stay valid.
- **Chunked attention** (§2, P3, Llama 4 `llama4`): a chunked layer with chunk `k` attends within fixed position blocks `[⌊p/k⌋·k, p]`, so a request at context `c` reads and attends to `c mod k` tokens (decode FLOPs likewise), and a prefill chunk of `n` tokens after `c0` costs `F(c0 + n) − F(c0)` query-key pairs with `F(t) = ⌊t/k⌋·k²/2 + (t mod k)²/2`. Stored KV is `min(c, k)`, each request's peak: SGLang keeps chunked layers in its hybrid sliding-window pool (`Llama4ForConditionalGeneration` is listed), and vLLM frees blocks left of the current chunk, so a request regrows to one full chunk every `k` tokens. Snapshot storage would be `c mod k`; the peak overstates a batch spread evenly across chunk positions by up to 2× on these layers but never admits a batch that later runs out of memory. Llama 4 chunks its RoPE layers (`no_rope_layers[i] = 1`, by default all but every fourth) by `attention_chunk_size` (8,192); the NoPE layers are global. Generic `layer_types: chunked_attention` is read the same way. The step time is a sawtooth over context (cheapest just after a chunk boundary), so a fixed `--context` at a multiple of `k` is the cheapest point; workload-derived contexts average across it. Only the language model (`text_config`) is modelled; the vision encoder's 0.87B parameters (0.8% of Scout, 0.2% of Maverick) are not counted (issue #8). Lower bounds use `c mod k` reads and `min(c, k)` storage. Scout on 8 H100s at batch 8: past the first chunk TPOT grows at 12/48 of the full-attention rate (only the global layers grow).
- **LoRA adapters** (§2, C1): a plan's `lora` reserves `adapters` slots of rank `r` in every targeted layer, as engines preallocate them (vLLM `--max-loras`, SGLang `--max-loras-per-batch`), in BF16. Targets are the attention projections, plus the MLP in models without MoE layers; MoE models get attention only, so both engines target the same modules. Linear-attention and MTP layers carry none. A slot is `r · (in + out)` elements per target, split as vLLM shards adapters: column-parallel targets keep `A` whole and split `B`, row-parallel targets split `A` and keep `B`, replicated targets (MLA's down-projections) keep both, and k/v outputs follow the KV-head split. Slots are stored with the layer's attention weights. A step reads one slot per adapter in use, at most `min(adapters, requests)`, and adds `2 · r · (in + out)` FLOPs per token. The analysis reports `kv_room`: the tier holding the KV, less weights and LoRA slots, on the stage with the least room. Not modelled: adapters on routed experts, embeddings or the LM head; host-side adapter caches (`--max-cpu-loras`); adapter swap time; and the SGMV/punica kernels' efficiency, which is costed like the other matmuls.
- **Vision encoders** (§2, C1; Gemma 3 `gemma3`, SigLIP + projector): the encoder's weights are stored with the embedding on the first pipeline stage, in BF16. Its matmuls are split by tensor parallelism, as vLLM and SGLang shard SigLIP; norms, biases, position embeddings and the projector are replicated. Parameters match the checkpoints exactly (`vision_params`). A step that encodes `prefill_images` images adds `max(images · F_img / tp / (peak · eff_prefill), encoder bytes / embedding-tier bandwidth)` to the first stage. `F_img` covers the patch convolution, `layers × (2·T·(4d² + 2·d·I) + 4·T²·d)` over `T` patches with full attention, and the projection of `tokens_per_image` tokens. A request's images are encoded with its first prefill chunk; this applies to the unloaded TTFT, `lamport pd`'s prefill times and the trace simulator, with the workload's mean `images_per_request`. Prompt lengths count the image tokens, as engines do. Not modelled: image tiling or pan-and-scan (more images per request), engines' encoder caches, and Llama 4's vision encoder. **Encoder as its own part** (decision 0018, step 4): `CostModel.part("encoder")` is the encoder and projector alone, with no decoder layers, embedding or head, planned as one stage. Its step is the image-encoding time above plus its instance's host time. `part("text")` is everything else. Their stored bytes add up to the whole model's, so the encoder can be planned on another machine (encode-prefill-decode disaggregation).
- **Linear attention** (§2, P3, C1; Qwen3-Next `qwen3_next` and Qwen3.5 `qwen3_5` / `qwen3_5_moe`, Gated DeltaNet): a linear-attention layer has no KV cache. Each request keeps a fixed state there: the SSM state `value_heads × key_head_dim × value_head_dim` (32 × 128 × 128 = 524,288 elements on Qwen3-Next) in the plan's `state_format`, and the causal convolution's last `kernel − 1` inputs over its `2·key_heads·key_head_dim + value_heads·value_head_dim` channels (8,192 × 3), in BF16. Storage is one state per request (decode and the prefill in progress), whatever the context. Every step reads and writes each request's state (2× its bytes). Compute is `7` FLOPs per state element per token (decay, the delta rule's read-out and rank-1 update, the output read-out) plus `2·channels·kernel` for the convolution, for decode and prefill tokens alike. The chunked parallel form's intra-chunk terms in prefill are not modelled. Weights shard by heads across TP and the state by value heads. Full-attention layers (`layer_types`, else every `full_attention_interval`-th) are gated when `attn_output_gate` is not false: the query projection is twice as wide. Dense Qwen3.5 (`qwen3_5`, `qwen3_5_text`) pairs Gated DeltaNet with a dense SwiGLU MLP and dense MTP layers; MoE variants (`qwen3_next`, `qwen3_5_moe`, `qwen3_5_moe_text`) pair it with routed experts plus a shared expert with a `hidden → 1` sigmoid gate. MTP reads `mtp_num_hidden_layers` or `num_nextn_predict_layers` (Qwen3-Next defaults to one layer as vLLM reads it; Qwen3.5 defaults to zero). For multimodal Qwen3.5 checkpoints only `text_config` is modelled; the dynamic-resolution ViT (~0.67–0.92 GB BF16) is not counted. The state format defaults to BF16, vLLM's default (the model dtype); SGLang defaults to FP32, so launches set it explicitly on both. P/D transfers carry the state with the prompt's KV. Lower bounds count the state as stored once per request and read and written per step. Qwen3-Next on 8 H100s at batch 64: 32× the context (1k→32k) costs under 3× the TPOT, since only the 12 attention layers grow; FP32 state costs more than BF16. Mamba-2 layers are read for Nemotron-H (`nemotron_h`, see `model/hf.rs`); Jamba is not yet supported.
- **Kimi Delta Attention** (§2, P3, Kimi Linear `kimi_linear`): a 3:1 hybrid of KDA linear layers (`linear_attn_config.kda_layers`, 1-indexed) and NoPE MLA full-attention layers (`full_attn_layers`), with one dense layer then MoE layers. KDA has no KV cache; each request keeps a `heads × head_dim × head_dim` recurrent state (32 × 128 × 128 = 524,288 elements per layer on Kimi-Linear-48B-A3B) at the plan's `state_format`, and a short-convolution state over q, k and v (`3 · heads · head_dim = 12,288` channels × `kernel − 1 = 3`) in BF16. Compute is the same `7` FLOPs per state element per token as the gated delta rule plus `2 · channels · kernel` for the convolution; the channel-wise decay changes the gate's parameterization (per-head `A_log`, per-channel `dt_bias`), not the state or its arithmetic. KDA projections q/k/v, f/g up-projections and beta shard by heads; the low-rank `f_a`/`g_a` down-projections are replicated (vLLM `ReplicatedLinear` and SGLang `MergedColumnParallelRepeatedLinear` at the pinned engine commits), and the state shards by heads. The full-attention layers are MLA (`q_lora_rank` absent, `kv_lora_rank` 512 + `qk_rope_head_dim` 64 cached per token), so the hybrid's KV is 7/27 of an all-MLA model's. KDA uses its own `kda` sharding primitive (`kda_heads`: `num_heads % tp == 0`, sourced from vLLM and SGLang KDA code at the pinned engine commits); the pinned checkpoints also store each KDA layer's `A_log` (32) and `dt_bias` (4,096) in FP32, which the element-count summary excludes from byte totals (as for Qwen3.5's FP32 linear-attention vectors). The chunked KDA kernel's intra-chunk prefill terms are not modelled, as for GDN.
- **Sparse attention** (§2, P3, DeepSeek-V3.2 `deepseek_v32`): MLA plus a lightning indexer (`index_n_heads`, `index_head_dim`, `index_topk`). Each token stores the latent and rope key plus one indexer key; each step reads the indexer keys of all `c` tokens and the latent KV of only `min(c, k)` (with a window too, `min(c, w, k)`), and attention FLOPs follow the same cap, prefill included (the integral of §14's windows with `cap = min(w, k)`). Indexer scoring adds `2·heads·(head_dim + 1)` FLOPs per query per cached token, over all of them. Indexer weights (`wq_b`, `wk`, `weights_proj`; `k_norm` as norms) are replicated across TP, like the latent projections: assumed, since the engines' indexer sharding hasn't been read from source. KV is costed at the plan's KV format; engines store DSA's cache in their own FP8 layout. Against DeepSeek-V3 on 16 SN40L sockets at batch 32: 1.08× TPOT at 1k context, 0.35× at 64k.
- **DeepSeek-V4 compressed attention** (`deepseek_v4`, CSA/HCA): every decoder layer keeps the last `min(c, sliding_window)` tokens at `head_dim` elements (the window) and, when `compress_ratios[layer] > 0`, one `head_dim`-wide compressed entry per full `ratio` tokens from token 0 (`Compressor` writes entry `start_pos // ratio`). A ratio-4 CSA layer also has an indexer key cache with one `index_head_dim`-wide entry per `ratio` tokens from token 0; a query reads `min(index_topk, stored entries)` compressed entries on CSA and all stored entries on HCA, and the indexer scores every stored compressed key. Compressor projections (`wkv`, `wgate`, the indexer's compressor, and their learned gates/norms) are `attn_qkv` weights, so the layer's dense attention GEMM charges them once per token (decode, speculative draft and prefill) with no separate compressor FLOPs term; the indexer's `wk`/`k_norm` from DeepSeek-V3.2 are absent. The compressor projections are replicated across TP (assumed: sharding is as in SGLang 1.0.0 `python/sglang/srt/layers/attention/dsv4/compressor.py:69` `Compressor.wkv_gate` `ReplicatedLinear` at commit `168f85b3` and vLLM 0.34.0 `vllm/models/deepseek_v4/compressor.py:284-292` `DeepseekV4CompressorKVScoreLinear` `disable_tp=True` at commit `62d4bc3c`; the indexer compressor does not attend to heads and is kept replicated as assumed). The grouped output projection is `wo_a` column-parallel over the `o_groups` groups and `wo_b` row-parallel (sharded `1/TP`), both tensor-parallel like the other heads; the latent cache stays replicated across TP. Parameter counts include the F32 mHC hyper-connection vectors (`Block`, `head`, each MTP block) and the hash layers' `vocab * top_k` `tid2eid` routing tables in their own `hash_table` parameter class; the first `num_hash_layers` layers use those tables instead of score top-k and have no router bias. A hash table is a lookup: it counts in parameters and capacity, not in dense GEMM FLOPs or per-step weight reads. Storage and read bytes separate the window/compressed main entries from the indexer's compressed keys. Lower bounds (§10) for these layers are not yet modelled.
- **Routed matrix alignment**. With a known `expert_alignment` of a elements, round the hidden width H up to a multiple of a and the expert intermediate width I up to a multiple of s × a. Here s is TP when the expert is sharded and one for whole-expert parallelism. If the new widths are H′ and I′, add 3(H′I′ − HI) elements per expert for its gate, up and down matrices, then apply the existing shard factor. Use those physical elements for reads, capacity, GEMM work and placement. Logical biases retain their old size. Shared experts, the router, the checkpoint inventory and logical lower bounds stay unchanged. Omit this positive integer to use logical matrix sizes.
- **Expert format** (P5): `expert_format` sets the routed experts' weight format when it differs from the rest (gpt-oss ships MXFP4 experts, 4.25 bits with block scales, and BF16 attention, router and embeddings). It applies to expert bytes read, stored and placed, and (when `compute_format` is omitted) to routed-expert GEMM compute: native formats use their peak capped at `act_format`'s peak when weights are narrower than activations (W4A16 cannot exceed the activation format's MMA throughput), and formats absent from `peak_flops_per_s` fall back to the fallback compute format scaled by `plan.software_dequant` when narrower than that format (default 1.0 when omitted). Expert biases (gpt-oss) are costed with their expert, at the expert format: the checkpoint stores them in BF16, a < 0.1% difference. Engines take the expert format from the checkpoint's `quantization_config`, so the launch file notes it instead of emitting a flag.
- **Block-scaled compute formats, software dequantisation and attention compute peak** (`step.rs` & `reference/costmodel.py`):
  - When `compute_format` is omitted and `weight_format` is a block-scaled storage format not listed directly in `peak_flops_per_s`, `NumFormat::unscaled()` resolves it to its unscaled hardware compute format (`nvfp4`/`mxfp4` → `fp4`, `mxfp8` → `fp8`, `mxint8` → `int8`, `mxint4` → `int4`) before falling back to `bf16` (and `MachineView::peak` applies the same resolution). Devices that list the scaled format directly (e.g. Corsair's `mxint4`) match verbatim first.
  - When neither the weight format nor its unscaled compute format is listed in `peak_flops_per_s` and the format is narrower than the fallback compute format (e.g. 4-bit weights on GPUs without native 4-bit matrix units), GEMMs divide by the fallback peak multiplied by the plan's optional `software_dequant` factor in `(0, 1]` (1.0 when omitted, because the dequantisation throughput depends on the engine version and dispatched kernel rather than hardware alone). Lower bounds (§10) divide by the hardware peak without `software_dequant`, so they stay valid.
  - **Routed-expert M-dimension row padding** (`plan.expert_row_padding`): when set to `"marlin"` (vLLM Marlin MXFP4 MoE, [`vllm/model_executor/layers/fused_moe/experts/marlin_moe.py#L325-L331`](https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py#L325-L331) at v0.22.0 commit `0b3ba88f`), routed-expert GEMM FLOPs are scaled by the expected padded-to-unpadded row ratio `Σ_e E[⌈N_e / B⌉·B] / (M·top_k)` under `N_e ~ Poisson(M·p_e)`, where `B = block_size_m` is selected from `{8, 16, 32, 48, 64}` (floored at 16) as in Marlin's kernel dispatch. Weight reads, capacity, and lower bounds (§10) stay unpadded (ratio ≥ 1). Omit to bill unpadded routed tokens.
  - Attention FLOPs divide by `min(peak(act_format), peak)` when the device lists `act_format` (or its unscaled base) rather than running at the weight-GEMM peak: FlashAttention multiplies activations (`act_format`, typically BF16) with K/V, never at FP4/FP8 weight-GEMM throughput. Lower bounds (§10) divide attention by `peak(compute)` ≥ `attn_peak`, so they stay valid.
- **Prefill/decode pools** (P9, `lamport pd`, `python/lamport/disagg.py`): decode instances are the planner's best plan at batch `b` (the workload's concurrency, halved while it doesn't fit or meet TPOT), serving `b / (TPOT·E[output])` requests/s. Prefill instances use the plan that minimises one prefill chunk (8,192 tokens); a prompt's service time is the sum of its chunk steps at 64 equal-mass prompt-length quantiles; each instance is an M/G/1 queue, and its load is the largest meeting the mean-TTFT target, closed form. KV transfer crosses the slowest machine-spanning link over `min(p, d)` devices, not overlapped. Colocated instances ([decision 0021](../decisions/0021-colocated-occupancy.md)) are priced at the batch they actually run: `n = λ·E[output]·TPOT` requests decode on average (Little's law), solved as a fixed point, and every step is costed at `n`, not at the batch's `b` slots. Prompts pack into each step's token budget (2,048), so a prompt's prefill service time is its own work plus its tokens' share of the step's fixed cost, and TPOT is the pure decode step stretched by prefill's share of time. A request holds its slot while it prefills and decodes; with `b` slots it may wait for one (M/G/c, Erlang C with the Allen-Cunneen correction), and TTFT adds the larger of that wait and the prefill queue's M/G/1 wait. The largest arrival rate meeting both targets is found by bisection. With a workload `prefix_cache` ([decision 0019](../decisions/0019-prefix-reuse-planning-input.md)), each prompt quantile's cached share (read from the curve at its rank in length) is skipped and only the suffix is prefilled, attending to the cached context; an instance's cache is its plan's free KV beside its state, in seconds of the prompt tokens it serves, and its rate and hit rate are solved together. Disaggregation is recommended only beyond the 10% tie band. Not modelled: layer-wise KV transfer overlap and the P/D connector's own overhead. **Prefill on one machine, decode on another** (`--decode-machine`, #221): prefill instances use `--machine`'s cost model and decode instances the second machine's, each with its own calibration (`--calibration`, `--decode-calibration`). The KV crosses the given link, `latency + bytes / (min(p, d) · bandwidth)`, not overlapped. The paired layout runs `n_p` prefill and `n_d` decode instances within each machine's devices. It sustains `min(n_p·rate_p, n_d·rate_d, C / B)`, keeping only the instances it needs. Here:
- `B` is the mean KV (and recurrent state) bytes a request sends;
- `C` is the link's capacity: `--link-capacity-bytes-per-s`, or by default the per-device bandwidth times the devices on the smaller side.

When `C / B` binds, the report and the deployment record say the link does (#283). Mix sizing (`--target-rps`) buys enough machines on each side for the KV, or, with a given capacity, refuses pairing above `C / B`. Queueing on a busy link is not modelled. It is compared with each machine running its own best layout (colocated or disaggregated within it), on the same devices, so no prices are needed: pairing is recommended only beyond the tie band. `--simulate N` simulates the paired layout with each instance on its own machine's cost model. `--tail` certifies the paired layout's P99s the same way, each instance on its own machine, against each machine's certified rate alone (#231, [tail planning](tail.md#mixed-machines)). `--engine` is single-machine and is refused with `--decode-machine` ([decision 0015](../decisions/0015-heterogeneous-deployments.md)). With `--target-rps` and a price file per machine (`--prices`, `--decode-prices`; `prices-v1` or `silicon-v1`, one currency), it sizes each rate `R` (#228). Paired: for every prefill and decode instance size, `n_p = ⌈R / rate_p⌉` and `n_d = ⌈R / rate_d⌉` instances, packed whole into `⌈n / ⌊N / devices⌋⌉` copies of each machine. Each machine alone: copies of its best single-machine layout. The cheapest wins, then the fewest devices. Not modelled: disaggregation across copies of one machine type (its KV would cross the network between them). **Per-role formats** (`--decode-weights`, `--decode-kv`, `--decode-experts`, #229): the decode machine plans in its own formats. When the KV formats differ, the KV crosses in the prefill format and is converted on arrival. That adds `prompt · (bytes_src + bytes_dst) · Σ_tier (share of KV layers in the tier / tier bandwidth) / d` to the hand-off, with the shares taken from the decode plan's placement by layer count. Narrowing (for example BF16 to FP8) is flagged as lossy. A KV format outside fp32, bf16, fp16, fp8 and int8, or one no decode tier holds, is refused. **The hand-off** (#230): `T = latency + overhead + wire + arrival`, where:
- `wire = bytes / (min(p, d) · bandwidth)`;
- `overhead` is the connector's fixed cost per request (`--link-overhead-us`, measured: time from prefill end to the decode instance holding the KV, minus the wire time);
- `arrival` is the format conversion above, plus one more read and write of the KV in the decode format when it is re-blocked (`--kv-relayout`: page size or head layout differ).

With `--kv-layerwise` (LMCache, Mooncake), each layer's KV streams while later layers prefill, so `wire` becomes `max(wire − prefill(prompt)·(L−1)/L, wire/L)`, per prompt (the analytic pool averages over the prompt-length quantiles; the simulator uses each prompt's own prefill time on a 128-token grid). vLLM's NIXL connector sends after prefill, which is the default.
- **Serial prefill work** (#34). An optional `calib-v1` field, `prefill_profile`, selects the [activation streams](../../experiments/public_calibration/README.md#serial-activation-traffic-during-prefill) in the [Rust step](../../crates/lamport-core/src/cost/activation.rs). The `vllm` profile charges each decoder block for its local streams on the rank processing the prompt chunk. `vllm_marlin` also counts separate routed MXFP4 buffers without expert parallelism. Both use `act_format` and the actual TP split. For a layerwise GPU the added time is logical bytes for the new tokens divided by 0.54 times peak bandwidth on the largest HBM or GDDR weight tier's path. The rate is an assumption from Vidur operator measurements. Fitted weight bandwidth does not change it.
  - The cost adds to the layer time after the read/compute maximum. The first block has no prior residual. Embedding and final norms belong to the stages holding those weights. Placement and search use the same constants. The simulator calls that step once for the work it admits, including the uncached suffix of a partially cached prompt.
  - Missing profile, fitted `efficiency.prefill`, pure decode and machines outside this scope retain their original costs. On a measured step, `source_engine` must match the profile. An ordinary plan omits it and inherits the selected calibration. Neither launch output nor the calibration's free-text `environment` selects a kernel.
- **Mixed attention** (#34). The vLLM profiles use the regular FA3 SM90 query tile as a reference for a shared call. For each prior visible key, `vllm` assigns a tile per query head. The SM90 profile `vllm_marlin` assumes variable-length FA3 and shares the tile among query heads on the same rank using the same KV head. This attention assumption is independent of Marlin's projection kernels. Cap the work per head by the local prompt chunk, with at least the regular one row. Pure steps, speculative decode and layers without separate KV heads keep their costs. See the [equations and replay](../../experiments/public_calibration/mixed_attention.md).
- **Native block FP4 prefill** (#34). Under either active vLLM profile above, assume at most [half of dense peak](../../experiments/public_calibration/README.md#native-block-fp4-prefill) for base, non-routed prompt GEMMs with BF16 activations and NVFP4 or MXFP4 weights. The machine must list that format or its unscaled FP4 peak. An explicit `compute_format` wins.
  - For P new prompt tokens on the rank, W local dense parameters, native peak F and machine prefill efficiency e, use `2PW / (F × min(e, 0.50))` for this part of compute inside the layer's read/compute maximum. Keep the serial input pack above. Decode, LoRA, routed experts, attention scores and the output head retain their rates. The correction is nonnegative, so existing lower bounds remain valid.
- **Trace simulation** (#10, #11, `python/lamport/simulate.py`): continuous batching per instance, each step a decode token for every running request plus prefill from the queue within the token budget and the KV room (as the engines' schedulers admit only prefill tokens they have KV blocks for, a step that doesn't fit is retried with half the prefill tokens; one that doesn't fit without prefill fails), timed by `CostModel.step_time` on that exact batch (memoised on decodes, total context rounded to 128 tokens, and prefill tokens and context: < 0.5% change in TTFT percentiles on Llama-70B, Mistral-7B and gpt-oss-20b). Poisson or gamma arrivals (`cv`), lengths from the workload sampler, least-loaded routing; prefill instances hand prompts to decode instances after the KV transfer time. A run is *stable* when it completes and late requests' median TTFT is at most twice the early ones' plus 50 ms, which is conservative near full load. `lamport plan --workload` reports the highest stable rate (bisection under the decode-only rate `B/(E[output]·TPOT)`) and TTFT at 80% of it. `lamport pd --simulate N` simulates both layouts and normally takes the verdict from the simulated rates. With [`--replacement-timing`](../../experiments/public_calibration/README.md#replacement-timing-under-load), only the colocated simulation is calibrated, so the verdict and ratio stay analytic. Analytic vs simulated rates on H100, Llama-3.1-8B (800 requests):

  | Workload, targets | Layout | Analytic req/s | Simulated req/s | Ratio |
  |---|---|---|---|---|
  | Azure conv, TTFT 500 ms, TPOT 50 ms | colocated | 196.1 | 226.7 | 1.16 |
  | | disaggregated | 145.4 | 140.8 | 0.97 |
  | Azure code, TTFT 300 ms, TPOT 8 ms | colocated | 121.0 | 121.0 | 1.00 |
  | | disaggregated | 141.0 | 130.0 | 0.92 |

  In the second case the analytic verdict (disaggregate, 1.17×) becomes colocate (1.07×, within the tie band) when simulated.
- **Dropped by decision 0009:** move windows (§4) and restore vs recompute (§7), both runtime decisions. Bounds (§8, §10) and a trace simulator exist in the reference and the experiment.
