# Translation notes: vendor-neutral export → vendor controls

Version 1, 2026-12-05. These notes show how `plan-export-v1` (`hal.md` §7) maps onto each vendor's **publicly documented** controls. Every mapping cites its source. Where a control isn't public, it says so: nothing here is inferred.

## Summary

| Export field | d-Matrix Corsair | SambaNova SN40L | Fractile |
|---|---|---|---|
| TP / PP / EP degree per stage | **Maps:** card count and "parallelism type/degree" in Aviator's distributed inference config [1]. TP for scale-up, PP/EP for scale-out [2] | **Maps (partly):** `--tensor-parallel batch\|weight`, up to 8 RDUs per node [5] (from search summaries; re-verify). No public PP/EP control | No public controls [8] |
| Devices used | **Maps:** number of cards [1] | **Maps:** node and replica counts in SambaStack deployment configurations [6] | Not public |
| Compiled shapes (batch × sequence) | Batch size in the generation config [1]. Autoregression runs on device with "no recompilation" [1] | **Maps:** the PEF (compiled artifact) name encodes static shapes, e.g. `ss8192-bs1` [6] | Not public |
| Per-layer-group byte budgets per tier | **No public control.** "Performance mode" (SRAM) vs "capacity mode" (LPDDR) appears in the product brief, but not how a user selects it [3] | **No user control:** HBM/DDR placement is compiler-managed and "transparent to the application developer" (SN40L paper §V-A) [4] | Not public |
| KV format and page size per tier | **No public control.** The engine has paged attention and dynamic cache management, but no settings are documented [2] | **No user control.** The only description is a research paper's fixed-length static cache [7] | Not public |
| Expert placement (MoE) | Not public | CoE runtime copies experts DDR→HBM with LRU eviction; not user-set [4] | Not public |
| Predicted stage times | For the vendor's own comparison | Same | Same |

## What this means

1. **The split and the shapes are realisable today** on Corsair and SN40L, through documented controls. They are the part of a Lamport plan a vendor team can apply without new interfaces.
2. **Memory budgets and KV layout have no public counterpart** at any of the three vendors. In the export they are **advisory**: inputs for a pilot conversation with the vendor's compiler team, not settings anyone can apply today.
   - So no vendor compiler is known to accept an external memory budget, and whether one would accept a budget hint is an open question.
   - It is the main thing to ask in the first technical call.
3. **MoE placement**, where the headroom test shows the largest gains (1.2–2.4×), sits on the side that isn't controllable today. On SN40L it is runtime LRU. Realising it needs a pilot integration (HAL L1), or the vendor exposing a budget hint.
4. **No vendor publishes a vLLM or SGLang hardware plugin** [1][5][8]. So, for now, the HAL L0 path (describe + metrics) plus this export is how Lamport plugs in.

## Per-vendor notes

### d-Matrix Corsair
- **Software stack:** Aviator, with an MLIR-based compiler (not open source) [1].
- **Documented user surface:** a Python distributed-inference config with card count, parallelism type and degree, plus a generation config with batch size [1].
- **Engine:** paged attention, continuous batching and dynamic cache management [2].
- **Export → Aviator:**
  - `split.stages` → card count and PP degree;
  - `split.tp` → TP degree within a card;
  - `groups` → no counterpart; budgets are advisory.
- **Not public:** flag names, limits, how SRAM vs LPDDR mode is selected [3], and any KV setting.

### SambaNova SN40L
- **Documented surface:**
  - SambaStack deployment configurations (ModelProfile/PEF). The PEF name encodes static sequence length and batch size, and the configs cover node and replica counts and ACB vs DCB disaggregation [6].
  - SambaFlow `--tensor-parallel` [5]. This comes from search-result summaries because the page returned 404; re-verify it in a browser.
- **Placement:** compiler-managed; HBM by default when everything fits; experts paged DDR→HBM by the CoE runtime [4].
- **Export → SambaNova:**
  - `split.tp` → tensor-parallel degree;
  - devices → RDU, node and replica counts;
  - shape buckets → the PEF's static `ss`/`bs`;
  - budgets and expert placement → advisory.

### Fractile
- **No public SDK, documentation or programming model** [8].
- Reports of a PyTorch/vLLM/SGLang integration and a QEMU simulator come only from a third-party site [9] and are unverified.
- The export can't be mapped until Fractile publishes controls or a pilot provides them. `machines/fractile-like.yaml` stays a what-if.

## GPU engines: vLLM and SGLang (`engine-launch-v1`)
`lamport plan --engine vllm|sglang` writes launch settings (`crates/lamport-core/src/engine.rs`). The mapping was read from source at **vLLM v0.34.0** and **SGLang v1.0.0**; the flags come from vLLM's `vllm/engine/arg_utils.py`, `vllm/config/` and `vllm/envs.py` at commit 62d4bc3c, and SGLang's `python/sglang/srt/server_args.py` and its argument groups at commit 168f85b3. `lamport serve` re-checks every flag against an allow-list. The two engines use the same words for different things, so each is mapped from the plan, not flag-for-flag.

| Plan | vLLM | SGLang |
|---|---|---|
| `dp` ranks, no EP | `dp` replicas of a `tp × pp` instance | same |
| `tp`, `dp`, EP | `--tensor-parallel-size tp --data-parallel-size dp --enable-expert-parallel` (EP group = TP × DP) | `--tp-size tp·dp --attn-dp-size dp --ep-size tp·dp` (attention DP sits inside TP and adds no GPUs) |
| `pp` and stage layer counts | `--pipeline-parallel-size`, `VLLM_PP_LAYER_PARTITION` | `--pp-size`, `SGLANG_PP_LAYER_PARTITION` |
| In-flight groups `G` | no flag (approximation noted) | `--pp-max-micro-batch-size ⌈B/G⌉`, `--pp-async-batch-depth G−pp` if `G > pp` |
| Concurrency `B` | `--max-num-seqs` per DP rank | `--max-running-requests` per instance |
| Weights BF16 / FP16 / FP8 | `--dtype bfloat16` / `float16` / `--quantization fp8` | same |
| KV BF16 / FP8 | `--kv-cache-dtype bfloat16` / `fp8_e4m3` | same (SGLang has no bare `fp8`) |
| Recurrent state BF16 / FP32 / FP16 (linear-attention models only) | `--mamba-ssm-cache-dtype bfloat16` / `float32` / `float16` (default `auto`: the model dtype, `vllm/config/cache.py`) | `--mamba-ssm-dtype` with the same values (default: the config's `mamba_ssm_dtype`, else FP32, `srt/configs/mamba_utils.py`); always set so the engine matches the plan |
| Redundant experts `R` | `--enable-eplb --eplb-config '{"num_redundant_experts": R}'` | `--ep-num-redundant-experts R --enable-eplb` |
| Weights outside HBM | `--cpu-offload-gb` (GiB per GPU, fullest stage) | `--cpu-offload-gb` (integer, rounded up) |

**Prefill/decode pools** (`lamport pd --engine ... -o pd.json` writes `pd.prefill.<engine>.json` and `pd.decode.<engine>.json`; read from source at the same releases):

| Pool setting | vLLM | SGLang |
|---|---|---|
| Role | `--kv-transfer-config '{"kv_connector": "NixlConnector", "kv_role": "kv_producer"}'` (prefill) / `"kv_consumer"` (decode); `kv_role` is required with a connector (`vllm/config/kv_transfer.py`) | `--disaggregation-mode prefill` / `decode` (`srt/arg_groups/fields/disagg.py`) |
| Prefill batch | `--max-num-batched-tokens <chunk>` and `--max-num-seqs min(chunk, 256)` (vLLM needs batched tokens ≥ seqs) | `--chunked-prefill-size <chunk·attn_dp>` (SGLang divides it by `--attn-dp-size`) |
| Per-replica ports (`lamport serve`) | HTTP from 8100 (prefill) / 8200 (decode); `VLLM_NIXL_SIDE_CHANNEL_PORT` from 5600 / 5700, offset `i·d` per replica | HTTP as vLLM; prefill replicas get `--disaggregation-bootstrap-port 8998 + i` |
| KV transport | NIXL over UCX (the documented default) | the engine's default backend (mooncake) |
| Router | none built in: `tests/v1/kv_connector/nixl_integration/toy_proxy_server.py` from the vLLM repository (a test utility), command printed by `lamport pd` | `sgl-router --worker-urls ...`, which reads each server's role; command printed by `lamport pd` |

Pools are placed on disjoint devices of one machine (`first_device` in the launch file). Different TP on the two sides is supported by both engines for non-MLA models; with MLA attention SGLang asserts equal attention TP when the KV cache is sharded and vLLM's NIXL connector doesn't split MLA heads, so such pairs are marked not realisable.

**Not expressible, reported in `unrealised`:** KV outside device memory (neither engine decodes from host KV), per-expert tiers, and weight formats with no flag (MX/INT formats need a pre-quantized checkpoint). Both engines' EPLB rebalances from observed expert load, while the plan assumes a static balanced placement from the workload's skew (listed under `approximations`). Placement is realised only as an offload amount; the engine chooses which parameters, so it's listed under `approximations`. Always set the partition variable when `pp > 1`: the engines' default remainder rules differ from each other (vLLM fills the stages before the last; SGLang the last ones).

## Sources
1. d-Matrix, LLVM Developers' Meeting 2025 quick talk (Aviator stack slide): https://llvm.org/devmtg/2025-10/slides/quick_talks/jain_srivastava.pdf — and github.com/d-matrix-ai (no vLLM plugin).
2. d-Matrix, Hot Chips 2025: https://hc2025.hotchips.org/assets/program/conference/day2/24_dMatrix_Bhoja_final.pdf
3. d-Matrix Corsair product brief: https://d-matrix.ai/pdf/d-Matrix-Corsair-Product-Brief-FINAL.pdf
4. Prabhakar et al., "SambaNova SN40L", arXiv 2405.07518, §V-A, §V-B: https://arxiv.org/abs/2405.07518
5. SambaNova developer docs, tensor parallel: https://docs.sambanova.ai/developer/latest/tensor-parallel.html (re-verify; 404 to an automated fetch).
6. SambaStack deployment configurations: https://docs.sambanova.ai/docs/en/v2.0.2/sambastack/service-administration/model-deployment/deployment-configurations
7. SnapStream (SambaNova KV cache research): https://arxiv.org/html/2511.03092v5
8. Fractile: https://fractile.com/
9. Sacra on Fractile (third-party, unverified): https://sacra.com/c/fractile/

Not reachable for this version: https://docs.alcf.anl.gov/ai-testbed/sn40l_inference/ (worth a manual look for more SN40L compile and serve controls).
