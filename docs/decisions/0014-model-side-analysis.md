# 0014: Model-side analysis is derived from the one cost model

- **Status:** proposed, 2026-12-16. Issue #152.
- **Context:** Lamport reads each model exactly (`model/hf.rs` turns a Hugging Face config into a per-layer inventory; checkpoint sizes match to the byte), but it never analyses the model as a whole. The split search uses only three facts about the model: KV heads divide TP (or TP is a multiple of them), PP is at most the layer count, and EP is offered for MoE models. Everything else reaches the decision only through predicted step time. Lamport can't say *why* a split wins, which bottleneck binds at which batch and context, or where one strategy overtakes another. It also misses a legality rule: it checks KV heads but not query heads, so it can propose a TP that vLLM refuses (Gemma-3-1B at TP8, Llama-4 and Qwen3.5/3.6-27B at TP16).

## What is published, and what isn't

A literature survey (December 2026; much of it at abstract or snippet level, so "not found" means not found in a limited search):

- **Published:** the batch at which weight reads stop dominating; the MoE batch threshold `B = RP · n_e / n_k`; MLA's decode arithmetic intensity and the advice to run MLA attention data-parallel rather than tensor-parallel ([arXiv 2507.15465](https://arxiv.org/abs/2507.15465)); collective counts per layer ([LIMINAL, 2507.14397](https://arxiv.org/abs/2507.14397)); closed-form layout crossovers for dense transformers on TPUs ([Pope et al., 2211.05102](https://arxiv.org/abs/2211.05102)); one measured TP-versus-EP crossover, Qwen3-235B on 8× H200 between batch 128 and 256 ([2606.26607](https://arxiv.org/abs/2606.26607)).
- **Not found:** a regime map computed from any model's config (where decode is weight-read, KV-read, compute or communication bound across batch and context); a TP cap from KV heads combined with KV bytes; a predicted TP-versus-EP crossover from the expert count, top-k and link speed; split rules for sliding-window, hybrid linear-attention and SSM layers; tier placement derived from architecture.
- **Industry:** NVIDIA AIConfigurator enumerates configurations over measured kernel tables, NVIDIA only, and is in maintenance mode. The Dynamo profiler picks TP, TEP or DEP by architecture class. Neither explains why a configuration wins.

## Options

| Option | Verdict |
|---|---|
| Profile many models, then choose a split for a new one by similarity to known ones | **Rejected.** It interpolates, fails on new architectures, and can't explain its choice. A June 2026 patent (CN122019114B) already does this with a learned predictor. |
| Closed-form cost templates per layer type, written beside `cost/step.rs` | **Rejected.** Two implementations of the same physics drift apart, and then the regime map and the planner disagree. Every new architecture would also touch one more place. |
| **Derive the analysis from the existing cost model** | **Chosen.** One source of truth; the map agrees with the planner by construction. |

## Decision

1. **One cost model.** Regime boundaries and strategy crossovers are found by root-finding (bisection) on `CostModel::step`: the batch or context at which two of a layer's terms are equal (weight read, KV read, compute, communication), or at which two splits tie. Non-linear terms (sliding windows, MoE expert coverage) need no special code. Closed-form expressions are used to *explain* a boundary, computed from the same terms, never as a second model.
2. **Three layers of input, kept separate.**
   - *Architecture facts* come from the model config (the inventory).
   - *Engine behaviour* becomes versioned data: an engine profile per engine version, with a source for every rule. It holds legality constraints (query heads, KV heads, experts and intermediate size divisible by the split), replication rules (KV heads copied when TP exceeds them; MLA's latent copied under TP) and padding (hybrid KV pages). Engines change these between versions, so they are not physics.
   - *Machine facts and calibration* stay in machine files and calibration files.
3. **No new fitted parameters.** Calibration keeps bandwidth, hop latency and per-step overhead. A compute–communication overlap factor (#105) ships only if it improves held-out error.
4. **Pruning stays exact.** A split is skipped only when a bound proves it can't win, never by a rule of thumb.
5. **Adapters are checked against the real model code, offline.** A tiny-config differential test shrinks a model's config (two layers, small dimensions, same structure), builds the Hugging Face class on CPU with random weights, runs one prefill and one decode step, and compares parameter shapes, KV and recurrent-state sizes and FLOP counts with the adapter's inventory for the same tiny config. It is an optional extra with a pinned `transformers`, run nightly and on PRs that add models, not part of the core install or default CI.
6. **Adapters emit layer descriptors.** Each architecture maps config fields onto a fixed set of layer types (attention variants, MLA, linear attention, SSM, MoE, dense FFN), each implemented once in Rust and once in the reference. An architecture built from known layer types needs only a config mapping.

## Phases

| Phase | Work | Gate |
|---|---|---|
| 0 | Engine profiles; legality checks (query heads first), pinned per engine version | Every vLLM refusal reproduced from its source at the pinned version |
| 1 | Regime solver on `step`; `lamport profile`; "why this split" in `plan` | Boundaries match the planner exactly; a full map in under a second |
| 2 | Tiny-config differential test for all shipped models | Exact agreement, or a documented, explained difference |
| 3 | Adapters emit layer descriptors | Parity and golden tests unchanged |
| 4 | Provable pruning rules; closed-form explanation text | Search result unchanged on every test |
| 5 | Predictions recorded in advance and checked against public sweeps (InferenceX, the measured TP/EP crossover, DeepSeek-V3's published deployment) | Hit rate published, misses included |

Deferred until a measured need: overlap modelling (#105), a read-density warm start for tier placement, symbolic tracing with `torch.export`.

## Consequences

- Adding an architecture gets cheaper, not costlier: phases 3 and 2 replace hand-written semantics with a mapping plus an automatic check against the real model code.
- The regime map inherits the cost model's accuracy and nothing better. Its boundaries are reported as bands from the calibration intervals, and two splits within the 10% tie band are reported as a tie.
- Whether decode becomes compute-bound at large batch is disputed in the literature ([2503.08311](https://arxiv.org/abs/2503.08311) against NanoFlow, [2408.12757](https://arxiv.org/abs/2408.12757)). That boundary is reported as unconfirmed until measured; the weight-read/KV-read boundary is exact algebra on the model.
- Everything through phase 4 runs on CPU only.
