# Engine profiles and split legality

Version 2 (draft for review), 2026-12-17. Implements phase 0 of [decision 0014](../decisions/0014-model-side-analysis.md).

Two design reviews read the vLLM v0.34.0 (`62d4bc3c`) and SGLang v1.0.0 (`168f85b3`) source; neither engine was run. This version fixes the second review's findings (`reports/Engine profiles design review 2.md`, F1–F16).

## 1. Problem and status

Lamport plans splits that engines refuse, and it can't say which rule a split breaks.

**Done (rollout step R0, §12):**
- [#165](https://github.com/inferphysics/lamport/pull/165): TP must split heads and intermediates on every layer group. Before this, `candidates()` checked only layer 0's KV heads. Across 1–64 devices, 25 of 29 shipped models were admitted at TP values vLLM refuses, and Qwen3.5-27B on 3 devices was planned at TP3 and marked realisable.
- [#167](https://github.com/inferphysics/lamport/issues/167): `engine::refusals` holds rules that differ by engine:
  - vLLM's 64-padded vocabulary;
  - vLLM's gpt-oss world size, `intermediate % (tp·pp·dp)`;
  - SGLang's expert slots dividing over EP.

  `plan --engine` searches only splits every listed engine accepts, so gpt-oss-120b on 7 devices no longer plans a DP-7 engine vLLM refuses.

**Open after R0, closed by R2 (#190).** Each of these was admitted after R0 and refused by vLLM 0.34; the vLLM profile now refuses them:
- DeepSeek-V3, DeepSeek-V3.2 and Kimi-K2 at TP32 and TP64: the FP8 block check on the dense and shared `down_proj` (`fp8_utils.py:1319-1344`). It needs the checkpoint's quantization block (§4).
- Gemma-3-27B at TP32: SigLIP's 16 heads (`siglip.py:378`). Gemma 3 has no data-parallel encoder mode. It needs the vision heads in `CheckpointFacts` (§4).
- **Unknown, not swept:** rules for vision towers Lamport doesn't model (Qwen3.5, Llama 4), SGLang's FP8 and GDN rules, and LoRA and speculative decoding under attention DP.

**Closed by R4 (#202).** SGLang was judged by whole-unit sharding plus one hand-coded rule (expert slots over EP). Across 1–64 devices, that admitted 159 splits of 6 shipped models that SGLang 1.0.0 refuses, and refused none it accepts. The SGLang profile now refuses them:
- Kimi-K2 (92 splits), DeepSeek-V3 and V3.2 (23 each): with EP, SGLang shards dense and shared-expert MLPs over its whole TP group (`tp·dp`), not attention TP. Kimi-K2's 2048-wide shared expert doesn't split over 3, and DeepSeek's FP8 `down_proj` breaks its 128 blocks over 32.
- Gemma-4-26B-A4B (15) and Gemma-4-31B (3): SGLang shards Gemma 4's vision tower (16 heads) where vLLM replicates it, and Gemma 4's attention uses the full TP group.
- Gemma-3-27B (3): SigLIP's 16 heads at TP32, as on vLLM.

**Why a design and not more hard-coded rules:**
- **Engine rules depend on more than the model:** the engine version, the checkpoint's quantization, launch flags and the platform.
- **The same Lamport split forms different groups on each engine.** SGLang shards dense MLPs over the full `tp·dp` group and picks the embedding and LM-head groups per model file. Without EP inside one engine, vLLM flattens MoE TP across that engine's DP.
- **Engines move fast.** vLLM shipped about 20 minor releases in 2026, roughly every two weeks.

## 2. Goals

1. **Exact legality per target.** A plan for an engine never uses a split that the engine refuses at its pinned version, given the plan's formats, checkpoint and launch flags.
2. **Sourced refusals with a way out.** Every refusal names its rule, the source and the failing quantity, plus the nearest legal alternative: a split, a launch flag, or a model change above or below the current value.
3. **Rules on primitives, not models.** A model built from known layer types needs no new rules; per-architecture overrides are sourced exceptions.
4. **Search stays exact.** The result equals full enumeration over the legal set (trust check D).
5. **One product evaluator.** Rust's, exposed to Python through `lamport._core`. The Python reference is a test oracle over a stated domain: no redundant experts, no stage modes.
6. **Maintenance proportional to upstream change.** A bump reviews only the code that changed. An unchanged profile is carried forward automatically.

**Non-goals for this phase:**
- costing padding, beyond carrying #154's MXFP4 alignment as an effect;
- context parallelism;
- speculative decoding, which also excludes MTP layers from engine targets (§4);
- user-supplied profiles (§11).

## 3. Engine configuration: the evaluation domain

Legality is evaluated on what one engine instance is launched with, not on Lamport's split.

```rust
/// One engine instance's parallel arguments, as written to argv.
pub struct EngineConfig {
    pub engine: Engine,
    pub tp: u32,        // --tensor-parallel-size / --tp-size
    pub dp: u32,        // DP ranks inside this instance (vLLM --data-parallel-size)
    pub pp: u32,
    pub ep: bool,
    pub attn_dp: u32,   // SGLang --attn-dp-size
    pub nnodes: u32,
    pub redundant: u32, // redundant expert replicas (R4: SGLang's experts % EP counts them)
    pub platform: Platform,
    pub knobs: Knobs,
}

/// The same function `EngineLaunch::build` uses for argv: instances, then one instance's config.
pub fn launch_config(plan: &Plan, engine: Engine, m: &Machine, knobs: &Knobs)
    -> (u32 /* replicas */, EngineConfig);
```

Mapping from a Lamport split `(tp, dp, pp, ep)`:

| Case | Replicas | Per-instance `EngineConfig` |
|---|---|---|
| No EP (any engine) | `dp` | `tp, dp = 1, pp, ep = false, attn_dp = 1` |
| EP, vLLM | 1 | `tp, dp, pp, ep = true` |
| EP, SGLang | 1 | `tp = tp·dp, attn_dp = dp, pp, ep = true` (EP size `tp·dp`) |

- **Independent replicas are separate engines.** Without EP, `dp` copies are each launched with DP = 1, so formulas over `EngineConfig.dp` never over-refuse them. This was the second review's F3.
- **`nnodes` comes from the machine's topology.** SGLang's `(tp·pp) % nnodes` rule needs it.
- **One function.** `EngineLaunch::build` is refactored to call `launch_config`, so legality and argv can't disagree.

## 4. Model side: sharding descriptors and checkpoint facts

Descriptors are a **derived view** computed from `ModelSpec` and `CheckpointFacts`, as #165's `tp_units` already is. They are not new fields on `Tensor`, so byte counts and golden vectors can't change.

```rust
pub struct Descriptor {
    pub group: LayerGroupId,
    pub module: &'static str,          // HF module path pattern, for per-module quantization
    pub primitive: Primitive,          // Column | Row | Qkv | Vocab | FusedMoe | Gdn | VisionAttn | VisionMlp | Replicated
    pub parts: Vec<u64>,               // column: output widths of each merged part (gate, up); one for unmerged
    pub in_dim: u64,                   // row: input width (FP8 block_k checks)
    pub heads: Option<Heads>,          // q, kv (qkv); k, v (gdn); vision heads
    pub quant: Quant,                  // per module: None | Fp8Block{n,k} | Mxfp4{block} | …
    pub role: Role,                    // Decoder | Mtp | Vision
    pub block: Block,                  // Attention | Ffn | Other (R4: SGLang groups them apart)
}
```

- **Merged parts.** vLLM skips the FP8 block check for a merged column layer whose parts are misaligned (`linear.py:565-584`). A single width would get the verdict wrong.
- **Row input.** Row layers carry their input width, which the FP8 `block_k` check reads.
- **Per-module quantization** comes from the checkpoint's `quantization_config`, including `modules_to_not_convert` and ignore lists. gpt-oss, for example, keeps attention, the router, the embedding and the LM head unquantized.
- **`CheckpointFacts`** sit beside the inventory, computed in `hf.rs` and hashed into provenance:
  - architecture;
  - quantization method and block;
  - the vision tower's heads and widths, taken from the config even for towers `ModelSpec` doesn't model (Qwen3.5, Llama 4);
  - tied embeddings;
  - vocabulary;
  - `supports_pp`, resolved at bump time by the MRO-aware AST sweep (§10).
- **MTP layers are excluded from engine targets** until speculative decoding is in scope. vLLM builds them only for speculative decoding. They stay in `whole-units` (§5); their sizes equal the main layers' for every shipped model.

## 5. Targets

- **Target ids:**
  - `vllm@<version>[:cuda|rocm|cpu]`;
  - `sglang@<version>[:…]`;
  - `hal:<vendor>@<version>`;
  - `whole-units`.
- **Defaults:**
  - `--engine X` selects the newest supported profile for X.
  - In `lamport plan`, repeated `--engine` flags are alternatives: each engine gets its own legal split search and calibrated plan. The planner's core still supports a joint target set when a shared split is required.
  - A HAL machine selects its HAL profile.
- **Platform.** Machine files carry no vendor or platform field: H100, MI300X and Gaudi files differ only in their text. So:
  - `--engine vllm` on a machine without a recorded platform assumes `:cuda` and says so;
  - non-NVIDIA GPUs need `--target …:rocm`, or a platform field recorded by `lamport detect` in machine-v2;
  - Gaudi and TPU use separate vLLM plugins, so they are separate targets.
- **`whole-units`** (was "ideal", then "physics") is exactly #165's rule set: heads and intermediates split into whole units, with KV heads replicated vLLM-style. Its plans are labelled "not engine-checked". It is the rule set for pre-silicon sizing and machines without a profile. It is not engine-neutral physics, and the name says so.
- **HAL targets** need their own unit multiplier (R6). Furiosa counts TP in processing elements, 8 per card, so Gemma-3-27B at 8 cards is TP64 against 32 query heads. Lamport admits that split today.

## 6. Profile file (`engine-profile-v1`)

- **One file per supported profile line** in `engines/<engine>/<version>.yaml`, embedded with `include_str!`.
  - `applies_to` gives the version range it covers.
  - The newest release and one older are supported; others are added on demand.
- **Format:** machine-file strictness (strict fields, no anchors or tags, 1 MiB cap), with a generated JSON Schema.
- **Load-time validation:** unknown names, type errors and expression-limit violations are rejected when a profile loads, never at evaluation. A build test loads every embedded profile.

```yaml
schema: engine-profile-v1
engine: vllm
version: "0.35.0"
applies_to: ">=0.35.0,<0.37.0"
commit: <sha>
platforms: [cuda, rocm, cpu]

groups:                       # per-instance EngineConfig (§3) → group size per primitive class
  attn: tp
  dense: tp
  moe_tp: "ep ? 1 : tp * dp"  # fused_moe/config.py; dp is this instance's DP (1 for replicas)
  moe_ep: "ep ? tp * dp : 1"
  vocab: tp
  vision: "knob.mm_encoder_tp_mode == 'data' ? 1 : tp"
  world: "tp * pp * dp"

primitives:
  - id: column.out
    on: {primitive: column}
    atom: {all_parts: {divides: [group, part]}}
    source: {file: vllm/model_executor/layers/linear.py, symbol: ColumnParallelLinear.__init__,
             cond: "divide(output_size, self.tp_size)"}
  - id: qkv.kv
    on: {primitive: qkv}
    atom: {divides_or_multiple: [group, heads.kv]}
    source: {…}
  - id: vocab.shard
    on: {primitive: vocab}
    atom: {divides: [group, "round_up(dim, 64)"]}
    source: {…}
  - id: fp8.row                       # refuses DeepSeek-V3 / Kimi-K2 down_proj at TP32
    on: {primitive: row, quant: fp8_block}
    atom: {divides: [quant.k, "in_dim / group"]}
    source: {file: vllm/model_executor/layers/quantization/utils/fp8_utils.py, symbol: validate_fp8_block_shape, cond: …}
  - id: fp8.column
    on: {primitive: column, quant: fp8_block}
    unless: {merged_misaligned: true}  # linear.py: merged layers with a misaligned part skip the check
    atom: {all_parts: {divides: [quant.n, "part / group"]}}
    source: {…}
  - id: fp8.moe
    on: {primitive: fused_moe, quant: fp8_block}
    cases:
      - when: {all: [{divides: [quant.n, "inter / group"]},
                     {any: [{eq: [group, 1]}, {divides: [quant.k, "inter / group"]}]}]}
        effect: exact
      - when: {all: [{ge: ["gcd(quant.n, quant.k, inter / group, hidden)", 32]},
                     {in: [fact.moe_backend, [triton]]}]}
        effect: approximation
      - when: {eq: [fact.moe_backend, unknown]}
        effect: approximation_unverified
      - effect: refuse
    source: {…}
  - id: gdn.k_heads
    on: {primitive: gdn}
    atom: {divides: [group, heads.k]}
    effect: refuse_unchecked
    reason: "qwen_gdn_linear_attn.py floor-divides num_k_heads by tp without a check"
    source: {…}

architectures:                       # sourced overrides: extra rules and group placement
  GptOssForCausalLM:
    extra: [{id: gpt_oss.world, atom: {divides: [world, inter]}, source: {…}}]
  Qwen3MoeForCausalLM:
    extra: [{id: qwen3_moe.tp_le_experts, atom: {le: [attn, experts]}, source: {…}}]
# SGLang group override and launch flag (R4, engines/sglang/1.0.0.yaml):
#   Gemma4ForConditionalGeneration: {groups: {attn: "tp"}}      # attention on the full TP group
#   Gemma3ForConditionalGeneration: {launch: [{flag: ["--enable-multimodal"], source: {…}}]}

knobs:
  mm_encoder_tp_mode:                # transparent: same service
    flag: --mm-encoder-tp-mode
    values: [weights, data]
    supported: [Qwen3VLForConditionalGeneration, Llama4ForConditionalGeneration]
    kind: transparent
    cost: replicated_encoder         # searchable only when the encoder is costed; else knob_required
  mm_tower_off:                      # service-changing: image requests are refused
    flag: "--limit-mm-per-prompt '{\"image\": 0}'"
    kind: service_changing           # only with --text-only and images_per_request = 0
```

**Grammar:**
- Integers use checked `u64` arithmetic: `+ - * /` (exact division), `round_up(x, m)`, `gcd`, `lcm` and `?:`.
- Booleans use `== != < <= > >=`, `&&`, `||` and `!`.
- Enums are typed values: knob and fact values, compared with `==` and `in`.
- Limits: at most 256 nodes and depth 16.

**Atoms:**
- `divides`, `divides_or_multiple`, `eq`, `le`, `ge`, `in`;
- `all`, `any`;
- `all_parts`, which applies to every part of a merged column;
- `cases`.

**Evaluation errors** (overflow or inexact division at evaluation):
- inside a `cases.when`, the case is false;
- elsewhere, the split is refused with the reason.

**Effects:**
- `exact`;
- `refuse`;
- `refuse_unchecked`, which needs a `reason`;
- `approximation`, with an optional cost hook. #154's MXFP4 expert alignment moves here as a `pad` hook;
- `approximation_unverified`;
- `knob_required`.

**Backend facts.** The MoE backend is chosen at run time from hardware and flags. It is resolved per platform into `fact.moe_backend`. When it can't be resolved, the value is `unknown` and the verdict is `approximation_unverified`, never `exact`.

**Unknown primitives fail closed:** "no rule coverage for `<primitive>` on `<target>`".

**Sources are structural:** `file`, the enclosing `symbol` and the normalised `cond`. The lockfile is described in §10.

## 7. Evaluation and search

1. Compute descriptors and facts once per model.
2. For each split and each allowed knob setting, compute `launch_config`, then the group sizes.
3. The verdict is the conjunction of the primitive atoms over the descriptors, plus any architecture extras. It is memoised on the full input vector: groups, knobs, formats, quantization, `nnodes`, redundant experts and role.
4. The result is a `LegalTable`: for each split, its verdict, the failing atoms and the knob settings that make it legal.
5. The search runs on `candidates ∩ legal` (`SplitSpace::targets`, `EngineTarget`).
   - Trust check D holds because the full-enumeration reference uses the same table.
   - Bounds are per candidate, so pruning stays exact.
   - The TTFT limit and the tie band apply unchanged.
   - Stage modes are unaffected by the rules swept so far. This is unverified for hybrid and MTP models under PP.
6. **Knobs:**
   - A *transparent* knob is searchable only when its cost is modelled. Otherwise the split is reported as `knob_required`, with "uncosted".
   - A *service-changing* knob is never chosen by the search. It needs `--text-only`, and a workload with `images_per_request = 0`.
   - Two knobs to start.
7. **Cost:** a few thousand splits at 1024 devices, times tens of atoms over a handful of distinct groups: microseconds. No SMT solver.

## 8. Explanations, counterfactuals, co-design

The same evaluator answers four questions:

- **Why refused:** the failing atoms, with sources. Example: `TP16 refused on vllm@0.35.0: 24 query heads not divisible by 16 (config/model.py, verify_with_parallel_config)`.
- **Nearest legal split:** first at the same device count, then at ± devices. Ranked by L1 distance over `(tp, dp, pp)`, then by the cost bound.
- **Knob fix:** the knob values under which the split is legal, with each knob's kind.
- **Model counterfactual:** for a fact `x`, enumerate `[1, 4x]` and report the nearest legal value below and above. Example: "40 query heads: TP16 is legal at 32 or 48".
- **Co-design** (`--codesign 6,12,24`): enumerate each fact over a bounded range and compress the result to residue classes.
  - Example: query heads must be a multiple of 24.
  - KV heads must be in {1, 2, 3, 6, 12} or a multiple of 24. 4 and 8 fail at TP6.
- **Examples are generated, not hand-written:** the examples in this document and in `lamport legal --help` come from a test that runs the evaluator.

**CLI:** `lamport legal --model M --devices N [--engine …] [--explain] [--json]` (R3a #194, R3b #196), with JSON output under `legality-v1`. This example is generated by the evaluator and checked by `tests/python/test_legal_cli.py`:

<!-- legal-example: lamport legal --model models/llama-3.1-8b --devices 6 -->
```text
llama-3.1-8b on 6 devices (vllm: vllm@0.34.0)

split        vllm
tp1 dp1 pp6  legal
tp1 dp2 pp3  legal
tp1 dp3 pp2  legal
tp1 dp6 pp1  legal
tp2 dp1 pp3  legal
tp2 dp3 pp1  legal
tp3 dp1 pp2  refused: q_heads, kv_heads, column_out
tp3 dp2 pp1  refused: q_heads, kv_heads, column_out
tp6 dp1 pp1  refused: q_heads, kv_heads, column_out
```
<!-- /legal-example -->

The co-design query, generated the same way:

<!-- legal-example: lamport legal --model models/llama-3.1-8b --codesign 6,12,24 -->
```text
Co-design for TP 6, 12, 24 on vllm@0.34.0:
  heads.q of model.layers.*.self_attn.qkv_proj: a multiple of 24 (model has 32: fails; nearest passing 24 or 48)
  heads.kv of model.layers.*.self_attn.qkv_proj: 1, 2, 3, 6, 12 or a multiple of 24 (model has 8: fails; nearest passing 6 or 12)
  part of model.layers.*.mlp.gate_up_proj: a multiple of 24 (model has 14336: fails; nearest passing 14328 or 14352)
  part of model.embed_tokens: no simple pattern (model has 128256: ok)
  part of lm_head: no simple pattern (model has 128256: ok)
```
<!-- /legal-example -->

## 9. Plan IR and launch

- **`realisable` stays.** It keeps being populated, marked deprecated. HAL consumers read it.
- **A new `targets` map is added beside it:** `{target_id: {verdict, rules, profile_id, profile_sha256, verification_level}}`. That is additive, a minor IR version.
- **`plan-v2`** is deferred until `realisable` can be removed.
- **`EngineLaunch`** reads `verified_against`, approximations and knob flags from the profile.
- **vLLM pipeline micro-batches.** A plan with `G ≠ pp` under vLLM becomes a costed approximation, not a silent difference.
- **Legality matrix.** A generated matrix (models × TP × engines, with rule ids) is published with each profile line.

## 10. Verification and maintenance

1. **Regression table** (R0.5, committed). `tests/fixtures/legality/<target>.json` lists, for every shipped model and every split of 1–64 devices, the verdict and the failing rule ids.
   - It is seeded from the reviews' independent re-implementation, then corrected by the oracle.
   - Rust and Python are both tested against it.
   - A parity test checks Rust's `tp_units` against Python's. The Python shared intermediate is `shared_params // (3·hidden)`, which floors silently if a bias term is ever added.
   - Implemented in #182: `tools/legality_oracle.py` writes `tests/fixtures/legality/vllm-0.34.0.json` from each model's config, without using Lamport's inventory; `crates/lamport-core/tests/legality_table.rs` and `tests/python/test_legality_table.py` test against it. Splits refused only by `known_open` rules (FP8 blocks, vision towers) are exactly the ones §1 lists as open.
2. **Structural anchors** (default CI, offline). `engines/<engine>/<version>.lock.json` records, per rule:
   - the file's sha256;
   - the qualname;
   - the normalised condition's AST hash;
   - an informational line number.

   No upstream source is stored in the repository.
3. **Bump tool** (`tools/profile_bump.py`; parses with `ast` and never imports engine code).
   - Walk the call graph from each shipped architecture's constructors and the `verify_*` functions.
   - Collect parallel-size checks: `divide`, `assert`, `%`, comparisons and `//`.
   - Diff that site set against the previous profile line.
   - **An empty delta carries the profile forward:** widen `applies_to`, refresh the hashes, and need no review.
   - A non-empty delta must be reviewed site by site, each site either covered by a rule or waived with a reason.
4. **CPU oracle** (nightly, and on non-empty bumps; ubuntu-24.04; the pinned CPU wheel, hash-locked).
   - For every model, every split of 1–64 devices and every knob value, it runs:
     - `verify_with_parallel_config` and the `ParallelConfig` checks;
     - a build on the meta device with stub coordinators and a fake process group.
   - No network access and never `-O`.
   - Two known costs:
     - the fake process group lives in `torch.testing._internal`, so the oracle pins torch with the wheel;
     - multimodal configs need their preprocessor files committed beside `models/`.
5. **GPU oracle.** The same harness on one CUDA GPU covers platform-dispatched NVIDIA code (Qwen3.5, DeepSeek-V3.2) and the CUDA FP8 backends.
   - It runs once per profile line, not per release, because it costs cloud money (no local GPU).
   - "One GPU is enough" is unverified until the first run.
6. **Verification levels.** Each rule records `oracle-gpu`, `oracle-cpu` or `anchor`. Plans state the weakest level they used. A profile line reaches v1.0 only after a GPU-oracle run.

## 11. Security

- **User-supplied profiles** (`--engine-profile`) and their `lamport serve` gate are deferred until after R5. Nobody has asked for them, and they add attack surface. When added, they follow machine-file parsing, the expression limits, a `user:` namespace and a recorded sha256.
- **Profile text** that reaches `approximations` never enters argv; control characters are stripped.
- **The oracle** executes engine code, so it runs in an isolated CI job with hash-pinned wheels and no secrets.

## 12. Rollout

| Step | Work | Gate |
|---|---|---|
| R0 | #165 (heads and intermediates, every group) and #167 (`engine::refusals`; `plan --engine` searches legal splits) | Done |
| R0.5 | Regression table and Rust/Python `tp_units` parity test (§10.1) | Done (#183) |
| R1 | `launch_config` and `EngineConfig` (§3); descriptors and `CheckpointFacts` as a derived view (§4) | Done (#187, #186) |
| R2 | Evaluator (Rust, exposed through `_core`), the vLLM profile line, search integration; FP8 and vision rules close §1's open refusals | Done (#189, #191, #192): exact against the independent oracle on every split of 1–128 devices and composite counts to 1024 for every shipped model; trust check D unchanged. The CPU oracle is still to do |
| R3 | `lamport legal`, explanations, two launch knobs, the `targets` IR map, the co-design query | Done (#195, #196): every refusal has a source, a nearest legal split and model counterfactuals; knob fixes are reported (transparent knobs aren't searched until their cost is modelled; `--knob` opts in); examples generated by a test |
| R4 | SGLang profile line with per-architecture group overrides | Done (#202): every shipped architecture's source read at `168f85b3` (a full sweep, not a delta: the lockfile of §10.2 doesn't exist yet and lands with R5); exact against the independent oracle on every split of 1–128 devices and composite counts to 1024; the overrides the table can't distinguish are tested by rule id. The CPU oracle moves to R5 |
| R5 | CPU oracle in CI; one GPU-oracle run per profile line | Zero unexplained disagreements |
| R6 | HAL profiles with unit multipliers, replacing free-text `vendor_rules`; co-design; published matrix | Vendor review of each profile |

## 13. Known unknowns

- **Not run against the engines:** every rule comes from reading source. R5 closes that.
- **Oracle reach:**
  - Meta-device construction with stub coordinators may not work for every architecture on the CPU wheel.
  - The CPU oracle may not reach the FP8 checks at all.
  - Whether one GPU suffices for the GPU oracle is untested.
- **Qwen3.5's key-head floor division:** whether it crashes at start-up or produces wrong output is unknown.
- **SGLang (R4):**
  - Gemma 4 shards attention over the full TP group and has no attention-DP path of its own. SGLang doesn't refuse `--attn-dp-size` for it, and whether its output is right under attention DP is unverified. Lamport only uses attention DP with EP, so this affects Gemma-4-26B-A4B with EP.
  - Block-FP8 MoE alignment depends on SGLang's MoE runner backend and platform (a blockwise tail on CUDA Triton, a finer scale grid otherwise), so it isn't a rule. The oracle checks that no verdict on a shipped model depends on it.
  - `(tp·pp) % nnodes` isn't checked: legality is evaluated without a machine.
  - Qwen3-Next's shared expert is fused into the MoE on CUDA and ROCm only; the profile covers those platforms.
- **Not yet swept:**
  - SGLang: LoRA and speculative decoding under attention DP; block-FP8 QKV (no shipped checkpoint has one);
  - vLLM: gpt-oss's MXFP4 intermediate padding and the ROCm aiter paths;
  - stage-dependent rules for hybrid models under PP.
