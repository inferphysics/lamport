//! Model specs: a transformer described as layer groups of tensor classes (`architecture.md` §4.1).
//!
//! A spec is built from a Hugging Face `config.json` by an adapter chosen from `model_type`
//! ([`hf`]). It holds structure only — parameter counts, KV elements and FLOPs per token — and no
//! number formats: bytes are decided by the plan (weights and KV formats are plan variables).
//!
//! Every count here is exact integer arithmetic; the tests check totals against the checkpoint
//! sizes published in each model's `model.safetensors.index.json`.

pub mod facts;
pub mod hf;
pub mod sharding;
pub mod v4;

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// What a group of weights is, for placement and sharding.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum TensorClass {
    /// Token embedding table (a lookup, not a matmul).
    Embedding,
    /// Learned absolute positions, looked up on the first stage.
    PositionEmbedding,
    /// Unshared projections between token width and decoder width.
    EmbeddingProj,
    /// Output projection to the vocabulary.
    LmHead,
    /// Query/key/value projections, including MLA down/up projections.
    AttnQkv,
    /// Attention output projection.
    AttnOut,
    /// Dense feed-forward (gate, up, down).
    Mlp,
    /// Routed MoE experts (all experts of the layer).
    Expert,
    /// Shared (always-active) MoE experts.
    SharedExpert,
    /// MoE router (gate) and its bias.
    Router,
    /// Token-id routing lookup table (`tid2eid`), a lookup rather than a matmul.
    HashTable,
    /// Norm weights and other per-channel vectors.
    Norm,
    /// MTP-specific projections (e.g. DeepSeek `eh_proj`).
    MtpProj,
}

/// Attention variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Attention {
    /// Grouped-query attention (MHA and MQA are special cases).
    Gqa {
        /// Query heads.
        heads: u32,
        /// Key/value heads.
        kv_heads: u32,
        /// Head dimension.
        head_dim: u32,
        /// Biases on q, k, v.
        qkv_bias: bool,
        /// Bias on the output projection.
        out_bias: bool,
        /// Per-head RMSNorm on q and k (Qwen3).
        qk_norm: bool,
        /// Full-width RMSNorm on q and k projections (OLMo 2: ``heads * head_dim`` and
        /// ``kv_heads * head_dim`` instead of per-head ``head_dim``).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        qk_norm_full: bool,
        /// A learned attention-sink logit per head (gpt-oss).
        #[serde(default)]
        sinks: bool,
        /// Gated attention output (Qwen3-Next): the query projection also produces a sigmoid
        /// gate per query channel, doubling its width.
        #[serde(default)]
        gate: bool,
    },
    /// Gated DeltaNet linear attention (Qwen3-Next): no KV cache; each request keeps a fixed-size
    /// recurrent state (`value_heads × key_head_dim × value_head_dim`) and a short-convolution
    /// state, read and written every step whatever the context.
    GatedDeltaNet {
        /// Query/key heads (`linear_num_key_heads`).
        key_heads: u32,
        /// Value heads (`linear_num_value_heads`).
        value_heads: u32,
        /// Query/key head dimension.
        key_head_dim: u32,
        /// Value head dimension.
        value_head_dim: u32,
        /// Causal convolution kernel width (`linear_conv_kernel_dim`).
        conv_kernel: u32,
    },
    /// Kimi Delta Attention (Kimi Linear): channel-wise gated delta-rule linear attention. No KV
    /// cache; each request keeps a `heads × head_dim × head_dim` recurrent state and a
    /// short-convolution state over q, k and v. Per-head `A_log` and per-channel `dt_bias` are
    /// FP32; q, k, v, the decay gate (low-rank `f_a`/`f_b`) and output gate (`g_a`/`g_b`) are
    /// projected separately.
    KimiDeltaNet {
        /// Linear-attention heads (`linear_attn_config.num_heads`).
        heads: u32,
        /// Key/value head dimension (`linear_attn_config.head_dim`).
        head_dim: u32,
        /// Causal short-convolution width (`linear_attn_config.short_conv_kernel_size`).
        conv_kernel: u32,
    },
    /// Mamba-2 selective state-space mixer (Nemotron-H): no KV cache; each request keeps a
    /// fixed-size SSM state (`heads × head_dim × state`) and a short-convolution state over
    /// `x`, `B` and `C`, read and written every step whatever the context.
    Mamba2 {
        /// SSM heads (`mamba_num_heads`).
        heads: u32,
        /// Head dimension (`mamba_head_dim`); `heads × head_dim` is the inner width.
        head_dim: u32,
        /// B/C groups (`n_groups`).
        groups: u32,
        /// SSM state size per head channel (`ssm_state_size`).
        state: u32,
        /// Causal convolution kernel width (`conv_kernel`).
        conv_kernel: u32,
        /// The convolution has a bias (`use_conv_bias`).
        conv_bias: bool,
    },
    /// No token mixer: the layer is an MLP-only block of a hybrid (Nemotron-H `-`).
    None,
    /// Multi-head latent attention (DeepSeek-V2/V3).
    Mla {
        /// Heads.
        heads: u32,
        /// Query low-rank dimension; `None` means a full query projection.
        q_lora_rank: Option<u32>,
        /// Latent KV dimension (the cached part, with the rope key).
        ///
        /// For DeepSeek-V4's compressed attention (`csa`, `hca`) this is the width of the
        /// compressed cache entry (`head_dim`, the windowed and compressed KV are one cache of
        /// `head_dim`-wide entries), not a latent that is up-projected; the cache stays
        /// replicated under TP as for any MLA latent.
        kv_lora_rank: u32,
        /// Non-rotary query/key dimension per head.
        qk_nope_head_dim: u32,
        /// Rotary query/key dimension per head (shared across heads for the key).
        qk_rope_head_dim: u32,
        /// Value dimension per head.
        v_head_dim: u32,
        /// Grouped low-rank output projection (`o_groups`, `o_lora_rank`): the heads split into
        /// `o_groups` groups, each `heads / o_groups × value_head_dim → o_lora_rank → hidden`
        /// (head-major `ColumnParallelLinear` then `RowParallelLinear` in the inference code).
        /// `None` = a full output projection.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        out_lora: Option<OutLora>,
        /// KV compressor of a compressed-attention layer (DeepSeek-V4 CSA / HCA): drains the
        /// cache above the sliding window into one entry per `ratio` tokens. Its parameters are
        /// counted here; what is cached and read is the layer group's `compressed`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        compressor: Option<Compressor>,
        /// Lightning indexer of DeepSeek Sparse Attention (DeepSeek-V3.2): each query attends
        /// to the `topk` tokens it scores highest, scored over all cached index keys.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        indexer: Option<Indexer>,
    },
}

/// DeepSeek-V4's grouped low-rank output projection (the `o_groups` / `o_lora_rank` fields).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OutLora {
    /// Output groups (`o_groups`); `heads % groups == 0`.
    pub groups: u32,
    /// Low rank per group (`o_lora_rank`).
    pub rank: u32,
}

/// What a compressed-attention layer keeps in its cache and how often it reads it.
///
/// DeepSeek-V4 (`deepseek_v4`) splits each layer's attention into the last `window` tokens of the
/// sliding window, kept at full resolution, and the entries that the layer's KV compressor pools
/// from every `ratio` tokens (`compress_ratios[layer]`: 4 in CSA layers, 128 in HCA layers, 0 in
/// the 128-token-window-only layers 0, 1 and the last one): one entry per `ratio` tokens, stored
/// for the whole context. CSA layers (`ratio == 4`) select entries with the lightning indexer
/// (top-`k` entries); HCA layers read every compressed entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct CompressedCache {
    /// Tokens pooled into one compressed entry (`compress_ratios[layer]`).
    pub ratio: u32,
    /// Compressed entries pooled with overlapping windows (CSA: `2 ×` projections).
    pub overlap: bool,
    /// Width of one compressed entry, elements (`head_dim`): the KV compressor's `wkv`/`wgate`
    /// projections, its gate positions and its entry norm are counted in the parameters.
    pub width: u32,
    /// Width of one indexer key entry, elements (`index_head_dim`), for CSA layers whose indexer
    /// compresses its keys; `0` for HCA (no indexer).
    pub index_width: u32,
}

/// Compressed KV cache of DeepSeek-V4's Compressed and Heavily Compressed attention (`csa`,
/// `hca`): above the 128-token window, cache entries pool `ratio` tokens into one entry with
/// learned gates (a gated average; `Compressor` in the checkpoint's `inference/model.py`). The
/// compressor's projections run on every token and are not split across TP (like the latent
/// projections); the pooled entry is `width` wide (`head_dim` for the KV entries, `index_head_dim`
/// for the indexer's keys).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Compressor {
    /// Tokens pooled into one cached entry (`compress_ratios`: 4 for CSA, 128 for HCA).
    pub ratio: u32,
    /// Overlapping pooling windows (CSA, `ratio == 4`): each entry pools the current `ratio`
    /// tokens and the `ratio` before them, so the projections are `2 × width` wide and every
    /// token is pooled into two entries. HCA pools each token into one entry.
    pub overlap: bool,
}

impl Compressor {
    /// Parameters per layer `(matmul, other)` of a compressor over entries of width `width`: the
    /// KV and gate projections (`hidden → (1 + overlap) × width`), the learned position gate
    /// (`ratio × (1 + overlap) × width`) and the entry RMS norm (`width`).
    pub fn params(hidden: u64, width: u64, ratio: u32, overlap: bool) -> (u64, u64) {
        let coff = 1 + u64::from(overlap);
        (
            2 * hidden * coff * width,
            u64::from(ratio) * coff * width + width,
        )
    }
}

/// The lightning indexer of DeepSeek Sparse Attention, or of DeepSeek-V4's Compressed Sparse
/// Attention (which scores compressed entries, `ratio` tokens each).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Indexer {
    /// Indexer heads (`index_n_heads`).
    pub heads: u32,
    /// Indexer head dimension; one key of this size is cached per token (`index_head_dim`), or per
    /// compressed entry (one per `compressor.ratio` tokens, 4 in CSA).
    pub head_dim: u32,
    /// Tokens each query attends to (`index_topk`), i.e. `index_topk` compressed entries in CSA.
    pub topk: u32,
    /// The indexer's own key compressor (CSA): its keys are pooled with the same rule as the KV
    /// entries, `index_head_dim` wide; `None` for DeepSeek-V3.2, whose index keys are per token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compressor: Option<Compressor>,
}

impl Indexer {
    /// Parameters per layer: `wq_b` (from the query low rank), `weights_proj`, and on DeepSeek
    /// V3.2 `wk` and `k_norm` (weight and bias); DeepSeek-V4's indexer has no `wk`/`k_norm` and
    /// pools its keys in `compressor` instead.
    pub fn params(&self, hidden: u64, q_lora_rank: u64) -> (u64, u64) {
        let (h, d) = (u64::from(self.heads), u64::from(self.head_dim));
        let (mut mm, mut norm) = if self.compressor.is_some() {
            (q_lora_rank * h * d + hidden * h, 0)
        } else {
            (q_lora_rank * h * d + hidden * d + hidden * h, 2 * d)
        };
        if let Some(comp) = self.compressor {
            let (m, n) = Compressor::params(hidden, d, comp.ratio, comp.overlap);
            mm += m;
            norm += n;
        }
        (mm, norm)
    }

    /// Scoring FLOPs per query token per cached entry (token for V3.2, compressed entry for V4):
    /// a dot product per head, then the weighted sum over heads.
    pub fn flops_per_context_token(&self) -> u64 {
        2 * u64::from(self.heads) * (u64::from(self.head_dim) + 1)
    }
}

/// Feed-forward variant. Gated (SwiGLU-style: gate, up and down matrices) unless `gated` is
/// false (Nemotron-H: up and down only, on the dense MLP and on every MoE expert).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Ffn {
    /// Dense gated MLP.
    Dense {
        /// Intermediate size.
        intermediate: u32,
        /// Biases on the three projections.
        bias: bool,
        /// Gated (gate, up, down); false = up and down only (Nemotron-H relu²).
        #[serde(default = "default_true", skip_serializing_if = "is_true")]
        gated: bool,
    },
    /// No feed-forward: the layer is a mixer-only block of a hybrid (Nemotron-H `M`, `*`).
    None,
    /// Mixture of experts.
    Moe {
        /// Routed experts.
        experts: u32,
        /// Experts selected per token.
        top_k: u32,
        /// Intermediate size of one routed expert.
        expert_intermediate: u32,
        /// Total intermediate size of the shared experts (0 if none).
        shared_intermediate: u32,
        /// The router has a per-expert bias vector (DeepSeek-V3 `e_score_correction_bias`).
        router_bias: bool,
        /// Each expert has biases on its gate/up and down projections (gpt-oss).
        #[serde(default)]
        expert_bias: bool,
        /// A sigmoid gate (`hidden → 1`) scales the shared expert's output (Qwen3-Next).
        #[serde(default)]
        shared_gate: bool,
        /// Gemma 4: the router scales its input (`hidden`) and each expert's weight
        /// (`experts`), and three RMSNorms wrap the dense and expert branches (`3 × hidden`).
        /// Vectors, costed with norms.
        #[serde(default)]
        scaled_router: bool,
        /// Routed and shared experts are gated (gate, up, down); false = up and down only
        /// (Nemotron-H relu² experts).
        #[serde(default = "default_true", skip_serializing_if = "is_true")]
        gated: bool,
        /// DeepSeek-V4 token-id hash routing: entries of the layer's `tid2eid` table
        /// (`vocab_size × top_k`), whose rows select the experts for each token. `None` = score
        /// top-k routing; hash-routed layers have no router bias.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        hash_table: Option<u32>,
    },
}

#[allow(clippy::trivially_copy_pass_by_ref)]
fn is_true(b: &bool) -> bool {
    *b
}

fn default_true() -> bool {
    true
}

/// What a layer group is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LayerRole {
    /// A decoder layer of the main model.
    Decoder,
    /// A multi-token-prediction module layer (used for speculative decode).
    Mtp,
}

/// Consecutive identical layers `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[allow(clippy::struct_excessive_bools)] // independent norm-layout switches, not states
pub struct LayerGroup {
    /// First layer index.
    pub start: u32,
    /// One past the last layer index.
    pub end: u32,
    /// Decoder or MTP.
    pub role: LayerRole,
    /// Attention.
    pub attention: Attention,
    /// Feed-forward.
    pub ffn: Ffn,
    /// Sliding attention window, tokens: the layer stores and attends to at most the last
    /// `window` tokens of a request. `None` = full attention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<u32>,
    /// Chunked attention, tokens (Llama 4): a token attends only within its fixed-size chunk
    /// of positions `[⌊p/chunk⌋·chunk, p]`, so a request at context `c` attends to `c mod chunk`
    /// cached tokens. Never set together with `window`. `None` = not chunked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk: Option<u32>,
    /// Gemma's sandwich norms: a post-attention norm and pre- and post-feedforward norms, four
    /// hidden-size norms per layer instead of two.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub extra_norms: bool,
    /// One hidden-size norm per layer instead of two (Nemotron-H: each layer holds a single
    /// mixer, Mamba-2, attention or MLP, behind one pre-norm).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub single_norm: bool,
    /// Affine LayerNorm stores a bias beside each scale (BLOOM).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub norm_bias: bool,
    /// An MTP layer whose shared head has no final norm (ERNIE 4.5: only `mtp_emb_norm` and
    /// `mtp_hidden_norm`).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub no_head_norm: bool,
    /// Compressed cache entries (DeepSeek-V4 `csa` / `hca`): `ratio` tokens pooled into one entry
    /// per layer. `None` = none (the layer's KV is the MLA latent or GQA heads, read per token).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compressed: Option<CompressedCache>,
}

/// Where a spec came from (N13 provenance).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ModelSource {
    /// `model_type` from the config.
    pub model_type: String,
    /// SHA-256 of the config file bytes.
    pub config_sha256: String,
}

/// A learned position table and possibly narrower input and output token vectors (GPT-2 and OPT).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct LearnedEmbeddings {
    /// Width of each token embedding and LM-head row.
    pub word_dim: u32,
    /// Rows of the position table, including any offset. Each row has hidden width.
    pub position_rows: u32,
}

/// A model, as layer groups.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelSpec {
    /// Name.
    pub name: String,
    /// Hidden size.
    pub hidden: u32,
    /// Vocabulary size.
    pub vocab: u32,
    /// Input embedding and LM head share one matrix.
    pub tied_embeddings: bool,
    /// Learned position and token embedding geometry, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub learned_embeddings: Option<LearnedEmbeddings>,
    /// One extra learned scalar per output row, sharded with the LM head.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub lm_head_bias: bool,
    /// Layer groups, main decoder first, then MTP layers.
    pub groups: Vec<LayerGroup>,
    /// Vision encoder and projector of a vision-language model; `None` for text-only models.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision: Option<VisionEncoder>,
    /// DeepSeek-V4's mHC hyper-connection vectors: checkpoint parameters the counted matrices
    /// leave out (`v4::extras`). Decoder + head part in `total_params`; MTP part in
    /// `mtp_params`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub v4_extras: Option<V4Extras>,
    /// Hidden-size norm vectors outside the blocks. Normally just the final scale.
    /// BLOOM has a scale and bias after the embedding and at the output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outer_norm_vectors: Option<u32>,
    /// Provenance.
    pub source: ModelSource,
}

/// DeepSeek-V4 checkpoint elements outside the counted matrices: mHC vectors (`Block`, `head`,
/// MTP); one unit of `total_params` / `mtp_params`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct V4Extras {
    /// Decoder + head elements of `total_params` not in any tensor class.
    pub main: u64,
    /// MTP layer elements (mHC head + FP4 scales) not in `mtp_params`.
    pub mtp: u64,
}

/// Parameter counts per tensor class.
pub type ParamCounts = BTreeMap<TensorClass, u64>;

/// A ViT vision encoder (SigLIP) and the projector into the language model (Gemma 3). An image
/// of `image_size²` pixels becomes `(image_size / patch_size)²` patch tokens, which `layers`
/// pre-norm transformer layers with full (bidirectional) attention process; the projector pools
/// them to `tokens_per_image` and maps them to the language model's width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct VisionEncoder {
    /// Encoder layers.
    pub layers: u32,
    /// Encoder width.
    pub hidden: u32,
    /// Encoder MLP width.
    pub intermediate: u32,
    /// Image side, pixels.
    pub image_size: u32,
    /// Patch side, pixels.
    pub patch_size: u32,
    /// Colour channels.
    pub channels: u32,
    /// Tokens per image passed to the language model.
    pub tokens_per_image: u32,
}

impl VisionEncoder {
    /// Patch tokens per image.
    pub fn patches(&self) -> u64 {
        u64::from(self.image_size / self.patch_size).pow(2)
    }

    /// `(matmul weights split by tensor parallelism, everything else)`, elements, for a
    /// language model of width `lm_hidden`. Per layer: two layer norms (weight and bias),
    /// q/k/v/o with biases, and a biased MLP; plus the patch convolution (with bias), learned
    /// position embeddings, the post-layer norm, and the projector (`hidden x lm_hidden` and an
    /// RMS norm of `hidden`). O(1).
    pub fn params(&self, lm_hidden: u64) -> (u64, u64) {
        let (d, i) = (u64::from(self.hidden), u64::from(self.intermediate));
        let p = u64::from(self.patch_size);
        let matmul = u64::from(self.layers) * (4 * d * d + 2 * d * i);
        let per_layer_vectors = 4 * d + 4 * d + i + d; // norms, attention biases, MLP biases
        let rest = u64::from(self.layers) * per_layer_vectors
            + d * u64::from(self.channels) * p * p
            + d
            + self.patches() * d
            + 2 * d
            + d * lm_hidden
            + d;
        (matmul, rest)
    }

    /// FLOPs to encode one image and project it: the patch convolution, `layers` x (matmuls
    /// over every patch + full attention `4·T²·d`), and the projection of `tokens_per_image`
    /// tokens. O(1).
    #[allow(clippy::cast_precision_loss)]
    pub fn flops_per_image(&self, lm_hidden: u64) -> f64 {
        let t = self.patches() as f64;
        let (d, i) = (f64::from(self.hidden), f64::from(self.intermediate));
        let p = f64::from(self.patch_size);
        let conv = 2.0 * t * d * f64::from(self.channels) * p * p;
        let per_layer = 2.0 * t * (4.0 * d * d + 2.0 * d * i) + 4.0 * t * t * d;
        let proj = 2.0 * f64::from(self.tokens_per_image) * d * lm_hidden as f64;
        conv + f64::from(self.layers) * per_layer + proj
    }
}

fn add(counts: &mut ParamCounts, class: TensorClass, n: u64) {
    if n > 0 {
        *counts.entry(class).or_insert(0) += n;
    }
}

impl Attention {
    /// Weight parameters of one layer's attention, per class. O(1).
    #[allow(clippy::too_many_lines)]
    pub fn params(&self, hidden: u64, out: &mut ParamCounts) {
        match *self {
            Attention::Gqa {
                heads,
                kv_heads,
                head_dim,
                qkv_bias,
                out_bias,
                qk_norm,
                qk_norm_full,
                sinks,
                gate,
            } => {
                let (q, kv, d) = (u64::from(heads), u64::from(kv_heads), u64::from(head_dim));
                if sinks {
                    add(out, TensorClass::Norm, q);
                }
                let gq = if gate { 2 * q } else { q };
                add(out, TensorClass::AttnQkv, hidden * (gq + 2 * kv) * d);
                add(out, TensorClass::AttnOut, q * d * hidden);
                if qkv_bias {
                    add(out, TensorClass::AttnQkv, (q + 2 * kv) * d);
                }
                if out_bias {
                    add(out, TensorClass::AttnOut, hidden);
                }
                if qk_norm {
                    add(out, TensorClass::Norm, 2 * d);
                }
                if qk_norm_full {
                    add(out, TensorClass::Norm, (q + kv) * d);
                }
            }
            Attention::Mla {
                heads,
                q_lora_rank,
                kv_lora_rank,
                qk_nope_head_dim,
                qk_rope_head_dim,
                v_head_dim,
                out_lora,
                compressor,
                indexer,
            } => {
                let h = u64::from(heads);
                let (nope, rope, v) = (
                    u64::from(qk_nope_head_dim),
                    u64::from(qk_rope_head_dim),
                    u64::from(v_head_dim),
                );
                let kvl = u64::from(kv_lora_rank);
                if let Some(ix) = indexer {
                    let (mm, norm) = ix.params(hidden, u64::from(q_lora_rank.unwrap_or(0)));
                    add(out, TensorClass::AttnQkv, mm);
                    add(out, TensorClass::Norm, norm);
                }
                if let Some(comp) = compressor {
                    let (mm, norm) = Compressor::params(hidden, kvl, comp.ratio, comp.overlap);
                    add(out, TensorClass::AttnQkv, mm);
                    add(out, TensorClass::Norm, norm);
                }
                let q_full = h * (nope + rope);
                match q_lora_rank {
                    Some(r) => {
                        let r = u64::from(r);
                        add(out, TensorClass::AttnQkv, hidden * r + r * q_full);
                        add(out, TensorClass::Norm, r);
                    }
                    None => add(out, TensorClass::AttnQkv, hidden * q_full),
                }
                match out_lora {
                    None => {
                        add(
                            out,
                            TensorClass::AttnQkv,
                            hidden * (kvl + rope) + kvl * h * (nope + v),
                        );
                        add(out, TensorClass::Norm, kvl);
                        add(out, TensorClass::AttnOut, h * v * hidden);
                    }
                    Some(ol) => {
                        // DeepSeek-V4: one head_dim-wide key/value from hidden, a kv_norm and
                        // one attention sink per head; grouped low-rank output (wo_a per group
                        // then wo_b).
                        let g = u64::from(ol.groups);
                        let r = u64::from(ol.rank);
                        add(out, TensorClass::AttnQkv, hidden * kvl);
                        add(out, TensorClass::Norm, kvl + h);
                        add(out, TensorClass::AttnOut, h * v * r + g * r * hidden);
                    }
                }
            }
            Attention::GatedDeltaNet {
                key_heads,
                value_heads,
                key_head_dim,
                value_head_dim,
                conv_kernel,
            } => {
                let (kh, vh) = (u64::from(key_heads), u64::from(value_heads));
                let (kd, vd) = (u64::from(key_head_dim), u64::from(value_head_dim));
                // in_proj_qkvz (q, k, v and the output gate z) and in_proj_ba (beta, alpha).
                add(
                    out,
                    TensorClass::AttnQkv,
                    hidden * (2 * kh * kd + 2 * vh * vd) + hidden * 2 * vh,
                );
                // Depthwise conv1d over q, k, v; A_log and dt_bias per value head; the gated
                // output norm over one head.
                add(
                    out,
                    TensorClass::Norm,
                    self.conv_channels() * u64::from(conv_kernel) + 2 * vh + vd,
                );
                add(out, TensorClass::AttnOut, vh * vd * hidden);
            }
            Attention::KimiDeltaNet {
                heads,
                head_dim,
                conv_kernel,
            } => {
                let (nh, d) = (u64::from(heads), u64::from(head_dim));
                let (proj, k) = (nh * d, u64::from(conv_kernel));
                kda_params(hidden, proj, d, nh, k, out);
            }
            Attention::Mamba2 { .. } => self.mamba2_params(hidden, out),
            Attention::None => {}
        }
    }

    /// Weight parameters of one Mamba-2 mixer (nothing for the other kinds).
    fn mamba2_params(&self, hidden: u64, out: &mut ParamCounts) {
        let Attention::Mamba2 {
            heads,
            head_dim,
            groups,
            state,
            conv_kernel,
            conv_bias,
        } = *self
        else {
            return;
        };
        let nh = u64::from(heads);
        let inner = nh * u64::from(head_dim);
        let gn = u64::from(groups) * u64::from(state);
        // in_proj: z (gate), x, B, C and dt.
        add(
            out,
            TensorClass::AttnQkv,
            hidden * (2 * inner + 2 * gn + nh),
        );
        // Depthwise conv1d over x, B, C (with bias); A_log, D and dt_bias per head; the gated
        // RMSNorm over the inner width.
        let conv_ch = self.conv_channels();
        add(
            out,
            TensorClass::Norm,
            conv_ch * u64::from(conv_kernel) + if conv_bias { conv_ch } else { 0 } + 3 * nh + inner,
        );
        add(out, TensorClass::AttnOut, inner * hidden);
    }

    /// Channels of a Gated DeltaNet layer's short convolution (q, k and v); 0 otherwise.
    pub fn conv_channels(&self) -> u64 {
        match *self {
            Attention::GatedDeltaNet {
                key_heads,
                value_heads,
                key_head_dim,
                value_head_dim,
                ..
            } => {
                2 * u64::from(key_heads) * u64::from(key_head_dim)
                    + u64::from(value_heads) * u64::from(value_head_dim)
            }
            Attention::KimiDeltaNet {
                heads, head_dim, ..
            } => 3 * u64::from(heads) * u64::from(head_dim),
            Attention::Mamba2 {
                heads,
                head_dim,
                groups,
                state,
                ..
            } => u64::from(heads) * u64::from(head_dim) + 2 * u64::from(groups) * u64::from(state),
            _ => 0,
        }
    }

    /// Recurrent state one request keeps in this layer, in elements: `(ssm, conv)`. The SSM
    /// state is `value_heads × key_head_dim × value_head_dim`; the convolution state the last
    /// `conv_kernel − 1` inputs of each channel. `(0, 0)` for attention with a KV cache.
    pub fn state_elements(&self) -> (u64, u64) {
        match *self {
            Attention::GatedDeltaNet {
                value_heads,
                key_head_dim,
                value_head_dim,
                conv_kernel,
                ..
            } => (
                u64::from(value_heads) * u64::from(key_head_dim) * u64::from(value_head_dim),
                self.conv_channels() * u64::from(conv_kernel.saturating_sub(1)),
            ),
            Attention::KimiDeltaNet {
                heads,
                head_dim,
                conv_kernel,
            } => (
                u64::from(heads) * u64::from(head_dim) * u64::from(head_dim),
                self.conv_channels() * u64::from(conv_kernel.saturating_sub(1)),
            ),
            Attention::Mamba2 {
                heads,
                head_dim,
                state,
                conv_kernel,
                ..
            } => (
                u64::from(heads) * u64::from(head_dim) * u64::from(state),
                self.conv_channels() * u64::from(conv_kernel.saturating_sub(1)),
            ),
            _ => (0, 0),
        }
    }

    /// Recurrent FLOPs per token (Gated DeltaNet): per state element, decay (1), the delta
    /// rule's `Sᵀk` read-out (2) and rank-1 update (2), and the output `Sᵀq` (2); plus the
    /// depthwise convolution (`2 · channels · kernel`). Prefill is costed the same per token
    /// (the chunked parallel form's intra-chunk terms are not modelled). 0 for attention.
    pub fn state_flops_per_token(&self) -> u64 {
        match *self {
            // KDA keeps a channel-wise decay but performs the same single decay multiply, delta
            // rule read-out/rank-1 update and output read-out per state element as Gated DeltaNet.
            Attention::GatedDeltaNet { conv_kernel, .. }
            | Attention::KimiDeltaNet { conv_kernel, .. } => {
                7 * self.state_elements().0 + 2 * self.conv_channels() * u64::from(conv_kernel)
            }
            // Mamba-2 recurrent step: per state element, decay (1), the `dt·B·x` update (2) and
            // the `C` read-out (2); plus the depthwise convolution. As for Gated DeltaNet, the
            // chunked-scan (SSD) prefill's intra-chunk terms are not modelled.
            Attention::Mamba2 { conv_kernel, .. } => {
                5 * self.state_elements().0 + 2 * self.conv_channels() * u64::from(conv_kernel)
            }
            _ => 0,
        }
    }

    /// KV-cache elements stored per token for one layer (MLA caches the latent plus the rope key).
    pub fn kv_elements_per_token(&self) -> u64 {
        match *self {
            Attention::Gqa {
                kv_heads, head_dim, ..
            } => 2 * u64::from(kv_heads) * u64::from(head_dim),
            Attention::Mla {
                kv_lora_rank,
                qk_rope_head_dim,
                out_lora,
                compressor,
                indexer,
                ..
            } => {
                // DeepSeek-V2/V3: latent plus rope key per token, plus the indexer's keys.
                // DeepSeek-V4: window-only layers keep head_dim-wide entries; compressed layers
                // amortise one head_dim entry (plus the indexer's key on CSA layers) over their
                // compress ratio.
                if out_lora.is_some() {
                    let entry =
                        u64::from(kv_lora_rank) + indexer.map_or(0, |ix| u64::from(ix.head_dim));
                    match compressor {
                        Some(comp) => entry / u64::from(comp.ratio.max(1)),
                        None => u64::from(kv_lora_rank),
                    }
                } else {
                    u64::from(kv_lora_rank)
                        + u64::from(qk_rope_head_dim)
                        + indexer.map_or(0, |ix| u64::from(ix.head_dim))
                }
            }
            Attention::GatedDeltaNet { .. }
            | Attention::KimiDeltaNet { .. }
            | Attention::Mamba2 { .. }
            | Attention::None => 0,
        }
    }

    /// Attention FLOPs (QKᵀ and PV) per query token per context token, for one layer.
    ///
    /// Decode uses the weight-absorbed form for MLA (attention runs in the latent space, as vLLM
    /// and SGLang do); prefill uses the expanded form.
    pub fn flops_per_context_token(&self, mode: AttnMode) -> u64 {
        match *self {
            Attention::Gqa {
                heads, head_dim, ..
            } => 4 * u64::from(heads) * u64::from(head_dim),
            Attention::Mla {
                heads,
                kv_lora_rank,
                qk_nope_head_dim,
                qk_rope_head_dim,
                v_head_dim,
                ..
            } => {
                let h = u64::from(heads);
                match mode {
                    AttnMode::Decode => {
                        2 * h * (2 * u64::from(kv_lora_rank) + u64::from(qk_rope_head_dim))
                    }
                    AttnMode::Prefill => {
                        2 * h
                            * (u64::from(qk_nope_head_dim)
                                + u64::from(qk_rope_head_dim)
                                + u64::from(v_head_dim))
                    }
                }
            }
            Attention::GatedDeltaNet { .. }
            | Attention::KimiDeltaNet { .. }
            | Attention::Mamba2 { .. }
            | Attention::None => 0,
        }
    }
}

/// Which attention formulation is being costed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AttnMode {
    /// Token-by-token decode.
    Decode,
    /// Prompt processing.
    Prefill,
}

/// KDA weights: q, k, v and the beta projection; the decay gate's low-rank `f_a`/`f_b` and the
/// output gate's `g_a`/`g_b`; the three short convolutions, `A_log`, `dt_bias` and the gated output
/// norm over one head.
fn kda_params(hidden: u64, proj: u64, d: u64, nh: u64, k: u64, out: &mut ParamCounts) {
    add(
        out,
        TensorClass::AttnQkv,
        hidden * (3 * proj + 2 * d + nh) + 2 * d * proj,
    );
    add(out, TensorClass::Norm, 3 * proj * k + nh + proj + d);
    add(out, TensorClass::AttnOut, proj * hidden);
}

impl Ffn {
    /// Weight parameters of one layer's feed-forward, per class. O(1).
    pub fn params(&self, hidden: u64, out: &mut ParamCounts) {
        match *self {
            Ffn::Dense {
                intermediate,
                bias,
                gated,
            } => {
                let i = u64::from(intermediate);
                let mats = if gated { 3 } else { 2 };
                add(out, TensorClass::Mlp, mats * hidden * i);
                if bias {
                    add(out, TensorClass::Mlp, (mats - 1) * i + hidden);
                }
            }
            Ffn::None => {}
            Ffn::Moe {
                experts,
                expert_intermediate,
                shared_intermediate,
                router_bias,
                expert_bias,
                shared_gate,
                scaled_router,
                gated,
                hash_table,
                ..
            } => {
                let e = u64::from(experts);
                let i = u64::from(expert_intermediate);
                let mats = if gated { 3 } else { 2 };
                let bias = if expert_bias {
                    (mats - 1) * i + hidden
                } else {
                    0
                };
                if scaled_router {
                    add(out, TensorClass::Norm, 4 * hidden + e);
                }
                add(out, TensorClass::Expert, e * (mats * hidden * i + bias));
                add(
                    out,
                    TensorClass::SharedExpert,
                    mats * hidden * u64::from(shared_intermediate),
                );
                add(
                    out,
                    TensorClass::Router,
                    hidden * e
                        + if router_bias { e } else { 0 }
                        + if shared_gate { hidden } else { 0 },
                );
                if let Some(table) = hash_table {
                    add(out, TensorClass::HashTable, u64::from(table));
                }
            }
        }
    }

    /// Parameters one token multiplies against (routed experts counted `top_k` times, with their
    /// biases, as the cost model charges them). O(1).
    pub fn active_params(&self, hidden: u64) -> u64 {
        match *self {
            Ffn::Dense { .. } | Ffn::None => {
                let mut c = ParamCounts::new();
                self.params(hidden, &mut c);
                c.values().sum()
            }
            Ffn::Moe {
                experts,
                top_k,
                shared_intermediate,
                shared_gate,
                gated,
                ..
            } => {
                let mats = if gated { 3 } else { 2 };
                u64::from(top_k) * self.params_per_expert(hidden)
                    + mats * hidden * u64::from(shared_intermediate)
                    + hidden * u64::from(experts)
                    + if shared_gate { hidden } else { 0 }
            }
        }
    }

    /// Parameters of one routed expert (0 for a dense FFN).
    pub fn params_per_expert(&self, hidden: u64) -> u64 {
        match *self {
            Ffn::Dense { .. } | Ffn::None => 0,
            Ffn::Moe {
                expert_intermediate,
                expert_bias,
                gated,
                ..
            } => {
                let i = u64::from(expert_intermediate);
                let mats = if gated { 3 } else { 2 };
                mats * hidden * i
                    + if expert_bias {
                        (mats - 1) * i + hidden
                    } else {
                        0
                    }
            }
        }
    }
}

impl LayerGroup {
    /// Layers in the group.
    pub fn len(&self) -> u32 {
        self.end - self.start
    }

    /// True if the group has no layers.
    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }

    /// Hidden-size norm parameter vectors per layer. The inventory and summary
    /// both count the bias as a second replicated vector for affine LayerNorm.
    pub fn norms(&self) -> u64 {
        let scales = if self.single_norm {
            1
        } else if self.extra_norms {
            4
        } else {
            2
        };
        scales * (1 + u64::from(self.norm_bias))
    }

    /// Hidden-size norm vectors of an MTP layer outside its block: DeepSeek MTP's enorm, hnorm
    /// and the shared head's final norm (no last one with `no_head_norm`).
    pub fn mtp_norms(&self) -> u64 {
        3 - u64::from(self.no_head_norm)
    }

    /// Parameters of one layer of the group, per class (its hidden-size norms included).
    pub fn layer_params(&self, hidden: u64) -> ParamCounts {
        let mut c = ParamCounts::new();
        self.attention.params(hidden, &mut c);
        self.ffn.params(hidden, &mut c);
        add(&mut c, TensorClass::Norm, self.norms() * hidden);
        if self.role == LayerRole::Mtp {
            // DeepSeek MTP: enorm, hnorm, the final norm of the shared head, and eh_proj (2h -> h).
            add(&mut c, TensorClass::Norm, self.mtp_norms() * hidden);
            add(&mut c, TensorClass::MtpProj, 2 * hidden * hidden);
        }
        c
    }
}

/// Summary figures of a spec.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Summary {
    /// All parameters of the main model (MTP excluded).
    pub total_params: u64,
    /// MTP module parameters, excluding embedding and LM head (engines share those).
    pub mtp_params: u64,
    /// Parameters per class over the main model.
    pub params_by_class: ParamCounts,
    /// Matmul parameters one decode token uses (embedding lookup excluded, LM head included).
    pub active_matmul_params: u64,
    /// KV-cache elements per token summed over the main model's layers.
    pub kv_elements_per_token: u64,
    /// Recurrent SSM state per request summed over the main model's layers, elements (linear
    /// attention; 0 without it).
    #[serde(default)]
    pub ssm_state_elements: u64,
    /// Short-convolution state per request, likewise.
    #[serde(default)]
    pub conv_state_elements: u64,
    /// Main-model decoder layers.
    pub layers: u32,
    /// Vision encoder and projector parameters (0 for a text-only model); not in
    /// `total_params`, which is the language model's.
    #[serde(default)]
    pub vision_params: u64,
}

impl ModelSpec {
    /// Main-model groups (MTP excluded).
    pub fn decoder_groups(&self) -> impl Iterator<Item = &LayerGroup> {
        self.groups.iter().filter(|g| g.role == LayerRole::Decoder)
    }

    /// Elements of one token embedding.
    pub(crate) fn word_width(&self) -> u64 {
        u64::from(self.learned_embeddings.map_or(self.hidden, |e| e.word_dim))
    }

    /// Parameters in each of the two bias-free projections around the decoder.
    pub(crate) fn embedding_proj(&self) -> u64 {
        let (word, h) = (self.word_width(), u64::from(self.hidden));
        if word == h { 0 } else { word * h }
    }

    /// Elements of one output row. Count bias like the other linear layers.
    pub(crate) fn head_width(&self) -> u64 {
        self.word_width() + u64::from(self.lm_head_bias)
    }

    /// Parameters per class over the main model. O(groups).
    pub fn params_by_class(&self) -> ParamCounts {
        let h = u64::from(self.hidden);
        let v = u64::from(self.vocab);
        let mut c = ParamCounts::new();
        add(&mut c, TensorClass::Embedding, v * self.word_width());
        if let Some(e) = self.learned_embeddings {
            add(
                &mut c,
                TensorClass::PositionEmbedding,
                u64::from(e.position_rows) * h,
            );
            if self.embedding_proj() != 0 {
                add(
                    &mut c,
                    TensorClass::EmbeddingProj,
                    2 * self.embedding_proj(),
                );
            }
        }
        if !self.tied_embeddings {
            add(&mut c, TensorClass::LmHead, v * self.head_width());
        }
        let outer = self.outer_norm_vectors.unwrap_or(1);
        add(&mut c, TensorClass::Norm, u64::from(outer) * h);
        for g in self.decoder_groups() {
            for (class, n) in g.layer_params(h) {
                add(&mut c, class, n * u64::from(g.len()));
            }
        }
        c
    }

    /// Summary figures. O(groups).
    pub fn summary(&self) -> Summary {
        let h = u64::from(self.hidden);
        let by_class = self.params_by_class();
        let extras = self.v4_extras.as_ref();
        // The head is active even when tied. The two embedding tables are lookups.
        let mut active = u64::from(self.vocab) * self.head_width() + 2 * self.embedding_proj();
        let mut kv = 0;
        let (mut ssm, mut conv) = (0, 0);
        let mut layers = 0;
        for g in self.decoder_groups() {
            let n = u64::from(g.len());
            let mut attn = ParamCounts::new();
            g.attention.params(h, &mut attn);
            let attn_mm: u64 = attn
                .iter()
                .filter(|(c, _)| **c != TensorClass::Norm)
                .map(|(_, n)| n)
                .sum();
            active += n * (attn_mm + g.ffn.active_params(h));
            kv += n * g.attention.kv_elements_per_token();
            let (s, c) = g.attention.state_elements();
            (ssm, conv) = (ssm + n * s, conv + n * c);
            layers += g.len();
        }
        let mtp_params = self
            .groups
            .iter()
            .filter(|g| g.role == LayerRole::Mtp)
            .map(|g| u64::from(g.len()) * g.layer_params(h).values().sum::<u64>())
            .sum::<u64>()
            + extras.map_or(0, |e| e.mtp);
        Summary {
            total_params: extras.map_or(0, |e| e.main) + by_class.values().sum::<u64>(),
            mtp_params,
            params_by_class: by_class,
            active_matmul_params: active,
            kv_elements_per_token: kv,
            ssm_state_elements: ssm,
            conv_state_elements: conv,
            layers,
            vision_params: self.vision.map_or(0, |v| {
                let (a, b) = v.params(h);
                a + b
            }),
        }
    }
}
