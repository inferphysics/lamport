//! Build a [`ModelSpec`] from a Hugging Face `config.json`.
//!
//! The config is parsed leniently (HF configs carry many fields we don't need), but every field an
//! adapter uses is required and checked. Adapters, by `model_type`:
//!
//! | Adapter | `model_type` |
//! |---|---|
//! | dense GQA | `granite`, `llama`, `mistral`, `mistral3` (its `text_config`), `ministral3`, `olmo2`, `phi3`, `qwen` (MHA), `qwen2`, `qwen3`, `smollm3` |
//! | MHA + affine LayerNorm + ungated MLP | `bloom`, `gptj`, `gpt2`, `opt` |
//! | dense GQA + sandwich norms + sliding windows | `gemma2`, `gemma3_text`, `gemma3` (its `text_config`) |
//! | as Gemma 3, wider global layers, optional parallel MoE | `gemma4`, `gemma4_unified` (their `text_config`), `gemma4_text`, `gemma4_unified_text` |
//! | MoE | `qwen2_moe`, `qwen3_moe`, `mixtral` |
//! | GQA + dense layers + MoE with shared experts + dense MTP | `ernie4_5_moe` |
//! | MoE + chunked attention | `llama4` (its `text_config`), `llama4_text` |
//! | Gated DeltaNet + gated attention + dense/MoE + MTP | `qwen3_next`, `qwen3_5` (its `text_config`), `qwen3_5_text`, `qwen3_5_moe` (its `text_config`), `qwen3_5_moe_text` |
//! | GQA + sinks + MoE | `gpt_oss` |
//! | GQA + full-width QK norm + MoE without a shared expert | `minimax_m2` |
//! | Mamba-2 / GQA / relu² MLP or relu² MoE hybrid, one mixer per layer | `nemotron_h` |
//! | GQA + optional QK norm + dense prefix + MoE + MTP | `glm4_moe` |
//! | MLA + MoE + MTP | `deepseek_v2`, `deepseek_v3`, `deepseek_v32`, `kimi_k2` (DeepseekV3ForCausalLM), `glm4_moe_lite` |
//! | KDA linear attention (3:1) + NoPE MLA + MoE + shared expert | `kimi_linear` |
//! | MLA + sliding window + compressed KV cache (CSA / HCA) + MoE + MTP | `deepseek_v4` |

use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{
    Attention, CompressedCache, Compressor, Ffn, Indexer, LayerGroup, LayerRole, LearnedEmbeddings,
    ModelSource, ModelSpec, OutLora, VisionEncoder,
};

/// Largest config accepted, in bytes.
pub const MAX_CONFIG_BYTES: u64 = 1 << 20;

/// Errors from building a spec.
#[derive(Debug, thiserror::Error)]
pub enum SpecError {
    /// The file could not be read.
    #[error("cannot read {path}: {source}")]
    Io {
        /// File path.
        path: String,
        /// Underlying error.
        source: std::io::Error,
    },
    /// Not valid JSON, or too large.
    #[error("{0}")]
    Parse(String),
    /// `model_type` has no adapter.
    #[error("unsupported model_type {0:?}; supported: {SUPPORTED}")]
    Unsupported(String),
    /// A field the adapter needs is missing or invalid.
    #[error("config field {field}: {message}")]
    Field {
        /// Field name.
        field: &'static str,
        /// What is wrong.
        message: String,
    },
}

const SUPPORTED: &str = "llama, mistral, mistral3, ministral3, granite, bloom, gptj, gpt2, opt, olmo2, phi3, qwen, qwen2, qwen3, gemma2, gemma3, gemma3_text, gemma4, gemma4_unified, gemma4_text, gemma4_unified_text, qwen2_moe, qwen3_moe, mixtral, ernie4_5_moe, llama4, llama4_text, qwen3_next, qwen3_5, qwen3_5_text, qwen3_5_moe, qwen3_5_moe_text, gpt_oss, glm4_moe, glm4_moe_lite, deepseek_v2, deepseek_v3, deepseek_v32, kimi_k2, kimi_linear, nemotron_h, deepseek_v4, minimax_m2";

/// The subset of HF config fields the adapters read.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
#[allow(missing_docs)]
pub(crate) struct HfConfig {
    pub(crate) model_type: Option<String>,
    pub(crate) hidden_size: Option<u32>,
    pub(crate) vocab_size: Option<u32>,
    pub(crate) num_hidden_layers: Option<u32>,
    pub(crate) num_attention_heads: Option<u32>,
    pub(crate) num_key_value_heads: Option<u32>,
    pub(crate) head_dim: Option<u32>,
    pub(crate) intermediate_size: Option<u32>,
    pub(crate) tie_word_embeddings: Option<bool>,
    pub(crate) attention_bias: Option<bool>,
    pub(crate) qkv_bias: Option<bool>,
    pub(crate) use_qk_norm: Option<bool>,
    pub(crate) mlp_bias: Option<bool>,
    // Geometry resolved by the family-specific adapter, never accepted from raw JSON.
    #[serde(skip)]
    learned_embeddings: Option<LearnedEmbeddings>,
    #[serde(skip)]
    outer_norm_vectors: Option<u32>,
    // MoE (Qwen / Mixtral)
    pub(crate) num_experts: Option<u32>,
    pub(crate) num_local_experts: Option<u32>,
    pub(crate) num_experts_per_tok: Option<u32>,
    pub(crate) num_experts_per_token: Option<u32>,
    pub(crate) moe_intermediate_size: Option<u32>,
    pub(crate) shared_expert_intermediate_size: Option<u32>,
    pub(crate) decoder_sparse_step: Option<u32>,
    pub(crate) mlp_only_layers: Option<Vec<u32>>,
    // ERNIE 4.5 MoE
    pub(crate) moe_num_experts: Option<u32>,
    // Signed so the adapter can refuse a negative value by name.
    pub(crate) moe_num_shared_experts: Option<i64>,
    pub(crate) moe_k: Option<u32>,
    pub(crate) moe_layer_start_index: Option<i64>,
    pub(crate) moe_layer_end_index: Option<i64>,
    pub(crate) moe_layer_interval: Option<i64>,
    // DeepSeek
    pub(crate) n_routed_experts: Option<u32>,
    pub(crate) n_shared_experts: Option<u32>,
    pub(crate) num_shared_experts: Option<u32>,
    pub(crate) first_k_dense_replace: Option<u32>,
    pub(crate) moe_layer_freq: Option<u32>,
    pub(crate) q_lora_rank: Option<u32>,
    pub(crate) kv_lora_rank: Option<u32>,
    pub(crate) qk_nope_head_dim: Option<u32>,
    pub(crate) qk_rope_head_dim: Option<u32>,
    pub(crate) v_head_dim: Option<u32>,
    pub(crate) topk_method: Option<String>,
    pub(crate) num_nextn_predict_layers: Option<u32>,
    // DeepSeek Sparse Attention (V3.2)
    pub(crate) index_n_heads: Option<u32>,
    pub(crate) index_head_dim: Option<u32>,
    pub(crate) index_topk: Option<u32>,
    // DeepSeek-V4: compressed attention (CSA / HCA), grouped low-rank output, hash-routed layers
    pub(crate) o_groups: Option<u32>,
    pub(crate) o_lora_rank: Option<u32>,
    pub(crate) compress_ratios: Option<Vec<u32>>,
    pub(crate) num_hash_layers: Option<u32>,
    pub(crate) hc_mult: Option<u32>,
    pub(crate) expert_dtype: Option<String>,
    // Sliding-window attention
    pub(crate) sliding_window: Option<u32>,
    pub(crate) use_sliding_window: Option<bool>,
    pub(crate) max_window_layers: Option<u32>,
    pub(crate) layer_types: Option<Vec<String>>,
    pub(crate) sliding_window_pattern: Option<u32>,
    // Llama 4
    pub(crate) text_config: Option<Box<HfConfig>>,
    pub(crate) attention_chunk_size: Option<u32>,
    pub(crate) no_rope_layers: Option<Vec<u32>>,
    pub(crate) no_rope_layer_interval: Option<u32>,
    pub(crate) interleave_moe_layer_step: Option<u32>,
    pub(crate) moe_layers: Option<Vec<u32>>,
    pub(crate) intermediate_size_mlp: Option<u32>,
    // Qwen3-Next / Qwen3.5 (Gated DeltaNet)
    pub(crate) full_attention_interval: Option<u32>,
    pub(crate) linear_num_key_heads: Option<u32>,
    pub(crate) linear_num_value_heads: Option<u32>,
    pub(crate) linear_key_head_dim: Option<u32>,
    pub(crate) linear_value_head_dim: Option<u32>,
    pub(crate) linear_conv_kernel_dim: Option<u32>,
    pub(crate) attn_output_gate: Option<bool>,
    pub(crate) mtp_num_hidden_layers: Option<u32>,
    // Vision-language models
    pub(crate) vision_config: Option<VisionConfig>,
    pub(crate) mm_tokens_per_image: Option<u32>,
    // Gemma 4
    pub(crate) global_head_dim: Option<u32>,
    pub(crate) num_global_key_value_heads: Option<u32>,
    pub(crate) attention_k_eq_v: Option<bool>,
    pub(crate) enable_moe_block: Option<bool>,
    pub(crate) top_k_experts: Option<u32>,
    pub(crate) hidden_size_per_layer_input: Option<u32>,
    pub(crate) num_kv_shared_layers: Option<u32>,
    pub(crate) use_double_wide_mlp: Option<bool>,
    // Nemotron-H (Mamba-2 hybrid)
    pub(crate) hybrid_override_pattern: Option<String>,
    pub(crate) mamba_num_heads: Option<u32>,
    pub(crate) mamba_head_dim: Option<u32>,
    pub(crate) n_groups: Option<u32>,
    pub(crate) ssm_state_size: Option<u32>,
    pub(crate) conv_kernel: Option<u32>,
    pub(crate) use_conv_bias: Option<bool>,
    pub(crate) mamba_proj_bias: Option<bool>,
    pub(crate) use_bias: Option<bool>,
    pub(crate) mlp_hidden_act: Option<String>,
    pub(crate) moe_shared_expert_intermediate_size: Option<u32>,
    pub(crate) n_group: Option<u32>,
    pub(crate) topk_group: Option<u32>,
    // MiniMax-M2
    pub(crate) attn_type_list: Option<Vec<u32>>,
    pub(crate) shared_intermediate_size: Option<u32>,
    pub(crate) qk_norm_type: Option<String>,
    pub(crate) use_routing_bias: Option<bool>,
    // Kimi Linear (KDA + MLA hybrid)
    pub(crate) linear_attn_config: Option<LinearAttnConfig>,
}

/// Kimi Linear's layer schedule and KDA widths (`linear_attn_config`).
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct LinearAttnConfig {
    pub(crate) kda_layers: Option<Vec<u32>>,
    pub(crate) full_attn_layers: Option<Vec<u32>>,
    pub(crate) head_dim: Option<u32>,
    pub(crate) num_heads: Option<u32>,
    pub(crate) short_conv_kernel_size: Option<u32>,
}

/// The vision tower fields of a Gemma 3 config (`vision_config`, a SigLIP model).
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct VisionConfig {
    model_type: Option<String>,
    hidden_size: Option<u32>,
    intermediate_size: Option<u32>,
    num_hidden_layers: Option<u32>,
    image_size: Option<u32>,
    patch_size: Option<u32>,
    num_channels: Option<u32>,
    vision_use_head: Option<bool>,
}

/// Gemma 3's SigLIP encoder and projector. A pooling head (`vision_use_head`) isn't modelled.
fn gemma3_vision(v: &VisionConfig, tokens: Option<u32>) -> Result<VisionEncoder, SpecError> {
    if v.model_type.as_deref() != Some("siglip_vision_model") {
        return Err(SpecError::Field {
            field: "vision_config",
            message: format!("unsupported vision model {:?}", v.model_type),
        });
    }
    if v.vision_use_head == Some(true) {
        return Err(SpecError::Field {
            field: "vision_config.vision_use_head",
            message: "a SigLIP pooling head isn't modelled".into(),
        });
    }
    let enc = VisionEncoder {
        layers: req(v.num_hidden_layers, "vision_config.num_hidden_layers")?,
        hidden: req(v.hidden_size, "vision_config.hidden_size")?,
        intermediate: req(v.intermediate_size, "vision_config.intermediate_size")?,
        image_size: req(v.image_size, "vision_config.image_size")?,
        patch_size: req(v.patch_size, "vision_config.patch_size")?,
        channels: v.num_channels.unwrap_or(3),
        tokens_per_image: req(tokens, "mm_tokens_per_image")?,
    };
    if !enc.image_size.is_multiple_of(enc.patch_size) {
        return Err(SpecError::Field {
            field: "vision_config.patch_size",
            message: "must divide image_size".into(),
        });
    }
    Ok(enc)
}

/// A decoder layer's attention span: a sliding window or a chunk (never both), or neither.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Span {
    window: Option<u32>,
    chunk: Option<u32>,
}

fn req(v: Option<u32>, field: &'static str) -> Result<u32, SpecError> {
    match v {
        Some(x) if x > 0 => Ok(x),
        Some(_) => Err(SpecError::Field {
            field,
            message: "must be > 0".into(),
        }),
        None => Err(SpecError::Field {
            field,
            message: "missing".into(),
        }),
    }
}

/// Merge consecutive layers with identical structure into groups. O(layers).
fn group_layers(
    layers: impl IntoIterator<Item = (Attention, Ffn)>,
    role: LayerRole,
    offset: u32,
) -> Vec<LayerGroup> {
    let mut groups: Vec<LayerGroup> = Vec::new();
    for (i, (attention, ffn)) in (offset..).zip(layers) {
        match groups.last_mut() {
            Some(g) if g.attention == attention && g.ffn == ffn && g.end == i => g.end = i + 1,
            _ => groups.push(LayerGroup {
                start: i,
                end: i + 1,
                role,
                attention,
                ffn,
                window: None,
                chunk: None,
                extra_norms: false,
                single_norm: false,
                norm_bias: false,
                no_head_norm: false,
                compressed: None,
            }),
        }
    }
    groups
}

/// SmolLM3 and Llama 4 both use 1 for RoPE and 0 for NoPE, despite the field name.
fn rope_flags(c: &HfConfig, n: u32) -> Result<Vec<bool>, SpecError> {
    Ok(if let Some(r) = &c.no_rope_layers {
        if r.len() != n as usize {
            return Err(SpecError::Field {
                field: "no_rope_layers",
                message: format!("{} entries for {n} layers", r.len()),
            });
        }
        r.iter().map(|&x| x != 0).collect()
    } else {
        let every = c.no_rope_layer_interval.unwrap_or(4).max(1);
        (0..n).map(|i| (i + 1) % every != 0).collect()
    })
}

/// Each decoder layer's attention span. `layer_types` (current HF configs) decides when present;
/// otherwise Mistral/Mixtral/Phi-3 window every layer by `sliding_window`, Qwen2/Qwen3 window layers
/// `>= max_window_layers` only when `use_sliding_window` is set, and Llama 4 chunks the RoPE
/// layers (`no_rope_layers[i] == 1`; by default all but every `no_rope_layer_interval`-th) by
/// `attention_chunk_size` when it is set, Gemma 2 windows the even layers, and Gemma 3 windows
/// all but every `sliding_window_pattern`-th layer. SmolLM3 optionally windows its NoPE layers.
fn spans(c: &HfConfig, mt: &str, n: u32) -> Result<Vec<Span>, SpecError> {
    let width = || req(c.sliding_window, "sliding_window");
    let chunk = || req(c.attention_chunk_size, "attention_chunk_size");
    let win = |w: Option<u32>| Span {
        window: w,
        chunk: None,
    };
    if let Some(types) = &c.layer_types {
        if types.len() != n as usize {
            return Err(SpecError::Field {
                field: "layer_types",
                message: format!("{} entries for {n} layers", types.len()),
            });
        }
        return types
            .iter()
            .map(|t| match t.as_str() {
                "full_attention" => Ok(Span::default()),
                // Its own attention kind, chosen by the adapter; no window.
                "linear_attention"
                    if matches!(mt, "qwen3_next" | "qwen3_5_text" | "qwen3_5_moe_text") =>
                {
                    Ok(Span::default())
                }
                "sliding_attention" => width().map(|w| win(Some(w))),
                "chunked_attention" => chunk().map(|k| Span {
                    window: None,
                    chunk: Some(k),
                }),
                other => Err(SpecError::Field {
                    field: "layer_types",
                    message: format!("unsupported layer type {other:?}"),
                }),
            })
            .collect();
    }
    let all = |w: Option<u32>| vec![win(w); n as usize];
    Ok(match mt {
        "mistral" | "mixtral" | "phi3" => all(c.sliding_window.filter(|&w| w > 0)),
        "deepseek_v4" => all(c.sliding_window),
        // The legacy Qwen2-MoE FlashAttention path and modern Transformers disagree
        // on the window schedule. Only explicit layer_types disambiguate it.
        "qwen2_moe" if c.use_sliding_window == Some(true) => {
            return Err(SpecError::Field {
                field: "layer_types",
                message: "required for sliding-window Qwen2-MoE".into(),
            });
        }
        "qwen2" | "qwen3" | "qwen3_moe" if c.use_sliding_window == Some(true) => {
            let (w, from) = (width()?, c.max_window_layers.unwrap_or(0));
            (0..n).map(|i| win((i >= from).then_some(w))).collect()
        }
        "smollm3" if c.use_sliding_window == Some(true) && c.sliding_window.is_some() => {
            rope_flags(c, n)?
                .into_iter()
                .map(|rope| win(if rope { None } else { c.sliding_window }))
                .collect()
        }
        "gemma2" => {
            let w = width()?;
            (0..n).map(|i| win((i % 2 == 0).then_some(w))).collect()
        }
        "gemma3_text" => {
            let every = c.sliding_window_pattern.unwrap_or(6).max(1);
            let w = width()?;
            (0..n)
                .map(|i| win(((i + 1) % every != 0).then_some(w)))
                .collect()
        }
        "llama4" => {
            let Some(size) = c.attention_chunk_size.filter(|&k| k > 0) else {
                return Ok(all(None));
            };
            rope_flags(c, n)?
                .into_iter()
                .map(|r| Span {
                    window: None,
                    chunk: r.then_some(size),
                })
                .collect()
        }
        _ => all(None),
    })
}

/// Give decoder layers their spans, splitting groups where spans differ.
fn with_spans(groups: Vec<LayerGroup>, w: &[Span]) -> Vec<LayerGroup> {
    let mut out: Vec<LayerGroup> = Vec::new();
    for g in groups {
        for i in g.start..g.end {
            let Span { window, chunk } = if g.role == LayerRole::Decoder {
                w[i as usize]
            } else {
                Span {
                    window: g.window,
                    chunk: g.chunk,
                }
            };
            match out.last_mut() {
                Some(p)
                    if p.role == g.role
                        && p.attention == g.attention
                        && p.ffn == g.ffn
                        && p.extra_norms == g.extra_norms
                        && p.single_norm == g.single_norm
                        && p.norm_bias == g.norm_bias
                        && p.no_head_norm == g.no_head_norm
                        && p.window == window
                        && p.chunk == chunk
                        && p.compressed == g.compressed
                        && p.end == i =>
                {
                    p.end = i + 1;
                }
                _ => out.push(LayerGroup {
                    start: i,
                    end: i + 1,
                    window,
                    chunk,
                    ..g
                }),
            }
        }
    }
    out
}

/// An adapter: builds layer groups and says whether embeddings are tied by default.
type Adapter = fn(&HfConfig, &str, &Common) -> Result<(Vec<LayerGroup>, bool), SpecError>;

/// Fields every adapter needs.
struct Common {
    hidden: u32,
    n_layers: u32,
    heads: u32,
    kv_heads: u32,
    /// Query/KV head dimension for GQA adapters (`None` when omitted and `hidden % heads != 0`,
    /// which MLA models such as `glm4_moe_lite` do not need).
    head_dim: Option<u32>,
}

impl Common {
    fn from_config(c: &HfConfig) -> Result<Self, SpecError> {
        let hidden = req(c.hidden_size, "hidden_size")?;
        let heads = req(c.num_attention_heads, "num_attention_heads")?;
        let head_dim = c
            .head_dim
            .or_else(|| (hidden % heads == 0).then_some(hidden / heads));
        Ok(Self {
            hidden,
            n_layers: req(c.num_hidden_layers, "num_hidden_layers")?,
            heads,
            kv_heads: c.num_key_value_heads.unwrap_or(heads),
            head_dim,
        })
    }

    fn head_dim(&self) -> Result<u32, SpecError> {
        self.head_dim.ok_or_else(|| SpecError::Field {
            field: "head_dim",
            message: "missing and hidden_size is not divisible by heads".into(),
        })
    }

    fn gqa(&self, qkv_bias: bool, out_bias: bool, qk_norm: bool) -> Result<Attention, SpecError> {
        Ok(Attention::Gqa {
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim()?,
            qkv_bias,
            out_bias,
            qk_norm,
            qk_norm_full: false,
            sinks: false,
            gate: false,
        })
    }
}

fn dense_ffn(c: &HfConfig, bias: bool) -> Result<Ffn, SpecError> {
    Ok(Ffn::Dense {
        intermediate: req(c.intermediate_size, "intermediate_size")?,
        bias,
        gated: true,
    })
}

/// Gemma 4 (`gemma4_text`; the unified 12B's text model is the same): Gemma 3's sandwich norms
/// and QK norm, sliding layers at `head_dim`, and full-attention layers at `global_head_dim`
/// with `num_global_key_value_heads` when `attention_k_eq_v` is set (HF's
/// `Gemma4TextConfig.per_layer_config`). With `attention_k_eq_v`, a full layer's checkpoint has
/// no value projection: vLLM loads the key weights into both halves of its fused QKV projection
/// and caches K and V separately, so the layer is costed as ordinary GQA (`models/README.md`).
/// `enable_moe_block` runs the dense MLP on every token beside `num_experts` routed experts
/// (`top_k_experts` per token) with Gemma 4's scaled router. Per-layer input embeddings,
/// cross-layer KV sharing and double-wide MLPs are not modelled and are refused.
fn gemma4(c: &HfConfig, _mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let refuse = |field: &'static str| {
        Err(SpecError::Field {
            field,
            message: "not modelled (no published Gemma 4 checkpoint we support uses it)".into(),
        })
    };
    if c.hidden_size_per_layer_input.unwrap_or(0) > 0 {
        return refuse("hidden_size_per_layer_input");
    }
    if c.num_kv_shared_layers.unwrap_or(0) > 0 {
        return refuse("num_kv_shared_layers");
    }
    if c.use_double_wide_mlp == Some(true) {
        return refuse("use_double_wide_mlp");
    }
    let types = c.layer_types.as_ref().ok_or(SpecError::Field {
        field: "layer_types",
        message: "missing (Gemma 4 lists each layer's attention)".into(),
    })?;
    if types.len() != k.n_layers as usize {
        return Err(SpecError::Field {
            field: "layer_types",
            message: format!("{} entries for {} layers", types.len(), k.n_layers),
        });
    }
    let bias = c.attention_bias.unwrap_or(false);
    let sliding = k.gqa(bias, bias, true)?;
    let k_eq_v = c.attention_k_eq_v.unwrap_or(true);
    let global = Attention::Gqa {
        heads: k.heads,
        kv_heads: if k_eq_v {
            c.num_global_key_value_heads.unwrap_or(k.kv_heads)
        } else {
            k.kv_heads
        },
        head_dim: c.global_head_dim.unwrap_or(512),
        qkv_bias: bias,
        out_bias: bias,
        qk_norm: true,
        qk_norm_full: false,
        sinks: false,
        gate: false,
    };
    let ffn = if c.enable_moe_block == Some(true) {
        Ffn::Moe {
            experts: req(c.num_experts, "num_experts")?,
            top_k: req(c.top_k_experts, "top_k_experts")?,
            expert_intermediate: req(c.moe_intermediate_size, "moe_intermediate_size")?,
            shared_intermediate: req(c.intermediate_size, "intermediate_size")?,
            router_bias: false,
            hash_table: None,
            expert_bias: false,
            shared_gate: false,
            scaled_router: true,
            gated: true,
        }
    } else {
        dense_ffn(c, false)?
    };
    let layers = types.iter().map(|t| {
        let a = if t == "full_attention" {
            global
        } else {
            sliding
        };
        (a, ffn)
    });
    let mut groups = group_layers(layers, LayerRole::Decoder, 0);
    for g in &mut groups {
        g.extra_norms = true;
    }
    Ok((groups, true))
}

/// The original QWenLMHeadModel stores the sum of its two MLP branch widths.
/// Its fused QKV is always biased, even with no_bias=true. Some multimodal and
/// quantized checkpoints also call themselves "qwen". Check the original
/// fields only for this family so other adapters can interpret their own flags.
fn original_qwen(c: &mut HfConfig, text: &str) -> Result<(), SpecError> {
    let raw: serde_json::Value =
        serde_json::from_str(text).map_err(|e| SpecError::Parse(e.to_string()))?;
    let invalid = |field, message: &str| SpecError::Field {
        field,
        message: message.into(),
    };
    let arch = &raw["architectures"];
    if !arch.is_null() && arch != &serde_json::json!(["QWenLMHeadModel"]) {
        return Err(invalid("architectures", "expected QWenLMHeadModel"));
    }
    for key in [
        "visual",
        "audio",
        "vision_config",
        "audio_config",
        "text_config",
        "n_routed_experts",
        "num_local_experts",
        "num_experts",
        "num_experts_per_tok",
        "quantization_config",
        "layer_types",
        "sliding_window",
        "moe_intermediate_size",
        "num_nextn_predict_layers",
        "mtp_num_hidden_layers",
    ] {
        if !raw[key].is_null() {
            return Err(invalid(
                key,
                "unsupported for the original Qwen text decoder",
            ));
        }
    }
    for (key, expected) in [
        ("no_bias", true),
        ("qkv_bias", true),
        ("mlp_bias", false),
        ("attention_bias", false),
        ("tie_word_embeddings", false),
        ("use_qk_norm", false),
        ("use_sliding_window", false),
        ("use_cache_quantization", false),
        ("attn_output_gate", false),
    ] {
        if !raw[key].is_null() && raw[key].as_bool() != Some(expected) {
            return Err(invalid(
                key,
                &format!("expected {expected} for the original Qwen text decoder"),
            ));
        }
    }

    let heads = req(c.num_attention_heads, "num_attention_heads")?;
    let hidden = req(c.hidden_size, "hidden_size")?;
    let width = raw["kv_channels"]
        .as_u64()
        .and_then(|v| u32::try_from(v).ok());
    let width = req(width, "kv_channels")?;
    if heads.checked_mul(width) != Some(hidden) {
        return Err(invalid(
            "kv_channels",
            "num_attention_heads * kv_channels must equal hidden_size",
        ));
    }
    if c.num_key_value_heads.is_some_and(|n| n != heads) {
        return Err(invalid(
            "num_key_value_heads",
            "expected one KV head per query head",
        ));
    }
    if c.head_dim.is_some_and(|d| d != width) {
        return Err(invalid("head_dim", "must match kv_channels"));
    }
    let combined = req(c.intermediate_size, "intermediate_size")?;
    if !combined.is_multiple_of(2) {
        return Err(invalid(
            "intermediate_size",
            "expected two equal Qwen MLP projections",
        ));
    }
    c.intermediate_size = Some(combined / 2);
    Ok(())
}

/// Validate the base causal decoder and its learned absolute position table.
fn gpt2_positions(raw: &serde_json::Value) -> Result<u32, SpecError> {
    let invalid = |field, message: &str| SpecError::Field {
        field,
        message: message.into(),
    };
    // A position table is a learned tensor. Its size cannot be inferred from the prompt.
    if raw["n_positions"].is_null() && raw["max_position_embeddings"].is_null() {
        return Err(invalid(
            "n_positions",
            "unsupported model_type variant: GPT-2 requires a position table",
        ));
    }
    let mut rows = None;
    for key in ["n_positions", "max_position_embeddings", "n_ctx"] {
        if !raw[key].is_null() {
            let count = req(raw[key].as_u64().and_then(|v| u32::try_from(v).ok()), key)?;
            if rows.is_some_and(|r| r != count) {
                return Err(invalid(key, "inconsistent position dimensions"));
            }
            rows = Some(count);
        }
    }
    for key in [
        "add_cross_attention",
        "scale_attn_by_inverse_layer_idx",
        "reorder_and_upcast_attn",
        "lm_head_bias",
        "rotary",
        "attn_output_gate",
    ] {
        if !raw[key].is_null() && raw[key].as_bool() != Some(false) {
            return Err(invalid(key, "unsupported for GPT-2"));
        }
    }
    if !raw["rotary_dim"].is_null() {
        return Err(invalid("rotary_dim", "GPT-2 uses learned positions"));
    }
    req(rows, "n_positions")
}

/// BLOOM, GPT-J and GPT-2 mix legacy and Transformers names. These aliases apply
/// only to their own family (notably n_embed vs n_embd).
fn legacy_mha_config(c: &mut HfConfig, text: &str) -> Result<(), SpecError> {
    let raw: serde_json::Value =
        serde_json::from_str(text).map_err(|e| SpecError::Parse(e.to_string()))?;
    let invalid = |field, message: &str| SpecError::Field {
        field,
        message: message.into(),
    };
    if c.model_type.as_deref() == Some("opt") {
        return opt_config(c, &raw);
    }
    let alias = |field, long: Option<u32>, short: &'static str| {
        if raw[short].is_null() {
            return req(long, field);
        }
        let n = raw[short].as_u64().and_then(|v| u32::try_from(v).ok());
        let value = req(n, short)?;
        if long.is_some_and(|v| v != value) {
            return Err(invalid(field, &format!("disagrees with {short}")));
        }
        Ok(value)
    };
    let gptj = c.model_type.as_deref() == Some("gptj");
    let gpt2 = c.model_type.as_deref() == Some("gpt2");
    // Validate learned positions before resolving the shared dense dimensions.
    let positions = gpt2.then(|| gpt2_positions(&raw)).transpose()?;
    let (hidden, arch) = if gpt2 {
        ("n_embd", "GPT2LMHeadModel")
    } else if gptj {
        ("n_embd", "GPTJForCausalLM")
    } else {
        ("n_embed", "BloomForCausalLM")
    };
    let h = alias("hidden_size", c.hidden_size, hidden)?;
    let q = alias("num_attention_heads", c.num_attention_heads, "n_head")?;
    let n = alias("num_hidden_layers", c.num_hidden_layers, "n_layer")?;
    let width = if (gptj || gpt2) && !raw["n_inner"].is_null() {
        alias("intermediate_size", c.intermediate_size, "n_inner")?
    } else {
        h.checked_mul(4)
            .ok_or_else(|| invalid("hidden_size", "4h overflows"))?
    };
    if gptj {
        if !raw["rotary_dim"].is_null() {
            let dim = alias("rotary_dim", None, "rotary_dim")?;
            if !dim.is_multiple_of(2) || dim > h / q {
                return Err(invalid(
                    "rotary_dim",
                    "expected an even width within each head",
                ));
            }
        }
        for (field, expected) in [
            ("tie_word_embeddings", false),
            ("lm_head_bias", true),
            ("rotary", true),
            ("attn_output_gate", false),
        ] {
            if !raw[field].is_null() && raw[field].as_bool() != Some(expected) {
                return Err(invalid(field, &format!("expected {expected} for GPT-J")));
            }
        }
    }
    c.hidden_size = Some(h);
    c.num_attention_heads = Some(q);
    c.num_hidden_layers = Some(n);
    c.intermediate_size = Some(width);
    c.attention_bias = Some(!gptj);
    c.mlp_bias = Some(true);
    if let Some(position_rows) = positions {
        c.learned_embeddings = Some(LearnedEmbeddings {
            word_dim: h,
            position_rows,
        });
    }
    c.outer_norm_vectors = Some(if gptj || gpt2 { 2 } else { 4 });
    check_mha(c, &raw, arch)
}

/// OPT uses learned absolute positions. The two reserved rows belong to the
/// position table only, even when the token vectors have a different width.
fn opt_config(c: &mut HfConfig, raw: &serde_json::Value) -> Result<(), SpecError> {
    let dim = |key: &'static str| req(raw[key].as_u64().and_then(|v| u32::try_from(v).ok()), key);
    let flag = |key: &'static str, default| match &raw[key] {
        serde_json::Value::Null => Ok(default),
        serde_json::Value::Bool(b) => Ok(*b),
        _ => Err(SpecError::Field {
            field: key,
            message: "expected a boolean".into(),
        }),
    };
    for (field, expected) in [
        ("layer_norm_elementwise_affine", true),
        ("lm_head_bias", false),
        ("attn_output_gate", false),
        ("rotary", false),
    ] {
        if flag(field, expected)? != expected {
            return Err(SpecError::Field {
                field,
                message: format!("expected {expected} for OPT"),
            });
        }
    }
    let h = req(c.hidden_size, "hidden_size")?;
    let word_dim = if raw["word_embed_proj_dim"].is_null() {
        h
    } else {
        dim("word_embed_proj_dim")?
    };
    let position_rows = dim("max_position_embeddings")?
        .checked_add(2)
        .ok_or_else(|| SpecError::Field {
            field: "max_position_embeddings",
            message: "position table offset overflows".into(),
        })?;
    let before = flag("do_layer_norm_before", true)?;
    let remove = flag("_remove_final_layer_norm", false)?;
    let bias = flag("enable_bias", true)?;
    c.learned_embeddings = Some(LearnedEmbeddings {
        word_dim,
        position_rows,
    });
    c.outer_norm_vectors = Some(if before && !remove { 2 } else { 0 });
    c.intermediate_size = Some(dim("ffn_dim")?);
    c.attention_bias = Some(bias);
    c.mlp_bias = Some(bias);
    check_mha(c, raw, "OPTForCausalLM")
}

/// Reject overrides that would make the resolved dense MHA shapes inconsistent.
fn check_mha(c: &HfConfig, raw: &serde_json::Value, arch: &str) -> Result<(), SpecError> {
    let invalid = |field, message: &str| SpecError::Field {
        field,
        message: message.into(),
    };
    let h = req(c.hidden_size, "hidden_size")?;
    let q = req(c.num_attention_heads, "num_attention_heads")?;
    let width = req(c.intermediate_size, "intermediate_size")?;
    if !h.is_multiple_of(q) {
        return Err(invalid(
            "hidden_size",
            "must divide evenly across attention heads",
        ));
    }
    if !raw["architectures"].is_null() && raw["architectures"] != serde_json::json!([arch]) {
        return Err(invalid("architectures", &format!("expected {arch}")));
    }
    for (field, value) in [
        ("num_key_value_heads", serde_json::json!(q)),
        ("head_dim", serde_json::json!(h / q)),
        ("n_inner", serde_json::json!(width)),
        ("intermediate_size", serde_json::json!(width)),
        ("attention_bias", serde_json::json!(c.attention_bias)),
        ("qkv_bias", serde_json::json!(c.attention_bias)),
        ("mlp_bias", serde_json::json!(c.mlp_bias)),
        ("use_qk_norm", serde_json::Value::Bool(false)),
        ("use_sliding_window", serde_json::Value::Bool(false)),
    ] {
        if !raw[field].is_null() && raw[field] != value {
            return Err(invalid(field, &format!("expected {value} for {arch}")));
        }
    }
    for field in [
        "text_config",
        "vision_config",
        "layer_types",
        "sliding_window",
        "quantization_config",
        "num_experts",
        "num_local_experts",
        "n_routed_experts",
        "mtp_num_hidden_layers",
        "num_nextn_predict_layers",
    ] {
        if !raw[field].is_null() {
            return Err(invalid(field, "unsupported for this decoder"));
        }
    }
    Ok(())
}

/// Phi-3 / Phi-4 (`phi3`): a dense GQA decoder whose Q/K/V and gate/up projections are fused
/// along their output dimension, which leaves the projection shapes (and so the parameter
/// count and KV traffic) those of the unfused dense GQA adapter. No projection carries a bias,
/// the MLP is SwiGLU (`hidden_act` silu), and each layer has two RMSNorms. A positive
/// `sliding_window` windows every layer (see `spans`); `partial_rotary_factor` only says how
/// much of each head RoPE rotates, so it changes neither parameters nor the KV cache.
///
/// The pinned Phi-3/Phi-4-mini configs name remote code in `auto_map`. Lamport never executes
/// it: the config is read as data, and an `auto_map` entry is accepted only when it names the
/// standard Phi-3 classes (or Phi-4-mini's tokenizer), whose shapes this adapter models. Any
/// other remote code is refused rather than guessed at.
fn phi3_config(text: &str) -> Result<(), SpecError> {
    let raw: serde_json::Value =
        serde_json::from_str(text).map_err(|e| SpecError::Parse(e.to_string()))?;
    let invalid = |field, message: &str| SpecError::Field {
        field,
        message: message.into(),
    };
    let arch = &raw["architectures"];
    if !arch.is_null() && arch != &serde_json::json!(["Phi3ForCausalLM"]) {
        return Err(invalid("architectures", "expected Phi3ForCausalLM"));
    }
    if let Some(auto_map) = raw.get("auto_map").filter(|v| !v.is_null()) {
        let entries = auto_map
            .as_object()
            .ok_or_else(|| invalid("auto_map", "expected an object"))?;
        for (key, value) in entries {
            let known = matches!(
                (key.as_str(), value.as_str()),
                ("AutoConfig", Some("configuration_phi3.Phi3Config"))
                    | ("AutoModel", Some("modeling_phi3.Phi3Model"))
                    | (
                        "AutoModelForCausalLM",
                        Some("modeling_phi3.Phi3ForCausalLM")
                    )
                    | ("AutoTokenizer", Some("Xenova/gpt-4o"))
            );
            if !known {
                return Err(invalid(
                    "auto_map",
                    "remote code is not executed; only the standard Phi-3 classes are modelled",
                ));
            }
        }
    }
    for field in ["attention_bias", "mlp_bias", "lm_head_bias"] {
        if !raw[field].is_null() && raw[field].as_bool() != Some(false) {
            return Err(invalid(field, "expected false for the Phi-3 decoder"));
        }
    }
    if !raw["hidden_act"].is_null() && raw["hidden_act"].as_str() != Some("silu") {
        return Err(invalid(
            "hidden_act",
            "expected silu (the SwiGLU MLP this adapter models)",
        ));
    }
    if let Some(f) = raw.get("partial_rotary_factor").filter(|v| !v.is_null()) {
        let ok = f.as_f64().is_some_and(|f| f > 0.0 && f <= 1.0);
        if !ok {
            return Err(invalid(
                "partial_rotary_factor",
                "expected a number in (0, 1]",
            ));
        }
    }
    // Phi-4-mini spells a full-attention period of 1: every layer is windowed alike. Any other
    // period (Phi-3-small's block-sparse schedule) is a different attention pattern.
    if !raw["full_attn_mod"].is_null() && raw["full_attn_mod"].as_u64() != Some(1) {
        return Err(invalid(
            "full_attn_mod",
            "only 1 is modelled (every layer windowed alike)",
        ));
    }
    for field in [
        "text_config",
        "vision_config",
        "num_experts",
        "num_local_experts",
        "n_routed_experts",
        "moe_intermediate_size",
        "mtp_num_hidden_layers",
        "num_nextn_predict_layers",
    ] {
        if !raw[field].is_null() {
            return Err(invalid(field, "unsupported for the Phi-3 decoder"));
        }
    }
    Ok(())
}

/// Full MHA with two ungated MLP projections. GPT-J shares a pre-norm
/// between its parallel branches. GPT-2, OPT and BLOOM have two norms per block.
fn legacy_mha(c: &HfConfig, mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let gptj = mt == "gptj";
    let bias = c.attention_bias.unwrap_or(false);
    let attention = k.gqa(bias, bias, false)?;
    let ffn = Ffn::Dense {
        intermediate: req(c.intermediate_size, "intermediate_size")?,
        bias: c.mlp_bias.unwrap_or(false),
        gated: false,
    };
    let mut groups = group_layers(
        (0..k.n_layers).map(|_| (attention, ffn)),
        LayerRole::Decoder,
        0,
    );
    for g in &mut groups {
        g.norm_bias = true;
        g.single_norm = gptj;
    }
    Ok((groups, !gptj))
}

/// Dense GQA decoders. Granite's embedding, attention, residual and logit multipliers
/// are scalars, so they leave projection shapes, stored parameters and KV traffic unchanged.
fn dense_gqa(c: &HfConfig, mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    // Phi-3's fused projections are unbiased; `phi3_config` has already refused a biased
    // config, so this only pins the adapter's reading of the family.
    let bias = mt != "phi3" && c.attention_bias.unwrap_or(false);
    let mut attention = match mt {
        "qwen" | "qwen2" => k.gqa(true, false, false)?,
        "qwen3" => k.gqa(bias, bias, true)?,
        _ => k.gqa(bias, bias, false)?,
    };
    if let Attention::Gqa { qk_norm_full, .. } = &mut attention {
        *qk_norm_full = mt == "olmo2";
    }
    let ffn = dense_ffn(c, mt != "phi3" && c.mlp_bias.unwrap_or(false))?;
    let layers = (0..k.n_layers).map(|_| (attention, ffn));
    Ok((
        group_layers(layers, LayerRole::Decoder, 0),
        matches!(mt, "qwen2" | "qwen3" | "smollm3"),
    ))
}

/// Gemma 2 and Gemma 3: dense GQA (Gemma 3 adds QK norm) with sandwich norms; embeddings tied
/// by default. The embedding's √hidden scaling and the logit soft-capping have no weights.
fn gemma(c: &HfConfig, mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let bias = c.attention_bias.unwrap_or(false);
    let attention = k.gqa(bias, bias, mt == "gemma3_text")?;
    let ffn = dense_ffn(c, false)?;
    let mut groups = group_layers(
        (0..k.n_layers).map(|_| (attention, ffn)),
        LayerRole::Decoder,
        0,
    );
    for g in &mut groups {
        g.extra_norms = true;
    }
    Ok((groups, true))
}

/// Qwen2-MoE, Qwen3-MoE and Mixtral.
fn moe_gqa(c: &HfConfig, mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let mixtral = mt == "mixtral";
    let bias = c.attention_bias.unwrap_or(false);
    let attention = match mt {
        "mixtral" => k.gqa(false, false, false)?,
        // Qwen2MoeAttention biases Q/K/V only and has no per-head QK norm.
        "qwen2_moe" => k.gqa(c.qkv_bias.unwrap_or(true), false, false)?,
        _ => k.gqa(bias, bias, true)?,
    };
    let (experts, expert_intermediate) = if mixtral {
        (
            req(c.num_local_experts, "num_local_experts")?,
            req(c.intermediate_size, "intermediate_size")?,
        )
    } else {
        (
            req(c.num_experts, "num_experts")?,
            req(c.moe_intermediate_size, "moe_intermediate_size")?,
        )
    };
    let top_k = req(c.num_experts_per_tok, "num_experts_per_tok")?;
    if top_k > experts {
        return Err(SpecError::Field {
            field: "num_experts_per_tok",
            message: format!("{top_k} > {experts} experts"),
        });
    }
    let moe = Ffn::Moe {
        experts,
        top_k,
        expert_intermediate,
        shared_intermediate: if mt == "qwen2_moe" {
            req(
                c.shared_expert_intermediate_size,
                "shared_expert_intermediate_size",
            )?
        } else {
            c.shared_expert_intermediate_size.unwrap_or(0)
        },
        router_bias: false,
        hash_table: None,
        expert_bias: false,
        shared_gate: mt == "qwen2_moe",
        scaled_router: false,
        gated: true,
    };
    let step = c.decoder_sparse_step.unwrap_or(1).max(1);
    let mlp_only = c.mlp_only_layers.clone().unwrap_or_default();
    let mut layers = Vec::with_capacity(k.n_layers as usize);
    for i in 0..k.n_layers {
        let is_moe = mixtral || (!mlp_only.contains(&i) && (i + 1) % step == 0);
        layers.push((attention, if is_moe { moe } else { dense_ffn(c, false)? }));
    }
    Ok((group_layers(layers, LayerRole::Decoder, 0), false))
}

/// ERNIE 4.5 MoE (`ernie4_5_moe`: ERNIE-4.5-21B-A3B): GQA with no biases or QK norm; layer `i`
/// is MoE when `moe_layer_start_index <= i <= moe_layer_end_index` and `(i + 1)` is a multiple of
/// `moe_layer_interval` (end `-1` = the last layer), else dense. That is Transformers 5.0.0
/// (`modeling_ernie4_5_moe.py`, `Ernie4_5_MoeDecoderLayer`) and vLLM's rule; SGLang 1.0.0 counts
/// the interval from the start index, which is the same at interval 1. MoE layers hold
/// `moe_num_experts` routed experts (`moe_k` per token), one shared MLP `moe_num_shared_experts`
/// experts wide, and a router bias (`moe_statics.e_score_correction_bias`, always stored). The
/// MTP layers (`num_nextn_predict_layers`) are dense, and have no shared-head norm.
fn ernie4_5_moe(c: &HfConfig, _mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let refuse = |field: &'static str, message: &str| SpecError::Field {
        field,
        message: message.into(),
    };
    if c.use_bias == Some(true) {
        return Err(refuse("use_bias", "biased projections are not modelled"));
    }
    if c.vision_config.is_some() {
        return Err(refuse("vision_config", "a vision tower is not modelled"));
    }
    let attention = k.gqa(false, false, false)?;
    let experts = req(c.moe_num_experts, "moe_num_experts")?;
    let top_k = req(c.moe_k, "moe_k")?;
    if top_k > experts {
        return Err(SpecError::Field {
            field: "moe_k",
            message: format!("{top_k} > {experts} experts"),
        });
    }
    let expert_intermediate = req(c.moe_intermediate_size, "moe_intermediate_size")?;
    let index =
        |v: i64, field| u32::try_from(v).map_err(|_| refuse(field, "must be a non-negative u32"));
    let shared = c
        .moe_num_shared_experts
        .ok_or_else(|| refuse("moe_num_shared_experts", "missing"))?;
    let shared_intermediate = index(shared, "moe_num_shared_experts")?
        .checked_mul(expert_intermediate)
        .ok_or_else(|| {
            refuse(
                "moe_num_shared_experts",
                "shared expert width overflows u32",
            )
        })?;
    let moe = Ffn::Moe {
        experts,
        top_k,
        expert_intermediate,
        shared_intermediate,
        router_bias: true,
        hash_table: None,
        expert_bias: false,
        shared_gate: false,
        scaled_router: false,
        gated: true,
    };
    let start = index(
        c.moe_layer_start_index.unwrap_or(1),
        "moe_layer_start_index",
    )?;
    let end = match c.moe_layer_end_index.unwrap_or(-1) {
        -1 => k.n_layers - 1,
        e => index(e, "moe_layer_end_index")?,
    };
    let interval = index(c.moe_layer_interval.unwrap_or(1), "moe_layer_interval")?;
    let interval = req(Some(interval), "moe_layer_interval")?;
    let dense = dense_ffn(c, false)?;
    let layers = (0..k.n_layers).map(|i| {
        let is_moe = i >= start && i <= end && (i + 1).is_multiple_of(interval);
        (attention, if is_moe { moe } else { dense })
    });
    let mut groups = group_layers(layers, LayerRole::Decoder, 0);
    let mtp = c.num_nextn_predict_layers.unwrap_or(0);
    let mut mtp_groups = group_layers(
        (0..mtp).map(|_| (attention, dense)),
        LayerRole::Mtp,
        k.n_layers,
    );
    for g in &mut mtp_groups {
        g.no_head_norm = true;
    }
    groups.extend(mtp_groups);
    Ok((groups, true))
}

/// gpt-oss: GQA with biases and per-head sinks; every layer MoE with biased experts and router.
fn gpt_oss(c: &HfConfig, _mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let mut attention = k.gqa(true, true, false)?;
    if let Attention::Gqa { sinks, .. } = &mut attention {
        *sinks = true;
    }
    let experts = req(c.num_local_experts, "num_local_experts")?;
    let top_k = req(c.num_experts_per_tok, "num_experts_per_tok")?;
    if top_k > experts {
        return Err(SpecError::Field {
            field: "num_experts_per_tok",
            message: format!("{top_k} > {experts} experts"),
        });
    }
    let moe = Ffn::Moe {
        experts,
        top_k,
        expert_intermediate: req(c.intermediate_size, "intermediate_size")?,
        shared_intermediate: 0,
        router_bias: true,
        hash_table: None,
        expert_bias: true,
        shared_gate: false,
        scaled_router: false,
        gated: true,
    };
    let layers = (0..k.n_layers).map(|_| (attention, moe));
    Ok((group_layers(layers, LayerRole::Decoder, 0), false))
}

/// MiniMax-M2 (`MiniMaxM2ForCausalLM`: M2 and M2.5): GQA with no biases, `head_dim` set apart
/// from `hidden_size / heads` and full-width Q/K RMSNorms (`q_norm` of `heads * head_dim`), then
/// an MoE on every layer with no shared expert, whose sigmoid router adds a per-expert
/// `e_score_correction_bias`. The checkpoint holds no MTP layer (`use_mtp` is not read). Variants
/// that change the weights or the attention are refused.
fn minimax_m2(c: &HfConfig, _mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let n = k.n_layers as usize;
    for (refused, field, message) in [
        (c.head_dim.is_none(), "head_dim", "missing"),
        (
            c.attn_type_list
                .as_ref()
                .is_some_and(|t| t.len() != n || t.iter().any(|&x| x != 1)),
            "attn_type_list",
            "expected 1 (full attention) for every layer",
        ),
        (
            c.layer_types.is_some(),
            "layer_types",
            "per-layer attention types are not modelled",
        ),
        (
            c.sliding_window.is_some(),
            "sliding_window",
            "sliding-window attention is not modelled",
        ),
        (
            c.shared_intermediate_size.unwrap_or(0) > 0,
            "shared_intermediate_size",
            "shared experts are not modelled",
        ),
        (
            c.use_qk_norm != Some(true)
                || c.qk_norm_type.as_deref().is_some_and(|t| t != "per_layer"),
            "use_qk_norm",
            "expected full-width (qk_norm_type per_layer) Q/K norms",
        ),
        (
            c.use_routing_bias != Some(true),
            "use_routing_bias",
            "expected true",
        ),
        (
            c.attention_bias == Some(true),
            "attention_bias",
            "attention biases are not modelled",
        ),
        (
            c.mlp_bias == Some(true),
            "mlp_bias",
            "expert biases are not modelled",
        ),
    ] {
        if refused {
            return Err(SpecError::Field {
                field,
                message: message.into(),
            });
        }
    }
    let mut attention = k.gqa(false, false, false)?;
    if let Attention::Gqa { qk_norm_full, .. } = &mut attention {
        *qk_norm_full = true;
    }
    let experts = req(c.num_local_experts, "num_local_experts")?;
    let top_k = req(c.num_experts_per_tok, "num_experts_per_tok")?;
    if top_k > experts {
        return Err(SpecError::Field {
            field: "num_experts_per_tok",
            message: format!("{top_k} > {experts} experts"),
        });
    }
    let moe = Ffn::Moe {
        experts,
        top_k,
        expert_intermediate: req(c.intermediate_size, "intermediate_size")?,
        shared_intermediate: 0,
        router_bias: true,
        hash_table: None,
        expert_bias: false,
        shared_gate: false,
        scaled_router: false,
        gated: true,
    };
    let layers = (0..k.n_layers).map(|_| (attention, moe));
    Ok((group_layers(layers, LayerRole::Decoder, 0), false))
}

/// Llama 4: GQA (its QK norm is a weightless L2 norm), MoE layers from `moe_layers` (else every
/// `interleave_moe_layer_step`-th layer, HF's default) with one routed expert per token plus a
/// shared expert of the same size, and dense layers of `intermediate_size_mlp`.
fn llama4(c: &HfConfig, _mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let bias = c.attention_bias.unwrap_or(false);
    let attention = k.gqa(bias, bias, false)?;
    let experts = req(c.num_local_experts, "num_local_experts")?;
    let top_k = req(c.num_experts_per_tok, "num_experts_per_tok")?;
    if top_k > experts {
        return Err(SpecError::Field {
            field: "num_experts_per_tok",
            message: format!("{top_k} > {experts} experts"),
        });
    }
    let inter = req(c.intermediate_size, "intermediate_size")?;
    let moe = Ffn::Moe {
        experts,
        top_k,
        expert_intermediate: inter,
        shared_intermediate: inter,
        router_bias: false,
        hash_table: None,
        expert_bias: false,
        shared_gate: false,
        scaled_router: false,
        gated: true,
    };
    let dense = Ffn::Dense {
        intermediate: req(c.intermediate_size_mlp, "intermediate_size_mlp")?,
        bias: false,
        gated: true,
    };
    if let Some(bad) = c.moe_layers.iter().flatten().find(|&&i| i >= k.n_layers) {
        return Err(SpecError::Field {
            field: "moe_layers",
            message: format!("layer {bad} out of range for {} layers", k.n_layers),
        });
    }
    let step = c.interleave_moe_layer_step.unwrap_or(1).max(1);
    let layers = (0..k.n_layers).map(|i| {
        let is_moe = c
            .moe_layers
            .as_ref()
            .map_or((i + 1) % step == 0, |l| l.contains(&i));
        (attention, if is_moe { moe } else { dense })
    });
    Ok((group_layers(layers, LayerRole::Decoder, 0), false))
}

/// The MoE of a Nemotron-H `E` layer. Its fields are read only when the pattern has one, so the
/// dense Nano v2 configs (whose MoE keys are absent or defaults) load unchanged.
fn nemotron_h_moe(c: &HfConfig) -> Result<Ffn, SpecError> {
    for (field, v) in [("n_group", c.n_group), ("topk_group", c.topk_group)] {
        if v.unwrap_or(1) != 1 {
            return Err(SpecError::Field {
                field,
                message: "grouped expert routing is not modelled (only 1)".into(),
            });
        }
    }
    if c.mlp_bias.unwrap_or(false) {
        return Err(SpecError::Field {
            field: "mlp_bias",
            message: "biased MoE experts are not modelled".into(),
        });
    }
    let experts = req(c.n_routed_experts, "n_routed_experts")?;
    let top_k = req(c.num_experts_per_tok, "num_experts_per_tok")?;
    if top_k > experts {
        return Err(SpecError::Field {
            field: "num_experts_per_tok",
            message: format!("{top_k} > {experts} experts"),
        });
    }
    let shared = c.n_shared_experts.unwrap_or(0);
    Ok(Ffn::Moe {
        experts,
        top_k,
        expert_intermediate: req(c.moe_intermediate_size, "moe_intermediate_size")?,
        shared_intermediate: if shared == 0 {
            0
        } else {
            shared
                * req(
                    c.moe_shared_expert_intermediate_size,
                    "moe_shared_expert_intermediate_size",
                )?
        },
        // `e_score_correction_bias` is a `register_buffer` here, not an `nn.Parameter`, so it is
        // not counted (the index `total_parameters` leaves it out too).
        router_bias: false,
        hash_table: None,
        expert_bias: false,
        shared_gate: false,
        scaled_router: false,
        gated: false,
    })
}

/// Nemotron-H (NVIDIA Nemotron Nano v2, Nemotron 3 Nano): each layer holds one mixer behind one
/// pre-norm, as `hybrid_override_pattern` spells it: `M` a Mamba-2 layer, `*` a GQA attention
/// layer (explicit `head_dim`), `-` a non-gated relu² MLP (`up`, `down`), `E` a MoE layer of
/// non-gated relu² experts: `n_routed_experts` of `moe_intermediate_size`, `num_experts_per_tok`
/// per token, `n_shared_experts` shared experts of `moe_shared_expert_intermediate_size` each,
/// and a DeepSeek-V3-style router (`gate.weight`; its `e_score_correction_bias` is a buffer, not
/// a parameter, and is not counted). Only one
/// routing group is modelled (`n_group` = `topk_group` = 1). Embeddings untied by default.
fn nemotron_h(c: &HfConfig, _mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let pattern = c
        .hybrid_override_pattern
        .as_deref()
        .ok_or(SpecError::Field {
            field: "hybrid_override_pattern",
            message: "missing".into(),
        })?;
    if pattern.chars().count() != k.n_layers as usize {
        return Err(SpecError::Field {
            field: "hybrid_override_pattern",
            message: format!(
                "{} characters for {} layers",
                pattern.chars().count(),
                k.n_layers
            ),
        });
    }
    if c.mamba_proj_bias.unwrap_or(false) {
        return Err(SpecError::Field {
            field: "mamba_proj_bias",
            message: "biased Mamba projections are not modelled".into(),
        });
    }
    if c.use_bias.unwrap_or(false) {
        return Err(SpecError::Field {
            field: "use_bias",
            message: "biased projections are not modelled".into(),
        });
    }
    // Only relu² is known to pair with the non-gated (up, down) MLP; refuse anything else rather
    // than guess its gating. A missing key means relu2, the transformers NemotronHConfig default.
    let act = c.mlp_hidden_act.as_deref().unwrap_or("relu2");
    if act != "relu2" {
        return Err(SpecError::Field {
            field: "mlp_hidden_act",
            message: format!("{act:?} not supported (only relu2, a non-gated up/down MLP)"),
        });
    }
    let heads = req(c.mamba_num_heads, "mamba_num_heads")?;
    let groups = req(c.n_groups, "n_groups")?;
    if heads % groups != 0 {
        return Err(SpecError::Field {
            field: "n_groups",
            message: format!("{heads} mamba heads are not a multiple of {groups} groups"),
        });
    }
    let mamba = Attention::Mamba2 {
        heads,
        head_dim: req(c.mamba_head_dim, "mamba_head_dim")?,
        groups,
        state: req(c.ssm_state_size, "ssm_state_size")?,
        conv_kernel: req(c.conv_kernel, "conv_kernel")?,
        conv_bias: c.use_conv_bias.unwrap_or(true),
    };
    let bias = c.attention_bias.unwrap_or(false);
    let attn = k.gqa(bias, bias, false)?;
    let mlp = Ffn::Dense {
        intermediate: req(c.intermediate_size, "intermediate_size")?,
        bias: c.mlp_bias.unwrap_or(false),
        gated: false,
    };
    let moe = if pattern.contains('E') {
        Some(nemotron_h_moe(c)?)
    } else {
        None
    };
    let layers = pattern
        .chars()
        .enumerate()
        .map(|(i, ch)| match (ch, moe) {
            ('M', _) => Ok((mamba, Ffn::None)),
            ('*', _) => Ok((attn, Ffn::None)),
            ('-', _) => Ok((Attention::None, mlp)),
            ('E', Some(moe)) => Ok((Attention::None, moe)),
            (other, _) => Err(SpecError::Field {
                field: "hybrid_override_pattern",
                message: format!(
                    "layer {i}: {other:?} not supported (M = Mamba-2, * = attention, - = MLP, \
                     E = MoE)"
                ),
            }),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut groups = group_layers(layers, LayerRole::Decoder, 0);
    for g in &mut groups {
        g.single_norm = true;
    }
    Ok((groups, false))
}

/// Qwen3-Next and Qwen3.5 (dense and MoE): Gated DeltaNet linear attention, with gated full
/// attention (QK norm, output gate unless `attn_output_gate` is false) on `layer_types`'
/// `full_attention` layers or else every `full_attention_interval`-th layer; dense SwiGLU MLP
/// (`qwen3_5_text`) or MoE with a gated shared expert (`qwen3_next`, `qwen3_5_moe_text`); and
/// MTP layers (`mtp_num_hidden_layers` / `num_nextn_predict_layers`; Qwen3-Next defaults to 1 as
/// vLLM reads it, Qwen3.5 to 0), each a full-attention layer matching the model's FFN kind.
fn qwen3_hybrid(c: &HfConfig, mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let bias = c.attention_bias.unwrap_or(false);
    let mut full = k.gqa(bias, bias, true)?;
    if let Attention::Gqa { gate, .. } = &mut full {
        *gate = c.attn_output_gate.unwrap_or(true);
    }
    let (kh, vh) = (
        req(c.linear_num_key_heads, "linear_num_key_heads")?,
        req(c.linear_num_value_heads, "linear_num_value_heads")?,
    );
    if vh % kh != 0 {
        return Err(SpecError::Field {
            field: "linear_num_value_heads",
            message: format!("{vh} is not a multiple of {kh} key heads"),
        });
    }
    let linear = Attention::GatedDeltaNet {
        key_heads: kh,
        value_heads: vh,
        key_head_dim: req(c.linear_key_head_dim, "linear_key_head_dim")?,
        value_head_dim: req(c.linear_value_head_dim, "linear_value_head_dim")?,
        conv_kernel: req(c.linear_conv_kernel_dim, "linear_conv_kernel_dim")?,
    };
    let is_full: Vec<bool> = if let Some(types) = &c.layer_types {
        // Lengths and values are checked by `spans`.
        types.iter().map(|t| t == "full_attention").collect()
    } else {
        let every = req(c.full_attention_interval, "full_attention_interval")?;
        (0..k.n_layers).map(|i| (i + 1) % every == 0).collect()
    };
    let mlp_bias = c.mlp_bias.unwrap_or(false);
    let (mtp_ffn, layers) = if mt == "qwen3_5_text" {
        let dense = dense_ffn(c, mlp_bias)?;
        let layers = (0..k.n_layers)
            .map(|i| {
                let attention = if is_full.get(i as usize).copied().unwrap_or(false) {
                    full
                } else {
                    linear
                };
                (attention, dense)
            })
            .collect();
        (dense, layers)
    } else {
        let experts = req(c.num_experts, "num_experts")?;
        let top_k = req(c.num_experts_per_tok, "num_experts_per_tok")?;
        if top_k > experts {
            return Err(SpecError::Field {
                field: "num_experts_per_tok",
                message: format!("{top_k} > {experts} experts"),
            });
        }
        let shared = c.shared_expert_intermediate_size.unwrap_or(0);
        let moe = Ffn::Moe {
            experts,
            top_k,
            expert_intermediate: req(c.moe_intermediate_size, "moe_intermediate_size")?,
            shared_intermediate: shared,
            router_bias: false,
            hash_table: None,
            expert_bias: false,
            shared_gate: shared > 0,
            scaled_router: false,
            gated: true,
        };
        let step = c.decoder_sparse_step.unwrap_or(1).max(1);
        let mlp_only = c.mlp_only_layers.clone().unwrap_or_default();
        let mut layers = Vec::with_capacity(k.n_layers as usize);
        for i in 0..k.n_layers {
            let attention = if is_full.get(i as usize).copied().unwrap_or(false) {
                full
            } else {
                linear
            };
            let is_moe = !mlp_only.contains(&i) && (i + 1) % step == 0;
            layers.push((
                attention,
                if is_moe { moe } else { dense_ffn(c, mlp_bias)? },
            ));
        }
        (moe, layers)
    };
    let mut groups = group_layers(layers, LayerRole::Decoder, 0);
    let mtp = c
        .mtp_num_hidden_layers
        .or(c.num_nextn_predict_layers)
        .unwrap_or(u32::from(mt == "qwen3_next"));
    groups.extend(group_layers(
        (0..mtp).map(|_| (full, mtp_ffn)),
        LayerRole::Mtp,
        k.n_layers,
    ));
    Ok((groups, false))
}

/// Kimi Linear (`kimi_linear`): a 3:1 hybrid of Kimi Delta Attention (KDA) linear layers and
/// NoPE MLA full-attention layers, on a one-dense + MoE backbone with one shared expert and a
/// per-expert router bias. `linear_attn_config.kda_layers` and `full_attn_layers` partition the
/// layers (1-indexed), as Hugging Face's `KimiLinearConfig.is_kda_layer` does.
#[allow(clippy::too_many_lines)]
fn kimi_linear(c: &HfConfig, _mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let field = |field: &'static str, message: String| SpecError::Field { field, message };
    if c.q_lora_rank.is_some() {
        return Err(field(
            "q_lora_rank",
            "not modelled for kimi_linear (the pinned checkpoint has a full query projection)"
                .into(),
        ));
    }
    if c.attention_bias.unwrap_or(false) {
        return Err(field(
            "attention_bias",
            "attention biases are not modelled for MLA/KDA".into(),
        ));
    }
    let la = c.linear_attn_config.as_ref().ok_or_else(|| {
        field(
            "linear_attn_config",
            "missing (Kimi Linear lists its KDA and full-attention layers here)".into(),
        )
    })?;
    let kda_layers = la
        .kda_layers
        .as_ref()
        .ok_or_else(|| field("linear_attn_config.kda_layers", "missing".into()))?;
    let full_layers = la
        .full_attn_layers
        .as_ref()
        .ok_or_else(|| field("linear_attn_config.full_attn_layers", "missing".into()))?;
    // Mark each layer's kind; both lists are 1-indexed and must partition 1..=n_layers.
    let mut is_kda = vec![None; k.n_layers as usize];
    for (name, list, kda) in [
        ("linear_attn_config.kda_layers", kda_layers, true),
        ("linear_attn_config.full_attn_layers", full_layers, false),
    ] {
        for &layer in list {
            let idx = layer
                .checked_sub(1)
                .filter(|&i| i < k.n_layers)
                .ok_or_else(|| {
                    field(
                        name,
                        format!("layer {layer} out of range for {} layers", k.n_layers),
                    )
                })?;
            if is_kda[idx as usize].replace(kda).is_some() {
                return Err(field(name, format!("layer {layer} listed twice")));
            }
        }
    }
    if let Some(i) = is_kda.iter().position(Option::is_none) {
        return Err(field(
            "linear_attn_config",
            format!(
                "layer {} is neither KDA nor full attention (the two lists must partition \
                 1..={})",
                i + 1,
                k.n_layers
            ),
        ));
    }
    let kda = Attention::KimiDeltaNet {
        heads: req(la.num_heads, "linear_attn_config.num_heads")?,
        head_dim: req(la.head_dim, "linear_attn_config.head_dim")?,
        conv_kernel: req(
            la.short_conv_kernel_size,
            "linear_attn_config.short_conv_kernel_size",
        )?,
    };
    let full = Attention::Mla {
        heads: k.heads,
        q_lora_rank: None,
        kv_lora_rank: req(c.kv_lora_rank, "kv_lora_rank")?,
        qk_nope_head_dim: req(c.qk_nope_head_dim, "qk_nope_head_dim")?,
        qk_rope_head_dim: req(c.qk_rope_head_dim, "qk_rope_head_dim")?,
        v_head_dim: req(c.v_head_dim, "v_head_dim")?,
        out_lora: None,
        compressor: None,
        indexer: None,
    };
    let experts = req(c.num_experts, "num_experts")?;
    let top_k = req(
        c.num_experts_per_token.or(c.num_experts_per_tok),
        "num_experts_per_token",
    )?;
    if top_k > experts {
        return Err(field(
            "num_experts_per_token",
            format!("{top_k} > {experts} experts"),
        ));
    }
    let expert_intermediate = req(c.moe_intermediate_size, "moe_intermediate_size")?;
    let shared_experts = c.num_shared_experts.or(c.n_shared_experts).unwrap_or(0);
    let moe = Ffn::Moe {
        experts,
        top_k,
        expert_intermediate,
        shared_intermediate: shared_experts * expert_intermediate,
        // `e_score_correction_bias` is an nn.Parameter (BF16) in the checkpoint.
        router_bias: true,
        hash_table: None,
        expert_bias: false,
        shared_gate: false,
        scaled_router: false,
        gated: true,
    };
    let first_dense = c.first_k_dense_replace.unwrap_or(0);
    let freq = c.moe_layer_freq.unwrap_or(1).max(1);
    let dense = dense_ffn(c, false)?;
    let mut layers = Vec::with_capacity(k.n_layers as usize);
    for (i, kind) in (0..k.n_layers).zip(is_kda.iter()) {
        let attention = if kind == &Some(true) { kda } else { full };
        let is_moe = i >= first_dense && i.is_multiple_of(freq);
        layers.push((attention, if is_moe { moe } else { dense }));
    }
    Ok((group_layers(layers, LayerRole::Decoder, 0), false))
}

/// GLM-4 MoE (`glm4_moe`: GLM-4.5, GLM-4.5-Air, GLM-4.6, GLM-4.7): GQA with Q/K/V biases
/// (no `o_proj` bias) when `attention_bias` is set and optional per-head QK RMSNorm
/// (`use_qk_norm`), `first_k_dense_replace` dense layers followed by MoE layers with shared
/// experts and a per-expert router bias (`e_score_correction_bias`), plus DeepSeek-style MTP
/// layers (`num_nextn_predict_layers`).
fn glm4_moe(c: &HfConfig, _mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let qkv_bias = c.attention_bias.unwrap_or(false);
    let qk_norm = c.use_qk_norm.unwrap_or(false);
    let attention = k.gqa(qkv_bias, false, qk_norm)?;
    let experts = req(c.n_routed_experts, "n_routed_experts")?;
    let top_k = req(c.num_experts_per_tok, "num_experts_per_tok")?;
    if top_k > experts {
        return Err(SpecError::Field {
            field: "num_experts_per_tok",
            message: format!("{top_k} > {experts} experts"),
        });
    }
    let expert_intermediate = req(c.moe_intermediate_size, "moe_intermediate_size")?;
    let moe = Ffn::Moe {
        experts,
        top_k,
        expert_intermediate,
        shared_intermediate: c.n_shared_experts.unwrap_or(0) * expert_intermediate,
        router_bias: true,
        hash_table: None,
        expert_bias: false,
        shared_gate: false,
        scaled_router: false,
        gated: true,
    };
    let first_dense = c.first_k_dense_replace.unwrap_or(0);
    let freq = c.moe_layer_freq.unwrap_or(1).max(1);
    let mut layers = Vec::with_capacity(k.n_layers as usize);
    for i in 0..k.n_layers {
        let is_moe = i >= first_dense && i % freq == 0;
        layers.push((attention, if is_moe { moe } else { dense_ffn(c, false)? }));
    }
    let mut groups = group_layers(layers, LayerRole::Decoder, 0);
    let mtp = c.num_nextn_predict_layers.unwrap_or(0);
    groups.extend(group_layers(
        (0..mtp).map(|_| (attention, moe)),
        LayerRole::Mtp,
        k.n_layers,
    ));
    Ok((groups, false))
}

/// DeepSeek-V2/V3 and GLM-4 MoE Lite (`glm4_moe_lite`, GLM-4.7-Flash): MLA attention, dense first
/// layers, MoE with shared experts, MTP layers.
fn mla_moe(c: &HfConfig, mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    if c.attention_bias == Some(true) {
        return Err(SpecError::Field {
            field: "attention_bias",
            message: "attention biases are not modelled for MLA".into(),
        });
    }
    let attention = Attention::Mla {
        heads: k.heads,
        q_lora_rank: c.q_lora_rank,
        kv_lora_rank: req(c.kv_lora_rank, "kv_lora_rank")?,
        qk_nope_head_dim: req(c.qk_nope_head_dim, "qk_nope_head_dim")?,
        qk_rope_head_dim: req(c.qk_rope_head_dim, "qk_rope_head_dim")?,
        v_head_dim: req(c.v_head_dim, "v_head_dim")?,
        out_lora: None,
        compressor: None,
        indexer: if mt == "deepseek_v32" {
            req(c.q_lora_rank, "q_lora_rank")?; // the indexer's queries come from it
            Some(Indexer {
                heads: req(c.index_n_heads, "index_n_heads")?,
                head_dim: req(c.index_head_dim, "index_head_dim")?,
                topk: req(c.index_topk, "index_topk")?,
                compressor: None,
            })
        } else {
            None
        },
    };
    let experts = req(c.n_routed_experts, "n_routed_experts")?;
    let top_k = req(c.num_experts_per_tok, "num_experts_per_tok")?;
    if top_k > experts {
        return Err(SpecError::Field {
            field: "num_experts_per_tok",
            message: format!("{top_k} > {experts} experts"),
        });
    }
    let expert_intermediate = req(c.moe_intermediate_size, "moe_intermediate_size")?;
    let moe = Ffn::Moe {
        experts,
        top_k,
        expert_intermediate,
        shared_intermediate: c.n_shared_experts.unwrap_or(0) * expert_intermediate,
        router_bias: c.topk_method.as_deref() == Some("noaux_tc") || mt == "glm4_moe_lite",
        hash_table: None,
        expert_bias: false,
        shared_gate: false,
        scaled_router: false,
        gated: true,
    };
    let first_dense = c.first_k_dense_replace.unwrap_or(0);
    let freq = c.moe_layer_freq.unwrap_or(1).max(1);
    let mut layers = Vec::with_capacity(k.n_layers as usize);
    for i in 0..k.n_layers {
        let is_moe = i >= first_dense && i % freq == 0;
        layers.push((attention, if is_moe { moe } else { dense_ffn(c, false)? }));
    }
    let mut groups = group_layers(layers, LayerRole::Decoder, 0);
    let mtp = c.num_nextn_predict_layers.unwrap_or(0);
    groups.extend(group_layers(
        (0..mtp).map(|_| (attention, moe)),
        LayerRole::Mtp,
        k.n_layers,
    ));
    Ok((groups, false))
}

/// DeepSeek-V4 (`deepseek_v4`; the config follows the checkpoint's `inference/model.py`,
/// `Transformer`): a 512-wide MLA variant (`wq_a` from `q_lora_rank`, `wq_b` heads × `head_dim`,
/// `wkv` one `head_dim`-wide key/value per token, per-rank query norm and `head_dim` KV norm, an
/// attention sink per head, grouped low-rank output `wo_a` / `wo_b`) whose cache is split per
/// layer into a sliding window of `sliding_window` (128) full-resolution tokens and compressed
/// entries that a `Compressor` pools from every `compress_ratios[layer]` tokens: 4 in the CSA
/// layers (overlapping windows, plus the lightning indexer) and 128 in the HCA layers (no
/// indexer); layers whose ratio is 0 (the first two and the last decoder layer) keep the window
/// only. Above the window a CSA layer reads `index_topk` compressed entries and an HCA layer reads
/// every compressed entry. Every layer is MoE with a shared expert and a per-expert router bias
/// (`e_score_correction_bias`); the first `num_hash_layers` layers also store a token-id routing
/// table (`tid2eid`, `vocab × top_k` int32) and carry no router bias. One MTP layer
/// (`num_nextn_predict_layers`) with no compressor.
///
/// The parameters counted are the weights of the checkpoint's `inference/model.py` (attention,
/// compressors, indexers, experts, routers, norms), plus the mHC hyper-connection vectors that
/// `Block` and `Transformer` wrap around each layer when the config says so; those vectors
/// (`hc_mult > 0`), the FP4 experts' block scales and the `tid2eid` indices are added by
/// [`crate::model::facts`]-independent code in `ModelSpec::from_hf_config_str` (see
/// `deepseek_v4_extra`), not here: `tests/models.rs` checks the sum against each checkpoint's
/// index.
#[allow(clippy::too_many_lines)]
fn deepseek_v4_layers(c: &HfConfig, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    if c.attention_bias == Some(true) {
        return Err(SpecError::Field {
            field: "attention_bias",
            message: "attention biases are not modelled for MLA".into(),
        });
    }
    let field = |field: &'static str, message: String| SpecError::Field { field, message };
    let head_dim = req(c.head_dim, "head_dim")?;
    let rope = req(c.qk_rope_head_dim, "qk_rope_head_dim")?;
    if rope >= head_dim {
        return Err(field(
            "qk_rope_head_dim",
            format!("must be < head_dim ({head_dim})"),
        ));
    }
    let groups_n = req(c.o_groups, "o_groups")?;
    if !k.heads.is_multiple_of(groups_n) {
        return Err(field(
            "o_groups",
            format!("{} heads are not a multiple of {groups_n} groups", k.heads),
        ));
    }
    let out_lora = OutLora {
        groups: groups_n,
        rank: req(c.o_lora_rank, "o_lora_rank")?,
    };
    let ratios = c
        .compress_ratios
        .as_deref()
        .ok_or_else(|| field("compress_ratios", "missing".into()))?;
    // One entry per layer: the decoder layers, then one per MTP layer (vLLM builds the MTP
    // layer as layer `n_layers`, so it reads entry `n_layers`; the inference code's MTP block
    // takes the last layer id).
    let mtp_n = c.num_nextn_predict_layers.unwrap_or(0);
    let want = k.n_layers + mtp_n;
    if ratios.len() != want as usize {
        return Err(field(
            "compress_ratios",
            format!(
                "{} entries for {want} layers (decoder and MTP)",
                ratios.len()
            ),
        ));
    }
    req(c.sliding_window, "sliding_window")?;
    let n_hash = c.num_hash_layers.unwrap_or(0);
    if n_hash > k.n_layers {
        return Err(field(
            "num_hash_layers",
            format!("{n_hash} > {} layers", k.n_layers),
        ));
    }
    let experts = req(c.n_routed_experts, "n_routed_experts")?;
    let top_k = req(c.num_experts_per_tok, "num_experts_per_tok")?;
    if top_k > experts {
        return Err(field(
            "num_experts_per_tok",
            format!("{top_k} > {experts} experts"),
        ));
    }
    let expert_intermediate = req(c.moe_intermediate_size, "moe_intermediate_size")?;
    let shared = c.n_shared_experts.unwrap_or(0) * expert_intermediate;
    // The inference code builds an indexer only for ratio-4 layers (CSA).
    let indexed = |ratio: u32| ratio == 4;
    // One lightning indexer for all CSA layers: its keys are compressed like the KV entries.
    let indexer = if ratios.contains(&4) {
        Some(Indexer {
            heads: req(c.index_n_heads, "index_n_heads")?,
            head_dim: req(c.index_head_dim, "index_head_dim")?,
            topk: req(c.index_topk, "index_topk")?,
            compressor: Some(Compressor {
                ratio: 4,
                overlap: true,
            }),
        })
    } else {
        None
    };
    // One layer's attention: MLA over head_dim-wide entries with grouped output; the compressor
    // layer also holds its own compressor (and the indexer on CSA layers).
    let attention_for = |ratio: u32, comp: Option<Compressor>| Attention::Mla {
        heads: k.heads,
        q_lora_rank: c.q_lora_rank,
        kv_lora_rank: head_dim,
        qk_nope_head_dim: head_dim - rope,
        qk_rope_head_dim: rope,
        v_head_dim: head_dim,
        out_lora: Some(out_lora),
        compressor: comp,
        indexer: if indexed(ratio) { indexer } else { None },
    };
    let vocab = req(c.vocab_size, "vocab_size")?;
    let hash_table = vocab.checked_mul(top_k).ok_or_else(|| {
        field(
            "vocab_size",
            format!("hash table {vocab} × {top_k} overflows"),
        )
    })?;
    let moe = |hash: bool| Ffn::Moe {
        experts,
        top_k,
        expert_intermediate,
        shared_intermediate: shared,
        router_bias: !hash,
        hash_table: hash.then_some(hash_table),
        expert_bias: false,
        shared_gate: false,
        scaled_router: false,
        gated: true,
    };
    let mut layers = Vec::with_capacity(k.n_layers as usize);
    for i in 0..k.n_layers {
        let ratio = ratios[i as usize];
        let comp = (ratio > 0).then_some(Compressor {
            ratio,
            overlap: indexed(ratio),
        });
        layers.push((attention_for(ratio, comp), moe(i < n_hash)));
    }
    let mut groups = group_layers(layers, LayerRole::Decoder, 0);
    groups.extend(group_layers(
        (0..mtp_n).map(|j| {
            let ratio = ratios[k.n_layers as usize + j as usize];
            let comp = (ratio > 0).then_some(Compressor {
                ratio,
                overlap: indexed(ratio),
            });
            (attention_for(ratio, comp), moe(false))
        }),
        LayerRole::Mtp,
        k.n_layers,
    ));
    Ok((groups, false))
}

/// The `deepseek_v4` adapter: the layer groups (with the window span and compressed cache of
/// each decoder layer, see `with_v4_caches`).
fn deepseek_v4(c: &HfConfig, _mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let (groups, tied) = deepseek_v4_layers(c, k)?;
    Ok((with_v4_caches(groups, c, k)?, tied))
}

/// Each layer of a DeepSeek-V4 model: its span (the `sliding_window` on every decoder layer) and
/// the compressed cache of the layers whose `compress_ratios` entry is above zero. Groups split
/// where either differs (the window-only layers, the CSA layers, the HCA layers, the MTP layer).
fn with_v4_caches(
    groups: Vec<LayerGroup>,
    c: &HfConfig,
    k: &Common,
) -> Result<Vec<LayerGroup>, SpecError> {
    let window = req(c.sliding_window, "sliding_window")?;
    let width = req(c.head_dim, "head_dim")?;
    let ratios = c.compress_ratios.as_deref().unwrap_or(&[]);
    let spans: Vec<Span> = (0..k.n_layers)
        .map(|_| Span {
            window: Some(window),
            chunk: None,
        })
        .collect();
    let mut out: Vec<LayerGroup> = Vec::new();
    for g in groups {
        for i in g.start..g.end {
            let span = if i < k.n_layers {
                spans[i as usize]
            } else {
                // MTP layer (index >= decoder layers): the last ratio entry; the sliding window
                // applies to its attention too.
                Span {
                    window: Some(window),
                    chunk: None,
                }
            };
            let compressed = {
                let ratio = ratios.get(i as usize).copied().unwrap_or(0);
                (ratio > 0).then_some(CompressedCache {
                    ratio,
                    overlap: ratio == 4,
                    width,
                    index_width: if ratio == 4 {
                        c.index_head_dim.unwrap_or(0)
                    } else {
                        0
                    },
                })
            };
            match out.last_mut() {
                Some(p)
                    if p.role == g.role
                        && p.attention == g.attention
                        && p.ffn == g.ffn
                        && p.window == span.window
                        && p.compressed == compressed
                        && p.end == i =>
                {
                    p.end = i + 1;
                }
                _ => out.push(LayerGroup {
                    start: i,
                    end: i + 1,
                    window: span.window,
                    chunk: None,
                    compressed,
                    ..g
                }),
            }
        }
    }
    Ok(out)
}

/// A list in an ERNIE MoE field fails the typed parse, before `model_type` is dispatched.
/// ERNIE-4.5-VL (`ernie4_5_moe_vl`) lists some per modality: report it as unsupported, and name
/// the field in an `ernie4_5_moe` config.
fn ernie_error(text: &str) -> Option<SpecError> {
    let raw: serde_json::Value = serde_json::from_str(text).ok()?;
    match raw["model_type"].as_str()? {
        "ernie4_5_moe" => {}
        vl @ "ernie4_5_moe_vl" => return Some(SpecError::Unsupported(vl.into())),
        _ => return None,
    }
    [
        "moe_num_experts",
        "moe_num_shared_experts",
        "moe_intermediate_size",
        "moe_k",
        "moe_layer_start_index",
        "moe_layer_end_index",
        "moe_layer_interval",
    ]
    .into_iter()
    .find(|f| raw[*f].is_array())
    .map(|field| SpecError::Field {
        field,
        message: "a list is not modelled".into(),
    })
}

/// Read the bounded input before adapting any family-specific dimensions.
fn parse_config(text: &str) -> Result<HfConfig, SpecError> {
    if text.len() as u64 > MAX_CONFIG_BYTES {
        return Err(SpecError::Parse(format!(
            "config is larger than {MAX_CONFIG_BYTES} bytes"
        )));
    }
    let mut c: HfConfig = serde_json::from_str(text)
        .map_err(|e| ernie_error(text).unwrap_or_else(|| SpecError::Parse(e.to_string())))?;
    match c.model_type.as_deref() {
        Some("qwen") => original_qwen(&mut c, text)?,
        Some("bloom" | "gptj" | "gpt2" | "opt") => legacy_mha_config(&mut c, text)?,
        Some("phi3") => phi3_config(text)?,
        _ => {}
    }
    Ok(c)
}

/// Replace a multimodal config by its `text_config`, which takes the outer tie flag when it has
/// none of its own.
fn unwrap_text(c: &mut HfConfig) -> Result<(), SpecError> {
    let outer_tied = c.tie_word_embeddings;
    let mut text = *c.text_config.take().ok_or(SpecError::Field {
        field: "text_config",
        message: "missing".into(),
    })?;
    text.tie_word_embeddings = text.tie_word_embeddings.or(outer_tied);
    *c = text;
    Ok(())
}

/// The text decoder of Ministral 3 and Devstral 2 is Mistral's GQA decoder without biases.
/// `mistral3` also wraps other text models (`mistral` in older Mistral Small), which were not
/// checked against a checkpoint.
fn check_ministral3(c: &HfConfig) -> Result<(), SpecError> {
    if c.model_type.as_deref() != Some("ministral3") {
        return Err(SpecError::Field {
            field: "text_config.model_type",
            message: format!(
                "expected \"ministral3\", got {:?}",
                c.model_type.as_deref().unwrap_or_default()
            ),
        });
    }
    for (field, bias) in [
        ("attention_bias", c.attention_bias),
        ("mlp_bias", c.mlp_bias),
    ] {
        if bias == Some(true) {
            return Err(SpecError::Field {
                field,
                message: "expected false for the Ministral 3 decoder".into(),
            });
        }
    }
    Ok(())
}

impl ModelSpec {
    /// Build a spec from config JSON text.
    ///
    /// # Errors
    /// [`SpecError`] if the JSON is invalid, the `model_type` is unsupported, or a needed field
    /// is missing or zero.
    pub fn from_hf_config_str(name: &str, text: &str) -> Result<Self, SpecError> {
        let mut c = parse_config(text)?;
        let model_type = c.model_type.clone().unwrap_or_default();
        let mut vision = None;
        // Llama 4 checkpoints are multimodal: the language model is `text_config`. Only it is
        // modelled; the vision encoder's weights are not counted (see `models/README.md`).
        let mt = match model_type.as_str() {
            "llama4" => {
                unwrap_text(&mut c)?;
                "llama4"
            }
            "llama4_text" => "llama4",
            // Ministral 3 and Devstral 2 take the `mistral` path. The multimodal checkpoints
            // (`mistral3`) wrap the decoder in `text_config`; the Pixtral tower is not modelled.
            "mistral3" | "ministral3" => {
                if model_type == "mistral3" {
                    unwrap_text(&mut c)?;
                }
                check_ministral3(&c)?;
                "mistral"
            }
            // Gemma 3 4B and larger are multimodal: likewise only `text_config` is modelled.
            "gemma3" => {
                let v = c.vision_config.take().ok_or(SpecError::Field {
                    field: "vision_config",
                    message: "missing".into(),
                })?;
                vision = Some(gemma3_vision(&v, c.mm_tokens_per_image)?);
                unwrap_text(&mut c)?;
                "gemma3_text"
            }
            // Qwen3.5 checkpoints are multimodal (`qwen3_5`, `qwen3_5_moe`): only `text_config`
            // is modelled; their dynamic-resolution ViT is not counted (see `models/README.md`).
            "qwen3_5" | "qwen3_5_moe" => {
                unwrap_text(&mut c)?;
                if model_type == "qwen3_5" {
                    "qwen3_5_text"
                } else {
                    "qwen3_5_moe_text"
                }
            }
            // Gemma 4 (`gemma4`, and the encoder-free `gemma4_unified`): only `text_config` is
            // modelled; the vision and audio towers or embedders are not counted
            // (`models/README.md`).
            "gemma4" | "gemma4_unified" => {
                unwrap_text(&mut c)?;
                "gemma4_text"
            }
            "gemma4_unified_text" => "gemma4_text",
            other => other,
        };
        let adapter: Adapter = match mt {
            "llama" | "mistral" | "granite" | "olmo2" | "phi3" | "qwen" | "qwen2" | "qwen3"
            | "smollm3" => dense_gqa,
            "bloom" | "gptj" | "gpt2" | "opt" => legacy_mha,
            "qwen2_moe" | "qwen3_moe" | "mixtral" => moe_gqa,
            "gemma2" | "gemma3_text" => gemma,
            "gemma4_text" => gemma4,
            "llama4" => llama4,
            "qwen3_next" | "qwen3_5_text" | "qwen3_5_moe_text" => qwen3_hybrid,
            "gpt_oss" => gpt_oss,
            "ernie4_5_moe" => ernie4_5_moe,
            "minimax_m2" => minimax_m2,
            "kimi_linear" => kimi_linear,
            "glm4_moe" => glm4_moe,
            "deepseek_v2" | "deepseek_v3" | "deepseek_v32" | "kimi_k2" | "glm4_moe_lite" => mla_moe,
            "deepseek_v4" => deepseek_v4,
            "nemotron_h" => nemotron_h,
            _ => return Err(SpecError::Unsupported(model_type)),
        };
        let common = Common::from_config(&c)?;
        let (hidden, vocab) = (common.hidden, req(c.vocab_size, "vocab_size")?);
        let (groups, tied_default) = adapter(&c, mt, &common)?;

        Ok(ModelSpec {
            name: name.to_owned(),
            hidden,
            vocab,
            tied_embeddings: c.tie_word_embeddings.unwrap_or(tied_default),
            lm_head_bias: mt == "gptj",
            learned_embeddings: c.learned_embeddings,
            outer_norm_vectors: c.outer_norm_vectors,
            groups: with_spans(groups, &spans(&c, mt, common.n_layers)?),
            vision,
            v4_extras: if mt == "deepseek_v4" {
                let (main, mtp_) = super::v4::extras(&c);
                Some(super::V4Extras { main, mtp: mtp_ })
            } else {
                None
            },
            source: ModelSource {
                model_type,
                config_sha256: hex::encode(Sha256::digest(text.as_bytes())),
            },
        })
    }

    /// Build a spec from a `config.json` on disk. The model name is the parent directory's name.
    ///
    /// # Errors
    /// [`SpecError`] as for [`ModelSpec::from_hf_config_str`], or on I/O failure.
    pub fn from_hf_config_path(path: impl AsRef<Path>) -> Result<Self, SpecError> {
        let path = path.as_ref();
        let shown = path.display().to_string();
        let io = |source| SpecError::Io {
            path: shown.clone(),
            source,
        };
        let size = std::fs::metadata(path).map_err(io)?.len();
        if size > MAX_CONFIG_BYTES {
            return Err(SpecError::Parse(format!(
                "{shown} is larger than {MAX_CONFIG_BYTES} bytes"
            )));
        }
        let text = std::fs::read_to_string(path).map_err(io)?;
        let name = path
            .parent()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
            .unwrap_or("model");
        Self::from_hf_config_str(name, &text)
    }
}
