//! Build a [`ModelSpec`] from a Hugging Face `config.json`.
//!
//! The config is parsed leniently (HF configs carry many fields we don't need), but every field an
//! adapter uses is required and checked. Adapters, by `model_type`:
//!
//! | Adapter | `model_type` |
//! |---|---|
//! | dense GQA | `llama`, `mistral`, `qwen2`, `qwen3` |
//! | MoE | `qwen3_moe`, `mixtral` |
//! | MLA + MoE + MTP | `deepseek_v2`, `deepseek_v3`, `kimi_k2` (DeepseekV3ForCausalLM) |

use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{Attention, Ffn, Indexer, LayerGroup, LayerRole, ModelSource, ModelSpec};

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

const SUPPORTED: &str = "llama, mistral, qwen2, qwen3, qwen3_moe, mixtral, gpt_oss, deepseek_v2, deepseek_v3, deepseek_v32, kimi_k2";

/// The subset of HF config fields the adapters read.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
#[allow(missing_docs)]
struct HfConfig {
    model_type: Option<String>,
    hidden_size: Option<u32>,
    vocab_size: Option<u32>,
    num_hidden_layers: Option<u32>,
    num_attention_heads: Option<u32>,
    num_key_value_heads: Option<u32>,
    head_dim: Option<u32>,
    intermediate_size: Option<u32>,
    tie_word_embeddings: Option<bool>,
    attention_bias: Option<bool>,
    mlp_bias: Option<bool>,
    // MoE (Qwen / Mixtral)
    num_experts: Option<u32>,
    num_local_experts: Option<u32>,
    num_experts_per_tok: Option<u32>,
    moe_intermediate_size: Option<u32>,
    shared_expert_intermediate_size: Option<u32>,
    decoder_sparse_step: Option<u32>,
    mlp_only_layers: Option<Vec<u32>>,
    // DeepSeek
    n_routed_experts: Option<u32>,
    n_shared_experts: Option<u32>,
    first_k_dense_replace: Option<u32>,
    moe_layer_freq: Option<u32>,
    q_lora_rank: Option<u32>,
    kv_lora_rank: Option<u32>,
    qk_nope_head_dim: Option<u32>,
    qk_rope_head_dim: Option<u32>,
    v_head_dim: Option<u32>,
    topk_method: Option<String>,
    num_nextn_predict_layers: Option<u32>,
    // DeepSeek Sparse Attention (V3.2)
    index_n_heads: Option<u32>,
    index_head_dim: Option<u32>,
    index_topk: Option<u32>,
    // Sliding-window attention
    sliding_window: Option<u32>,
    use_sliding_window: Option<bool>,
    max_window_layers: Option<u32>,
    layer_types: Option<Vec<String>>,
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
            }),
        }
    }
    groups
}

/// Each decoder layer's sliding window. `layer_types` (current HF configs) decides when present;
/// otherwise Mistral/Mixtral window every layer by `sliding_window`, and Qwen2/Qwen3 window
/// layers `>= max_window_layers` only when `use_sliding_window` is set (HF's own rule).
fn windows(c: &HfConfig, mt: &str, n: u32) -> Result<Vec<Option<u32>>, SpecError> {
    let width = || req(c.sliding_window, "sliding_window");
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
                "full_attention" => Ok(None),
                "sliding_attention" => width().map(Some),
                other => Err(SpecError::Field {
                    field: "layer_types",
                    message: format!("unsupported layer type {other:?}"),
                }),
            })
            .collect();
    }
    let all = |w: Option<u32>| vec![w; n as usize];
    Ok(match mt {
        "mistral" | "mixtral" => all(c.sliding_window.filter(|&w| w > 0)),
        "qwen2" | "qwen3" | "qwen3_moe" if c.use_sliding_window == Some(true) => {
            let (w, from) = (width()?, c.max_window_layers.unwrap_or(0));
            (0..n).map(|i| (i >= from).then_some(w)).collect()
        }
        _ => all(None),
    })
}

/// Give decoder layers their windows, splitting groups where windows differ.
fn with_windows(groups: Vec<LayerGroup>, w: &[Option<u32>]) -> Vec<LayerGroup> {
    let mut out: Vec<LayerGroup> = Vec::new();
    for g in groups {
        for i in g.start..g.end {
            let window = if g.role == LayerRole::Decoder {
                w[i as usize]
            } else {
                g.window
            };
            match out.last_mut() {
                Some(p)
                    if p.role == g.role
                        && p.attention == g.attention
                        && p.ffn == g.ffn
                        && p.window == window
                        && p.end == i =>
                {
                    p.end = i + 1;
                }
                _ => out.push(LayerGroup {
                    start: i,
                    end: i + 1,
                    window,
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
    head_dim: u32,
}

impl Common {
    fn from_config(c: &HfConfig) -> Result<Self, SpecError> {
        let hidden = req(c.hidden_size, "hidden_size")?;
        let heads = req(c.num_attention_heads, "num_attention_heads")?;
        let head_dim = if let Some(d) = c.head_dim {
            d
        } else if hidden % heads == 0 {
            hidden / heads
        } else {
            return Err(SpecError::Field {
                field: "head_dim",
                message: "missing and hidden_size is not divisible by heads".into(),
            });
        };
        Ok(Self {
            hidden,
            n_layers: req(c.num_hidden_layers, "num_hidden_layers")?,
            heads,
            kv_heads: c.num_key_value_heads.unwrap_or(heads),
            head_dim,
        })
    }

    fn gqa(&self, qkv_bias: bool, out_bias: bool, qk_norm: bool) -> Attention {
        Attention::Gqa {
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            qkv_bias,
            out_bias,
            qk_norm,
            sinks: false,
        }
    }
}

fn dense_ffn(c: &HfConfig, bias: bool) -> Result<Ffn, SpecError> {
    Ok(Ffn::Dense {
        intermediate: req(c.intermediate_size, "intermediate_size")?,
        bias,
    })
}

/// Llama, Mistral, Qwen2, Qwen3. Returns the groups and the default for tied embeddings.
fn dense_gqa(c: &HfConfig, mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let bias = c.attention_bias.unwrap_or(false);
    let attention = match mt {
        "qwen2" => k.gqa(true, false, false),
        "qwen3" => k.gqa(bias, bias, true),
        _ => k.gqa(bias, bias, false),
    };
    let ffn = dense_ffn(c, c.mlp_bias.unwrap_or(false))?;
    let layers = (0..k.n_layers).map(|_| (attention, ffn));
    Ok((
        group_layers(layers, LayerRole::Decoder, 0),
        mt == "qwen2" || mt == "qwen3",
    ))
}

/// Qwen3-MoE and Mixtral.
fn moe_gqa(c: &HfConfig, mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let mixtral = mt == "mixtral";
    let bias = c.attention_bias.unwrap_or(false);
    let attention = if mixtral {
        k.gqa(false, false, false)
    } else {
        k.gqa(bias, bias, true)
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
        shared_intermediate: c.shared_expert_intermediate_size.unwrap_or(0),
        router_bias: false,
        expert_bias: false,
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

/// gpt-oss: GQA with biases and per-head sinks; every layer MoE with biased experts and router.
fn gpt_oss(c: &HfConfig, _mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let attention = match k.gqa(true, true, false) {
        Attention::Gqa {
            heads,
            kv_heads,
            head_dim,
            qkv_bias,
            out_bias,
            qk_norm,
            ..
        } => Attention::Gqa {
            heads,
            kv_heads,
            head_dim,
            qkv_bias,
            out_bias,
            qk_norm,
            sinks: true,
        },
        mla @ Attention::Mla { .. } => mla,
    };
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
        expert_bias: true,
    };
    let layers = (0..k.n_layers).map(|_| (attention, moe));
    Ok((group_layers(layers, LayerRole::Decoder, 0), false))
}

/// DeepSeek-V2/V3: MLA attention, dense first layers, MoE with shared experts, MTP layers.
fn mla_moe(c: &HfConfig, mt: &str, k: &Common) -> Result<(Vec<LayerGroup>, bool), SpecError> {
    let attention = Attention::Mla {
        heads: k.heads,
        q_lora_rank: c.q_lora_rank,
        kv_lora_rank: req(c.kv_lora_rank, "kv_lora_rank")?,
        qk_nope_head_dim: req(c.qk_nope_head_dim, "qk_nope_head_dim")?,
        qk_rope_head_dim: req(c.qk_rope_head_dim, "qk_rope_head_dim")?,
        v_head_dim: req(c.v_head_dim, "v_head_dim")?,
        indexer: if mt == "deepseek_v32" {
            req(c.q_lora_rank, "q_lora_rank")?; // the indexer's queries come from it
            Some(Indexer {
                heads: req(c.index_n_heads, "index_n_heads")?,
                head_dim: req(c.index_head_dim, "index_head_dim")?,
                topk: req(c.index_topk, "index_topk")?,
            })
        } else {
            None
        },
    };
    let expert_intermediate = req(c.moe_intermediate_size, "moe_intermediate_size")?;
    let moe = Ffn::Moe {
        experts: req(c.n_routed_experts, "n_routed_experts")?,
        top_k: req(c.num_experts_per_tok, "num_experts_per_tok")?,
        expert_intermediate,
        shared_intermediate: c.n_shared_experts.unwrap_or(0) * expert_intermediate,
        router_bias: c.topk_method.as_deref() == Some("noaux_tc"),
        expert_bias: false,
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

impl ModelSpec {
    /// Build a spec from config JSON text.
    ///
    /// # Errors
    /// [`SpecError`] if the JSON is invalid, the `model_type` is unsupported, or a needed field
    /// is missing or zero.
    pub fn from_hf_config_str(name: &str, text: &str) -> Result<Self, SpecError> {
        if text.len() as u64 > MAX_CONFIG_BYTES {
            return Err(SpecError::Parse(format!(
                "config is larger than {MAX_CONFIG_BYTES} bytes"
            )));
        }
        let c: HfConfig =
            serde_json::from_str(text).map_err(|e| SpecError::Parse(e.to_string()))?;
        let model_type = c.model_type.clone().unwrap_or_default();
        let adapter: Adapter = match model_type.as_str() {
            "llama" | "mistral" | "qwen2" | "qwen3" => dense_gqa,
            "qwen3_moe" | "mixtral" => moe_gqa,
            "gpt_oss" => gpt_oss,
            "deepseek_v2" | "deepseek_v3" | "deepseek_v32" | "kimi_k2" => mla_moe,
            _ => return Err(SpecError::Unsupported(model_type)),
        };
        let common = Common::from_config(&c)?;
        let (hidden, vocab) = (common.hidden, req(c.vocab_size, "vocab_size")?);
        let (groups, tied_default) = adapter(&c, &model_type, &common)?;
        let groups = with_windows(groups, &windows(&c, &model_type, common.n_layers)?);

        Ok(ModelSpec {
            name: name.to_owned(),
            hidden,
            vocab,
            tied_embeddings: c.tie_word_embeddings.unwrap_or(tied_default),
            groups,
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
