//! Per-layer tensor inventory with sharding rules (`cost-model.md` §14).
//!
//! Must match `python/lamport/reference/layers.py` exactly; the golden vectors check it.

use crate::model::{Attention, CompressedCache, Ffn, LayerRole, ModelSpec, TensorClass};

/// How a tensor splits across a tensor-parallel group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Shard {
    /// Split by query heads (`params / tp`).
    Heads,
    /// Split by KV heads; replicated once `tp` exceeds the KV-head count.
    KvHeads,
    /// Split by MLP intermediate (`params / tp`).
    Intermediate,
    /// A full copy on every device.
    Replicate,
    /// One routed expert: whole experts across EP ranks, or split by intermediate under TP.
    Expert,
}

/// A weight tensor (or group of identical ones) of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Tensor {
    /// Class, for placement.
    pub class: TensorClass,
    /// Parameters of one tensor.
    pub params: u64,
    /// Sharding rule.
    pub shard: Shard,
    /// Identical tensors (routed experts).
    pub count: u64,
}

/// MoE structure of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MoeShape {
    /// Routed experts.
    pub experts: u32,
    /// Experts per token.
    pub top_k: u32,
    /// Parameters of one routed expert.
    pub params_per_expert: u64,
    /// Logical intermediate width of one routed expert before TP sharding.
    pub intermediate: u32,
}

/// A dimension that tensor parallelism must split into whole units (heads or channels), with
/// what an engine refuses otherwise (vLLM `divide()` in its layer constructors).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TpUnit {
    /// What is split, for messages ("query heads").
    pub what: &'static str,
    /// Units in the model.
    pub count: u32,
    /// Copied once `tp` exceeds `count` (KV heads), so `tp` may also be a multiple of it.
    pub replicable: bool,
    /// Split only when routed experts are not expert-parallel (an expert's intermediate).
    pub without_ep: bool,
}

impl TpUnit {
    /// Whether a TP group of `tp` splits this dimension into whole units.
    #[must_use]
    pub fn admits(&self, tp: u32, expert_parallel: bool) -> bool {
        if self.count == 0 || tp <= 1 || (expert_parallel && self.without_ep) {
            return true;
        }
        self.count.is_multiple_of(tp) || (self.replicable && tp.is_multiple_of(self.count))
    }
}

/// The whole-unit dimensions of one layer group: attention heads by variant, then the
/// feed-forward intermediate sizes.
fn tp_units(a: &Attention, f: &Ffn, out: &mut Vec<TpUnit>) {
    let mut add = |what, count, replicable, without_ep| {
        out.push(TpUnit {
            what,
            count,
            replicable,
            without_ep,
        });
    };
    match *a {
        Attention::Gqa {
            heads, kv_heads, ..
        } => {
            add("query heads", heads, false, false);
            add("KV heads", kv_heads, true, false);
        }
        Attention::Mla {
            heads, out_lora, ..
        } => {
            add("query heads", heads, false, false);
            if let Some(ol) = out_lora {
                add("output groups", ol.groups, false, false);
            }
        }
        Attention::GatedDeltaNet {
            key_heads,
            value_heads,
            ..
        } => {
            add("linear-attention key heads", key_heads, false, false);
            add("linear-attention value heads", value_heads, false, false);
        }
        Attention::KimiDeltaNet { heads, .. } => {
            add("linear-attention key heads", heads, false, false);
            add("linear-attention value heads", heads, false, false);
        }
        Attention::Mamba2 { heads, groups, .. } => {
            // vLLM MambaMixer2: num_heads % tp == 0; n_groups % tp == 0 unless n_groups == 1
            // (then the single group is replicated per shard).
            add("Mamba-2 heads", heads, false, false);
            add("Mamba-2 groups", groups, groups == 1, false);
        }
        Attention::None => {}
    }
    match *f {
        Ffn::Dense { intermediate, .. } => add("MLP intermediate", intermediate, false, false),
        Ffn::Moe {
            expert_intermediate,
            shared_intermediate,
            ..
        } => {
            add("expert intermediate", expert_intermediate, false, true);
            add(
                "shared-expert intermediate",
                shared_intermediate,
                false,
                false,
            );
        }
        Ffn::None => {}
    }
}

/// One layer as the cost model sees it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Layer {
    /// Layer index.
    pub index: u32,
    /// Weight tensors.
    pub tensors: Vec<Tensor>,
    /// KV elements per token.
    pub kv_elements_per_token: u64,
    /// KV heads for TP sharding of the cache (0 = latent cache, replicated).
    pub kv_heads: u32,
    /// Attention FLOPs per query token per context token, decode form.
    pub attn_flops_decode: u64,
    /// Same, prefill form.
    pub attn_flops_prefill: u64,
    /// MoE shape, if any.
    pub moe: Option<MoeShape>,
    /// Sliding attention window, tokens (`None` = full attention).
    pub window: Option<u32>,
    /// Chunked attention, tokens (Llama 4); never set with `window` or `topk`.
    pub chunk: Option<u32>,
    /// Sparse attention: tokens each query attends to (DeepSeek Sparse Attention's top-k).
    pub topk: Option<u32>,
    /// KV elements per token read in full every step (the sparse-attention indexer's keys);
    /// included in `kv_elements_per_token`.
    pub index_kv: u64,
    /// Indexer scoring FLOPs per query token per cached token.
    pub index_flops: u64,
    /// DeepSeek-V4 compressed cache (CSA / HCA): one entry per `ratio` tokens, above the window.
    /// `None` = the layer's KV is kept per token (`kv_elements_per_token` elements each).
    pub compressed: Option<CompressedCache>,
    /// KV elements one compressed entry holds (`index_width + width`: indexer key + KV entry).
    pub compressed_entry: u64,
    /// Recurrent SSM state per request, elements (Gated DeltaNet); costed in the plan's state
    /// format, read and written every step whatever the context.
    pub ssm_state: u64,
    /// Short-convolution state per request, elements; costed in BF16 (engines' default).
    pub conv_state: u64,
    /// Recurrent FLOPs per token (state update and read-out, convolution).
    pub state_flops: u64,
    /// Activation stream dimensions for the optional prefill profile.
    pub prefill: super::PrefillShape,
    /// LoRA target dimensions of this layer, per unit of adapter rank.
    pub lora: LoraDims,
}

/// A layer's LoRA targets, as elements per unit of adapter rank (`A: r x in`, `B: out x r`),
/// by how they shard under tensor parallelism, as vLLM shards adapters: a column-parallel
/// target keeps `A` whole and splits `B`'s output rows, a row-parallel one splits `A`'s input
/// columns and keeps `B` whole, a replicated one keeps both.
///
/// Targets are the attention projections, plus the MLP in models without MoE layers (for MoE
/// models only attention, so both engines target the same modules; routed and shared experts
/// carry no adapter). Linear-attention (Gated DeltaNet) and MTP layers have none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct LoraDims {
    /// Never split.
    pub full: u64,
    /// Split by tensor parallelism.
    pub split: u64,
    /// Split by KV heads (k/v outputs; replicated beyond the KV-head count).
    pub kv: u64,
}

/// The module names [`lora_dims`] targets, in a fixed order.
fn lora_target_names(spec: &ModelSpec, mlp: bool) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    let mut add = |names: &[&'static str]| {
        for n in names {
            if !out.contains(n) {
                out.push(n);
            }
        }
    };
    for g in spec.groups.iter().filter(|g| g.role == LayerRole::Decoder) {
        match g.attention {
            Attention::Gqa { .. } => add(&["q_proj", "k_proj", "v_proj", "o_proj"]),
            Attention::Mla { q_lora_rank, .. } => {
                if q_lora_rank.is_some() {
                    add(&["q_a_proj", "q_b_proj"]);
                } else {
                    add(&["q_proj"]);
                }
                add(&["kv_a_proj_with_mqa", "kv_b_proj", "o_proj"]);
            }
            Attention::GatedDeltaNet { .. }
            | Attention::KimiDeltaNet { .. }
            | Attention::Mamba2 { .. }
            | Attention::None => {}
        }
        if mlp && let Ffn::Dense { gated, .. } = g.ffn {
            if gated {
                add(&["gate_proj", "up_proj", "down_proj"]);
            } else {
                add(&["up_proj", "down_proj"]);
            }
        }
    }
    out
}

/// LoRA dimensions of one layer (see [`LoraDims`]).
fn lora_dims(a: &Attention, ffn: &Ffn, h: u64, mlp: bool) -> LoraDims {
    let mut d = LoraDims::default();
    match *a {
        Attention::Gqa {
            heads,
            kv_heads,
            head_dim,
            gate,
            ..
        } => {
            let q = u64::from(heads) * u64::from(head_dim);
            // q, k, v read h whole; o writes h whole. q (doubled when gated) and o's input
            // split by heads; k and v outputs by KV heads.
            d.full += 4 * h;
            d.split += q * if gate { 2 } else { 1 } + q;
            d.kv += 2 * u64::from(kv_heads) * u64::from(head_dim);
        }
        Attention::Mla {
            heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
            out_lora,
            ..
        } => {
            let nh = u64::from(heads);
            let (kvl, rope) = (u64::from(kv_lora_rank), u64::from(qk_rope_head_dim));
            let qk = nh * (u64::from(qk_nope_head_dim) + rope);
            if let Some(ol) = out_lora {
                let hd = u64::from(qk_nope_head_dim) + rope;
                let ql = u64::from(q_lora_rank.unwrap_or(0));
                let g = u64::from(ol.groups);
                let r = u64::from(ol.rank);
                // q_a (rep), q_b (col), wkv (rep), wo_a (col), wo_b (row).
                d.full += 3 * h + 2 * ql + hd + nh * hd / g;
                d.split += qk + 2 * g * r;
                let _ = kvl;
            } else {
                // q_a replicated and q_b reading its rank whole, or one q_proj reading h whole;
                // either way the query heads' output splits.
                d.full += q_lora_rank.map_or(h, |r| h + 2 * u64::from(r));
                d.split += qk;
                d.full += h + kvl + rope; // kv_a_proj_with_mqa, replicated
                d.full += kvl; // kv_b reads the latent whole
                d.split += nh * (u64::from(qk_nope_head_dim) + u64::from(v_head_dim));
                d.split += nh * u64::from(v_head_dim); // o's input
                d.full += h; // o's output
            }
        }
        Attention::GatedDeltaNet { .. }
        | Attention::KimiDeltaNet { .. }
        | Attention::Mamba2 { .. } => return d,
        Attention::None => {}
    }
    if mlp
        && let Ffn::Dense {
            intermediate,
            gated,
            ..
        } = *ffn
    {
        // gate (if gated) and up read h, down writes h
        let mats = if gated { 3 } else { 2 };
        d.full += mats * h;
        d.split += mats * u64::from(intermediate);
    }
    d
}

impl Layer {
    /// Tokens this layer stores for a request at context `c`: window-capped; chunked layers hold
    /// the request's peak, one full chunk (`min(c, chunk)`), which SGLang's hybrid pool keeps and
    /// vLLM reaches every chunk before freeing the previous one.
    pub fn eff(&self, c: f64) -> f64 {
        let e = self
            .window
            .or(self.chunk)
            .map_or(c, |w| c.min(f64::from(w)));
        e + self.compressed_entries(c)
    }

    /// Compressed entries stored at context `c`: one per full `ratio` tokens from token 0
    /// (`Compressor` writes entry `start_pos // ratio` in the checkpoint's `inference/model.py`).
    #[allow(clippy::cast_precision_loss)]
    pub fn compressed_entries(&self, c: f64) -> f64 {
        self.compressed
            .map_or(0.0, |cr| (c.max(0.0) / f64::from(cr.ratio.max(1))).floor())
    }

    /// Compressed entries a query at context `c` attends to: the lightning indexer's top-`k`
    /// entries on CSA layers, every entry on HCA layers, none without a compressor.
    #[allow(clippy::cast_precision_loss)]
    pub fn compressed_read_entries(&self, c: f64) -> f64 {
        self.compressed.map_or(0.0, |_| {
            let stored = self.compressed_entries(c);
            match self.topk {
                Some(k) => stored.min(f64::from(k)),
                None => stored,
            }
        })
    }

    /// Cached entries of a request at context `c` whose main KV this layer reads and attends to:
    /// the window in full plus the compressed entries it attends to; without a compressor the
    /// window/top-k/chunk rule applies.
    pub fn eff_read(&self, c: f64) -> f64 {
        if let Some(k) = self.chunk {
            return c.rem_euclid(f64::from(k));
        }
        if self.compressed.is_some() {
            let w = self.window.map_or(c, |w| c.min(f64::from(w)));
            w + self.compressed_read_entries(c)
        } else {
            let e = self.eff(c);
            self.topk.map_or(e, |k| e.min(f64::from(k)))
        }
    }

    /// Indexer keys a query at context `c` scores, in entries of the layer's cache: one per cached
    /// token for DeepSeek-V3.2; for DeepSeek-V4's CSA layers, one compressed index entry per
    /// `ratio` tokens beyond the window; 0 where there is no indexer.
    #[allow(clippy::cast_precision_loss)]
    pub fn index_read_tokens(&self, c: f64) -> f64 {
        match self.compressed {
            Some(_) if self.topk.is_some() => self.compressed_entries(c),
            Some(_) => 0.0,
            None => c,
        }
    }

    /// KV elements one request stores in this layer at context `c`: main slots (window and
    /// compressed entries) at `main_kv` elements each, plus the indexer's compressed keys.
    #[allow(clippy::cast_precision_loss)]
    pub fn stored_kv_elements(&self, c: f64) -> f64 {
        if self.compressed.is_some() {
            self.eff(c) * self.main_kv() as f64 + self.compressed_entries(c) * self.index_kv as f64
        } else {
            self.eff(c) * self.kv_elements_per_token as f64
        }
    }

    /// Recurrent-state bytes one request holds in this layer, the SSM state at `ssm_bytes` per
    /// element and the convolution state in BF16.
    #[allow(clippy::cast_precision_loss)]
    pub fn state_bytes(&self, ssm_bytes: f64) -> f64 {
        self.ssm_state as f64 * ssm_bytes + self.conv_state as f64 * 2.0
    }

    /// Main-KV elements per token: everything except the indexer's keys.
    pub fn main_kv(&self) -> u64 {
        self.kv_elements_per_token - self.index_kv
    }

    /// Query-key pairs of a prefill chunk of `n` tokens after `c0` cached ones:
    /// `∫₀ⁿ min(c0 + x, cap) dx` with `cap` the window or top-k (`n·c0 + n²/2` without); for
    /// chunked attention `∫₀ⁿ ((c0 + x) mod chunk) dx`.
    pub fn prefill_pairs(&self, n: f64, c0: f64) -> f64 {
        if let Some(k) = self.chunk {
            // F(t) = ∫₀ᵗ (y mod k) dy = ⌊t/k⌋·k²/2 + (t mod k)²/2.
            let k = f64::from(k);
            let f = |t: f64| (t / k).floor() * k * k / 2.0 + (t % k).powi(2) / 2.0;
            return f(c0 + n) - f(c0);
        }
        if let Some(cr) = self.compressed {
            let w = f64::from(self.window.unwrap_or(0));
            let int_min = |t: f64| {
                if t <= w {
                    t * t / 2.0
                } else {
                    w * w / 2.0 + (t - w) * w
                }
            };
            let r = f64::from(cr.ratio.max(1));
            let int_floor = |t: f64| {
                if t <= 0.0 {
                    return 0.0;
                }
                let m = (t / r).floor();
                r * m * (m - 1.0) / 2.0 + m * (t - m * r)
            };
            let int_comp = |t: f64| match self.topk {
                Some(k) => {
                    let cap = f64::from(k) * r;
                    if t <= cap {
                        int_floor(t)
                    } else {
                        int_floor(cap) + f64::from(k) * (t - cap)
                    }
                }
                None => int_floor(t),
            };
            return (int_min(c0 + n) - int_min(c0)) + (int_comp(c0 + n) - int_comp(c0));
        }
        let cap = match (self.window, self.topk) {
            (Some(w), Some(k)) => Some(f64::from(w.min(k))),
            (w, k) => w.or(k).map(f64::from),
        };
        let Some(w) = cap else {
            return n * c0 + n * n / 2.0;
        };
        if c0 + n <= w {
            return n * c0 + n * n / 2.0;
        }
        if c0 >= w {
            return n * w;
        }
        let a = w - c0;
        a * c0 + a * a / 2.0 + (n - a) * w
    }

    /// Fraction of a non-expert tensor one device of a TP group holds.
    pub fn shard_factor(&self, t: &Tensor, tp: u32) -> f64 {
        match t.shard {
            Shard::Heads | Shard::Intermediate => 1.0 / f64::from(tp),
            Shard::KvHeads => f64::from(self.kv_heads.div_ceil(tp)) / f64::from(self.kv_heads),
            Shard::Replicate | Shard::Expert => 1.0,
        }
    }

    /// Fraction of the layer's KV one device holds (latent caches replicate across TP).
    pub fn kv_share(&self, tp: u32) -> f64 {
        if self.kv_heads == 0 {
            1.0
        } else {
            f64::from(self.kv_heads.div_ceil(tp)) / f64::from(self.kv_heads)
        }
    }

    /// The layer has attention work: projections, a KV cache or recurrent state.
    pub fn has_attention(&self) -> bool {
        self.kv_elements_per_token > 0
            || self.ssm_state > 0
            || self
                .tensors
                .iter()
                .any(|t| matches!(t.class, TensorClass::AttnQkv | TensorClass::AttnOut))
    }

    /// The layer has feed-forward work: a dense MLP or experts.
    pub fn has_ffn(&self) -> bool {
        self.moe.is_some()
            || self.tensors.iter().any(|t| {
                matches!(
                    t.class,
                    TensorClass::Mlp | TensorClass::Expert | TensorClass::SharedExpert
                )
            })
    }

    /// One half of the layer for attention-FFN disaggregation ([`Part`]). LoRA targets are
    /// dropped from both halves.
    #[must_use]
    pub fn part(&self, part: Part) -> Layer {
        let keep = |c: TensorClass| {
            let ffn = matches!(
                c,
                TensorClass::Mlp
                    | TensorClass::Expert
                    | TensorClass::SharedExpert
                    | TensorClass::Router
                    | TensorClass::HashTable
            );
            ffn == (part == Part::Ffn)
        };
        let tensors = self
            .tensors
            .iter()
            .copied()
            .filter(|t| keep(t.class))
            .collect();
        match part {
            // Whole-model parts: `Inventory::part` handles them without splitting layers.
            Part::Text => self.clone(),
            Part::Encoder | Part::Attention => Layer {
                tensors,
                prefill: super::PrefillShape {
                    norm_streams: self.prefill.norm_streams,
                    ..super::PrefillShape::default()
                },
                moe: None,
                lora: LoraDims::default(),
                ..self.clone()
            },
            Part::Ffn => Layer {
                tensors,
                prefill: super::PrefillShape {
                    norm_streams: 0,
                    ..self.prefill
                },
                kv_elements_per_token: 0,
                attn_flops_decode: 0,
                attn_flops_prefill: 0,
                window: None,
                chunk: None,
                topk: None,
                index_kv: 0,
                index_flops: 0,
                compressed: None,
                compressed_entry: 0,
                ssm_state: 0,
                conv_state: 0,
                state_flops: 0,
                lora: LoraDims::default(),
                ..self.clone()
            },
        }
    }
}

/// One half of every layer, for attention-FFN disaggregation: separate instances run the
/// attention (projections, norms, KV cache, recurrent state, and the embedding and LM head)
/// and the feed-forward network (dense MLP, shared and routed experts, router).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// Attention, norms, KV and the embedding and LM head.
    Attention,
    /// Dense MLP, experts and router; no KV, no head.
    Ffn,
    /// The vision encoder and projector alone (decision 0018, step 4): no decoder layers, no
    /// embedding or head.
    Encoder,
    /// Everything but the vision encoder: the language model.
    Text,
}

/// A model as the cost model sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Inventory {
    /// Hidden size.
    pub hidden: u64,
    /// Vocabulary size.
    pub vocab: u64,
    /// Elements in the input token vector before any projection.
    pub word_width: u64,
    /// Elements per LM-head row (including any output bias).
    pub head_width: u64,
    /// Normalization passes outside decoder blocks, excluding bias vectors.
    pub outer_norms: u32,
    /// Tied embeddings.
    pub tied: bool,
    /// Decoder layers in order.
    pub layers: Vec<Layer>,
    /// MTP layers.
    pub mtp_layers: Vec<Layer>,
    /// Vision encoder and projector (vision-language models).
    pub vision: Option<crate::model::VisionEncoder>,
    /// Module names LoRA targets (Hugging Face / engine names; see [`LoraDims`]).
    pub lora_targets: Vec<&'static str>,
    /// Holds the embedding (and vision encoder): false for a pipeline stage after the first
    /// ([`Inventory::stage`]).
    pub holds_embedding: bool,
    /// Holds the LM head (and MTP layers): false for a pipeline stage before the last.
    pub holds_head: bool,
    /// Whole-unit dimensions over every layer group (decoder and MTP), sorted, without
    /// duplicates: a split is legal only if its TP admits all of them (`search::candidates`).
    pub tp_units: Vec<TpUnit>,
    /// The config's `model_type` (engines apply a few rules per architecture, e.g. gpt-oss).
    pub model_type: String,
    /// A separate draft model for speculative decoding (`cost-model.md` §5), run on the last
    /// pipeline stage at the same TP and DP; without it the drafter is the MTP layers.
    pub draft: Option<std::sync::Arc<Inventory>>,
}

#[allow(clippy::too_many_lines)]
fn attention_tensors(a: &Attention, h: u64, out: &mut Vec<Tensor>) -> (u64, u32, u64, u64) {
    let t = |class, params, shard| Tensor {
        class,
        params,
        shard,
        count: 1,
    };
    match *a {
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
                // One logit per head: a vector, costed with norms.
                out.push(t(TensorClass::Norm, q, Shard::Replicate));
            }
            let qb = if qkv_bias { q * d } else { 0 };
            let kvb = if qkv_bias { 2 * kv * d } else { 0 };
            let gq = if gate { 2 * q } else { q };
            out.push(t(TensorClass::AttnQkv, h * gq * d + qb, Shard::Heads));
            out.push(t(
                TensorClass::AttnQkv,
                h * 2 * kv * d + kvb,
                Shard::KvHeads,
            ));
            out.push(t(TensorClass::AttnOut, q * d * h, Shard::Heads));
            if out_bias {
                out.push(t(TensorClass::AttnOut, h, Shard::Replicate));
            }
            if qk_norm {
                out.push(t(TensorClass::Norm, 2 * d, Shard::Replicate));
            }
            if qk_norm_full {
                out.push(t(TensorClass::Norm, q * d, Shard::Heads));
                out.push(t(TensorClass::Norm, kv * d, Shard::KvHeads));
            }
            (2 * kv * d, kv_heads, 4 * q * d, 4 * q * d)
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
            let nh = u64::from(heads);
            if let Some(ix) = indexer {
                // Replicated across TP, like the latent projections (assumed: engines' indexer
                // sharding not yet read from source).
                let (mm, norm) = ix.params(h, u64::from(q_lora_rank.unwrap_or(0)));
                out.push(t(TensorClass::AttnQkv, mm, Shard::Replicate));
                out.push(t(TensorClass::Norm, norm, Shard::Replicate));
            }
            let (nope, rope, v) = (
                u64::from(qk_nope_head_dim),
                u64::from(qk_rope_head_dim),
                u64::from(v_head_dim),
            );
            let kvl = u64::from(kv_lora_rank);
            if let Some(comp) = compressor {
                // The compressor's projections run on every token, replicated like the latent
                // projections (assumed: not read from an engine's source).
                let (mm, norm) = crate::model::Compressor::params(h, kvl, comp.ratio, comp.overlap);
                out.push(t(TensorClass::AttnQkv, mm, Shard::Replicate));
                out.push(t(TensorClass::Norm, norm, Shard::Replicate));
            }
            if let Some(r) = q_lora_rank {
                let r = u64::from(r);
                out.push(t(TensorClass::AttnQkv, h * r, Shard::Replicate));
                out.push(t(TensorClass::Norm, r, Shard::Replicate));
                let q_proj = if out_lora.is_some() { kvl } else { nope + rope };
                out.push(t(TensorClass::AttnQkv, r * nh * q_proj, Shard::Heads));
            } else {
                let q_proj = if out_lora.is_some() { kvl } else { nope + rope };
                out.push(t(TensorClass::AttnQkv, h * nh * q_proj, Shard::Heads));
            }
            let kv_per_token = if let Some(ol) = out_lora {
                // DeepSeek-V4: one head_dim-wide key/value produced from hidden, with kv_norm
                // over it and one attention sink per head; output head-major, per group a
                // column-parallel wo_a (heads/groups × head_dim → o_lora_rank) then a row-parallel
                // wo_b (groups × o_lora_rank → hidden).
                let g = u64::from(ol.groups);
                let r = u64::from(ol.rank);
                out.push(t(TensorClass::AttnQkv, h * kvl, Shard::Replicate));
                out.push(t(TensorClass::Norm, kvl, Shard::Replicate));
                out.push(t(TensorClass::Norm, nh, Shard::Replicate));
                out.push(t(TensorClass::AttnOut, nh * v * r, Shard::Heads));
                out.push(t(TensorClass::AttnOut, g * r * h, Shard::Heads));
                kvl
            } else {
                out.push(t(TensorClass::AttnQkv, h * (kvl + rope), Shard::Replicate));
                out.push(t(TensorClass::Norm, kvl, Shard::Replicate));
                out.push(t(TensorClass::AttnQkv, kvl * nh * (nope + v), Shard::Heads));
                out.push(t(TensorClass::AttnOut, nh * v * h, Shard::Heads));
                kvl + rope
            };
            (
                kv_per_token + indexer.map_or(0, |x| u64::from(x.head_dim)),
                0,
                2 * nh * (2 * kvl + rope),
                2 * nh * (nope + rope + v),
            )
        }
        Attention::GatedDeltaNet { .. } => gdn_tensors(a, h, out),
        Attention::KimiDeltaNet { .. } => kda_tensors(a, h, out),
        Attention::Mamba2 { .. } => mamba2_tensors(a, h, out),
        Attention::None => (0, 0, 0, 0),
    }
}

/// Kimi Delta Attention weights, sharded as vLLM and SGLang shard them: q/k/v, the f/g up
/// projections and beta split by heads; the low-rank f_a/g_a down projections are replicated;
/// the three short convolutions, A_log and dt_bias split by heads, and the gated output norm
/// over one head is replicated. No KV; the recurrent state shards by heads.
fn kda_tensors(a: &Attention, h: u64, out: &mut Vec<Tensor>) -> (u64, u32, u64, u64) {
    let Attention::KimiDeltaNet {
        heads,
        head_dim,
        conv_kernel,
    } = *a
    else {
        return (0, 0, 0, 0);
    };
    let t = |class, params, shard| Tensor {
        class,
        params,
        shard,
        count: 1,
    };
    let (nh, d) = (u64::from(heads), u64::from(head_dim));
    let proj = nh * d;
    out.push(t(TensorClass::AttnQkv, h * 3 * proj, Shard::Heads));
    out.push(t(TensorClass::AttnQkv, 2 * h * d, Shard::Replicate));
    out.push(t(TensorClass::AttnQkv, 2 * d * proj, Shard::Heads));
    out.push(t(TensorClass::AttnQkv, h * nh, Shard::Heads));
    out.push(t(
        TensorClass::Norm,
        3 * proj * u64::from(conv_kernel) + nh + proj,
        Shard::Heads,
    ));
    out.push(t(TensorClass::Norm, d, Shard::Replicate));
    out.push(t(TensorClass::AttnOut, proj * h, Shard::Heads));
    (0, heads, 0, 0)
}

/// Gated DeltaNet weights. Everything per head splits across TP (vLLM shards the projections,
/// convolution and per-head vectors by heads); the gated norm over one head is replicated. No KV;
/// the state shards by value heads like a KV cache by KV heads.
fn gdn_tensors(a: &Attention, h: u64, out: &mut Vec<Tensor>) -> (u64, u32, u64, u64) {
    let Attention::GatedDeltaNet {
        key_heads,
        value_heads,
        key_head_dim,
        value_head_dim,
        conv_kernel,
    } = *a
    else {
        return (0, 0, 0, 0);
    };
    let t = |class, params, shard| Tensor {
        class,
        params,
        shard,
        count: 1,
    };
    let (kh, vh) = (u64::from(key_heads), u64::from(value_heads));
    let (kd, vd) = (u64::from(key_head_dim), u64::from(value_head_dim));
    out.push(t(
        TensorClass::AttnQkv,
        h * (2 * kh * kd + 2 * vh * vd) + h * 2 * vh,
        Shard::Heads,
    ));
    out.push(t(
        TensorClass::Norm,
        a.conv_channels() * u64::from(conv_kernel) + 2 * vh,
        Shard::Heads,
    ));
    out.push(t(TensorClass::Norm, vd, Shard::Replicate));
    out.push(t(TensorClass::AttnOut, vh * vd * h, Shard::Heads));
    (0, value_heads, 0, 0)
}

/// Mamba-2 weights, sharded as Gated DeltaNet: the projections, convolution and per-head
/// vectors split by heads across TP (vLLM's `MambaMixer2` shards heads and groups); the gated
/// norm over the inner width also splits by heads (vLLM normalises per group shard). B and C
/// (projection and convolution) split by groups, and are replicated on every shard when there
/// is a single group. No KV; the state shards by heads like a KV cache by KV heads.
fn mamba2_tensors(a: &Attention, h: u64, out: &mut Vec<Tensor>) -> (u64, u32, u64, u64) {
    let Attention::Mamba2 {
        heads,
        head_dim,
        groups,
        state,
        conv_kernel,
        conv_bias,
    } = *a
    else {
        return (0, 0, 0, 0);
    };
    let t = |class, params, shard| Tensor {
        class,
        params,
        shard,
        count: 1,
    };
    let nh = u64::from(heads);
    let inner = nh * u64::from(head_dim);
    let gn = u64::from(groups) * u64::from(state);
    // z, x and dt split by heads; B and C split by groups, or are replicated on every shard
    // when there is a single group (vLLM's `MambaMixer2` replicates the lone group).
    let bc = if groups == 1 {
        Shard::Replicate
    } else {
        Shard::Heads
    };
    let k = u64::from(conv_kernel) + u64::from(conv_bias);
    debug_assert_eq!(a.conv_channels(), inner + 2 * gn);
    out.push(t(TensorClass::AttnQkv, h * (2 * inner + nh), Shard::Heads));
    out.push(t(TensorClass::AttnQkv, h * 2 * gn, bc));
    out.push(t(
        TensorClass::Norm,
        inner * k + 3 * nh + inner,
        Shard::Heads,
    ));
    out.push(t(TensorClass::Norm, 2 * gn * k, bc));
    out.push(t(TensorClass::AttnOut, inner * h, Shard::Heads));
    (0, heads, 0, 0)
}

fn ffn_tensors(f: &Ffn, h: u64, out: &mut Vec<Tensor>) -> Option<MoeShape> {
    match *f {
        Ffn::None => None,
        Ffn::Dense {
            intermediate,
            bias,
            gated,
        } => {
            let i = u64::from(intermediate);
            let mats = if gated { 3 } else { 2 };
            let params = mats * h * i + if bias { (mats - 1) * i + h } else { 0 };
            out.push(Tensor {
                class: TensorClass::Mlp,
                params,
                shard: Shard::Intermediate,
                count: 1,
            });
            None
        }
        Ffn::Moe {
            experts,
            top_k,
            expert_intermediate,
            shared_intermediate,
            router_bias,
            expert_bias,
            shared_gate,
            scaled_router,
            gated,
            hash_table,
        } => {
            let e = u64::from(experts);
            let i = u64::from(expert_intermediate);
            // gate (if gated) and up read h, down writes h
            let mats = if gated { 3 } else { 2 };
            let per = mats * h * i + if expert_bias { (mats - 1) * i + h } else { 0 };
            out.push(Tensor {
                class: TensorClass::Expert,
                params: per,
                shard: Shard::Expert,
                count: e,
            });
            out.push(Tensor {
                class: TensorClass::Router,
                params: h * e,
                shard: Shard::Replicate,
                count: 1,
            });
            if router_bias {
                // A vector, not a matmul: costed with norms.
                out.push(Tensor {
                    class: TensorClass::Norm,
                    params: e,
                    shard: Shard::Replicate,
                    count: 1,
                });
            }
            if shared_gate {
                out.push(Tensor {
                    class: TensorClass::Router,
                    params: h,
                    shard: Shard::Replicate,
                    count: 1,
                });
            }
            if let Some(table) = hash_table {
                out.push(Tensor {
                    class: TensorClass::HashTable,
                    params: u64::from(table),
                    shard: Shard::Replicate,
                    count: 1,
                });
            }
            if scaled_router {
                // Gemma 4's router input and per-expert scales and branch norms: vectors.
                out.push(Tensor {
                    class: TensorClass::Norm,
                    params: 4 * h + e,
                    shard: Shard::Replicate,
                    count: 1,
                });
            }
            if shared_intermediate > 0 {
                out.push(Tensor {
                    class: TensorClass::SharedExpert,
                    params: mats * h * u64::from(shared_intermediate),
                    shard: Shard::Intermediate,
                    count: 1,
                });
            }
            Some(MoeShape {
                experts,
                top_k,
                params_per_expert: per,
                intermediate: expert_intermediate,
            })
        }
    }
}

impl Inventory {
    /// The model's attention half or feed-forward half ([`Part`]), for costing one side of
    /// attention-FFN disaggregation with the unchanged cost model. The FFN half has no
    /// embedding or LM head (vocabulary 0) and no vision encoder.
    #[must_use]
    pub fn part(&self, part: Part) -> Inventory {
        match part {
            Part::Encoder => {
                return Inventory {
                    vocab: 0,
                    tied: false,
                    layers: Vec::new(),
                    mtp_layers: Vec::new(),
                    draft: None,
                    lora_targets: Vec::new(),
                    outer_norms: 0,
                    holds_embedding: true,
                    holds_head: false,
                    ..self.clone()
                };
            }
            Part::Text => {
                return Inventory {
                    vision: None,
                    ..self.clone()
                };
            }
            Part::Attention | Part::Ffn => {}
        }
        let ffn = part == Part::Ffn;
        Inventory {
            vocab: if ffn { 0 } else { self.vocab },
            outer_norms: if ffn { 0 } else { self.outer_norms },
            tied: self.tied && !ffn,
            layers: self.layers.iter().map(|l| l.part(part)).collect(),
            mtp_layers: self.mtp_layers.iter().map(|l| l.part(part)).collect(),
            vision: if ffn { None } else { self.vision },
            draft: if ffn { None } else { self.draft.clone() },
            ..self.clone()
        }
    }

    /// One pipeline stage's slice: layers `range`, the embedding (and vision encoder) when it
    /// is the first stage, the LM head (and MTP layers) when it is the last. Placed as a
    /// one-stage model, it costs exactly that stage: stages share no capacity and no rows.
    ///
    /// # Panics
    /// If `range` is outside the layers.
    #[must_use]
    pub fn stage(&self, range: std::ops::Range<usize>, first: bool, last: bool) -> Inventory {
        Inventory {
            layers: self.layers[range].to_vec(),
            mtp_layers: if last {
                self.mtp_layers.clone()
            } else {
                Vec::new()
            },
            vision: if first { self.vision } else { None },
            draft: if last { self.draft.clone() } else { None },
            holds_embedding: self.holds_embedding && first,
            holds_head: self.holds_head && last,
            ..self.clone()
        }
    }

    /// Build the inventory from a model spec. O(layers).
    #[allow(clippy::too_many_lines)]
    pub fn from_spec(spec: &ModelSpec) -> Self {
        let h = u64::from(spec.hidden);
        let mut layers = Vec::new();
        let mut mtp_layers = Vec::new();
        let mlp_lora = !spec.groups.iter().any(|g| matches!(g.ffn, Ffn::Moe { .. }));
        let mut units = Vec::new();
        for g in &spec.groups {
            tp_units(&g.attention, &g.ffn, &mut units);
        }
        units.retain(|u| u.count > 0);
        units.sort_unstable();
        units.dedup();
        for g in &spec.groups {
            for index in g.start..g.end {
                let mut tensors = Vec::new();
                let (kv, kv_heads, dec, pre) = attention_tensors(&g.attention, h, &mut tensors);
                let ix = match g.attention {
                    Attention::Mla { indexer, .. } => indexer,
                    Attention::Gqa { .. }
                    | Attention::GatedDeltaNet { .. }
                    | Attention::KimiDeltaNet { .. }
                    | Attention::Mamba2 { .. }
                    | Attention::None => None,
                };
                let (ssm_state, conv_state) = g.attention.state_elements();
                let moe = ffn_tensors(&g.ffn, h, &mut tensors);
                let norm = |params| Tensor {
                    class: TensorClass::Norm,
                    params,
                    shard: Shard::Replicate,
                    count: 1,
                };
                tensors.push(norm(g.norms() * h));
                if g.role == LayerRole::Mtp {
                    tensors.push(norm(g.mtp_norms() * h));
                    tensors.push(Tensor {
                        class: TensorClass::MtpProj,
                        params: 2 * h * h,
                        shard: Shard::Replicate,
                        count: 1,
                    });
                }
                let lora = if g.role == LayerRole::Decoder {
                    lora_dims(&g.attention, &g.ffn, h, mlp_lora)
                } else {
                    LoraDims::default()
                };
                let layer = Layer {
                    index,
                    prefill: super::PrefillShape::from_group(g),
                    lora,
                    tensors,
                    kv_elements_per_token: kv,
                    kv_heads,
                    attn_flops_decode: dec,
                    attn_flops_prefill: pre,
                    moe,
                    window: g.window,
                    chunk: g.chunk,
                    topk: ix.map(|x| x.topk),
                    index_kv: ix.map_or(0, |x| u64::from(x.head_dim)),
                    index_flops: ix.map_or(0, |x| x.flops_per_context_token()),
                    compressed: g.compressed,
                    compressed_entry: g
                        .compressed
                        .map_or(0, |c| u64::from(c.width) + u64::from(c.index_width)),
                    ssm_state,
                    conv_state,
                    state_flops: g.attention.state_flops_per_token(),
                };
                match g.role {
                    LayerRole::Decoder => layers.push(layer),
                    LayerRole::Mtp => mtp_layers.push(layer),
                }
            }
        }
        // Only the original first block lacks a residual. This travels with the block
        // through pipeline slicing, including both placement and search.
        if let Some(first) = layers.first_mut() {
            first.prefill.norm_streams = first.prefill.norm_streams.saturating_sub(2);
        }
        // Keep OPT's position lookup on the first stage. vLLM replicates both
        // bias-free projections under TP. Attaching them to the adjacent blocks
        // lets the same capacity and compute accounting follow pipeline slices.
        if let Some(e) = spec.learned_embeddings
            && let Some((first, rest)) = layers.split_first_mut()
        {
            first.tensors.push(Tensor {
                class: TensorClass::PositionEmbedding,
                params: u64::from(e.position_rows) * h,
                shard: Shard::Replicate,
                count: 1,
            });
            let params = spec.embedding_proj();
            if params != 0 {
                let proj = Tensor {
                    class: TensorClass::EmbeddingProj,
                    params,
                    shard: Shard::Replicate,
                    count: 1,
                };
                first.tensors.push(proj);
                rest.last_mut().unwrap_or(first).tensors.push(proj);
            }
        }
        let affine = spec.groups.first().is_some_and(|g| g.norm_bias);
        Self {
            hidden: h,
            vocab: u64::from(spec.vocab),
            word_width: spec.word_width(),
            head_width: spec.head_width(),
            outer_norms: spec
                .outer_norm_vectors
                .map_or(1, |n| n / (1 + u32::from(affine))),
            tied: spec.tied_embeddings,
            layers,
            mtp_layers,
            vision: spec.vision,
            lora_targets: lora_target_names(spec, mlp_lora),
            holds_embedding: true,
            holds_head: true,
            tp_units: units,
            model_type: spec.source.model_type.clone(),
            draft: None,
        }
    }

    /// This model with `draft` as its speculative-decoding draft model.
    #[must_use]
    pub fn with_draft(mut self, draft: Inventory) -> Self {
        self.draft = Some(std::sync::Arc::new(draft));
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mamba2(groups: u32) -> Vec<Tensor> {
        let a = Attention::Mamba2 {
            heads: 16,
            head_dim: 8,
            groups,
            state: 4,
            conv_kernel: 4,
            conv_bias: true,
        };
        let mut out = Vec::new();
        mamba2_tensors(&a, 64, &mut out);
        out
    }

    /// With one group vLLM replicates B and C on every TP shard; with several it splits them.
    #[test]
    fn mamba2_bc_replicates_with_one_group() {
        let (h, nh, inner, state, k) = (64u64, 16u64, 128u64, 4u64, 5u64);
        for groups in [1u32, 8] {
            let gn = u64::from(groups) * state;
            let bc = if groups == 1 {
                Shard::Replicate
            } else {
                Shard::Heads
            };
            let got: Vec<_> = mamba2(groups)
                .iter()
                .map(|t| (t.class, t.params, t.shard))
                .collect();
            let want = vec![
                (TensorClass::AttnQkv, h * (2 * inner + nh), Shard::Heads),
                (TensorClass::AttnQkv, h * 2 * gn, bc),
                (TensorClass::Norm, inner * k + 3 * nh + inner, Shard::Heads),
                (TensorClass::Norm, 2 * gn * k, bc),
                (TensorClass::AttnOut, inner * h, Shard::Heads),
            ];
            assert_eq!(got, want, "groups={groups}");
        }
    }
}
