//! Sharding descriptors (`engine-profiles.md` §4): how each tensor group of a model splits under
//! tensor parallelism, as the engine-profile rules see it. Each descriptor gives the primitive
//! (column, row, QKV, fused MoE, ...), the widths it shards (merged parts, input width), the head
//! counts and the module's quantization.
//!
//! A derived view computed from a [`ModelSpec`] and its [`CheckpointFacts`]. It is not stored in
//! the inventory, so byte counts and golden vectors can't change. Rules attach to these
//! primitives, not to models, so a new model built from known layer types needs no new rules.

use super::facts::{CheckpointFacts, Quant};
use super::{Attention, Ffn, LayerRole, ModelSpec};

/// How a tensor group splits under tensor parallelism.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Primitive {
    /// Output split by TP (`ColumnParallelLinear`; merged when it has several parts).
    Column,
    /// Input split by TP (`RowParallelLinear`).
    Row,
    /// Fused Q/K/V: query heads split, KV heads split or replicated.
    Qkv,
    /// Routed experts, fused: intermediate split by TP, or whole experts across EP ranks.
    FusedMoe,
    /// Gated DeltaNet linear attention: key and value heads split.
    Gdn,
    /// Kimi Delta Attention: heads split (vLLM and SGLang `num_heads % tp == 0`).
    Kda,
    /// Mamba-2: heads split; groups split unless there is one.
    Mamba,
    /// Vocabulary-parallel embedding or LM head.
    Vocab,
    /// Vision-tower attention.
    VisionAttn,
    /// Vision-tower MLP.
    VisionMlp,
    /// A full copy on every rank (routers, latent projections).
    Replicated,
}

/// Which part of the model a descriptor belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Role {
    /// A decoder layer, or the embedding and LM head.
    Decoder,
    /// A multi-token-prediction layer (built by engines only for speculative decoding).
    Mtp,
    /// The vision tower.
    Vision,
}

/// Which block of a layer a descriptor belongs to, for engines that shard attention and
/// feed-forward tensors over different groups (SGLang under attention data parallelism).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Block {
    /// Attention or the token mixer that replaces it (MLA, Gated DeltaNet, Mamba-2).
    Attention,
    /// The dense MLP, routed experts and shared experts.
    Ffn,
    /// The embedding, the LM head and the vision tower.
    Other,
}

impl Block {
    /// The block of a decoder module path as [`descriptors`] writes it
    /// (`model.layers.*.<block>.<tensor>`).
    fn of(module: &str) -> Self {
        match module
            .strip_prefix("model.layers.*.")
            .and_then(|m| m.split('.').next())
        {
            Some("self_attn" | "linear_attn" | "mixer") => Self::Attention,
            Some("mlp") => Self::Ffn,
            _ => Self::Other,
        }
    }
}

/// Head counts a primitive shards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Heads {
    /// Query heads (QKV, MLA); key heads (GDN); heads (Mamba-2, vision).
    pub q: u32,
    /// KV heads (QKV); value heads (GDN); groups (Mamba-2). 0 if none.
    pub kv: u32,
    /// Output groups of a grouped low-rank output projection (DeepSeek-V4 `o_groups`).
    pub groups: u32,
}

/// One tensor group's sharding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Descriptor {
    /// Index of the layer group in [`ModelSpec::groups`]; `None` for the embedding, the LM head
    /// and the vision tower.
    pub group: Option<usize>,
    /// Module path pattern, Hugging Face style, `*` for the layer index; used for per-module
    /// quantization.
    pub module: String,
    /// How it splits.
    pub primitive: Primitive,
    /// Output widths of each merged part (gate and up); one entry when unmerged.
    pub parts: Vec<u64>,
    /// Input width (row-parallel inputs; the FP8 `block_k` checks read it).
    pub in_dim: u64,
    /// Head counts, where the primitive shards heads.
    pub heads: Heads,
    /// Routed experts (fused MoE only).
    pub experts: u32,
    /// Quantization of this module.
    pub quant: Quant,
    /// Decoder, MTP or vision.
    pub role: Role,
    /// Attention, feed-forward or other.
    pub block: Block,
}

struct Builder<'a> {
    facts: &'a CheckpointFacts,
    out: Vec<Descriptor>,
}

impl Builder<'_> {
    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        group: Option<usize>,
        module: &str,
        primitive: Primitive,
        parts: &[u64],
        in_dim: u64,
        heads: Heads,
        experts: u32,
        role: Role,
    ) {
        self.out.push(Descriptor {
            group,
            module: module.to_owned(),
            primitive,
            parts: parts.to_vec(),
            in_dim,
            heads,
            experts,
            quant: self.facts.quant_for(module),
            role,
            block: Block::of(module),
        });
    }
}

/// The sharding descriptors of `spec`: per layer group, its attention then its feed-forward
/// tensors; then the embedding, the LM head (unless tied) and the vision tower (from `facts`).
/// O(groups).
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn descriptors(spec: &ModelSpec, facts: &CheckpointFacts) -> Vec<Descriptor> {
    use Primitive::{Column, FusedMoe, Gdn, Kda, Mamba, Qkv, Replicated, Row, Vocab};
    let h = u64::from(spec.hidden);
    let mut b = Builder {
        facts,
        out: Vec::new(),
    };
    let none = Heads::default();
    for (i, g) in spec.groups.iter().enumerate() {
        let role = match g.role {
            LayerRole::Decoder => Role::Decoder,
            LayerRole::Mtp => Role::Mtp,
        };
        let at = |m: &str| format!("model.layers.*.{m}");
        let gi = Some(i);
        match g.attention {
            Attention::Gqa {
                heads,
                kv_heads,
                head_dim,
                gate,
                ..
            } => {
                let d = u64::from(head_dim);
                let q = u64::from(heads) * d * if gate { 2 } else { 1 };
                let kv = u64::from(kv_heads) * d;
                let hd = Heads {
                    q: heads,
                    kv: kv_heads,
                    ..Heads::default()
                };
                b.push(
                    gi,
                    &at("self_attn.qkv_proj"),
                    Qkv,
                    &[q, kv, kv],
                    h,
                    hd,
                    0,
                    role,
                );
                let o = u64::from(heads) * d;
                b.push(gi, &at("self_attn.o_proj"), Row, &[h], o, none, 0, role);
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
                let n = u64::from(heads);
                let kvl = u64::from(kv_lora_rank);
                if let Some(ol) = out_lora {
                    let q_in = if let Some(r) = q_lora_rank {
                        let r = u64::from(r);
                        b.push(
                            gi,
                            &at("self_attn.wq_a"),
                            Replicated,
                            &[r],
                            h,
                            none,
                            0,
                            role,
                        );
                        r
                    } else {
                        h
                    };
                    let q = Heads {
                        q: heads,
                        ..Heads::default()
                    };
                    b.push(
                        gi,
                        &at("self_attn.wq_b"),
                        Column,
                        &[n * kvl],
                        q_in,
                        q,
                        0,
                        role,
                    );
                    b.push(
                        gi,
                        &at("self_attn.wkv"),
                        Replicated,
                        &[kvl],
                        h,
                        none,
                        0,
                        role,
                    );
                    let g = u64::from(ol.groups);
                    let r = u64::from(ol.rank);
                    let groups = Heads {
                        groups: ol.groups,
                        ..Heads::default()
                    };
                    b.push(
                        gi,
                        &at("self_attn.wo_a"),
                        Column,
                        &[g * r],
                        n * kvl / g,
                        groups,
                        0,
                        role,
                    );
                    b.push(gi, &at("self_attn.wo_b"), Row, &[h], g * r, none, 0, role);
                } else {
                    let qk = u64::from(qk_nope_head_dim + qk_rope_head_dim);
                    let hd = Heads {
                        q: heads,
                        kv: 0,
                        groups: 0,
                    };
                    let q_in = if let Some(r) = q_lora_rank {
                        let r = u64::from(r);
                        b.push(
                            gi,
                            &at("self_attn.q_a_proj"),
                            Replicated,
                            &[r],
                            h,
                            none,
                            0,
                            role,
                        );
                        r
                    } else {
                        h
                    };
                    b.push(
                        gi,
                        &at("self_attn.q_b_proj"),
                        Column,
                        &[n * qk],
                        q_in,
                        hd,
                        0,
                        role,
                    );
                    let latent = kvl + u64::from(qk_rope_head_dim);
                    b.push(
                        gi,
                        &at("self_attn.kv_a_proj_with_mqa"),
                        Replicated,
                        &[latent],
                        h,
                        none,
                        0,
                        role,
                    );
                    let kvb = n * u64::from(qk_nope_head_dim + v_head_dim);
                    b.push(
                        gi,
                        &at("self_attn.kv_b_proj"),
                        Column,
                        &[kvb],
                        kvl,
                        hd,
                        0,
                        role,
                    );
                    let o = n * u64::from(v_head_dim);
                    b.push(gi, &at("self_attn.o_proj"), Row, &[h], o, none, 0, role);
                }
            }
            Attention::GatedDeltaNet {
                key_heads,
                value_heads,
                key_head_dim,
                value_head_dim,
                ..
            } => {
                let k = u64::from(key_heads) * u64::from(key_head_dim);
                let v = u64::from(value_heads) * u64::from(value_head_dim);
                let hd = Heads {
                    q: key_heads,
                    kv: value_heads,
                    ..Heads::default()
                };
                b.push(
                    gi,
                    &at("linear_attn.in_proj_qkvz"),
                    Gdn,
                    &[k, k, v, v],
                    h,
                    hd,
                    0,
                    role,
                );
                b.push(gi, &at("linear_attn.out_proj"), Row, &[h], v, none, 0, role);
            }
            Attention::KimiDeltaNet {
                heads, head_dim, ..
            } => {
                let proj = u64::from(heads) * u64::from(head_dim);
                let d = u64::from(head_dim);
                let hd = Heads {
                    q: heads,
                    kv: heads,
                    groups: 0,
                };
                // q, k and v split by linear-attention heads (KDA reuses the GDN head rule:
                // num_heads must be divisible by the attention TP size).
                b.push(
                    gi,
                    &at("self_attn.qkv_proj"),
                    Kda,
                    &[proj, proj, proj],
                    h,
                    hd,
                    0,
                    role,
                );
                // The low-rank decay/output-gate down projections are replicated; their up
                // projections and beta split by heads.
                b.push(
                    gi,
                    &at("self_attn.f_a_proj"),
                    Replicated,
                    &[d],
                    h,
                    none,
                    0,
                    role,
                );
                b.push(
                    gi,
                    &at("self_attn.g_a_proj"),
                    Replicated,
                    &[d],
                    h,
                    none,
                    0,
                    role,
                );
                b.push(
                    gi,
                    &at("self_attn.f_b_proj"),
                    Column,
                    &[proj],
                    d,
                    none,
                    0,
                    role,
                );
                b.push(
                    gi,
                    &at("self_attn.g_b_proj"),
                    Column,
                    &[proj],
                    d,
                    none,
                    0,
                    role,
                );
                b.push(
                    gi,
                    &at("self_attn.b_proj"),
                    Column,
                    &[u64::from(heads)],
                    h,
                    none,
                    0,
                    role,
                );
                b.push(gi, &at("self_attn.o_proj"), Row, &[h], proj, none, 0, role);
            }
            Attention::Mamba2 {
                heads,
                head_dim,
                groups,
                state,
                ..
            } => {
                let inner = u64::from(heads) * u64::from(head_dim);
                let gn = u64::from(groups) * u64::from(state);
                let hd = Heads {
                    q: heads,
                    kv: groups,
                    ..Heads::default()
                };
                let parts = [inner, inner, gn, gn, u64::from(heads)];
                b.push(gi, &at("mixer.in_proj"), Mamba, &parts, h, hd, 0, role);
                b.push(gi, &at("mixer.out_proj"), Row, &[h], inner, none, 0, role);
            }
            Attention::None => {}
        }
        match g.ffn {
            Ffn::Dense {
                intermediate,
                gated,
                ..
            } => {
                let i = u64::from(intermediate);
                if gated {
                    b.push(
                        gi,
                        &at("mlp.gate_up_proj"),
                        Column,
                        &[i, i],
                        h,
                        none,
                        0,
                        role,
                    );
                } else {
                    b.push(gi, &at("mlp.up_proj"), Column, &[i], h, none, 0, role);
                }
                b.push(gi, &at("mlp.down_proj"), Row, &[h], i, none, 0, role);
            }
            Ffn::Moe {
                experts,
                expert_intermediate,
                shared_intermediate,
                ..
            } => {
                let i = u64::from(expert_intermediate);
                let e = u64::from(experts);
                b.push(gi, &at("mlp.gate"), Replicated, &[e], h, none, 0, role);
                b.push(
                    gi,
                    &at("mlp.experts"),
                    FusedMoe,
                    &[i, i],
                    h,
                    none,
                    experts,
                    role,
                );
                if shared_intermediate > 0 {
                    let s = u64::from(shared_intermediate);
                    let up = at("mlp.shared_experts.gate_up_proj");
                    b.push(gi, &up, Column, &[s, s], h, none, 0, role);
                    let down = at("mlp.shared_experts.down_proj");
                    b.push(gi, &down, Row, &[h], s, none, 0, role);
                }
            }
            Ffn::None => {}
        }
    }
    let v = u64::from(spec.vocab);
    let dec = Role::Decoder;
    let word = spec.word_width();
    b.push(None, "model.embed_tokens", Vocab, &[v], word, none, 0, dec);
    if let Some(e) = spec.learned_embeddings {
        b.push(
            None,
            "model.embed_positions",
            Replicated,
            &[u64::from(e.position_rows)],
            h,
            none,
            0,
            dec,
        );
        if word != h {
            b.push(
                None,
                "model.project_in",
                Replicated,
                &[h],
                word,
                none,
                0,
                dec,
            );
            b.push(
                None,
                "model.project_out",
                Replicated,
                &[word],
                h,
                none,
                0,
                dec,
            );
        }
    }
    if !spec.tied_embeddings {
        b.push(None, "lm_head", Vocab, &[v], word, none, 0, dec);
    }
    if let Some(vf) = facts.vision {
        let (vh, vi) = (u64::from(vf.hidden), u64::from(vf.intermediate));
        let heads = Heads {
            q: vf.heads,
            kv: vf.heads,
            ..Heads::default()
        };
        let attn = "vision_tower.*.self_attn";
        b.push(
            None,
            attn,
            Primitive::VisionAttn,
            &[vh, vh, vh],
            vh,
            heads,
            0,
            Role::Vision,
        );
        let mlp = "vision_tower.*.mlp";
        b.push(
            None,
            mlp,
            Primitive::VisionMlp,
            &[vi],
            vh,
            none,
            0,
            Role::Vision,
        );
    }
    b.out
}
