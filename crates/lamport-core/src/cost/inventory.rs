//! Per-layer tensor inventory with sharding rules (`cost-model.md` §14).
//!
//! Must match `python/lamport/reference/layers.py` exactly; the golden vectors check it.

use crate::model::{Attention, Ffn, LayerRole, ModelSpec, TensorClass};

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
}

impl Layer {
    /// Tokens this layer stores and attends to for a request at context `c`.
    pub fn eff(&self, c: f64) -> f64 {
        self.window.map_or(c, |w| c.min(f64::from(w)))
    }

    /// Query-key pairs of a prefill chunk of `n` tokens after `c0` cached ones:
    /// `∫₀ⁿ min(c0 + x, w) dx` (`n·c0 + n²/2` without a window).
    pub fn prefill_pairs(&self, n: f64, c0: f64) -> f64 {
        match self.window.map(f64::from) {
            None => n * c0 + n * n / 2.0,
            Some(w) if c0 + n <= w => n * c0 + n * n / 2.0,
            Some(w) if c0 >= w => n * w,
            Some(w) => {
                let a = w - c0;
                a * c0 + a * a / 2.0 + (n - a) * w
            }
        }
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
}

/// A model as the cost model sees it.
#[derive(Clone, Debug, PartialEq)]
pub struct Inventory {
    /// Hidden size.
    pub hidden: u64,
    /// Vocabulary size.
    pub vocab: u64,
    /// Tied embeddings.
    pub tied: bool,
    /// Decoder layers in order.
    pub layers: Vec<Layer>,
    /// MTP layers.
    pub mtp_layers: Vec<Layer>,
}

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
            sinks,
        } => {
            let (q, kv, d) = (u64::from(heads), u64::from(kv_heads), u64::from(head_dim));
            if sinks {
                // One logit per head: a vector, costed with norms.
                out.push(t(TensorClass::Norm, q, Shard::Replicate));
            }
            let qb = if qkv_bias { q * d } else { 0 };
            let kvb = if qkv_bias { 2 * kv * d } else { 0 };
            out.push(t(TensorClass::AttnQkv, h * q * d + qb, Shard::Heads));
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
            (2 * kv * d, kv_heads, 4 * q * d, 4 * q * d)
        }
        Attention::Mla {
            heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
        } => {
            let nh = u64::from(heads);
            let (nope, rope, v) = (
                u64::from(qk_nope_head_dim),
                u64::from(qk_rope_head_dim),
                u64::from(v_head_dim),
            );
            let kvl = u64::from(kv_lora_rank);
            if let Some(r) = q_lora_rank {
                let r = u64::from(r);
                out.push(t(TensorClass::AttnQkv, h * r, Shard::Replicate));
                out.push(t(TensorClass::Norm, r, Shard::Replicate));
                out.push(t(
                    TensorClass::AttnQkv,
                    r * nh * (nope + rope),
                    Shard::Heads,
                ));
            } else {
                out.push(t(
                    TensorClass::AttnQkv,
                    h * nh * (nope + rope),
                    Shard::Heads,
                ));
            }
            out.push(t(TensorClass::AttnQkv, h * (kvl + rope), Shard::Replicate));
            out.push(t(TensorClass::Norm, kvl, Shard::Replicate));
            out.push(t(TensorClass::AttnQkv, kvl * nh * (nope + v), Shard::Heads));
            out.push(t(TensorClass::AttnOut, nh * v * h, Shard::Heads));
            (
                kvl + rope,
                0,
                2 * nh * (2 * kvl + rope),
                2 * nh * (nope + rope + v),
            )
        }
    }
}

fn ffn_tensors(f: &Ffn, h: u64, out: &mut Vec<Tensor>) -> Option<MoeShape> {
    match *f {
        Ffn::Dense { intermediate, bias } => {
            let i = u64::from(intermediate);
            let params = 3 * h * i + if bias { 2 * i + h } else { 0 };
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
        } => {
            let e = u64::from(experts);
            let i = u64::from(expert_intermediate);
            let per = 3 * h * i + if expert_bias { 2 * i + h } else { 0 };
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
            if shared_intermediate > 0 {
                out.push(Tensor {
                    class: TensorClass::SharedExpert,
                    params: 3 * h * u64::from(shared_intermediate),
                    shard: Shard::Intermediate,
                    count: 1,
                });
            }
            Some(MoeShape {
                experts,
                top_k,
                params_per_expert: per,
            })
        }
    }
}

impl Inventory {
    /// Build the inventory from a model spec. O(layers).
    pub fn from_spec(spec: &ModelSpec) -> Self {
        let h = u64::from(spec.hidden);
        let mut layers = Vec::new();
        let mut mtp_layers = Vec::new();
        for g in &spec.groups {
            for index in g.start..g.end {
                let mut tensors = Vec::new();
                let (kv, kv_heads, dec, pre) = attention_tensors(&g.attention, h, &mut tensors);
                let moe = ffn_tensors(&g.ffn, h, &mut tensors);
                let norm = |params| Tensor {
                    class: TensorClass::Norm,
                    params,
                    shard: Shard::Replicate,
                    count: 1,
                };
                tensors.push(norm(2 * h));
                if g.role == LayerRole::Mtp {
                    tensors.push(norm(3 * h));
                    tensors.push(Tensor {
                        class: TensorClass::MtpProj,
                        params: 2 * h * h,
                        shard: Shard::Replicate,
                        count: 1,
                    });
                }
                let layer = Layer {
                    index,
                    tensors,
                    kv_elements_per_token: kv,
                    kv_heads,
                    attn_flops_decode: dec,
                    attn_flops_prefill: pre,
                    moe,
                    window: g.window,
                };
                match g.role {
                    LayerRole::Decoder => layers.push(layer),
                    LayerRole::Mtp => mtp_layers.push(layer),
                }
            }
        }
        Self {
            hidden: h,
            vocab: u64::from(spec.vocab),
            tied: spec.tied_embeddings,
            layers,
            mtp_layers,
        }
    }
}
