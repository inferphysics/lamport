//! The decode step (`cost-model.md` §2–§6, §14). A line-by-line port of the reference
//! `CostModel`; see `tests/golden.rs`.
//!
//! Complexity per step: O(distinct layers × (tensors + tiers + experts·G)) where G = 4097 is the
//! expected-maximum grid, plus O(layers × tiers) for capacity. Identical layers with identical
//! placement are costed once.

use std::collections::{BTreeMap, HashMap};

use crate::machine::{CostKind, Machine, NumFormat};
use crate::model::TensorClass;

use super::experts;
use super::inventory::{Inventory, Layer, MoeShape, Shard};
use super::stats::{expected_max_normal, touched_probability};
use super::{Calib, CostError, Fractions, LayerCost, MachineView, Plan, State, StepResult};

pub(super) fn class_name(c: TensorClass) -> &'static str {
    match c {
        TensorClass::Embedding => "embedding",
        TensorClass::LmHead => "lm_head",
        TensorClass::AttnQkv => "attn_qkv",
        TensorClass::AttnOut => "attn_out",
        TensorClass::Mlp => "mlp",
        TensorClass::Expert => "expert",
        TensorClass::SharedExpert => "shared_expert",
        TensorClass::Router => "router",
        TensorClass::Norm => "norm",
        TensorClass::MtpProj => "mtp_proj",
    }
}

fn fmt_bytes(f: NumFormat) -> f64 {
    f.bits() / 8.0
}

/// Small insertion-ordered map (the reference relies on dict insertion order for labels).
#[derive(Default)]
struct Ordered(Vec<(String, f64)>);

impl Ordered {
    fn add(&mut self, k: &str, v: f64) {
        if let Some(e) = self.0.iter_mut().find(|(key, _)| key == k) {
            e.1 += v;
        } else {
            self.0.push((k.to_owned(), v));
        }
    }
}

/// Load of the busiest DP rank in one step.
struct RankLoad {
    contexts: Vec<f64>,
    tokens: f64,
    ep_tokens: f64,
}

/// The cost model for one (model, machine) pair.
#[derive(Debug)]
pub struct CostModel<'a> {
    /// The first tier alone (default placement).
    first_only: Fractions,
    /// The model.
    pub model: &'a Inventory,
    /// The machine.
    pub mv: MachineView<'a>,
    /// Calibration.
    pub calib: Calib,
}

impl<'a> CostModel<'a> {
    /// Build a cost model.
    pub fn new(model: &'a Inventory, machine: &'a Machine, calib: Calib) -> Self {
        let mv = MachineView::new(machine);
        let first_only = [(mv.first_tier().to_owned(), 1.0)].into_iter().collect();
        Self {
            first_only,
            model,
            mv,
            calib,
        }
    }

    /// Tier fractions for a class: the layer override, else the class placement, else the
    /// default, else the first tier. Borrowed, not cloned: plans are validated once per step.
    pub(crate) fn fractions<'p>(
        &'p self,
        plan: &'p Plan,
        class: &str,
        layer: Option<u32>,
    ) -> &'p Fractions {
        let from_layer = match layer {
            Some(l) if !plan.layer_placement.is_empty() => plan
                .layer_placement
                .get(&l.to_string())
                .and_then(|lp| lp.get(class)),
            _ => None,
        };
        from_layer
            .or_else(|| plan.placement.get(class))
            .or(plan.default_placement.as_ref())
            .unwrap_or(&self.first_only)
    }

    /// Check every placement map once: fractions sum to 1 and name known tiers.
    fn validate_plan(&self, plan: &Plan) -> Result<(), CostError> {
        if let Some(l) = plan.lora
            && (l.adapters == 0 || l.rank == 0)
        {
            return Err(CostError::Plan(
                "lora adapters and rank must be >= 1".into(),
            ));
        }
        let check = |what: &str, f: &Fractions| -> Result<(), CostError> {
            let total: f64 = f.values().sum();
            if (total - 1.0).abs() > 1e-9 {
                return Err(CostError::Plan(format!(
                    "placement of {what:?} sums to {total}, not 1"
                )));
            }
            for t in f.keys() {
                self.mv.tier(t)?;
            }
            Ok(())
        };
        for (c, f) in &plan.placement {
            check(c, f)?;
        }
        if let Some(f) = &plan.default_placement {
            check("default", f)?;
        }
        for lp in plan.layer_placement.values() {
            for (c, f) in lp {
                check(c, f)?;
            }
        }
        for t in plan.expert_tiers.iter().flatten() {
            self.mv.tier(t)?;
        }
        Ok(())
    }

    /// All three routed matrices, before the existing TP share. Round the local
    /// intermediate, never the global width alone. Preserve the logical biases.
    #[allow(clippy::cast_precision_loss)]
    fn expert_elements(&self, moe: MoeShape, plan: &Plan) -> f64 {
        let logical = moe.params_per_expert as f64;
        let Some(a) = plan.expert_alignment else {
            return logical;
        };
        let h = self.model.hidden;
        let i = u64::from(moe.intermediate);
        let a = u64::from(a.get());
        let block = if plan.expert_parallel {
            a
        } else {
            a * u64::from(plan.tp.max(1))
        };
        let hp = h.div_ceil(a) * a;
        let ip = i.div_ceil(block) * block;
        logical + 3.0 * (hp as f64 * ip as f64 - h as f64 * i as f64)
    }

    fn ep_size(plan: &Plan) -> u32 {
        if plan.expert_parallel {
            plan.tp * plan.dp
        } else {
            1
        }
    }

    /// `(expert, share)` per EP device: contiguous blocks, or balanced with the plan's
    /// redundant replicas ([`experts::balanced`]).
    fn expert_devices(
        moe: MoeShape,
        plan: &Plan,
        p: &[f64],
    ) -> Result<experts::DeviceExperts, CostError> {
        let ep = Self::ep_size(plan) as usize;
        if plan.redundant_experts == 0 {
            return Ok(experts::contiguous(moe.experts as usize, ep));
        }
        if !plan.expert_parallel || ep < 2 {
            return Err(CostError::Plan(
                "redundant_experts needs expert parallelism over >= 2 devices".into(),
            ));
        }
        if plan.expert_tiers.is_some() {
            return Err(CostError::Plan(
                "redundant_experts can't be combined with expert_tiers".into(),
            ));
        }
        experts::balanced(p, ep, plan.redundant_experts as usize)
    }

    /// Routed-expert copies on the fullest EP device.
    fn expert_slots(moe: MoeShape, plan: &Plan) -> u32 {
        (moe.experts + plan.redundant_experts).div_ceil(Self::ep_size(plan))
    }

    fn popularity(layer: &Layer, state: &State) -> Result<Vec<f64>, CostError> {
        let moe = layer
            .moe
            .as_ref()
            .ok_or_else(|| CostError::State("not a MoE layer".into()))?;
        let (e, k) = (moe.experts as usize, f64::from(moe.top_k));
        match &state.expert_popularity {
            None => {
                #[allow(clippy::cast_precision_loss)]
                let p = k / e as f64;
                Ok(vec![p; e])
            }
            Some(p) => {
                if p.len() != e {
                    return Err(CostError::State(format!(
                        "expert_popularity must have {e} entries"
                    )));
                }
                if (p.iter().sum::<f64>() - k).abs() > 1e-6 * k {
                    return Err(CostError::State(format!(
                        "expert_popularity must sum to top_k = {k}"
                    )));
                }
                Ok(p.clone())
            }
        }
    }

    fn rank_contexts(state: &State, plan: &Plan) -> Vec<Vec<f64>> {
        let mut c = state.contexts.clone();
        c.sort_by(|a, b| b.total_cmp(a));
        let dp = plan.dp as usize;
        (0..dp)
            .map(|r| c.iter().skip(r).step_by(dp).copied().collect())
            .collect()
    }

    /// KV and recurrent-state bytes one layer keeps on one device of the busiest DP rank, per
    /// in-flight group (its requests' windowed KV, one recurrent state each, and the prefill in
    /// progress), charged to a tier whose copy `s` devices of the TP group share
    /// (`MachineView::pool_sharers`; `s = 1` for a device's own tier): each distinct KV head once
    /// (§14).
    fn pooled_kv_bytes(
        layer: &Layer,
        ranks: &[Vec<f64>],
        state: &State,
        plan: &Plan,
        s: u32,
    ) -> f64 {
        Self::rank_kv_bytes(layer, ranks, state, plan) * layer.kv_stored_share(plan.tp, s)
    }

    /// KV and recurrent-state bytes of the busiest DP rank's requests in one layer, all heads.
    #[allow(clippy::cast_precision_loss)]
    fn rank_kv_bytes(layer: &Layer, ranks: &[Vec<f64>], state: &State, plan: &Plan) -> f64 {
        let kv_tok = layer.kv_elements_per_token as f64 * fmt_bytes(plan.kv_format);
        let st = layer.state_bytes(fmt_bytes(plan.states_format()));
        let mut busiest = ranks
            .iter()
            .map(|r| r.iter().map(|&c| layer.eff(c)).sum::<f64>() * kv_tok + r.len() as f64 * st)
            .fold(f64::NEG_INFINITY, f64::max);
        if let Some(reserve) = &state.kv_reserve {
            // The rank's requests are a random draw, not the batch's quantiles: hold the
            // quantile of their stored tokens (this layer's window or chunk applied).
            let n = ranks.iter().map(Vec::len).max().unwrap_or(0) as f64;
            let q = if layer.window.is_none() && layer.chunk.is_none() {
                reserve.context_sum_quantile(n)
            } else {
                reserve.sum_quantile(n, |c| layer.eff(c))
            };
            busiest = busiest.max(q * kv_tok + n * st);
        }
        let prefill = if state.prefill_tokens > 0 { st } else { 0.0 }
            + layer.eff((state.prefill_context + state.prefill_tokens) as f64) * kv_tok;
        busiest + prefill
    }

    /// KV and recurrent-state bytes one layer reads in a step on one device, for requests at
    /// contexts `ctx` plus (if `prefill`) the prefill chunk's cached context: the attended main
    /// KV, the indexer keys of every token, and each request's state read and written back.
    #[allow(clippy::cast_precision_loss)]
    fn kv_read_bytes(layer: &Layer, ctx: &[f64], prefill: bool, state: &State, plan: &Plan) -> f64 {
        let pre = if prefill {
            state.prefill_context as f64
        } else {
            0.0
        };
        let main = ctx.iter().map(|&c| layer.eff_read(c)).sum::<f64>() + layer.eff_read(pre);
        let index = ctx.iter().sum::<f64>() + pre;
        let requests = ctx.len() as f64 + if prefill { 1.0 } else { 0.0 };
        ((main * layer.main_kv() as f64 + index * layer.index_kv as f64)
            * fmt_bytes(plan.kv_format)
            + 2.0 * requests * layer.state_bytes(fmt_bytes(plan.states_format())))
            * layer.kv_share(plan.tp)
    }

    fn tokens(state: &State, plan: &Plan) -> (Vec<f64>, f64) {
        let per = 1 + u64::from(state.spec_k);
        let toks: Vec<f64> = Self::rank_contexts(state, plan)
            .iter()
            .enumerate()
            .map(|(i, r)| {
                #[allow(clippy::cast_precision_loss)]
                let v =
                    (r.len() as u64 * per + if i == 0 { state.prefill_tokens } else { 0 }) as f64;
                v
            })
            .collect();
        let sum = toks.iter().sum();
        (toks, sum)
    }

    // Exact ties pick the first rank, as the reference's max() does.
    #[allow(clippy::float_cmp)]
    fn slow_rank(state: &State, plan: &Plan) -> RankLoad {
        let ranks = Self::rank_contexts(state, plan);
        let (toks, ep_tokens) = Self::tokens(state, plan);
        let mut best = 0;
        for r in 1..ranks.len() {
            let a = (toks[r], ranks[r].iter().sum::<f64>());
            let b = (toks[best], ranks[best].iter().sum::<f64>());
            if a.0 > b.0 || (a.0 == b.0 && a.1 > b.1) {
                best = r;
            }
        }
        RankLoad {
            contexts: ranks[best].clone(),
            tokens: toks[best],
            ep_tokens,
        }
    }

    fn dense_bytes(&self, layer: &Layer, plan: &Plan) -> Ordered {
        let wb = fmt_bytes(plan.weight_format);
        let mut out = Ordered::default();
        for t in &layer.tensors {
            if t.shard == Shard::Expert {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let b = (t.params * t.count) as f64 * layer.shard_factor(t, plan.tp) * wb;
            for (tier, f) in self.fractions(plan, class_name(t.class), Some(layer.index)) {
                out.add(tier, b * f);
            }
        }
        out
    }

    fn dense_and_kv_reads(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        ctx: &[f64],
        prefill: bool,
    ) -> Ordered {
        let first = self.mv.first_tier();
        let bound = self.mv.weights_bound();
        let mut reads = Ordered::default();
        for (tier, b) in self.dense_bytes(layer, plan).0 {
            if !(bound && tier == first) {
                reads.add(&tier, b);
            }
        }
        let kv = Self::kv_read_bytes(layer, ctx, prefill, state, plan);
        for (tier, f) in self.fractions(plan, "kv", Some(layer.index)) {
            reads.add(tier, kv * f);
        }
        #[allow(clippy::cast_precision_loss)]
        let requests = ctx.len() as f64 + if prefill { 1.0 } else { 0.0 };
        let lora = Self::lora_read_bytes(layer, plan, requests);
        if lora > 0.0 {
            for (tier, f) in self.fractions(plan, "attn_qkv", Some(layer.index)) {
                if !(bound && tier == first) {
                    reads.add(tier, lora * f);
                }
            }
        }
        reads
    }

    /// LoRA elements of one adapter slot in `layer` on one device (§2, C1; `LoraDims`).
    #[allow(clippy::cast_precision_loss)]
    pub fn lora_elements(layer: &Layer, plan: &Plan) -> f64 {
        let Some(l) = plan.lora else {
            return 0.0;
        };
        let d = layer.lora;
        f64::from(l.rank)
            * (d.full as f64
                + d.split as f64 / f64::from(plan.tp)
                + d.kv as f64 * layer.kv_share(plan.tp))
    }

    /// Bytes of `layer`'s preallocated LoRA slots on one device (BF16).
    pub fn lora_stored_bytes(layer: &Layer, plan: &Plan) -> f64 {
        Self::lora_pooled_bytes(layer, plan, 1)
    }

    /// The same, charged to one device of a pooled tier shared by `s` TP peers: unsplit and
    /// KV-head parts once per copy (§14).
    #[allow(clippy::cast_precision_loss)]
    pub fn lora_pooled_bytes(layer: &Layer, plan: &Plan, s: u32) -> f64 {
        let Some(l) = plan.lora else {
            return 0.0;
        };
        let d = layer.lora;
        let elems = f64::from(l.rank)
            * (d.full as f64 / f64::from(s)
                + d.split as f64 / f64::from(plan.tp)
                + d.kv as f64 * layer.kv_stored_share(plan.tp, s));
        f64::from(l.adapters) * elems * 2.0
    }

    /// LoRA bytes one step reads in `layer`: the slots of the adapters in use, at most one per
    /// request of the rank's batch (each distinct adapter's matrices are read once per step).
    fn lora_read_bytes(layer: &Layer, plan: &Plan, requests: f64) -> f64 {
        plan.lora.map_or(0.0, |l| {
            f64::from(l.adapters).min(requests) * Self::lora_elements(layer, plan) * 2.0
        })
    }

    /// Adds expected expert reads of the slowest EP device; returns `(t_cold, uses_cold)`.
    fn expert_reads(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        ep_tokens: f64,
        reads: &mut Ordered,
    ) -> Result<(f64, bool), CostError> {
        let moe = layer.moe.expect("caller checked");
        let p = Self::popularity(layer, state)?;
        let ep = Self::ep_size(plan);
        #[allow(clippy::cast_precision_loss)]
        let mut per_expert = self.expert_elements(moe, plan) * fmt_bytes(plan.experts_format());
        if ep == 1 {
            per_expert /= f64::from(plan.tp);
        }
        let pt: Vec<f64> = p
            .iter()
            .map(|&x| touched_probability(x, ep_tokens, self.calib.rho))
            .collect();
        let groups = Self::expert_devices(moe, plan, &p)?;
        let first = self.mv.first_tier();
        let bound = self.mv.weights_bound();
        let rho = self.calib.rho;
        let slowest = |mask: &dyn Fn(usize) -> bool| {
            let (mu, var) =
                experts::device_moments(&groups, &p, ep_tokens, rho, per_expert, Some(mask));
            expected_max_normal(&mu, &var)
        };
        let Some(tier_of) = &plan.expert_tiers else {
            let emax = slowest(&|_| true);
            for (tier, f) in self.fractions(plan, "expert", Some(layer.index)) {
                if !(bound && tier == first) {
                    reads.add(tier, emax * f);
                }
            }
            return Ok((0.0, false));
        };
        if tier_of.len() != moe.experts as usize {
            return Err(CostError::Plan(
                "expert_tiers must name a tier for every routed expert".into(),
            ));
        }
        let mut tiers: Vec<&String> = tier_of.iter().collect();
        tiers.sort();
        tiers.dedup();
        let (mut t_cold, mut cold) = (0.0, false);
        for tier in tiers {
            let emax = slowest(&|e| &tier_of[e] == tier);
            if tier == first {
                if !bound {
                    reads.add(tier, emax);
                }
                continue;
            }
            cold = true;
            let t = self.mv.tier(tier)?;
            let lat = self.mv.path_latency_s(&t.path);
            let none: f64 = (0..pt.len())
                .filter(|&e| &tier_of[e] == tier)
                .map(|e| 1.0 - pt[e])
                .product();
            t_cold += (1.0 - none) * lat + emax / self.mv.tier_bw(t);
        }
        Ok((t_cold, cold))
    }

    fn read_time(&self, plan: &Plan, reads: &Ordered) -> Result<(f64, String), CostError> {
        let mut path_time = Ordered::default();
        let mut path_bytes = Ordered::default();
        for (tier, nbytes) in &reads.0 {
            let t = self.mv.tier(tier)?;
            path_time.add(&t.path, nbytes / self.mv.tier_bw(t));
            path_bytes.add(&t.path, *nbytes);
        }
        let (mut best, mut label) = (0.0, "none".to_owned());
        let mut node_bytes = Ordered::default();
        for ((path, secs), (_, pb)) in path_time.0.iter().zip(&path_bytes.0) {
            let lat = self.mv.path_latency_s(path);
            if secs + lat > best {
                best = secs + lat;
                label = format!("read:{path}");
            }
            for node in &self.mv.path(path).via {
                node_bytes.add(node, *pb);
            }
        }
        for (node, nbytes) in &node_bytes.0 {
            let n = self.mv.node(node);
            let secs = nbytes * self.mv.node_sharers(n, plan.devices()) / n.bytes_per_s.get();
            if secs > best {
                best = secs;
                label = format!("node:{node}");
            }
        }
        Ok((best, label))
    }

    fn compute_format(&self, plan: &Plan) -> NumFormat {
        plan.compute_format.unwrap_or_else(|| {
            let peaks = &self.mv.m.device.compute.peak_flops_per_s;
            if peaks.contains_key(&plan.weight_format) {
                plan.weight_format
            } else {
                let base = plan.weight_format.unscaled();
                if peaks.contains_key(&base) {
                    base
                } else {
                    NumFormat::Bf16
                }
            }
        })
    }

    fn busiest_load(layer: &Layer, plan: &Plan, state: &State) -> Result<f64, CostError> {
        let moe = layer.moe.expect("caller checked");
        let p = Self::popularity(layer, state)?;
        Ok(experts::busiest(&Self::expert_devices(moe, plan, &p)?, &p))
    }

    #[allow(clippy::cast_precision_loss)]
    fn compute_time(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        load: &RankLoad,
    ) -> Result<f64, CostError> {
        let peak = self.mv.peak(self.compute_format(plan));
        let eff = self.mv.m.device.compute.efficiency;
        let mm: f64 = layer
            .tensors
            .iter()
            .filter(|t| t.shard != Shard::Expert && t.class != TensorClass::Norm)
            .map(|t| t.params as f64 * layer.shard_factor(t, plan.tp))
            .sum();
        let mut expert_flops = 0.0;
        if let Some(moe) = layer.moe {
            if Self::ep_size(plan) > 1 {
                let busiest = Self::busiest_load(layer, plan, state)?;
                expert_flops = 2.0 * load.ep_tokens * busiest * self.expert_elements(moe, plan);
            } else {
                expert_flops =
                    2.0 * load.tokens * f64::from(moe.top_k) * self.expert_elements(moe, plan)
                        / f64::from(plan.tp);
            }
        }
        let per = f64::from(1 + state.spec_k);
        let n_decode = load.contexts.len() as f64 * per;
        let prefill = if load.tokens > n_decode {
            state.prefill_tokens
        } else {
            0
        };
        let mut attn = (load
            .contexts
            .iter()
            .map(|&c| layer.eff_read(c))
            .sum::<f64>()
            * layer.attn_flops_decode as f64
            + load.contexts.iter().sum::<f64>() * layer.index_flops as f64)
            * per;
        if prefill > 0 {
            let (n, c0) = (prefill as f64, state.prefill_context as f64);
            attn += layer.prefill_pairs(n, c0) * layer.attn_flops_prefill as f64
                + (n * c0 + n * n / 2.0) * layer.index_flops as f64;
        }
        attn += (n_decode + prefill as f64) * layer.state_flops as f64;
        attn /= f64::from(plan.tp);
        // LoRA: shrink and expand, 2 FLOPs per element per token.
        let gemm = 2.0 * load.tokens * (mm + Self::lora_elements(layer, plan)) + expert_flops;
        let dec = n_decode / load.tokens.max(1.0);
        // Attention multiplies activations (Q) with K/V rather than low-bit weights: run it at
        // the activation format's peak when the device lists it (never faster than GEMM peak).
        let peaks = &self.mv.m.device.compute.peak_flops_per_s;
        let attn_peak = peaks
            .get(&plan.act_format)
            .or_else(|| peaks.get(&plan.act_format.unscaled()))
            .map_or(peak, |v| v.get())
            .min(peak);
        Ok(gemm * dec / (peak * eff.decode)
            + gemm * (1.0 - dec) / (peak * eff.prefill)
            + attn / (attn_peak * eff.attention))
    }

    fn sync_time(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        load: &RankLoad,
    ) -> Result<f64, CostError> {
        #[allow(clippy::cast_precision_loss)]
        let h = self.model.hidden as f64;
        let ab = fmt_bytes(plan.act_format);
        let ep_moe = layer.moe.is_some() && plan.expert_parallel;
        let mut total = 0.0;
        if plan.tp > 1 {
            // One all-reduce after attention and one after a TP-sharded FFN (none with expert
            // parallelism, whose all-to-all is below); a half layer (attention-FFN
            // disaggregation) has only its own.
            let n = f64::from(u8::from(layer.has_attention()))
                + f64::from(u8::from(layer.has_ffn() && !ep_moe));
            let nbytes = load.tokens * h * ab;
            // Across a link_per_unit level the all-reduce runs in two levels (§6): inside each
            // unit of g devices, then across the k units over each unit's one link.
            total += n * if let Some(u) = self.mv.unit_split(plan.tp)? {
                let (a_in, b_in) = self.mv.level_for(u.g)?;
                allreduce(nbytes, u.g, a_in, b_in) + allreduce(nbytes, u.k, u.alpha, u.beta)
            } else {
                let (alpha, beta) = self.mv.level_for(plan.tp)?;
                allreduce(nbytes, plan.tp, alpha, beta)
            };
        }
        if ep_moe {
            let ep = Self::ep_size(plan);
            let busiest = Self::busiest_load(layer, plan, state)?;
            // Across a link_per_unit level the g devices of a unit send their traffic to other
            // units over its one link, while traffic inside the unit runs over the inner links at
            // the same time.
            total += 2.0
                * if let Some(u) = self.mv.unit_split(ep)? {
                    let per_peer = load.ep_tokens * busiest * h * ab / f64::from(ep);
                    let (a_in, b_in) = self.mv.level_for(u.g)?;
                    let inside = a_in + per_peer * f64::from(u.g - 1) / b_in;
                    let across = u.alpha + f64::from(u.g) * per_peer * f64::from(ep - u.g) / u.beta;
                    inside.max(across)
                } else {
                    let (alpha, beta) = self.mv.level_for(ep)?;
                    let recv =
                        load.ep_tokens * busiest * h * ab * f64::from(ep - 1) / f64::from(ep);
                    alpha + recv / beta
                };
        }
        Ok(total)
    }

    fn layer_cost(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        hal: bool,
    ) -> Result<(LayerCost, bool), CostError> {
        let load = Self::slow_rank(state, plan);
        #[allow(clippy::cast_precision_loss)]
        let prefill = load.tokens > load.contexts.len() as f64 * f64::from(1 + state.spec_k);
        let mut reads = self.dense_and_kv_reads(layer, plan, state, &load.contexts, prefill);
        let (mut t_cold, mut cold) = (0.0, false);
        if layer.moe.is_some() {
            (t_cold, cold) = self.expert_reads(layer, plan, state, load.ep_tokens, &mut reads)?;
        }
        let (t_read, mut bottleneck) = self.read_time(plan, &reads)?;
        let t_comp = self.compute_time(layer, plan, state, &load)?;
        if t_comp > t_read {
            bottleneck = "compute".into();
        }
        let t_sync = self.sync_time(layer, plan, state, &load)?;
        let overhead = if self.mv.m.cost_kind == CostKind::Dataflow {
            0.0
        } else {
            self.calib.overhead_layer_s
        };
        let t_layer = t_read.max(t_comp) + overhead + t_cold + t_sync;
        if t_cold > t_read.max(t_comp) {
            bottleneck = "cold_expert".into();
        }
        Ok((
            LayerCost {
                index: layer.index,
                t_read,
                t_comp,
                t_sync,
                t_cold,
                t_layer,
                bottleneck,
            },
            cold && !hal,
        ))
    }

    /// TP peers storing into one copy of `tier` (1 unless the tier is pooled, §14).
    pub(crate) fn tier_sharers(&self, tier: &str, plan: &Plan) -> u32 {
        self.mv
            .tier(tier)
            .map_or(1, |t| self.mv.pool_sharers(t, plan.tp))
    }

    /// True if any tier is pooled (`Tier::pool`).
    pub(crate) fn any_pooled(&self) -> bool {
        self.mv.m.device.tiers.iter().any(|t| t.pool.is_some())
    }

    /// Weight bytes of one layer charged to one device's capacity, per tier (first EP device
    /// for experts). In a pooled tier, bytes the TP peers sharing it would each copy are
    /// charged once over them (§14).
    fn layer_weight_bytes(&self, layer: &Layer, plan: &Plan, used: &mut HashMap<String, f64>) {
        let wb = fmt_bytes(plan.weight_format);
        if plan.lora.is_some() {
            for (tier, f) in self.fractions(plan, "attn_qkv", Some(layer.index)) {
                let lora = Self::lora_pooled_bytes(layer, plan, self.tier_sharers(tier, plan));
                *used.get_mut(tier.as_str()).expect("validated tier") += lora * f;
            }
        }
        for t in &layer.tensors {
            if t.shard != Shard::Expert {
                for (tier, f) in self.fractions(plan, class_name(t.class), Some(layer.index)) {
                    let s = self.tier_sharers(tier, plan);
                    #[allow(clippy::cast_precision_loss)]
                    let b = (t.params * t.count) as f64 * layer.stored_factor(t, plan.tp, s) * wb;
                    *used.get_mut(tier.as_str()).expect("validated tier") += b * f;
                }
                continue;
            }
            let moe = layer.moe.expect("expert tensor in a MoE layer");
            let ep = Self::ep_size(plan);
            #[allow(clippy::cast_precision_loss)]
            let per = self.expert_elements(moe, plan)
                * fmt_bytes(plan.experts_format())
                * if ep > 1 {
                    1.0
                } else {
                    1.0 / f64::from(plan.tp)
                };
            match &plan.expert_tiers {
                None => {
                    let n = f64::from(Self::expert_slots(moe, plan));
                    for (tier, f) in self.fractions(plan, "expert", Some(layer.index)) {
                        *used.get_mut(tier.as_str()).expect("validated tier") += n * per * f;
                    }
                }
                Some(tiers) => {
                    let local =
                        experts::contiguous(moe.experts as usize, ep as usize).swap_remove(0);
                    for (e, _) in local {
                        *used.get_mut(tiers[e].as_str()).expect("validated tier") += per;
                    }
                }
            }
        }
    }

    /// Weight bytes one device holds per tier, for each pipeline stage (heads included on the
    /// first and last stage, as in the capacity check). Used to size engine weight offload.
    /// O(layers × tensors).
    ///
    /// # Errors
    /// If the plan is invalid for this model or machine.
    ///
    /// # Panics
    /// Never: tiers are validated first.
    pub fn stage_weight_bytes(&self, plan: &Plan) -> Result<Vec<TierMap>, CostError> {
        self.validate_plan(plan)?;
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(self.model.layers.len() as u32)?;
        #[allow(clippy::cast_precision_loss)]
        let emb = (self.model.vocab * self.model.hidden) as f64 * fmt_bytes(plan.weight_format)
            / f64::from(plan.tp);
        let names: Vec<&str> = self.mv.tier_order().collect();
        let last = sizes.len() - 1;
        let mut out = Vec::with_capacity(sizes.len());
        let mut start = 0usize;
        for (s, n) in sizes.iter().enumerate() {
            let mut used: HashMap<String, f64> =
                names.iter().map(|t| ((*t).to_owned(), 0.0)).collect();
            for layer in &self.model.layers[start..start + *n as usize] {
                self.layer_weight_bytes(layer, plan, &mut used);
            }
            start += *n as usize;
            let mut heads = Vec::new();
            if s == 0 && self.model.holds_embedding {
                heads.push("embedding");
            }
            if s == last && self.model.holds_head && !self.tied_shared(plan) {
                heads.push("lm_head");
            }
            for class in heads {
                let bytes = if class == "embedding" {
                    emb + self.vision_bytes(plan)
                } else {
                    emb
                };
                for (tier, f) in self.fractions(plan, class, None) {
                    *used.get_mut(tier.as_str()).expect("validated tier") += bytes * f;
                }
            }
            out.push(used.into_iter().collect());
        }
        Ok(out)
    }

    /// Usable bytes per tier (capacity less the calibrated reserve).
    pub(crate) fn tier_limits(&self) -> Vec<(String, f64)> {
        self.mv
            .m
            .device
            .tiers
            .iter()
            .map(|t| {
                let kind = serde_json::to_value(t.kind)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_default();
                let r = self
                    .calib
                    .reserve_fraction
                    .get(&kind)
                    .copied()
                    .unwrap_or(0.0);
                (t.name.clone(), t.capacity_bytes.get() * (1.0 - r))
            })
            .collect()
    }

    /// Bytes per device per tier on the fullest stage, and the usable limit per tier.
    fn capacity(&self, plan: &Plan, state: &State, stages: &[&[Layer]]) -> (TierBytes, TierBytes) {
        let names: Vec<&str> = self.mv.tier_order().collect();
        let limit = self.tier_limits();
        let ranks = Self::rank_contexts(state, plan);
        #[allow(clippy::cast_precision_loss)]
        let emb = (self.model.vocab * self.model.hidden) as f64 * fmt_bytes(plan.weight_format)
            / f64::from(plan.tp);
        let mut worst: HashMap<String, f64> =
            names.iter().map(|n| ((*n).to_owned(), 0.0)).collect();
        let last = stages.len() - 1;
        for (s, layers) in stages.iter().enumerate() {
            let mut used: HashMap<String, f64> =
                names.iter().map(|n| ((*n).to_owned(), 0.0)).collect();
            for layer in *layers {
                self.layer_weight_bytes(layer, plan, &mut used);
                let raw = Self::rank_kv_bytes(layer, &ranks, state, plan);
                for (tier, f) in self.fractions(plan, "kv", Some(layer.index)) {
                    let share = layer.kv_stored_share(plan.tp, self.tier_sharers(tier, plan));
                    let kv = f64::from(plan.groups_in_flight) * (raw * share);
                    *used.get_mut(tier.as_str()).expect("validated tier") += kv * f;
                }
            }
            let mut heads = Vec::new();
            if s == 0 && self.model.holds_embedding {
                heads.push("embedding");
            }
            if s == last && self.model.holds_head && !self.tied_shared(plan) {
                heads.push("lm_head");
            }
            for class in heads {
                let bytes = if class == "embedding" {
                    emb + self.vision_bytes(plan)
                } else {
                    emb
                };
                for (tier, f) in self.fractions(plan, class, None) {
                    *used.get_mut(tier.as_str()).expect("validated tier") += bytes * f;
                }
            }
            for (tier, b) in used {
                let w = worst.entry(tier).or_insert(0.0);
                *w = w.max(b);
            }
        }
        let used = names.iter().map(|n| ((*n).to_owned(), worst[*n])).collect();
        (used, limit)
    }

    /// The tied LM head shares the embedding's storage: one stage holds both.
    pub(crate) fn tied_shared(&self, plan: &Plan) -> bool {
        self.model.tied && plan.pp == 1 && self.model.holds_embedding && self.model.holds_head
    }

    /// Embedding (plus vision encoder) bytes per device, when this model holds them.
    pub(crate) fn embedding_bytes(&self, plan: &Plan) -> f64 {
        if !self.model.holds_embedding {
            return 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let emb = (self.model.vocab * self.model.hidden) as f64 * fmt_bytes(plan.weight_format)
            / f64::from(plan.tp);
        emb + self.vision_bytes(plan)
    }

    fn head_time(&self, plan: &Plan, state: &State) -> Result<f64, CostError> {
        if !self.model.holds_head {
            return Ok(0.0);
        }
        #[allow(clippy::cast_precision_loss)]
        let (v, h) = (self.model.vocab as f64, self.model.hidden as f64);
        let b = v * h * fmt_bytes(plan.weight_format) / f64::from(plan.tp);
        let mut t_read = 0.0;
        for (tier, f) in self.fractions(plan, "lm_head", None) {
            if self.mv.m.cost_kind == CostKind::InMemoryCompute && tier == self.mv.first_tier() {
                continue;
            }
            t_read += b * f / self.mv.tier_bw(self.mv.tier(tier)?);
        }
        let (toks, _) = Self::tokens(state, plan);
        let max_tok = toks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let flops = 2.0 * max_tok * v * h / f64::from(plan.tp);
        let peak = self.mv.peak(self.compute_format(plan));
        Ok(t_read.max(flops / (peak * self.mv.m.device.compute.efficiency.decode)))
    }

    /// Bytes one device holds for one layer, per tier: `(weights, kv)`, with KV for all
    /// in-flight groups at the busiest DP rank (as in the capacity check). O(tensors + tiers).
    ///
    /// # Errors
    /// If the plan's placement is invalid.
    ///
    /// # Panics
    /// Never: tiers are validated first.
    pub fn layer_bytes(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
    ) -> Result<(TierMap, TierMap), CostError> {
        self.validate_plan(plan)?;
        let names: Vec<&str> = self.mv.tier_order().collect();
        let mut w: HashMap<String, f64> = names.iter().map(|n| ((*n).to_owned(), 0.0)).collect();
        self.layer_weight_bytes(layer, plan, &mut w);
        let raw = Self::rank_kv_bytes(layer, &Self::rank_contexts(state, plan), state, plan);
        let mut k: BTreeMap<String, f64> = names.iter().map(|n| ((*n).to_owned(), 0.0)).collect();
        for (tier, f) in self.fractions(plan, "kv", Some(layer.index)) {
            let share = layer.kv_stored_share(plan.tp, self.tier_sharers(tier, plan));
            let kv = f64::from(plan.groups_in_flight) * (raw * share);
            *k.get_mut(tier.as_str()).expect("validated tier") += kv * f;
        }
        Ok((w.into_iter().collect(), k))
    }

    /// The effective placement of one layer: class → tier fractions for every class present.
    pub fn layer_placement(&self, layer: &Layer, plan: &Plan) -> BTreeMap<String, Fractions> {
        let mut out = BTreeMap::new();
        for t in &layer.tensors {
            let c = class_name(t.class);
            out.entry(c.to_owned())
                .or_insert_with(|| self.fractions(plan, c, Some(layer.index)).clone());
        }
        out.insert(
            "kv".into(),
            self.fractions(plan, "kv", Some(layer.index)).clone(),
        );
        out
    }

    /// Placement-independent terms of one layer on the busiest device (`placement.rs` uses
    /// them as MILP coefficients). Matches the reference `layer_terms`.
    ///
    /// # Errors
    /// If the state is inconsistent with the model (expert popularity).
    #[allow(clippy::cast_precision_loss)]
    pub fn layer_terms(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
    ) -> Result<LayerTerms, CostError> {
        let load = Self::slow_rank(state, plan);
        let dense: f64 = layer
            .tensors
            .iter()
            .filter(|t| t.shard != Shard::Expert)
            .map(|t| {
                (t.params * t.count) as f64
                    * layer.shard_factor(t, plan.tp)
                    * fmt_bytes(plan.weight_format)
            })
            .sum();
        let per = f64::from(1 + state.spec_k);
        let prefill = load.tokens > load.contexts.len() as f64 * per;
        let kv_read = Self::kv_read_bytes(layer, &load.contexts, prefill, state, plan);
        let mut e_read = 0.0;
        if let Some(moe) = layer.moe {
            let p = Self::popularity(layer, state)?;
            let ep = Self::ep_size(plan);
            let per_e = self.expert_elements(moe, plan)
                * fmt_bytes(plan.experts_format())
                * if ep > 1 {
                    1.0
                } else {
                    1.0 / f64::from(plan.tp)
                };
            let groups = Self::expert_devices(moe, plan, &p)?;
            let (mu, var) =
                experts::device_moments(&groups, &p, load.ep_tokens, self.calib.rho, per_e, None);
            e_read = expected_max_normal(&mu, &var);
        }
        let t_comp = self.compute_time(layer, plan, state, &load)?;
        let overhead = if self.mv.m.cost_kind == CostKind::Dataflow {
            0.0
        } else {
            self.calib.overhead_layer_s
        };
        let t_const = self.sync_time(layer, plan, state, &load)? + overhead;
        let requests = load.contexts.len() as f64 + if prefill { 1.0 } else { 0.0 };
        let lora_read = Self::lora_read_bytes(layer, plan, requests);
        Ok(LayerTerms {
            read: [dense + lora_read, e_read, kv_read],
            stored: self.layer_stored(layer, plan, state, 1),
            t_comp,
            t_const,
        })
    }

    /// Bytes of one layer charged to one device's capacity per class `[weights, expert, kv]`,
    /// for a tier whose copy `s` TP peers share (`s = 1`: the device's own; §14). KV for all
    /// in-flight groups at the busiest DP rank. O(tensors + batch).
    #[allow(clippy::cast_precision_loss)]
    pub fn layer_stored(&self, layer: &Layer, plan: &Plan, state: &State, s: u32) -> [f64; 3] {
        let dense: f64 = layer
            .tensors
            .iter()
            .filter(|t| t.shard != Shard::Expert)
            .map(|t| {
                (t.params * t.count) as f64
                    * layer.stored_factor(t, plan.tp, s)
                    * fmt_bytes(plan.weight_format)
            })
            .sum();
        let kv = f64::from(plan.groups_in_flight)
            * Self::pooled_kv_bytes(layer, &Self::rank_contexts(state, plan), state, plan, s);
        let experts = layer.moe.map_or(0.0, |moe| {
            let per_e = moe.params_per_expert as f64
                * fmt_bytes(plan.experts_format())
                * if Self::ep_size(plan) > 1 {
                    1.0
                } else {
                    1.0 / f64::from(plan.tp)
                };
            f64::from(Self::expert_slots(moe, plan)) * per_e
        });
        [dense + Self::lora_pooled_bytes(layer, plan, s), experts, kv]
    }

    /// LM head terms: `(bytes per device, compute seconds, max query tokens on a rank)`.
    #[allow(clippy::cast_precision_loss)]
    pub fn head_terms(&self, plan: &Plan, state: &State) -> (f64, f64, f64) {
        let v = if self.model.holds_head {
            self.model.vocab as f64
        } else {
            0.0
        };
        let h = self.model.hidden as f64;
        let bytes = v * h * fmt_bytes(plan.weight_format) / f64::from(plan.tp);
        let (toks, _) = Self::tokens(state, plan);
        let max_tok = toks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let flops = 2.0 * max_tok * v * h / f64::from(plan.tp);
        let comp = flops
            / (self.mv.peak(self.compute_format(plan))
                * self.mv.m.device.compute.efficiency.decode);
        (bytes, comp, max_tok)
    }

    /// Vision encoder and projector bytes per device, stored with the embedding on the first
    /// stage: BF16 (checkpoints ship it so, and quantised checkpoints keep it so), matmul
    /// weights split by tensor parallelism as vLLM and SGLang do, the rest replicated. 0 for a
    /// text-only model.
    #[allow(clippy::cast_precision_loss)]
    pub fn vision_bytes(&self, plan: &Plan) -> f64 {
        self.model.vision.map_or(0.0, |v| {
            let (mm, rest) = v.params(self.model.hidden);
            (mm as f64 / f64::from(plan.tp) + rest as f64) * 2.0
        })
    }

    /// Encoding `state.prefill_images` images on the first stage: the encoder's FLOPs split by
    /// tensor parallelism at the plan's compute peak and prefill efficiency, or one read of its
    /// weights from the embedding's tiers, whichever is longer (§2, C1).
    #[allow(clippy::cast_precision_loss)]
    fn encoder_time(&self, plan: &Plan, state: &State) -> Result<f64, CostError> {
        let images = state.prefill_images;
        if !(images.is_finite() && images >= 0.0) {
            return Err(CostError::State("prefill_images must be >= 0".into()));
        }
        let Some(v) = self
            .model
            .vision
            .filter(|_| images > 0.0 && self.model.holds_embedding)
        else {
            return Ok(0.0);
        };
        let flops = images * v.flops_per_image(self.model.hidden) / f64::from(plan.tp);
        let comp = flops
            / (self.mv.peak(self.compute_format(plan))
                * self.mv.m.device.compute.efficiency.prefill);
        let bytes = self.vision_bytes(plan);
        let mut read = 0.0;
        for (tier, f) in self.fractions(plan, "embedding", None) {
            read += bytes * f / self.mv.tier_bw(self.mv.tier(tier)?);
        }
        Ok(comp.max(read))
    }

    /// Speculative / MTP drafts (§5): `k_s` sequential passes of the MTP layers plus the head.
    fn draft_time(&self, plan: &Plan, state: &State, hal: bool) -> Result<f64, CostError> {
        if state.spec_k == 0 || !self.model.holds_head {
            return Ok(0.0);
        }
        let draft = State {
            contexts: state.contexts.clone(),
            expert_popularity: state.expert_popularity.clone(),
            ..State::default()
        };
        let mut per_pass = 0.0;
        for m in &self.model.mtp_layers {
            per_pass += self.layer_cost(m, plan, &draft, hal)?.0.t_layer;
        }
        per_pass += self.head_time(plan, &draft)?;
        Ok(f64::from(state.spec_k) * per_pass)
    }

    /// Engine step overhead each extra pipeline stage pays in series (§5, decision 0013): `c0`
    /// in engine mode with `pp > 1` on non-dataflow machines, else zero.
    pub(crate) fn stage_overhead(&self, plan: &Plan, hal: bool) -> f64 {
        if plan.pp > 1 && !hal && self.mv.m.cost_kind != CostKind::Dataflow {
            self.calib.c0_s
        } else {
            0.0
        }
    }

    /// Pipeline hop time between stages (§5), zero without PP.
    ///
    /// # Errors
    /// If the stage group is larger than the machine.
    pub fn hop_time(&self, plan: &Plan, state: &State) -> Result<f64, CostError> {
        if plan.pp <= 1 {
            return Ok(0.0);
        }
        let (a, b) = self.mv.level_for(2 * plan.tp * plan.dp)?;
        let (toks, _) = Self::tokens(state, plan);
        let max_tok = toks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        #[allow(clippy::cast_precision_loss)]
        let h = self.model.hidden as f64;
        Ok(a + max_tok * h * fmt_bytes(plan.act_format) / b)
    }

    /// The smallest compiled shape `(batch, seq)` covering `state`, if the machine declares
    /// shape buckets (§4): smallest by padded tokens, then batch.
    ///
    /// # Errors
    /// If no compiled shape covers the state.
    pub fn bucket(&self, state: &State) -> Result<Option<(u32, u32)>, CostError> {
        let Some(buckets) = &self.mv.m.capabilities.shape_buckets else {
            return Ok(None);
        };
        let need_b = state.batch();
        let max_c = state.contexts.iter().copied().fold(0.0, f64::max);
        let fits = buckets
            .iter()
            .filter(|b| b.batch as usize >= need_b && f64::from(b.seq) >= max_c.ceil())
            .min_by_key(|b| (u64::from(b.batch) * u64::from(b.seq), b.batch, b.seq));
        match fits {
            Some(b) => Ok(Some((b.batch, b.seq))),
            None => Err(CostError::State(format!(
                "no compiled shape covers batch {need_b} x seq {}",
                max_c.ceil()
            ))),
        }
    }

    /// `state` at its compiled shape (a copy of `state` without shape buckets).
    ///
    /// # Errors
    /// If no compiled shape covers the state.
    pub fn padded(&self, state: &State) -> Result<State, CostError> {
        Ok(match self.bucket(state)? {
            Some((b, sq)) => State {
                contexts: vec![f64::from(sq); b as usize],
                ..state.clone()
            },
            None => state.clone(),
        })
    }

    /// Decode step time, TPOT and throughput (§3, §5). With shape buckets (§4) the step runs at
    /// the padded shape; throughput counts real requests; `padding_waste` is the padded share of
    /// token positions. Prefill chunks are not bucketed (v0.1).
    ///
    /// # Errors
    /// [`CostError`] if the plan or state is inconsistent with the model or machine.
    pub fn step(&self, plan: &Plan, state: &State, hal: bool) -> Result<StepResult, CostError> {
        let Some((b, sq)) = self.bucket(state)? else {
            return self.step_inner(plan, state, hal);
        };
        let padded = State {
            contexts: vec![f64::from(sq); b as usize],
            ..state.clone()
        };
        let mut r = self.step_inner(plan, &padded, hal)?;
        #[allow(clippy::cast_precision_loss)]
        let real = state.batch() as f64;
        r.throughput = f64::from(plan.groups_in_flight) * real * r.tokens_per_step / r.cycle;
        r.padding_waste = 1.0 - state.contexts.iter().sum::<f64>() / (f64::from(b) * f64::from(sq));
        Ok(r)
    }

    fn step_inner(&self, plan: &Plan, state: &State, hal: bool) -> Result<StepResult, CostError> {
        self.validate_plan(plan)?;
        if plan.devices() > self.mv.m.device_count {
            return Err(CostError::Plan(format!(
                "plan uses {} devices; machine has {}",
                plan.devices(),
                self.mv.m.device_count
            )));
        }
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(self.model.layers.len() as u32)?;
        let mut stages: Vec<&[Layer]> = Vec::new();
        let mut i = 0;
        for n in sizes {
            stages.push(&self.model.layers[i..i + n as usize]);
            i += n as usize;
        }
        let mut cache: LayerCache = HashMap::new();
        let mut costs = Vec::with_capacity(self.model.layers.len());
        let mut engine_ok = true;
        let mut stage_times = Vec::with_capacity(stages.len());
        for (s, stage) in stages.iter().enumerate() {
            let mut total = 0.0;
            for layer in *stage {
                let key_layer = Layer {
                    index: 0,
                    ..layer.clone()
                };
                let lp = plan.layer_placement.get(&layer.index.to_string());
                let key = (key_layer, lp.map(placement_key));
                if !cache.contains_key(&key) {
                    let v = self.layer_cost(layer, plan, state, hal)?;
                    cache.insert(key.clone(), v);
                }
                let (c, not_ok) = &cache[&key];
                costs.push(LayerCost {
                    index: layer.index,
                    ..c.clone()
                });
                engine_ok &= !not_ok;
                total += c.t_layer;
            }
            if s == stages.len() - 1 {
                total += self.head_time(plan, state)?;
            }
            stage_times.push(total);
        }
        let t_draft = self.draft_time(plan, state, hal)?;
        if let Some(last) = stage_times.last_mut() {
            *last += t_draft;
        }
        let t_encoder = self.encoder_time(plan, state)?;
        stage_times[0] += t_encoder;
        let g = f64::from(plan.groups_in_flight);
        #[allow(clippy::cast_precision_loss)]
        let t_cpu = self.calib.c0_s + self.calib.c1_s * state.batch() as f64;
        let hop = self.hop_time(plan, state)?;
        let pp_hops = if plan.pp > 1 {
            f64::from(plan.pp - 1) * hop + hop
        } else {
            0.0
        };
        // Engines run each pipeline stage as its own worker step (vLLM v1: every PP rank runs
        // `execute_model` and waits for the previous stage's tensors), so every extra stage pays
        // the engine's fixed step overhead `c0` in series (§5, decision 0013). Not in HAL mode
        // or on dataflow machines, whose stages aren't engine workers.
        let stage_c0 = self.stage_overhead(plan, hal);
        let loop_t =
            stage_times.iter().sum::<f64>() + pp_hops + t_cpu + f64::from(plan.pp - 1) * stage_c0;
        let max_stage = stage_times
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let cycle = (g * (max_stage + stage_c0)).max(g * t_cpu).max(loop_t);
        let tps = state.tokens_per_step()?;
        let (used, limit) = self.capacity(plan, state, &stages);
        let feasible = used
            .iter()
            .zip(&limit)
            .all(|((_, u), (_, l))| *u <= l * (1.0 + 1e-9));
        #[allow(clippy::cast_precision_loss)]
        let throughput = g * state.batch() as f64 * tps / cycle;
        Ok(StepResult {
            feasible,
            tokens_per_step: tps,
            t_cpu,
            stage_times,
            cycle,
            tpot: cycle / tps,
            throughput,
            t_draft,
            layers: costs,
            capacity_used: used.into_iter().collect(),
            capacity_limit: limit.into_iter().collect(),
            realisable_engine: engine_ok,
            padding_waste: 0.0,
            t_encoder,
        })
    }
}

/// Placement-independent terms of one layer; classes are `[weights, expert, kv]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerTerms {
    /// Bytes read per step, per class.
    pub read: [f64; 3],
    /// Bytes stored per device, per class.
    pub stored: [f64; 3],
    /// Compute time, seconds.
    pub t_comp: f64,
    /// Sync plus per-layer overhead, seconds.
    pub t_const: f64,
}

/// Bytes per tier, by name.
pub type TierMap = BTreeMap<String, f64>;

/// Bytes per tier, in tier order.
type TierBytes = Vec<(String, f64)>;

/// Layer costs keyed by (structure, placement).
type LayerCache = HashMap<(Layer, Option<Vec<(String, String, u64)>>), (LayerCost, bool)>;

/// Hashable, exact form of one layer's placement (fractions by their bit patterns).
fn placement_key(lp: &BTreeMap<String, Fractions>) -> Vec<(String, String, u64)> {
    lp.iter()
        .flat_map(|(c, f)| {
            f.iter()
                .map(move |(t, v)| (c.clone(), t.clone(), v.to_bits()))
        })
        .collect()
}

/// Best of ring and one-shot all-reduce (§6).
fn allreduce(nbytes: f64, n: u32, alpha: f64, beta: f64) -> f64 {
    let nf = f64::from(n);
    let ring = 2.0 * (nf - 1.0) * alpha + 2.0 * (nf - 1.0) / nf * nbytes / beta;
    let one_shot = alpha + (nf - 1.0) * nbytes / beta;
    ring.min(one_shot)
}
