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

/// Structural equality of two layers ignoring `index`, without cloning `Vec<Tensor>`.
fn same_layer_structure(a: &Layer, b: &Layer) -> bool {
    let Layer {
        index: _,
        tensors,
        kv_elements_per_token,
        kv_heads,
        attn_flops_decode,
        attn_flops_prefill,
        moe,
        window,
        chunk,
        topk,
        index_kv,
        index_flops,
        ssm_state,
        conv_state,
        state_flops,
        lora,
    } = a;
    *tensors == b.tensors
        && *kv_elements_per_token == b.kv_elements_per_token
        && *kv_heads == b.kv_heads
        && *attn_flops_decode == b.attn_flops_decode
        && *attn_flops_prefill == b.attn_flops_prefill
        && *moe == b.moe
        && *window == b.window
        && *chunk == b.chunk
        && *topk == b.topk
        && *index_kv == b.index_kv
        && *index_flops == b.index_flops
        && *ssm_state == b.ssm_state
        && *conv_state == b.conv_state
        && *state_flops == b.state_flops
        && *lora == b.lora
}

/// Precomputed rank loads for one `(plan, state)` pair, avoiding repeated cloning/sorting of
/// `state.contexts`. When every request has the same context length, avoids allocation altogether.
pub(crate) struct StepLoad {
    /// Uniform context value and per-rank count on rank 0, when all requests share one context.
    uniform: Option<(f64, usize)>,
    /// Per-DP-rank sorted contexts when contexts are heterogeneous (empty when `uniform.is_some()`).
    ranks: Vec<Vec<f64>>,
    /// Index of the busiest DP rank (0 when `uniform.is_some()`).
    slow_rank: usize,
    /// Query tokens on the busiest DP rank.
    pub(crate) slow_tokens: f64,
    /// Total tokens across all DP ranks (for EP).
    pub(crate) ep_tokens: f64,
    /// Maximum tokens across DP ranks (for LM head and PP hops).
    pub(crate) max_tokens: f64,
    /// Whether the busiest DP rank carries the prefill chunk.
    pub(crate) slow_prefill: bool,
    /// Maximum request count held by any DP rank.
    max_rank_len: usize,
}

impl StepLoad {
    #[allow(clippy::cast_precision_loss, clippy::float_cmp)]
    pub(crate) fn new(state: &State, plan: &Plan) -> Self {
        let dp = plan.dp as usize;
        let batch = state.contexts.len();
        let per = 1 + u64::from(state.spec_k);
        let all_equal = match state.contexts.first() {
            None => true,
            Some(&c0) => state.contexts[1..]
                .iter()
                .all(|&c| c.to_bits() == c0.to_bits()),
        };
        if all_equal {
            let c0 = state.contexts.first().copied().unwrap_or(0.0);
            let n0 = batch.div_ceil(dp);
            let slow_tokens = (n0 as u64 * per + state.prefill_tokens) as f64;
            let ep_tokens = (batch as u64 * per + state.prefill_tokens) as f64;
            let slow_prefill = slow_tokens > (n0 as f64) * (per as f64);
            return Self {
                uniform: Some((c0, n0)),
                ranks: Vec::new(),
                slow_rank: 0,
                slow_tokens,
                ep_tokens,
                max_tokens: slow_tokens,
                slow_prefill,
                max_rank_len: n0,
            };
        }
        let mut c = state.contexts.clone();
        c.sort_by(|a, b| b.total_cmp(a));
        let ranks: Vec<Vec<f64>> = (0..dp)
            .map(|r| c.iter().skip(r).step_by(dp).copied().collect())
            .collect();
        let mut toks = Vec::with_capacity(dp);
        let mut ep_tokens = 0.0;
        let mut max_tokens = f64::NEG_INFINITY;
        let mut max_rank_len = 0usize;
        for (i, r) in ranks.iter().enumerate() {
            max_rank_len = max_rank_len.max(r.len());
            let t = (r.len() as u64 * per + if i == 0 { state.prefill_tokens } else { 0 }) as f64;
            toks.push(t);
            ep_tokens += t;
            max_tokens = max_tokens.max(t);
        }
        let mut best = 0;
        let mut best_sum: f64 = ranks[0].iter().sum();
        for r in 1..ranks.len() {
            let s: f64 = ranks[r].iter().sum();
            if toks[r] > toks[best] || (toks[r] == toks[best] && s > best_sum) {
                best = r;
                best_sum = s;
            }
        }
        let slow_tokens = toks[best];
        let slow_prefill = slow_tokens > (ranks[best].len() as f64) * (per as f64);
        Self {
            uniform: None,
            ranks,
            slow_rank: best,
            slow_tokens,
            ep_tokens,
            max_tokens,
            slow_prefill,
            max_rank_len,
        }
    }

    fn slow_count(&self) -> usize {
        match self.uniform {
            Some((_, n0)) => n0,
            None => self.ranks[self.slow_rank].len(),
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn slow_read_sums(&self, layer: &Layer) -> (f64, f64) {
        if let Some((c0, n0)) = self.uniform {
            let n = n0 as f64;
            (n * layer.eff_read(c0), n * c0)
        } else {
            let ctx = &self.ranks[self.slow_rank];
            let main = ctx.iter().map(|&c| layer.eff_read(c)).sum::<f64>();
            let index = ctx.iter().sum::<f64>();
            (main, index)
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn stored_bytes(&self, layer: &Layer, state: &State, plan: &Plan) -> f64 {
        let kv_tok = layer.kv_elements_per_token as f64 * fmt_bytes(plan.kv_format);
        let st = layer.state_bytes(fmt_bytes(plan.states_format()));
        let mut busiest = match self.uniform {
            Some((c0, n0)) => (n0 as f64) * (layer.eff(c0) * kv_tok + st),
            None => self
                .ranks
                .iter()
                .map(|r| {
                    r.iter().map(|&c| layer.eff(c)).sum::<f64>() * kv_tok + r.len() as f64 * st
                })
                .fold(f64::NEG_INFINITY, f64::max),
        };
        if let Some(reserve) = &state.kv_reserve {
            let n = self.max_rank_len as f64;
            let q = if layer.window.is_none() && layer.chunk.is_none() {
                reserve.context_sum_quantile(n)
            } else {
                reserve.sum_quantile(n, |c| layer.eff(c))
            };
            busiest = busiest.max(q * kv_tok + n * st);
        }
        let prefill = if state.prefill_tokens > 0 { st } else { 0.0 }
            + layer.eff((state.prefill_context + state.prefill_tokens) as f64) * kv_tok;
        (busiest + prefill) * layer.kv_share(plan.tp)
    }

    #[allow(clippy::cast_precision_loss)]
    fn kv_read_bytes(&self, layer: &Layer, state: &State, plan: &Plan) -> f64 {
        let pre = if self.slow_prefill {
            state.prefill_context as f64
        } else {
            0.0
        };
        let (main_ctx, index_ctx) = self.slow_read_sums(layer);
        let main = main_ctx + layer.eff_read(pre);
        let index = index_ctx + pre;
        let requests = self.slow_count() as f64 + if self.slow_prefill { 1.0 } else { 0.0 };
        ((main * layer.main_kv() as f64 + index * layer.index_kv as f64)
            * fmt_bytes(plan.kv_format)
            + 2.0 * requests * layer.state_bytes(fmt_bytes(plan.states_format())))
            * layer.kv_share(plan.tp)
    }
}

/// Inline insertion-ordered accumulator over small dense indices (`0..n`), zero heap allocation
/// for `n <= 8` (every real machine has <= 3 tiers, <= 3 paths, <= 1 shared node).
struct IndexedAccum {
    vals: [f64; 8],
    touched: [bool; 8],
    order: [usize; 8],
    len: usize,
    heap: Option<(Vec<f64>, Vec<bool>, Vec<usize>)>,
}

impl IndexedAccum {
    fn new(n: usize) -> Self {
        if n <= 8 {
            Self {
                vals: [0.0; 8],
                touched: [false; 8],
                order: [0; 8],
                len: 0,
                heap: None,
            }
        } else {
            Self {
                vals: [0.0; 8],
                touched: [false; 8],
                order: [0; 8],
                len: 0,
                heap: Some((vec![0.0; n], vec![false; n], Vec::with_capacity(n))),
            }
        }
    }

    fn add(&mut self, idx: usize, v: f64) {
        if let Some((vals, touched, order)) = &mut self.heap {
            if !touched[idx] {
                touched[idx] = true;
                order.push(idx);
            }
            vals[idx] += v;
        } else {
            if !self.touched[idx] {
                self.touched[idx] = true;
                self.order[self.len] = idx;
                self.len += 1;
            }
            self.vals[idx] += v;
        }
    }

    fn iter(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        let (order, vals): (&[usize], &[f64]) = match &self.heap {
            Some((vals, _, order)) => (order.as_slice(), vals.as_slice()),
            None => (&self.order[..self.len], &self.vals),
        };
        order.iter().map(move |&i| (i, vals[i]))
    }
}

/// The cost model for one (model, machine) pair.
#[derive(Debug)]
pub struct CostModel<'a> {
    /// The first tier alone (default placement).
    first_only: Fractions,
    /// Structural type id for each layer in `model.layers` (equal modulo `index`).
    pub(crate) layer_type_id: Vec<usize>,
    /// Representative index into `model.layers` for each distinct layer type.
    pub(crate) unique_layers: Vec<usize>,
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
        let mut unique_layers: Vec<usize> = Vec::new();
        let mut layer_type_id = Vec::with_capacity(model.layers.len());
        for (i, layer) in model.layers.iter().enumerate() {
            let id = unique_layers
                .iter()
                .position(|&rep| same_layer_structure(&model.layers[rep], layer))
                .unwrap_or_else(|| {
                    unique_layers.push(i);
                    unique_layers.len() - 1
                });
            layer_type_id.push(id);
        }
        Self {
            first_only,
            layer_type_id,
            unique_layers,
            model,
            mv,
            calib,
        }
    }

    /// Tier fractions for a class using a pre-resolved layer override map.
    fn fractions_lp<'p>(
        &'p self,
        plan: &'p Plan,
        class: &str,
        lp: Option<&'p BTreeMap<String, Fractions>>,
    ) -> &'p Fractions {
        lp.and_then(|m| m.get(class))
            .or_else(|| plan.placement.get(class))
            .or(plan.default_placement.as_ref())
            .unwrap_or(&self.first_only)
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

    /// Validate `state.expert_popularity` if present, returning `Some(&[f64])` or `None` (uniform).
    fn checked_popularity(moe: MoeShape, state: &State) -> Result<Option<&[f64]>, CostError> {
        let (e, k) = (moe.experts as usize, f64::from(moe.top_k));
        match &state.expert_popularity {
            None => Ok(None),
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
                Ok(Some(p.as_slice()))
            }
        }
    }

    /// Compute `(emax_bytes, busiest_load, t_cold, uses_cold)` for a MoE layer once, avoiding
    /// redundant `DeviceExperts` allocations and `touched_probability` evaluations.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn moe_metrics(
        &self,
        moe: MoeShape,
        plan: &Plan,
        state: &State,
        ep_tokens: f64,
        reads: Option<&mut IndexedAccum>,
        lp: Option<&BTreeMap<String, Fractions>>,
    ) -> Result<(f64, f64, f64, bool), CostError> {
        let ep_u32 = Self::ep_size(plan);
        let ep = ep_u32 as usize;
        let pop = Self::checked_popularity(moe, state)?;
        let mut per_expert = moe.params_per_expert as f64 * fmt_bytes(plan.experts_format());
        if ep_u32 == 1 {
            per_expert /= f64::from(plan.tp);
        }
        let e = moe.experts as usize;
        let rho = self.calib.rho;

        // Fast path: contiguous experts, no per-expert tiering.
        if plan.redundant_experts == 0 && plan.expert_tiers.is_none() {
            let (emax, busiest) = match pop {
                None => {
                    let emax = experts::uniform_contiguous_expected_max(
                        e, moe.top_k, ep, ep_tokens, rho, per_expert,
                    );
                    let busiest = e.div_ceil(ep) as f64 * (f64::from(moe.top_k) / e as f64);
                    (emax, busiest)
                }
                Some(p) => {
                    let emax = experts::contiguous_expected_max(p, ep, ep_tokens, rho, per_expert);
                    let busiest = experts::busiest_contiguous(p, ep);
                    (emax, busiest)
                }
            };
            if let Some(reads) = reads {
                let bound = self.mv.weights_bound();
                for (tier, f) in self.fractions_lp(plan, "expert", lp) {
                    let ti = self.mv.tier_index(tier)?;
                    if !(bound && ti == 0) {
                        reads.add(ti, emax * f);
                    }
                }
            }
            return Ok((emax, busiest, 0.0, false));
        }

        // General path: redundant balanced experts and/or per-expert cold tiering.
        let uniform_p: Vec<f64>;
        let p: &[f64] = if let Some(p) = pop {
            p
        } else {
            uniform_p = vec![f64::from(moe.top_k) / e as f64; e];
            &uniform_p
        };
        let groups = Self::expert_devices(moe, plan, p)?;
        let busiest = experts::busiest(&groups, p);

        let Some(tier_of) = &plan.expert_tiers else {
            let (mu, var) = experts::device_moments(&groups, p, ep_tokens, rho, per_expert, None);
            let emax = expected_max_normal(&mu, &var);
            if let Some(reads) = reads {
                let bound = self.mv.weights_bound();
                for (tier, f) in self.fractions_lp(plan, "expert", lp) {
                    let ti = self.mv.tier_index(tier)?;
                    if !(bound && ti == 0) {
                        reads.add(ti, emax * f);
                    }
                }
            }
            return Ok((emax, busiest, 0.0, false));
        };

        if tier_of.len() != e {
            return Err(CostError::Plan(
                "expert_tiers must name a tier for every routed expert".into(),
            ));
        }
        let pt: Vec<f64> = p
            .iter()
            .map(|&x| touched_probability(x, ep_tokens, rho))
            .collect();
        let first = self.mv.first_tier();
        let bound = self.mv.weights_bound();
        let mut tiers: Vec<&String> = tier_of.iter().collect();
        tiers.sort();
        tiers.dedup();
        let (mut t_cold, mut cold) = (0.0, false);
        let mut reads = reads;
        for tier in tiers {
            let (mu, var) = experts::device_moments(
                &groups,
                p,
                ep_tokens,
                rho,
                per_expert,
                Some(&|idx| &tier_of[idx] == tier),
            );
            let emax = expected_max_normal(&mu, &var);
            if tier == first {
                if !bound && let Some(r) = reads.as_deref_mut() {
                    r.add(0, emax);
                }
                continue;
            }
            cold = true;
            let ti = self.mv.tier_index(tier)?;
            let lat = self.mv.path_latency[self.mv.tier_path[ti]];
            let none: f64 = (0..pt.len())
                .filter(|&idx| &tier_of[idx] == tier)
                .map(|idx| 1.0 - pt[idx])
                .product();
            t_cold += (1.0 - none) * lat + emax / self.mv.tier_bw_vec[ti];
        }
        Ok((0.0, busiest, t_cold, cold))
    }

    fn dense_and_kv_reads_indexed(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        load: &StepLoad,
        lp: Option<&BTreeMap<String, Fractions>>,
    ) -> Result<IndexedAccum, CostError> {
        let nt = self.mv.m.device.tiers.len();
        let bound = self.mv.weights_bound();
        let wb = fmt_bytes(plan.weight_format);
        let mut reads = IndexedAccum::new(nt);
        for t in &layer.tensors {
            if t.shard == Shard::Expert {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let b = (t.params * t.count) as f64 * layer.shard_factor(t, plan.tp) * wb;
            for (tier, f) in self.fractions_lp(plan, class_name(t.class), lp) {
                let ti = self.mv.tier_index(tier)?;
                if !(bound && ti == 0) {
                    reads.add(ti, b * f);
                }
            }
        }
        let kv = load.kv_read_bytes(layer, state, plan);
        for (tier, f) in self.fractions_lp(plan, "kv", lp) {
            let ti = self.mv.tier_index(tier)?;
            reads.add(ti, kv * f);
        }
        #[allow(clippy::cast_precision_loss)]
        let requests = load.slow_count() as f64 + if load.slow_prefill { 1.0 } else { 0.0 };
        let lora = Self::lora_read_bytes(layer, plan, requests);
        if lora > 0.0 {
            for (tier, f) in self.fractions_lp(plan, "attn_qkv", lp) {
                let ti = self.mv.tier_index(tier)?;
                if !(bound && ti == 0) {
                    reads.add(ti, lora * f);
                }
            }
        }
        Ok(reads)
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
        plan.lora.map_or(0.0, |l| {
            f64::from(l.adapters) * Self::lora_elements(layer, plan) * 2.0
        })
    }

    /// LoRA bytes one step reads in `layer`: the slots of the adapters in use, at most one per
    /// request of the rank's batch (each distinct adapter's matrices are read once per step).
    fn lora_read_bytes(layer: &Layer, plan: &Plan, requests: f64) -> f64 {
        plan.lora.map_or(0.0, |l| {
            f64::from(l.adapters).min(requests) * Self::lora_elements(layer, plan) * 2.0
        })
    }

    fn read_time_indexed(&self, plan: &Plan, reads: &IndexedAccum) -> (f64, BottleneckKind) {
        let np = self.mv.m.device.paths.len();
        let nn = self.mv.m.shared_nodes.len();
        let mut path_time = IndexedAccum::new(np);
        let mut path_bytes = IndexedAccum::new(np);
        for (ti, nbytes) in reads.iter() {
            let pi = self.mv.tier_path[ti];
            path_time.add(pi, nbytes / self.mv.tier_bw_vec[ti]);
            path_bytes.add(pi, nbytes);
        }
        let mut best = 0.0;
        let mut kind = BottleneckKind::None;
        let mut node_bytes = IndexedAccum::new(nn);
        for ((pi, secs), (_, pb)) in path_time.iter().zip(path_bytes.iter()) {
            let lat = self.mv.path_latency[pi];
            if secs + lat > best {
                best = secs + lat;
                kind = BottleneckKind::Path(pi);
            }
            for &ni in &self.mv.path_nodes[pi] {
                node_bytes.add(ni, pb);
            }
        }
        for (ni, nbytes) in node_bytes.iter() {
            let n = &self.mv.m.shared_nodes[ni];
            let secs = nbytes * self.mv.node_sharers(n, plan.devices()) / n.bytes_per_s.get();
            if secs > best {
                best = secs;
                kind = BottleneckKind::Node(ni);
            }
        }
        (best, kind)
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

    #[allow(clippy::cast_precision_loss)]
    fn compute_time_with_load(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        load: &StepLoad,
        busiest: f64,
    ) -> f64 {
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
                expert_flops = 2.0 * load.ep_tokens * busiest * moe.params_per_expert as f64;
            } else {
                expert_flops =
                    2.0 * load.slow_tokens * f64::from(moe.top_k) * moe.params_per_expert as f64
                        / f64::from(plan.tp);
            }
        }
        let per = f64::from(1 + state.spec_k);
        let n_decode = load.slow_count() as f64 * per;
        let prefill = if load.slow_prefill {
            state.prefill_tokens
        } else {
            0
        };
        let (main_ctx, index_ctx) = load.slow_read_sums(layer);
        let mut attn = (main_ctx * layer.attn_flops_decode as f64
            + index_ctx * layer.index_flops as f64)
            * per;
        if prefill > 0 {
            let (n, c0) = (prefill as f64, state.prefill_context as f64);
            attn += layer.prefill_pairs(n, c0) * layer.attn_flops_prefill as f64
                + (n * c0 + n * n / 2.0) * layer.index_flops as f64;
        }
        attn += (n_decode + prefill as f64) * layer.state_flops as f64;
        attn /= f64::from(plan.tp);
        // LoRA: shrink and expand, 2 FLOPs per element per token.
        let gemm = 2.0 * load.slow_tokens * (mm + Self::lora_elements(layer, plan)) + expert_flops;
        let dec = n_decode / load.slow_tokens.max(1.0);
        // Attention multiplies activations (Q) with K/V rather than low-bit weights: run it at
        // the activation format's peak when the device lists it (never faster than GEMM peak).
        let peaks = &self.mv.m.device.compute.peak_flops_per_s;
        let attn_peak = peaks
            .get(&plan.act_format)
            .or_else(|| peaks.get(&plan.act_format.unscaled()))
            .map_or(peak, |v| v.get())
            .min(peak);
        gemm * dec / (peak * eff.decode)
            + gemm * (1.0 - dec) / (peak * eff.prefill)
            + attn / (attn_peak * eff.attention)
    }

    fn sync_time_with_load(
        &self,
        layer: &Layer,
        plan: &Plan,
        load: &StepLoad,
        busiest: f64,
    ) -> Result<f64, CostError> {
        #[allow(clippy::cast_precision_loss)]
        let h = self.model.hidden as f64;
        let ab = fmt_bytes(plan.act_format);
        let ep_moe = layer.moe.is_some() && plan.expert_parallel;
        let mut total = 0.0;
        if plan.tp > 1 {
            let (alpha, beta) = self.mv.level_for(plan.tp)?;
            // One all-reduce after attention and one after a TP-sharded FFN (none with expert
            // parallelism, whose all-to-all is below); a half layer (attention-FFN
            // disaggregation) has only its own.
            let n = f64::from(u8::from(layer.has_attention()))
                + f64::from(u8::from(layer.has_ffn() && !ep_moe));
            total += n * allreduce(load.slow_tokens * h * ab, plan.tp, alpha, beta);
        }
        if ep_moe {
            let ep = Self::ep_size(plan);
            let (alpha, beta) = self.mv.level_for(ep)?;
            let recv = load.ep_tokens * busiest * h * ab * f64::from(ep - 1) / f64::from(ep);
            total += 2.0 * (alpha + recv / beta);
        }
        Ok(total)
    }

    fn layer_cost_with_load(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        load: &StepLoad,
        lp: Option<&BTreeMap<String, Fractions>>,
        hal: bool,
    ) -> Result<(LayerCost, bool), CostError> {
        let mut reads = self.dense_and_kv_reads_indexed(layer, plan, state, load, lp)?;
        let (mut t_cold, mut cold, mut busiest) = (0.0, false, 0.0);
        if let Some(moe) = layer.moe {
            let (_, b, tc, c) =
                self.moe_metrics(moe, plan, state, load.ep_tokens, Some(&mut reads), lp)?;
            busiest = b;
            t_cold = tc;
            cold = c;
        }
        let (t_read, read_kind) = self.read_time_indexed(plan, &reads);
        let t_comp = self.compute_time_with_load(layer, plan, state, load, busiest);
        let t_sync = self.sync_time_with_load(layer, plan, load, busiest)?;
        let overhead = if self.mv.m.cost_kind == CostKind::Dataflow {
            0.0
        } else {
            self.calib.overhead_layer_s
        };
        let t_layer = t_read.max(t_comp) + overhead + t_cold + t_sync;
        let bottleneck = if t_cold > t_read.max(t_comp) {
            "cold_expert".to_owned()
        } else if t_comp > t_read {
            "compute".to_owned()
        } else {
            match read_kind {
                BottleneckKind::None => "none".to_owned(),
                BottleneckKind::Path(pi) => format!("read:{}", self.mv.m.device.paths[pi].id),
                BottleneckKind::Node(ni) => format!("node:{}", self.mv.m.shared_nodes[ni].id),
            }
        };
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

    fn layer_weight_bytes_indexed(
        &self,
        layer: &Layer,
        plan: &Plan,
        lp: Option<&BTreeMap<String, Fractions>>,
        used: &mut [f64],
    ) {
        let wb = fmt_bytes(plan.weight_format);
        let lora = Self::lora_stored_bytes(layer, plan);
        if lora > 0.0 {
            for (tier, f) in self.fractions_lp(plan, "attn_qkv", lp) {
                let ti = self.mv.tier_index(tier).expect("validated tier");
                used[ti] += lora * f;
            }
        }
        for t in &layer.tensors {
            if t.shard != Shard::Expert {
                #[allow(clippy::cast_precision_loss)]
                let b = (t.params * t.count) as f64 * layer.shard_factor(t, plan.tp) * wb;
                for (tier, f) in self.fractions_lp(plan, class_name(t.class), lp) {
                    let ti = self.mv.tier_index(tier).expect("validated tier");
                    used[ti] += b * f;
                }
                continue;
            }
            let moe = layer.moe.expect("expert tensor in a MoE layer");
            let ep = Self::ep_size(plan);
            #[allow(clippy::cast_precision_loss)]
            let per = t.params as f64
                * fmt_bytes(plan.experts_format())
                * if ep > 1 {
                    1.0
                } else {
                    1.0 / f64::from(plan.tp)
                };
            match &plan.expert_tiers {
                None => {
                    let n = f64::from(Self::expert_slots(moe, plan));
                    for (tier, f) in self.fractions_lp(plan, "expert", lp) {
                        let ti = self.mv.tier_index(tier).expect("validated tier");
                        used[ti] += n * per * f;
                    }
                }
                Some(tiers) => {
                    let local_count = (moe.experts as usize) / (ep as usize)
                        + usize::from(!(moe.experts as usize).is_multiple_of(ep as usize));
                    for t_name in &tiers[..local_count] {
                        let ti = self.mv.tier_index(t_name).expect("validated tier");
                        used[ti] += per;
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
        let nt = self.mv.m.device.tiers.len();
        let last = sizes.len() - 1;
        let lp_map = self.resolve_layer_placements(plan);
        let mut out = Vec::with_capacity(sizes.len());
        let mut start = 0usize;
        for (s, n) in sizes.iter().enumerate() {
            let mut used = vec![0.0; nt];
            for (offset, layer) in self.model.layers[start..start + *n as usize]
                .iter()
                .enumerate()
            {
                let lp = lp_map.get(start + offset);
                self.layer_weight_bytes_indexed(layer, plan, lp, &mut used);
            }
            start += *n as usize;
            if s == 0 && self.model.holds_embedding {
                let bytes = emb + self.vision_bytes(plan);
                for (tier, f) in self.fractions(plan, "embedding", None) {
                    let ti = self.mv.tier_index(tier).expect("validated tier");
                    used[ti] += bytes * f;
                }
            }
            if s == last && self.model.holds_head && !self.tied_shared(plan) {
                for (tier, f) in self.fractions(plan, "lm_head", None) {
                    let ti = self.mv.tier_index(tier).expect("validated tier");
                    used[ti] += emb * f;
                }
            }
            let map: TierMap = self
                .mv
                .m
                .device
                .tiers
                .iter()
                .zip(used)
                .map(|(t, v)| (t.name.clone(), v))
                .collect();
            out.push(map);
        }
        Ok(out)
    }

    /// Usable bytes per tier in tier order (without cloning tier names).
    pub(crate) fn tier_limits_vec(&self) -> Vec<f64> {
        self.mv
            .m
            .device
            .tiers
            .iter()
            .map(|t| {
                let r = self
                    .calib
                    .reserve_fraction
                    .get(t.kind.as_str())
                    .copied()
                    .unwrap_or(0.0);
                t.capacity_bytes.get() * (1.0 - r)
            })
            .collect()
    }

    /// Usable bytes per tier (capacity less the calibrated reserve).
    pub(crate) fn tier_limits(&self) -> Vec<(String, f64)> {
        self.mv
            .m
            .device
            .tiers
            .iter()
            .map(|t| {
                let r = self
                    .calib
                    .reserve_fraction
                    .get(t.kind.as_str())
                    .copied()
                    .unwrap_or(0.0);
                (t.name.clone(), t.capacity_bytes.get() * (1.0 - r))
            })
            .collect()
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

    fn head_time_with_load(&self, plan: &Plan, load: &StepLoad) -> Result<f64, CostError> {
        if !self.model.holds_head {
            return Ok(0.0);
        }
        #[allow(clippy::cast_precision_loss)]
        let (v, h) = (self.model.vocab as f64, self.model.hidden as f64);
        let b = v * h * fmt_bytes(plan.weight_format) / f64::from(plan.tp);
        let mut t_read = 0.0;
        let is_imc = self.mv.m.cost_kind == CostKind::InMemoryCompute;
        for (tier, f) in self.fractions(plan, "lm_head", None) {
            let ti = self.mv.tier_index(tier)?;
            if is_imc && ti == 0 {
                continue;
            }
            t_read += b * f / self.mv.tier_bw_vec[ti];
        }
        let flops = 2.0 * load.max_tokens * v * h / f64::from(plan.tp);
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
        let nt = self.mv.m.device.tiers.len();
        let lp = if plan.layer_placement.is_empty() {
            None
        } else {
            plan.layer_placement.get(&layer.index.to_string())
        };
        let mut w_vec = vec![0.0; nt];
        self.layer_weight_bytes_indexed(layer, plan, lp, &mut w_vec);
        let load = StepLoad::new(state, plan);
        let kv = f64::from(plan.groups_in_flight) * load.stored_bytes(layer, state, plan);
        let mut k_vec = vec![0.0; nt];
        for (tier, f) in self.fractions_lp(plan, "kv", lp) {
            let ti = self.mv.tier_index(tier).expect("validated tier");
            k_vec[ti] += kv * f;
        }
        let w = self
            .mv
            .m
            .device
            .tiers
            .iter()
            .zip(w_vec)
            .map(|(t, v)| (t.name.clone(), v))
            .collect();
        let k = self
            .mv
            .m
            .device
            .tiers
            .iter()
            .zip(k_vec)
            .map(|(t, v)| (t.name.clone(), v))
            .collect();
        Ok((w, k))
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

    /// Placement-independent terms of one layer using a precomputed [`StepLoad`].
    /// When `need_stored` is false (for `split_bound`), skips computing stored bytes.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn layer_terms_with_load(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        load: &StepLoad,
        need_stored: bool,
    ) -> Result<LayerTerms, CostError> {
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
        let kv_read = load.kv_read_bytes(layer, state, plan);
        let kv_stored = if need_stored {
            f64::from(plan.groups_in_flight) * load.stored_bytes(layer, state, plan)
        } else {
            0.0
        };
        let (mut e_read, mut e_stored, mut busiest) = (0.0, 0.0, 0.0);
        if let Some(moe) = layer.moe {
            // Note: `layer_terms` ignores `plan.expert_tiers` (uses total slowest-device read).
            let ep_u32 = Self::ep_size(plan);
            let ep = ep_u32 as usize;
            let pop = Self::checked_popularity(moe, state)?;
            let per_e = moe.params_per_expert as f64
                * fmt_bytes(plan.experts_format())
                * if ep_u32 > 1 {
                    1.0
                } else {
                    1.0 / f64::from(plan.tp)
                };
            if plan.redundant_experts == 0 {
                let e = moe.experts as usize;
                match pop {
                    None => {
                        e_read = experts::uniform_contiguous_expected_max(
                            e,
                            moe.top_k,
                            ep,
                            load.ep_tokens,
                            self.calib.rho,
                            per_e,
                        );
                        busiest = e.div_ceil(ep) as f64 * (f64::from(moe.top_k) / e as f64);
                    }
                    Some(p) => {
                        e_read = experts::contiguous_expected_max(
                            p,
                            ep,
                            load.ep_tokens,
                            self.calib.rho,
                            per_e,
                        );
                        busiest = experts::busiest_contiguous(p, ep);
                    }
                }
            } else {
                let e = moe.experts as usize;
                let uniform_p: Vec<f64>;
                let p: &[f64] = if let Some(p) = pop {
                    p
                } else {
                    uniform_p = vec![f64::from(moe.top_k) / e as f64; e];
                    &uniform_p
                };
                let groups = Self::expert_devices(moe, plan, p)?;
                let (mu, var) = experts::device_moments(
                    &groups,
                    p,
                    load.ep_tokens,
                    self.calib.rho,
                    per_e,
                    None,
                );
                e_read = expected_max_normal(&mu, &var);
                busiest = experts::busiest(&groups, p);
            }
            if need_stored {
                e_stored = f64::from(Self::expert_slots(moe, plan)) * per_e;
            }
        }
        let t_comp = self.compute_time_with_load(layer, plan, state, load, busiest);
        let overhead = if self.mv.m.cost_kind == CostKind::Dataflow {
            0.0
        } else {
            self.calib.overhead_layer_s
        };
        let t_const = self.sync_time_with_load(layer, plan, load, busiest)? + overhead;
        let requests = load.slow_count() as f64 + if load.slow_prefill { 1.0 } else { 0.0 };
        let lora_read = Self::lora_read_bytes(layer, plan, requests);
        let lora_stored = if need_stored {
            Self::lora_stored_bytes(layer, plan)
        } else {
            0.0
        };
        Ok(LayerTerms {
            read: [dense + lora_read, e_read, kv_read],
            stored: [dense + lora_stored, e_stored, kv_stored],
            t_comp,
            t_const,
        })
    }

    /// Placement-independent terms of one layer on the busiest device (`placement.rs` uses
    /// them as MILP coefficients). Matches the reference `layer_terms`.
    ///
    /// # Errors
    /// If the state is inconsistent with the model (expert popularity).
    pub fn layer_terms(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
    ) -> Result<LayerTerms, CostError> {
        let load = StepLoad::new(state, plan);
        self.layer_terms_with_load(layer, plan, state, &load, true)
    }

    /// LM head terms using a precomputed [`StepLoad`].
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn head_terms_with_load(&self, plan: &Plan, load: &StepLoad) -> (f64, f64, f64) {
        let v = if self.model.holds_head {
            self.model.vocab as f64
        } else {
            0.0
        };
        let h = self.model.hidden as f64;
        let bytes = v * h * fmt_bytes(plan.weight_format) / f64::from(plan.tp);
        let max_tok = load.max_tokens;
        let flops = 2.0 * max_tok * v * h / f64::from(plan.tp);
        let comp = flops
            / (self.mv.peak(self.compute_format(plan))
                * self.mv.m.device.compute.efficiency.decode);
        (bytes, comp, max_tok)
    }

    /// LM head terms: `(bytes per device, compute seconds, max query tokens on a rank)`.
    pub fn head_terms(&self, plan: &Plan, state: &State) -> (f64, f64, f64) {
        let load = StepLoad::new(state, plan);
        self.head_terms_with_load(plan, &load)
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
            let ti = self.mv.tier_index(tier)?;
            read += bytes * f / self.mv.tier_bw_vec[ti];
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
        let load = StepLoad::new(&draft, plan);
        let mut per_pass = 0.0;
        for m in &self.model.mtp_layers {
            let lp = if plan.layer_placement.is_empty() {
                None
            } else {
                plan.layer_placement.get(&m.index.to_string())
            };
            per_pass += self
                .layer_cost_with_load(m, plan, &draft, &load, lp, hal)?
                .0
                .t_layer;
        }
        per_pass += self.head_time_with_load(plan, &load)?;
        Ok(f64::from(state.spec_k) * per_pass)
    }

    /// Pipeline hop time using a precomputed [`StepLoad`].
    pub(crate) fn hop_time_with_load(
        &self,
        plan: &Plan,
        load: &StepLoad,
    ) -> Result<f64, CostError> {
        if plan.pp <= 1 {
            return Ok(0.0);
        }
        let (a, b) = self.mv.level_for(2 * plan.tp * plan.dp)?;
        #[allow(clippy::cast_precision_loss)]
        let h = self.model.hidden as f64;
        Ok(a + load.max_tokens * h * fmt_bytes(plan.act_format) / b)
    }

    /// Pipeline hop time between stages (§5), zero without PP.
    ///
    /// # Errors
    /// If the stage group is larger than the machine.
    pub fn hop_time(&self, plan: &Plan, state: &State) -> Result<f64, CostError> {
        if plan.pp <= 1 {
            return Ok(0.0);
        }
        let load = StepLoad::new(state, plan);
        self.hop_time_with_load(plan, &load)
    }

    /// Resolve `plan.layer_placement` string keys once into per-layer borrowed references and
    /// deduplicated integer IDs (0 = no override, 1.. = unique placement maps).
    fn resolve_layer_placements<'p>(&self, plan: &'p Plan) -> LayerPlacements<'p> {
        let nl = self.model.layers.len();
        if plan.layer_placement.is_empty() || nl == 0 {
            return LayerPlacements {
                id_of: Vec::new(),
                unique: Vec::new(),
            };
        }
        let base_idx = self.model.layers[0].index;
        let contiguous = self
            .model
            .layers
            .iter()
            .enumerate()
            .all(|(pos, l)| l.index == base_idx + u32::try_from(pos).unwrap_or(u32::MAX));
        let mut id_of = vec![0usize; nl];
        let mut unique: Vec<&'p BTreeMap<String, Fractions>> = Vec::new();
        let mut dedup_map: Option<HashMap<PlacementKey, usize>> = None;
        for (k, v) in &plan.layer_placement {
            if k.is_empty()
                || (k.len() > 1 && k.starts_with('0'))
                || !k.bytes().all(|b| b.is_ascii_digit())
            {
                continue;
            }
            let Ok(idx) = k.parse::<u32>() else {
                continue;
            };
            let pos = if contiguous {
                let Some(off) = idx.checked_sub(base_idx) else {
                    continue;
                };
                if (off as usize) >= nl {
                    continue;
                }
                off as usize
            } else if let Some(p) = self.model.layers.iter().position(|l| l.index == idx) {
                p
            } else {
                continue;
            };
            let uid = if let Some(map) = &mut dedup_map {
                let key = placement_key(v);
                *map.entry(key).or_insert_with(|| {
                    unique.push(v);
                    unique.len()
                })
            } else if let Some(i) = unique.iter().position(|u| **u == *v) {
                i + 1
            } else {
                unique.push(v);
                let id = unique.len();
                if id == 16 {
                    let mut map = HashMap::with_capacity(plan.layer_placement.len());
                    for (i, u) in unique.iter().enumerate() {
                        map.insert(placement_key(u), i + 1);
                    }
                    dedup_map = Some(map);
                }
                id
            };
            id_of[pos] = uid;
        }
        LayerPlacements { id_of, unique }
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

    #[allow(clippy::too_many_lines)]
    fn step_inner(&self, plan: &Plan, state: &State, hal: bool) -> Result<StepResult, CostError> {
        self.validate_plan(plan)?;
        if plan.devices() > self.mv.m.device_count {
            return Err(CostError::Plan(format!(
                "plan uses {} devices; machine has {}",
                plan.devices(),
                self.mv.m.device_count
            )));
        }
        let nl = self.model.layers.len();
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(nl as u32)?;
        let load = StepLoad::new(state, plan);
        let lp_map = self.resolve_layer_placements(plan);
        let n_types = self.unique_layers.len();
        let n_lps = lp_map.unique.len() + 1;
        let nt = self.mv.m.device.tiers.len();

        // Cache keyed by integer `(type_id, lp_id)`: stores `(LayerCost, not_ok, cap_bytes[0..nt])`.
        let mut cache: Vec<Option<(LayerCost, bool, Vec<f64>)>> = vec![None; n_types * n_lps];
        let mut costs = Vec::with_capacity(nl);
        let mut engine_ok = true;
        let mut stage_times = Vec::with_capacity(sizes.len());
        let mut worst = vec![0.0_f64; nt];
        let mut used = vec![0.0_f64; nt];
        #[allow(clippy::cast_precision_loss)]
        let emb = (self.model.vocab * self.model.hidden) as f64 * fmt_bytes(plan.weight_format)
            / f64::from(plan.tp);
        let last = sizes.len() - 1;
        let mut pos = 0usize;
        for (s, &n) in sizes.iter().enumerate() {
            let mut total = 0.0;
            used.fill(0.0);
            for _ in 0..n as usize {
                let layer = &self.model.layers[pos];
                let tid = self.layer_type_id[pos];
                let lid = lp_map.id_of(pos);
                let slot = tid * n_lps + lid;
                if cache[slot].is_none() {
                    let lp = lp_map.by_id(lid);
                    let (c, not_ok) =
                        self.layer_cost_with_load(layer, plan, state, &load, lp, hal)?;
                    let mut cap = vec![0.0; nt];
                    self.layer_weight_bytes_indexed(layer, plan, lp, &mut cap);
                    let kv =
                        f64::from(plan.groups_in_flight) * load.stored_bytes(layer, state, plan);
                    for (tier, f) in self.fractions_lp(plan, "kv", lp) {
                        let ti = self.mv.tier_index(tier).expect("validated tier");
                        cap[ti] += kv * f;
                    }
                    cache[slot] = Some((c, not_ok, cap));
                }
                let (c, not_ok, cap) = cache[slot].as_ref().expect("populated above");
                costs.push(LayerCost {
                    index: layer.index,
                    ..c.clone()
                });
                engine_ok &= !*not_ok;
                total += c.t_layer;
                for t in 0..nt {
                    used[t] += cap[t];
                }
                pos += 1;
            }
            if s == 0 && self.model.holds_embedding {
                let bytes = emb + self.vision_bytes(plan);
                for (tier, f) in self.fractions(plan, "embedding", None) {
                    let ti = self.mv.tier_index(tier).expect("validated tier");
                    used[ti] += bytes * f;
                }
            }
            if s == last && self.model.holds_head {
                total += self.head_time_with_load(plan, &load)?;
                if !self.tied_shared(plan) {
                    for (tier, f) in self.fractions(plan, "lm_head", None) {
                        let ti = self.mv.tier_index(tier).expect("validated tier");
                        used[ti] += emb * f;
                    }
                }
            }
            for t in 0..nt {
                worst[t] = worst[t].max(used[t]);
            }
            stage_times.push(total);
        }
        let t_draft = self.draft_time(plan, state, hal)?;
        if let Some(last_st) = stage_times.last_mut() {
            *last_st += t_draft;
        }
        let t_encoder = self.encoder_time(plan, state)?;
        stage_times[0] += t_encoder;
        let g = f64::from(plan.groups_in_flight);
        #[allow(clippy::cast_precision_loss)]
        let t_cpu = self.calib.c0_s + self.calib.c1_s * state.batch() as f64;
        let hop = self.hop_time_with_load(plan, &load)?;
        let pp_hops = if plan.pp > 1 {
            f64::from(plan.pp - 1) * hop + hop
        } else {
            0.0
        };
        let loop_t = stage_times.iter().sum::<f64>() + pp_hops + t_cpu;
        let max_stage = stage_times
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let cycle = (g * max_stage).max(g * t_cpu).max(loop_t);
        let tps = state.tokens_per_step()?;
        let limit_vec = self.tier_limits_vec();
        let feasible = worst
            .iter()
            .zip(&limit_vec)
            .all(|(&u, &l)| u <= l * (1.0 + 1e-9));
        let mut capacity_used = BTreeMap::new();
        let mut capacity_limit = BTreeMap::new();
        for (i, t) in self.mv.m.device.tiers.iter().enumerate() {
            capacity_used.insert(t.name.clone(), worst[i]);
            capacity_limit.insert(t.name.clone(), limit_vec[i]);
        }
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
            capacity_used,
            capacity_limit,
            realisable_engine: engine_ok,
            padding_waste: 0.0,
            t_encoder,
        })
    }
}

#[derive(Clone, Copy)]
enum BottleneckKind {
    None,
    Path(usize),
    Node(usize),
}

struct LayerPlacements<'p> {
    id_of: Vec<usize>,
    unique: Vec<&'p BTreeMap<String, Fractions>>,
}

impl<'p> LayerPlacements<'p> {
    fn id_of(&self, pos: usize) -> usize {
        if self.id_of.is_empty() {
            0
        } else {
            self.id_of[pos]
        }
    }

    fn by_id(&self, id: usize) -> Option<&'p BTreeMap<String, Fractions>> {
        if id == 0 {
            None
        } else {
            Some(self.unique[id - 1])
        }
    }

    fn get(&self, pos: usize) -> Option<&'p BTreeMap<String, Fractions>> {
        self.by_id(self.id_of(pos))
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

/// Hashable, exact form of one layer's placement (fractions by their bit patterns).
type PlacementKey = Vec<(String, String, u64)>;

fn placement_key(lp: &BTreeMap<String, Fractions>) -> PlacementKey {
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
