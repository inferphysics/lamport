//! The decode step (`cost-model.md` §2–§6, §14). A line-by-line port of the reference
//! `CostModel`; see `tests/golden.rs`.
//!
//! Complexity per step: O(distinct layers × (tensors + tiers + experts·G)) where G = 4097 is the
//! expected-maximum grid, plus O(layers × tiers) for capacity. Identical layers with identical
//! placement are costed once.

use std::collections::BTreeMap;

use crate::machine::{CostKind, Machine, NumFormat};
use crate::model::TensorClass;

use super::activation::{OuterNorms, PrefillCost};
use super::experts;
use super::inventory::{Inventory, Layer, MoeShape, Shard};
use super::stats::{
    expected_max_normal, expected_max_normal_from_groups, expected_padded_row_ratio,
    marlin_block_m, touched_probability,
};
use super::{
    Calib, CostError, ExpertRowPadding, Fractions, LayerCost, MachineView, Plan, PrefillAllreduce,
    State, StepResult,
};

pub(crate) type UniformEmaxCache = std::collections::HashMap<[(u64, u64, i32); 2], f64>;

// Compute the moments for every plan as usual. When scoring splits the caller owns
// the table; placement and its workers later share that same search's frozen entries.
pub(super) enum UniformMemo<'a> {
    Populate(&'a mut UniformEmaxCache),
    Reuse(&'a UniformEmaxCache),
}

#[derive(Clone, Copy)]
struct LayerInputs<'a> {
    load: &'a StepLoad,
    emax: Option<&'a UniformEmaxCache>,
}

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
        TensorClass::HashTable => "hash_table",
        TensorClass::Norm => "norm",
        TensorClass::MtpProj => "mtp_proj",
    }
}

fn fmt_bytes(f: NumFormat) -> f64 {
    f.bits() / 8.0
}

/// Accumulate `x` `n` times in left-to-right order, matching `Iterator::sum` on repeated values.
#[inline]
fn sum_repeated(x: f64, n: usize) -> f64 {
    let mut acc = 0.0;
    for _ in 0..n {
        acc += x;
    }
    acc
}

/// Inline insertion-ordered index accumulator (preserves insertion order for tie labels,
/// zero heap allocation for machines with <= 16 tiers/paths/nodes).
struct IndexedAccum {
    entries: [(usize, f64); 16],
    len: usize,
    overflow: Vec<(usize, f64)>,
}

impl Default for IndexedAccum {
    fn default() -> Self {
        Self {
            entries: [(0, 0.0); 16],
            len: 0,
            overflow: Vec::new(),
        }
    }
}

impl IndexedAccum {
    fn add(&mut self, idx: usize, v: f64) {
        for e in &mut self.entries[..self.len] {
            if e.0 == idx {
                e.1 += v;
                return;
            }
        }
        for e in &mut self.overflow {
            if e.0 == idx {
                e.1 += v;
                return;
            }
        }
        if self.len < self.entries.len() {
            self.entries[self.len] = (idx, v);
            self.len += 1;
        } else {
            self.overflow.push((idx, v));
        }
    }

    fn iter(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.entries[..self.len]
            .iter()
            .copied()
            .chain(self.overflow.iter().copied())
    }
}

/// Format a `u32` layer index into a stack buffer without heap allocation.
fn fmt_u32(mut n: u32, buf: &mut [u8; 10]) -> &str {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    // SAFETY-free ASCII decode (all bytes are b'0'..=b'9').
    std::str::from_utf8(&buf[i..]).expect("ascii digits")
}

/// Bit-exact equality for per-layer placement override maps.
fn lp_eq(a: Option<&BTreeMap<String, Fractions>>, b: Option<&BTreeMap<String, Fractions>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => {
            if std::ptr::eq(x, y) {
                return true;
            }
            if x.len() != y.len() {
                return false;
            }
            x.iter().zip(y.iter()).all(|((kc, fx), (ky, fy))| {
                kc == ky
                    && fx.len() == fy.len()
                    && fx
                        .iter()
                        .zip(fy.iter())
                        .all(|((t1, v1), (t2, v2))| t1 == t2 && v1.to_bits() == v2.to_bits())
            })
        }
        _ => false,
    }
}

/// Precomputed DP-rank load for one `(state, plan)` pair, shared across all layers of a step.
pub(crate) struct StepLoad {
    /// When all contexts in `state` are equal: `(ctx_val, slowest_rank_len)`.
    uniform: Option<(f64, usize)>,
    /// Per-DP-rank contexts (only populated when `uniform` is `None`).
    ranks: Vec<Vec<f64>>,
    /// Index of the slowest DP rank inside `ranks` (0 when `uniform` is `Some`).
    slow_idx: usize,
    /// Query tokens on the slowest DP rank.
    tokens: f64,
    /// Total tokens across all DP ranks (for EP expert touches).
    ep_tokens: f64,
    /// Largest query-token count across DP ranks.
    pub(crate) max_tok: f64,
    /// True when the slowest DP rank also processes a prefill chunk.
    prefill: bool,
}

impl StepLoad {
    #[allow(clippy::cast_precision_loss, clippy::float_cmp)]
    pub(crate) fn new(state: &State, plan: &Plan) -> Self {
        let dp = plan.dp as usize;
        let per = 1 + u64::from(state.spec_k);
        let n = state.contexts.len();
        let all_equal = n == 0 || {
            let c0 = state.contexts[0];
            state.contexts[1..]
                .iter()
                .all(|&c| c.to_bits() == c0.to_bits())
        };
        if all_equal {
            let c0 = if n == 0 { 0.0 } else { state.contexts[0] };
            let r0 = n.div_ceil(dp);
            let tokens = (r0 as u64 * per + state.prefill_tokens) as f64;
            let ep_tokens = (n as u64 * per + state.prefill_tokens) as f64;
            let prefill = tokens > r0 as f64 * per as f64;
            return Self {
                uniform: Some((c0, r0)),
                ranks: Vec::new(),
                slow_idx: 0,
                tokens,
                ep_tokens,
                max_tok: tokens,
                prefill,
            };
        }
        let ranks = CostModel::rank_contexts(state, plan);
        let mut best = 0usize;
        let mut best_tok = (ranks[0].len() as u64 * per + state.prefill_tokens) as f64;
        let mut best_sum: f64 = ranks[0].iter().sum();
        let mut ep_tokens = best_tok;
        let mut max_tok = best_tok;
        for (r, rc) in ranks.iter().enumerate().skip(1) {
            let tok = (rc.len() as u64 * per) as f64;
            let sum: f64 = rc.iter().sum();
            ep_tokens += tok;
            max_tok = max_tok.max(tok);
            if tok > best_tok || (tok == best_tok && sum > best_sum) {
                best = r;
                best_tok = tok;
                best_sum = sum;
            }
        }
        let prefill = best_tok > ranks[best].len() as f64 * per as f64;
        Self {
            uniform: None,
            ranks,
            slow_idx: best,
            tokens: best_tok,
            ep_tokens,
            max_tok,
            prefill,
        }
    }

    fn slow_len(&self) -> usize {
        match self.uniform {
            Some((_, r0)) => r0,
            None => self.ranks[self.slow_idx].len(),
        }
    }
}

/// Layers with the same costs can share a cache entry and placement symmetry constraints.
/// Only prefill distinguishes decoder blocks by their activation streams.
#[derive(Debug)]
pub(super) struct LayerGroups {
    pub(super) ids: Vec<usize>,
    pub(super) unique: Vec<usize>,
}

impl LayerGroups {
    fn new(model: &Inventory, profile: bool) -> Self {
        let mut unique: Vec<usize> = Vec::new();
        let mut ids = Vec::with_capacity(model.layers.len());
        for (idx, layer) in model.layers.iter().enumerate() {
            let id = unique
                .iter()
                .position(|&u| same_layer_structure(&model.layers[u], layer, profile))
                .unwrap_or_else(|| {
                    unique.push(idx);
                    unique.len() - 1
                });
            ids.push(id);
        }
        Self { ids, unique }
    }
}

/// The cost model for one (model, machine) pair.
#[derive(Debug)]
pub struct CostModel<'a> {
    /// Optional activation profile and rate resolved once per machine.
    prefill_cost: Option<PrefillCost>,
    /// The first tier alone (default placement).
    first_only: Fractions,
    groups: LayerGroups,
    prefill_groups: Option<LayerGroups>,
    /// Usable capacity bytes per tier, in tier order.
    tier_limits_by_idx: Vec<f64>,
    /// The model.
    pub model: &'a Inventory,
    /// The machine.
    pub mv: MachineView<'a>,
    /// Calibration.
    pub calib: Calib,
    /// The draft model's cost model, when the model has one (`Inventory::draft`).
    draft_cm: Option<Box<CostModel<'a>>>,
}

/// The drafter of speculative decoding (`cost-model.md` §5): a separate draft model, else the
/// model's MTP layers.
pub(crate) struct Drafter<'c, 'a> {
    /// The cost model its layers are costed with (the draft model's, or this one's for MTP).
    pub(crate) cm: &'c CostModel<'a>,
    /// Its layers, run in sequence once per draft pass.
    pub(crate) layers: &'a [Layer],
    /// A draft model has its own embedding and head; MTP layers share the target's head.
    pub(crate) own_head: bool,
}

/// Why a speculative step can't be costed without a drafter.
const NO_DRAFTER: &str = "speculative decoding needs a drafter: this model has no MTP layers, \
                          so give a draft model";

impl<'a> CostModel<'a> {
    /// Build a cost model.
    pub fn new(model: &'a Inventory, machine: &'a Machine, calib: Calib) -> Self {
        let mv = MachineView::new(machine);
        let first_only = [(mv.first_tier().to_owned(), 1.0)].into_iter().collect();
        let prefill_cost = PrefillCost::new(calib.prefill_profile, machine);
        let tier_limits_by_idx: Vec<f64> =
            mv.m.device
                .tiers
                .iter()
                .map(|t| {
                    let r = calib
                        .reserve_fraction
                        .get(t.kind.as_str())
                        .copied()
                        .unwrap_or(0.0);
                    t.capacity_bytes.get() * (1.0 - r)
                })
                .collect();
        let draft_cm = model
            .draft
            .as_deref()
            .map(|d| Box::new(CostModel::new(d, machine, calib.clone())));
        Self {
            prefill_cost,
            first_only,
            groups: LayerGroups::new(model, false),
            prefill_groups: prefill_cost.map(|_| LayerGroups::new(model, true)),
            tier_limits_by_idx,
            model,
            mv,
            calib,
            draft_cm,
        }
    }

    /// The drafter, if the model has one: its draft model, else its MTP layers.
    pub(crate) fn drafter(&self) -> Option<Drafter<'_, 'a>> {
        if let Some(d) = &self.draft_cm {
            Some(Drafter {
                cm: d,
                layers: &d.model.layers,
                own_head: true,
            })
        } else if self.model.mtp_layers.is_empty() {
            None
        } else {
            Some(Drafter {
                cm: self,
                layers: &self.model.mtp_layers,
                own_head: false,
            })
        }
    }

    /// The plan the drafter runs with. With a `draft` placement (from the placement solver or
    /// the user), all of the drafter's weights and KV sit there; a draft model's head and
    /// embedding too, while MTP layers read the target's head. Without one, MTP layers keep the
    /// plan's class placements, as before; a draft model takes the default placement. Either
    /// way it runs on the last stage at the plan's TP and DP.
    pub(crate) fn drafter_plan(plan: &Plan, own_head: bool) -> std::borrow::Cow<'_, Plan> {
        use std::borrow::Cow;
        let draft = plan.placement.get("draft");
        if !own_head && draft.is_none() {
            return Cow::Borrowed(plan);
        }
        let mut p = Plan {
            layer_placement: BTreeMap::new(),
            pp: 1,
            stage_layers: None,
            expert_tiers: if own_head {
                None
            } else {
                plan.expert_tiers.clone()
            },
            ..plan.clone()
        };
        if let Some(f) = draft {
            p.default_placement = Some(f.clone());
            p.placement
                .retain(|class, _| !own_head && class.as_str() == "lm_head");
        } else {
            p.placement.clear();
        }
        Cow::Owned(p)
    }

    /// The state a draft pass sees: every request's context, one token each.
    fn drafter_state(state: &State, own_head: bool) -> State {
        State {
            contexts: state.contexts.clone(),
            expert_popularity: if own_head {
                None
            } else {
                state.expert_popularity.clone()
            },
            ..State::default()
        }
    }

    /// Bytes per tier the drafter stores on the last stage when speculating: its weights and
    /// its KV for every request, and a draft model's embedding and head. Empty without
    /// speculation or before the last stage.
    ///
    /// # Errors
    /// If speculating without a drafter.
    pub(crate) fn drafter_capacity_adds(
        &self,
        plan: &Plan,
        state: &State,
    ) -> Result<Vec<(usize, f64)>, CostError> {
        if state.spec_k == 0 || !self.model.holds_head {
            return Ok(Vec::new());
        }
        let d = self
            .drafter()
            .ok_or_else(|| CostError::State(NO_DRAFTER.into()))?;
        let dplan = Self::drafter_plan(plan, d.own_head);
        let dstate = Self::drafter_state(state, d.own_head);
        let load = StepLoad::new(&dstate, &dplan);
        let mut adds = Vec::new();
        for m in d.layers {
            let lp = Self::layer_override(&dplan, Some(m.index));
            adds.extend(d.cm.layer_capacity_adds(m, &dplan, lp, &load, &dstate));
        }
        if d.own_head {
            let bytes = d.cm.draft_vocab_bytes(&dplan);
            for (tier, f) in d.cm.fractions(&dplan, "lm_head", None) {
                adds.push((self.mv.tier_idx(tier)?, bytes * f));
            }
        }
        Ok(adds)
    }

    /// Per-pass terms of the drafter at `state`, for the placement solver: bytes read and
    /// stored per class (a draft model's head counted as weights), compute and constant time.
    /// `None` without speculation or before the last stage.
    ///
    /// # Errors
    /// If speculating without a drafter.
    pub(crate) fn drafter_terms(
        &self,
        plan: &Plan,
        state: &State,
    ) -> Result<Option<(LayerTerms, bool)>, CostError> {
        if state.spec_k == 0 || !self.model.holds_head {
            return Ok(None);
        }
        let d = self
            .drafter()
            .ok_or_else(|| CostError::State(NO_DRAFTER.into()))?;
        let dplan = Self::drafter_plan(plan, d.own_head);
        let dstate = Self::drafter_state(state, d.own_head);
        let load = StepLoad::new(&dstate, &dplan);
        let mut sum = LayerTerms {
            read: [0.0; 3],
            stored: [0.0; 3],
            t_comp: 0.0,
            t_const: 0.0,
        };
        for m in d.layers {
            let lt = d.cm.layer_terms_with_load(m, &dplan, &dstate, &load)?;
            for c in 0..3 {
                sum.read[c] += lt.read[c];
                sum.stored[c] += lt.stored[c];
            }
            sum.t_comp += lt.t_comp;
            sum.t_const += lt.t_const;
        }
        if d.own_head {
            let (bytes, comp, _) = d.cm.head_terms_with_load(&dplan, &load);
            sum.read[0] += bytes;
            sum.stored[0] += d.cm.draft_vocab_bytes(&dplan);
            sum.t_comp += comp;
        }
        Ok(Some((sum, d.own_head)))
    }

    fn activation_cost(&self, state: &State) -> Option<PrefillCost> {
        self.prefill_cost.filter(|profile| profile.applies(state))
    }

    pub(super) fn layer_groups(&self, state: &State) -> &LayerGroups {
        if self.activation_cost(state).is_some()
            && let Some(groups) = &self.prefill_groups
        {
            return groups;
        }
        &self.groups
    }

    pub(crate) fn tier_limits_slice(&self) -> &[f64] {
        &self.tier_limits_by_idx
    }

    fn layer_override(plan: &Plan, layer: Option<u32>) -> Option<&BTreeMap<String, Fractions>> {
        match layer {
            Some(l) if !plan.layer_placement.is_empty() => {
                let mut buf = [0u8; 10];
                plan.layer_placement.get(fmt_u32(l, &mut buf))
            }
            _ => None,
        }
    }

    fn fractions_with_lp<'p>(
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
        self.fractions_with_lp(plan, class, Self::layer_override(plan, layer))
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
        if let Some(sd) = plan.software_dequant
            && !(sd.is_finite() && sd > 0.0 && sd <= 1.0)
        {
            return Err(CostError::Plan(format!(
                "software_dequant {sd} is not in (0, 1]"
            )));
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

    fn validate_popularity<'s>(
        layer: &Layer,
        state: &'s State,
    ) -> Result<Option<&'s [f64]>, CostError> {
        let moe = layer
            .moe
            .as_ref()
            .ok_or_else(|| CostError::State("not a MoE layer".into()))?;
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

    fn rank_contexts(state: &State, plan: &Plan) -> Vec<Vec<f64>> {
        let mut c = state.contexts.clone();
        c.sort_by(|a, b| b.total_cmp(a));
        let dp = plan.dp as usize;
        (0..dp)
            .map(|r| c.iter().skip(r).step_by(dp).copied().collect())
            .collect()
    }

    /// KV and recurrent-state bytes one layer keeps on one device of the busiest DP rank, per
    /// in-flight group: its requests' (windowed) KV and one recurrent state each, plus the
    /// prefill in progress.
    #[allow(clippy::cast_precision_loss)]
    fn stored_bytes_with_load(layer: &Layer, load: &StepLoad, state: &State, plan: &Plan) -> f64 {
        let kv_byte = fmt_bytes(plan.kv_format);
        let st = layer.state_bytes(fmt_bytes(plan.states_format()));
        let (mut busiest, max_n) = if let Some((c0, r0)) = load.uniform {
            let n = r0 as f64;
            (
                sum_repeated(layer.stored_kv_elements(c0), r0) * kv_byte + n * st,
                n,
            )
        } else {
            let b = load
                .ranks
                .iter()
                .map(|r| {
                    r.iter().map(|&c| layer.stored_kv_elements(c)).sum::<f64>() * kv_byte
                        + r.len() as f64 * st
                })
                .fold(f64::NEG_INFINITY, f64::max);
            let n = load.ranks.iter().map(Vec::len).max().unwrap_or(0) as f64;
            (b, n)
        };
        if let Some(reserve) = &state.kv_reserve {
            // The rank's requests are a random draw, not the batch's quantiles: hold the
            // quantile of their stored elements (this layer's window, chunk or compressor applied).
            let q = if layer.window.is_none() && layer.chunk.is_none() && layer.compressed.is_none()
            {
                reserve.context_sum_quantile(max_n) * layer.kv_elements_per_token as f64
            } else {
                reserve.sum_quantile(max_n, |c| layer.stored_kv_elements(c))
            };
            busiest = busiest.max(q * kv_byte + max_n * st);
        }
        let prefill = if state.prefill_tokens > 0 { st } else { 0.0 }
            + layer.stored_kv_elements((state.prefill_context + state.prefill_tokens) as f64)
                * kv_byte;
        (busiest + prefill) * layer.kv_share(plan.tp)
    }

    /// KV and recurrent-state bytes one layer reads in a step on one device, for requests at
    /// contexts `load` plus (if `load.prefill`) the prefill chunk's cached context: the attended
    /// main KV, the indexer keys of every token, and each request's state read and written back.
    #[allow(clippy::cast_precision_loss)]
    fn kv_read_bytes_with_load(layer: &Layer, load: &StepLoad, state: &State, plan: &Plan) -> f64 {
        let pre = if load.prefill {
            state.prefill_context as f64
        } else {
            0.0
        };
        let one = |c: f64| -> (f64, f64) {
            match layer.compressed {
                // Compressed layers (DeepSeek-V4): `eff_read` entries of the window/compressed
                // main cache (`main_kv` elements each) and the compressed index entries scored
                // (`index_kv` elements each); the entry widths come from the layer's cache shape.
                Some(_) => (layer.eff_read(c), layer.index_read_tokens(c)),
                None => (layer.eff_read(c), c),
            }
        };
        let (main, index, req_base) = if let Some((c0, r0)) = load.uniform {
            let n = r0 as f64;
            let (m0, i0) = one(c0);
            let (mp, ip) = one(pre);
            (sum_repeated(m0, r0) + mp, sum_repeated(i0, r0) + ip, n)
        } else {
            let ctx = &load.ranks[load.slow_idx];
            let (mut m, mut ix) = (0.0, 0.0);
            for &c in ctx {
                let (a, b) = one(c);
                m += a;
                ix += b;
            }
            let (mp, ip) = one(pre);
            (m + mp, ix + ip, ctx.len() as f64)
        };
        let requests = req_base + if load.prefill { 1.0 } else { 0.0 };
        ((main * layer.main_kv() as f64 + index * layer.index_kv as f64)
            * fmt_bytes(plan.kv_format)
            + 2.0 * requests * layer.state_bytes(fmt_bytes(plan.states_format())))
            * layer.kv_share(plan.tp)
    }

    fn dense_and_kv_reads(
        &self,
        layer: &Layer,
        plan: &Plan,
        lp: Option<&BTreeMap<String, Fractions>>,
        state: &State,
        load: &StepLoad,
    ) -> Result<IndexedAccum, CostError> {
        let bound = self.mv.weights_bound();
        let wb = fmt_bytes(plan.weight_format);
        let mut dense = IndexedAccum::default();
        for t in &layer.tensors {
            if t.shard == Shard::Expert || t.class == TensorClass::HashTable {
                continue;
            }
            #[allow(clippy::cast_precision_loss)]
            let b = (t.params * t.count) as f64 * layer.shard_factor(t, plan.tp) * wb;
            for (tier, f) in self.fractions_with_lp(plan, class_name(t.class), lp) {
                dense.add(self.mv.tier_idx(tier)?, b * f);
            }
        }
        let mut reads = IndexedAccum::default();
        for (ti, b) in dense.iter() {
            if !(bound && ti == 0) {
                reads.add(ti, b);
            }
        }
        let kv = Self::kv_read_bytes_with_load(layer, load, state, plan);
        for (tier, f) in self.fractions_with_lp(plan, "kv", lp) {
            reads.add(self.mv.tier_idx(tier)?, kv * f);
        }
        #[allow(clippy::cast_precision_loss)]
        let requests = load.slow_len() as f64 + if load.prefill { 1.0 } else { 0.0 };
        let lora = Self::lora_read_bytes(layer, plan, requests);
        if lora > 0.0 {
            for (tier, f) in self.fractions_with_lp(plan, "attn_qkv", lp) {
                let ti = self.mv.tier_idx(tier)?;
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

    /// Expected expert reads of the slowest EP device for an unmasked expert set.
    fn expert_emax_unmasked_cached(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        ep_tokens: f64,
        per_expert: f64,
        cache: Option<UniformMemo<'_>>,
    ) -> Result<f64, CostError> {
        let moe = layer.moe.expect("caller checked");
        let ep = Self::ep_size(plan) as usize;
        let pop = Self::validate_popularity(layer, state)?;
        let rho = self.calib.rho;
        if plan.redundant_experts == 0 {
            if let Some(p) = pop {
                let (mu, var) = experts::device_moments_contiguous(
                    moe.experts as usize,
                    ep,
                    p,
                    ep_tokens,
                    rho,
                    per_expert,
                    None,
                );
                return Ok(expected_max_normal(&mu, &var));
            }
            let groups = experts::uniform_contiguous_groups(
                moe.experts as usize,
                ep,
                f64::from(moe.top_k),
                ep_tokens,
                rho,
                per_expert,
            );
            if let Some(c) = cache
                && groups.len() <= 2
            {
                let mut key = [(0u64, 0u64, 0i32); 2];
                for (i, &(m, v, cnt)) in groups.iter().enumerate() {
                    key[i] = (m.to_bits(), v.to_bits(), cnt);
                }
                let evaluate = || expected_max_normal_from_groups(&groups);
                return Ok(match c {
                    UniformMemo::Populate(map) => *map.entry(key).or_insert_with(evaluate),
                    UniformMemo::Reuse(map) => map.get(&key).copied().unwrap_or_else(evaluate),
                });
            }
            return Ok(expected_max_normal_from_groups(&groups));
        }
        let owned;
        let p: &[f64] = if let Some(s) = pop {
            s
        } else {
            let u = f64::from(moe.top_k) / f64::from(moe.experts);
            owned = vec![u; moe.experts as usize];
            &owned
        };
        let groups = Self::expert_devices(moe, plan, p)?;
        let (mu, var) = experts::device_moments(&groups, p, ep_tokens, rho, per_expert, None);
        Ok(expected_max_normal(&mu, &var))
    }

    pub(super) fn layer_terms_with_load_cached(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        load: &StepLoad,
        cache: Option<UniformMemo<'_>>,
    ) -> Result<LayerTerms, CostError> {
        #[allow(clippy::cast_precision_loss)]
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
        let kv_read = Self::kv_read_bytes_with_load(layer, load, state, plan);
        let kv_stored = f64::from(plan.groups_in_flight)
            * Self::stored_bytes_with_load(layer, load, state, plan);
        let (mut e_read, mut e_stored) = (0.0, 0.0);
        if let Some(moe) = layer.moe {
            let ep = Self::ep_size(plan);
            let per_e = self.expert_elements(moe, plan)
                * fmt_bytes(plan.experts_format())
                * if ep > 1 {
                    1.0
                } else {
                    1.0 / f64::from(plan.tp)
                };
            e_read =
                self.expert_emax_unmasked_cached(layer, plan, state, load.ep_tokens, per_e, cache)?;
            e_stored = f64::from(Self::expert_slots(moe, plan)) * per_e;
        }
        let t_comp = self.compute_time(layer, plan, state, load)?;
        let overhead = self.layer_overhead(layer, plan, state, load);
        let t_const = self.sync_time(layer, plan, state, load)?
            + overhead
            + self.expert_dispatch_time(layer, plan, state, load.ep_tokens)?;
        #[allow(clippy::cast_precision_loss)]
        let requests = load.slow_len() as f64 + if load.prefill { 1.0 } else { 0.0 };
        let lora_read = Self::lora_read_bytes(layer, plan, requests);
        let lora_stored = Self::lora_stored_bytes(layer, plan);
        Ok(LayerTerms {
            read: [dense + lora_read, e_read, kv_read],
            stored: [dense + lora_stored, e_stored, kv_stored],
            t_comp,
            t_const,
        })
    }

    pub(super) fn outer_norms(&self, plan: &Plan, state: &State, load: &StepLoad) -> OuterNorms {
        if load.prefill
            && let Some(profile) = self.activation_cost(state)
        {
            return profile.outer_norms(self.model, plan, state.prefill_tokens);
        }
        OuterNorms::default()
    }

    // The same serial work goes into the step, the placement objective and the search
    // bounds. Use the actual prefill rank and the final chunk size, never its prefix.
    fn layer_overhead(&self, layer: &Layer, plan: &Plan, state: &State, load: &StepLoad) -> f64 {
        if self.mv.m.cost_kind == CostKind::Dataflow {
            return 0.0;
        }
        let fixed = self.calib.overhead_layer_s;
        if load.prefill
            && let Some(profile) = self.activation_cost(state)
        {
            return fixed + profile.layer(layer, self.model.hidden, plan, state);
        }
        fixed
    }

    /// Expert dispatch time of one MoE layer (#358): `expert_slot_s` per routed-expert slot on
    /// the device, for kernels that visit every slot, plus `expert_active_s` per active expert on
    /// the busiest device. Both are calibrated per engine and zero by default.
    fn expert_dispatch_time(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        ep_tokens: f64,
    ) -> Result<f64, CostError> {
        let Some(moe) = layer.moe else {
            return Ok(0.0);
        };
        let (slot, active) = (self.calib.expert_slot_s, self.calib.expert_active_s);
        let mut t = slot * f64::from(Self::expert_slots(moe, plan));
        if active > 0.0 {
            t += active * self.expert_emax_unmasked(layer, plan, state, ep_tokens, 1.0)?;
        }
        Ok(t)
    }

    fn expert_emax_unmasked(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        ep_tokens: f64,
        per_expert: f64,
    ) -> Result<f64, CostError> {
        self.expert_emax_unmasked_cached(layer, plan, state, ep_tokens, per_expert, None)
    }

    /// Adds expected expert reads of the slowest EP device; returns `(t_cold, uses_cold)`.
    fn expert_reads(
        &self,
        layer: &Layer,
        plan: &Plan,
        lp: Option<&BTreeMap<String, Fractions>>,
        state: &State,
        inputs: LayerInputs<'_>,
        reads: &mut IndexedAccum,
    ) -> Result<(f64, bool), CostError> {
        let ep_tokens = inputs.load.ep_tokens;
        let moe = layer.moe.expect("caller checked");
        let ep = Self::ep_size(plan);
        #[allow(clippy::cast_precision_loss)]
        let mut per_expert = self.expert_elements(moe, plan) * fmt_bytes(plan.experts_format());
        if ep == 1 {
            per_expert /= f64::from(plan.tp);
        }
        let bound = self.mv.weights_bound();
        let Some(tier_of) = &plan.expert_tiers else {
            let emax = self.expert_emax_unmasked_cached(
                layer,
                plan,
                state,
                ep_tokens,
                per_expert,
                inputs.emax.map(UniformMemo::Reuse),
            )?;
            for (tier, f) in self.fractions_with_lp(plan, "expert", lp) {
                let ti = self.mv.tier_idx(tier)?;
                if !(bound && ti == 0) {
                    reads.add(ti, emax * f);
                }
            }
            return Ok((0.0, false));
        };
        if tier_of.len() != moe.experts as usize {
            return Err(CostError::Plan(
                "expert_tiers must name a tier for every routed expert".into(),
            ));
        }
        let pop = Self::validate_popularity(layer, state)?;
        let owned;
        let p: &[f64] = if let Some(s) = pop {
            s
        } else {
            let u = f64::from(moe.top_k) / f64::from(moe.experts);
            owned = vec![u; moe.experts as usize];
            &owned
        };
        let rho = self.calib.rho;
        let pt: Vec<f64> = p
            .iter()
            .map(|&x| touched_probability(x, ep_tokens, rho))
            .collect();
        let groups = Self::expert_devices(moe, plan, p)?;
        let first = self.mv.first_tier();
        let slowest = |mask: &dyn Fn(usize) -> bool| {
            let (mu, var) =
                experts::device_moments(&groups, p, ep_tokens, rho, per_expert, Some(mask));
            expected_max_normal(&mu, &var)
        };
        let mut tiers: Vec<&String> = tier_of.iter().collect();
        tiers.sort();
        tiers.dedup();
        let (mut t_cold, mut cold) = (0.0, false);
        for tier in tiers {
            let emax = slowest(&|e| &tier_of[e] == tier);
            if tier == first {
                if !bound {
                    reads.add(0, emax);
                }
                continue;
            }
            cold = true;
            let ti = self.mv.tier_idx(tier)?;
            let lat = self.mv.path_latency_idx(self.mv.tier_path_idx(ti));
            let none: f64 = (0..pt.len())
                .filter(|&e| &tier_of[e] == tier)
                .map(|e| 1.0 - pt[e])
                .product();
            t_cold += (1.0 - none) * lat + emax / self.mv.tier_bw_idx(ti);
        }
        Ok((t_cold, cold))
    }

    fn read_time(&self, plan: &Plan, reads: &IndexedAccum) -> (f64, String) {
        let mut path_time = IndexedAccum::default();
        let mut path_bytes = IndexedAccum::default();
        for (ti, nbytes) in reads.iter() {
            let pi = self.mv.tier_path_idx(ti);
            path_time.add(pi, nbytes / self.mv.tier_bw_idx(ti));
            path_bytes.add(pi, nbytes);
        }
        let mut best = 0.0;
        let mut best_path: Option<usize> = None;
        let mut best_node: Option<usize> = None;
        let mut node_bytes = IndexedAccum::default();
        for ((pi, secs), (_, pb)) in path_time.iter().zip(path_bytes.iter()) {
            let lat = self.mv.path_latency_idx(pi);
            if outranks(secs + lat, best) {
                best_path = Some(pi);
            }
            best = best.max(secs + lat);
            for &ni in self.mv.path_via_idx(pi) {
                node_bytes.add(ni, pb);
            }
        }
        for (ni, nbytes) in node_bytes.iter() {
            let n = &self.mv.m.shared_nodes[ni];
            let secs = nbytes * self.mv.node_sharers(n, plan.devices()) / n.bytes_per_s.get();
            if outranks(secs, best) {
                best_node = Some(ni);
                best_path = None;
            }
            best = best.max(secs);
        }
        let label = if let Some(ni) = best_node {
            format!("node:{}", self.mv.m.shared_nodes[ni].id)
        } else if let Some(pi) = best_path {
            format!("read:{}", self.mv.m.device.paths[pi].id)
        } else {
            "none".to_owned()
        };
        (best, label)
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
    fn busiest_load(layer: &Layer, plan: &Plan, state: &State) -> Result<f64, CostError> {
        let moe = layer.moe.expect("caller checked");
        let ep = Self::ep_size(plan) as usize;
        let pop = Self::validate_popularity(layer, state)?;
        if plan.redundant_experts == 0 {
            if let Some(p) = pop {
                return Ok(experts::busiest_contiguous(moe.experts as usize, ep, p));
            }
            let max_per_dev = (moe.experts as usize).div_ceil(ep);
            let p = f64::from(moe.top_k) / f64::from(moe.experts);
            return Ok(sum_repeated(p, max_per_dev));
        }
        let owned;
        let p: &[f64] = if let Some(s) = pop {
            s
        } else {
            let u = f64::from(moe.top_k) / f64::from(moe.experts);
            owned = vec![u; moe.experts as usize];
            &owned
        };
        Ok(experts::busiest(&Self::expert_devices(moe, plan, p)?, p))
    }

    /// Peak compute for a weight format, applying `software_dequant` when the format is narrower
    /// than the fallback compute format and absent from `peak_flops_per_s`.
    fn weight_peak(&self, fmt: NumFormat, cap: Option<f64>, software_dequant: Option<f64>) -> f64 {
        let peaks = &self.mv.m.device.compute.peak_flops_per_s;
        let native = peaks.contains_key(&fmt) || peaks.contains_key(&fmt.unscaled());
        if native {
            let p = self.mv.peak(fmt);
            return match cap {
                Some(c) => p.min(c),
                None => p,
            };
        }
        let (fallback_fmt, mut p) = if let Some(v) = peaks.get(&NumFormat::Bf16) {
            (NumFormat::Bf16, v.get())
        } else {
            peaks
                .iter()
                .map(|(&k, v)| (k, v.get()))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .expect("validated non-empty peaks")
        };
        if let Some(c) = cap {
            p = p.min(c);
        }
        if fmt.bits() < fallback_fmt.bits()
            && let Some(factor) = software_dequant
        {
            p *= factor;
        }
        p
    }

    fn dense_peak(&self, plan: &Plan) -> f64 {
        plan.compute_format.map_or_else(
            || self.weight_peak(plan.weight_format, None, plan.software_dequant),
            |cf| self.mv.peak(cf),
        )
    }

    fn native_fp4_prefill(&self, plan: &Plan, state: &State) -> bool {
        matches!(plan.weight_format, NumFormat::Nvfp4 | NumFormat::Mxfp4)
            && plan.act_format == NumFormat::Bf16
            && plan.compute_format.is_none()
            && self.activation_cost(state).is_some()
            && self.compute_format(plan).unscaled() == NumFormat::Fp4
    }

    #[allow(clippy::cast_precision_loss)]
    fn compute_time(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        load: &StepLoad,
    ) -> Result<f64, CostError> {
        let peaks = &self.mv.m.device.compute.peak_flops_per_s;
        let peak = self.dense_peak(plan);
        let act_peak = peaks
            .get(&plan.act_format)
            .or_else(|| peaks.get(&plan.act_format.unscaled()))
            .map_or(peak, |v| v.get());
        let expert_peak = if plan.compute_format.is_some() {
            peak
        } else {
            let ef = plan.experts_format();
            if ef == plan.weight_format {
                peak
            } else {
                let cap = (ef.bits() < plan.act_format.bits()).then_some(act_peak);
                self.weight_peak(ef, cap, plan.software_dequant)
            }
        };
        let eff = self.mv.m.device.compute.efficiency;
        let mm: f64 = layer
            .tensors
            .iter()
            .filter(|t| {
                t.shard != Shard::Expert
                    && !matches!(t.class, TensorClass::Norm | TensorClass::HashTable)
            })
            .map(|t| t.params as f64 * layer.shard_factor(t, plan.tp))
            .sum();
        let mut expert_flops = 0.0;
        if let Some(moe) = layer.moe {
            let moe_tokens = if Self::ep_size(plan) > 1 {
                let busiest = Self::busiest_load(layer, plan, state)?;
                expert_flops = 2.0 * load.ep_tokens * busiest * self.expert_elements(moe, plan);
                load.ep_tokens
            } else {
                expert_flops =
                    2.0 * load.tokens * f64::from(moe.top_k) * self.expert_elements(moe, plan)
                        / f64::from(plan.tp);
                load.tokens
            };
            if let Some(ExpertRowPadding::Marlin) = plan.expert_row_padding {
                let pop = Self::validate_popularity(layer, state)?;
                let block_m = marlin_block_m(moe_tokens, moe.top_k, moe.experts);
                expert_flops *=
                    expected_padded_row_ratio(moe_tokens, pop, moe.experts, moe.top_k, block_m);
            }
        }
        let per = f64::from(1 + state.spec_k);
        let n_decode = load.slow_len() as f64 * per;
        let prefill = if load.prefill {
            state.prefill_tokens
        } else {
            0
        };
        let (eff_sum, ctx_sum) = if let Some((c0, r0)) = load.uniform {
            (sum_repeated(layer.eff_read(c0), r0), sum_repeated(c0, r0))
        } else {
            let ctx = &load.ranks[load.slow_idx];
            (
                ctx.iter().map(|&c| layer.eff_read(c)).sum::<f64>(),
                ctx.iter().sum::<f64>(),
            )
        };
        // Compressed layers (DeepSeek-V4): the CSA indexer scores the compressed index entries
        // (`ratio` tokens each), so its scoring count is the entries, not every token.
        let index_decode = match layer.compressed {
            Some(_) if layer.topk.is_some() => {
                if let Some((c0, r0)) = load.uniform {
                    sum_repeated(layer.index_read_tokens(c0), r0)
                } else {
                    load.ranks[load.slow_idx]
                        .iter()
                        .map(|&c| layer.index_read_tokens(c))
                        .sum::<f64>()
                }
            }
            _ => ctx_sum,
        };
        let mut attn = (eff_sum * layer.attn_flops_decode as f64
            + index_decode * layer.index_flops as f64)
            * per;
        if prefill > 0 {
            let (n, c0) = (prefill as f64, state.prefill_context as f64);
            attn += layer.prefill_pairs(n, c0) * layer.attn_flops_prefill as f64
                + index_prefill_queries(n, c0, layer) * layer.index_flops as f64;
        }
        attn += (n_decode + prefill as f64) * layer.state_flops as f64;
        attn /= f64::from(plan.tp);
        // LoRA: shrink and expand, 2 FLOPs per element per token.
        let dense_gemm = 2.0 * load.tokens * (mm + Self::lora_elements(layer, plan));
        let dec = n_decode / load.tokens.max(1.0);
        // Attention multiplies activations (Q) with K/V rather than low-bit weights: run it at
        // the activation format's peak when the device lists it (never faster than GEMM peak).
        let attn_peak = act_peak.min(peak);
        let gemm_time = |flops: f64, p: f64| {
            flops * dec / (p * eff.decode) + flops * (1.0 - dec) / (p * eff.prefill)
        };
        let mut dense_time = gemm_time(dense_gemm, peak);
        if prefill > 0 && self.native_fp4_prefill(plan, state) {
            // Cap only base prompt GEMMs. Packing is already in the activation streams.
            // B200 width differences give 0.497 of peak. See fp4_prefill.py for MXFP4.
            let rate = eff.prefill.min(0.50);
            dense_time += 2.0 * prefill as f64 * mm / peak * (rate.recip() - eff.prefill.recip());
        }
        Ok(dense_time + gemm_time(expert_flops, expert_peak) + attn / (attn_peak * eff.attention))
    }

    fn sync_time(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        load: &StepLoad,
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
            let bytes = load.tokens * h * ab;
            let mut reduction = allreduce(bytes, plan.tp, alpha, beta);
            if load.prefill
                && plan.act_format == NumFormat::Bf16
                && let Some(fabric) = plan.prefill_allreduce
                && self.activation_cost(state).is_some()
            {
                #[allow(clippy::cast_precision_loss)]
                let prompt = state.prefill_tokens as f64 * h * ab;
                let decode = bytes - prompt;
                if let Some(extra) = fabric.increment(plan.tp, decode, prompt, beta) {
                    // One collective. Keep the calibrated decode cost, including a single
                    // startup for an all-prompt batch (allreduce(0) = alpha).
                    reduction = allreduce(decode, plan.tp, alpha, beta) + extra;
                }
            }
            total += n * reduction;
        }
        if ep_moe {
            let ep = Self::ep_size(plan);
            let (alpha, beta) = self.mv.level_for(ep)?;
            let busiest = Self::busiest_load(layer, plan, state)?;
            let recv = load.ep_tokens * busiest * h * ab * f64::from(ep - 1) / f64::from(ep);
            total += 2.0 * (alpha + recv / beta);
        }
        Ok(total)
    }

    fn layer_cost(
        &self,
        layer: &Layer,
        plan: &Plan,
        lp: Option<&BTreeMap<String, Fractions>>,
        state: &State,
        inputs: LayerInputs<'_>,
        hal: bool,
    ) -> Result<(LayerCost, bool), CostError> {
        let load = inputs.load;
        let mut reads = self.dense_and_kv_reads(layer, plan, lp, state, load)?;
        let (mut t_cold, mut cold) = (0.0, false);
        if layer.moe.is_some() {
            (t_cold, cold) = self.expert_reads(layer, plan, lp, state, inputs, &mut reads)?;
        }
        let (t_read, mut bottleneck) = self.read_time(plan, &reads);
        let t_comp = self.compute_time(layer, plan, state, load)?;
        if t_comp > t_read {
            bottleneck = "compute".into();
        }
        let t_sync = self.sync_time(layer, plan, state, load)?;
        let overhead = self.layer_overhead(layer, plan, state, load);
        let t_layer = t_read.max(t_comp)
            + overhead
            + t_cold
            + t_sync
            + self.expert_dispatch_time(layer, plan, state, load.ep_tokens)?;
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

    fn for_each_layer_weight_add(
        &self,
        layer: &Layer,
        plan: &Plan,
        lp: Option<&BTreeMap<String, Fractions>>,
        mut add: impl FnMut(usize, f64),
    ) {
        let wb = fmt_bytes(plan.weight_format);
        let lora = Self::lora_stored_bytes(layer, plan);
        if lora > 0.0 {
            for (tier, f) in self.fractions_with_lp(plan, "attn_qkv", lp) {
                add(self.mv.tier_idx(tier).expect("validated tier"), lora * f);
            }
        }
        for t in &layer.tensors {
            if t.shard != Shard::Expert {
                #[allow(clippy::cast_precision_loss)]
                let b = (t.params * t.count) as f64 * layer.shard_factor(t, plan.tp) * wb;
                for (tier, f) in self.fractions_with_lp(plan, class_name(t.class), lp) {
                    add(self.mv.tier_idx(tier).expect("validated tier"), b * f);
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
                    for (tier, f) in self.fractions_with_lp(plan, "expert", lp) {
                        add(self.mv.tier_idx(tier).expect("validated tier"), n * per * f);
                    }
                }
                Some(tiers) => {
                    let n0 = (moe.experts as usize).div_ceil(ep as usize);
                    for tier in &tiers[..n0] {
                        add(self.mv.tier_idx(tier).expect("validated tier"), per);
                    }
                }
            }
        }
    }

    fn layer_weight_bytes_idx(
        &self,
        layer: &Layer,
        plan: &Plan,
        lp: Option<&BTreeMap<String, Fractions>>,
        used: &mut [f64],
    ) {
        self.for_each_layer_weight_add(layer, plan, lp, |ti, b| used[ti] += b);
    }

    /// Ordered `(tier_idx, bytes)` capacity additions for one layer (weights, then KV),
    /// matching the exact accumulation order of per-layer capacity summation.
    fn layer_capacity_adds(
        &self,
        layer: &Layer,
        plan: &Plan,
        lp: Option<&BTreeMap<String, Fractions>>,
        load: &StepLoad,
        state: &State,
    ) -> Vec<(usize, f64)> {
        let mut adds = Vec::with_capacity(layer.tensors.len() + 2);
        self.for_each_layer_weight_add(layer, plan, lp, |ti, b| adds.push((ti, b)));
        let kv = f64::from(plan.groups_in_flight)
            * Self::stored_bytes_with_load(layer, load, state, plan);
        for (tier, f) in self.fractions_with_lp(plan, "kv", lp) {
            adds.push((self.mv.tier_idx(tier).expect("validated tier"), kv * f));
        }
        adds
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
        let (emb, head) = self.vocab_bytes(plan, plan.weight_format);
        let nt = self.mv.num_tiers();
        let last = sizes.len() - 1;
        let mut out = Vec::with_capacity(sizes.len());
        let mut start = 0usize;
        for (s, n) in sizes.iter().enumerate() {
            let mut used = vec![0.0; nt];
            for layer in &self.model.layers[start..start + *n as usize] {
                let lp = Self::layer_override(plan, Some(layer.index));
                self.layer_weight_bytes_idx(layer, plan, lp, &mut used);
            }
            start += *n as usize;
            if s == 0 && self.model.holds_embedding {
                let bytes = emb + self.vision_bytes(plan);
                for (tier, f) in self.fractions(plan, "embedding", None) {
                    used[self.mv.tier_idx(tier).expect("validated tier")] += bytes * f;
                }
            }
            if s == last && self.model.holds_head && !self.tied_shared(plan) {
                for (tier, f) in self.fractions(plan, "lm_head", None) {
                    used[self.mv.tier_idx(tier).expect("validated tier")] += head * f;
                }
            }
            out.push(
                self.mv
                    .tier_order()
                    .zip(used)
                    .map(|(t, v)| (t.to_owned(), v))
                    .collect(),
            );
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
            .zip(&self.tier_limits_by_idx)
            .map(|(t, &lim)| (t.name.clone(), lim))
            .collect()
    }

    /// The tied LM head shares the embedding's storage: one stage holds both.
    pub(crate) fn tied_shared(&self, plan: &Plan) -> bool {
        self.model.tied && plan.pp == 1 && self.model.holds_embedding && self.model.holds_head
    }

    /// Per-device input and output tensors. Only the output can have a bias.
    #[allow(clippy::cast_precision_loss)]
    fn vocab_bytes(&self, plan: &Plan, format: NumFormat) -> (f64, f64) {
        let bytes =
            |width| (self.model.vocab * width) as f64 * fmt_bytes(format) / f64::from(plan.tp);
        (bytes(self.model.hidden), bytes(self.model.head_width))
    }

    fn draft_vocab_bytes(&self, plan: &Plan) -> f64 {
        let (emb, head) = self.vocab_bytes(plan, plan.weight_format);
        if self.model.tied { head } else { head + emb }
    }

    /// Embedding (plus vision encoder) bytes per device, when this model holds them.
    pub(crate) fn embedding_bytes(&self, plan: &Plan) -> f64 {
        if !self.model.holds_embedding {
            return 0.0;
        }
        self.vocab_bytes(plan, plan.weight_format).0 + self.vision_bytes(plan)
    }

    /// vLLM's vocab-parallel embedding reduces every input position. After the
    /// projection each TP rank needs all vocabulary shards for the selected rows.
    fn vocab_sync(&self, plan: &Plan, tokens: f64, rows: f64) -> Result<f64, CostError> {
        if plan.tp == 1 || rows == 0.0 {
            return Ok(0.0);
        }
        let (alpha, beta) = self.mv.level_for(plan.tp)?;
        let ab = fmt_bytes(plan.act_format);
        #[allow(clippy::cast_precision_loss)]
        let (h, v) = (self.model.hidden as f64, self.model.vocab as f64);
        let mut t = 0.0;
        if self.model.holds_embedding {
            t += allreduce(tokens * h * ab, plan.tp, alpha, beta);
        }
        if self.model.holds_head {
            // Ring all-gather: one local shard per hop, no reduction pass.
            let n = f64::from(plan.tp);
            t += (n - 1.0) * (alpha + rows * v * ab / n / beta);
        }
        Ok(t)
    }

    fn head_time_with_load(&self, plan: &Plan, load: &StepLoad) -> Result<f64, CostError> {
        self.projection_time(
            plan,
            plan.weight_format,
            self.dense_peak(plan),
            load.max_tok,
        )
    }

    fn projection_time(
        &self,
        plan: &Plan,
        format: NumFormat,
        peak: f64,
        rows: f64,
    ) -> Result<f64, CostError> {
        if !self.model.holds_head {
            return Ok(0.0);
        }
        #[allow(clippy::cast_precision_loss)]
        let (v, h) = (self.model.vocab as f64, self.model.head_width as f64);
        let b = v * h * fmt_bytes(format) / f64::from(plan.tp);
        let mut t_read = 0.0;
        let imc = self.mv.m.cost_kind == CostKind::InMemoryCompute;
        for (tier, f) in self.fractions(plan, "lm_head", None) {
            let ti = self.mv.tier_idx(tier)?;
            if imc && ti == 0 {
                continue;
            }
            t_read += b * f / self.mv.tier_bw_idx(ti);
        }
        let flops = 2.0 * rows * v * h / f64::from(plan.tp);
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
        let nt = self.mv.num_tiers();
        let lp = Self::layer_override(plan, Some(layer.index));
        let mut w = vec![0.0; nt];
        self.layer_weight_bytes_idx(layer, plan, lp, &mut w);
        let load = StepLoad::new(state, plan);
        let kv = f64::from(plan.groups_in_flight)
            * Self::stored_bytes_with_load(layer, &load, state, plan);
        let mut k = vec![0.0; nt];
        for (tier, f) in self.fractions_with_lp(plan, "kv", lp) {
            k[self.mv.tier_idx(tier).expect("validated tier")] += kv * f;
        }
        let w_map = self
            .mv
            .tier_order()
            .zip(w)
            .map(|(n, v)| (n.to_owned(), v))
            .collect();
        let k_map = self
            .mv
            .tier_order()
            .zip(k)
            .map(|(n, v)| (n.to_owned(), v))
            .collect();
        Ok((w_map, k_map))
    }

    /// The effective placement of one layer: class → tier fractions for every class present.
    pub fn layer_placement(&self, layer: &Layer, plan: &Plan) -> BTreeMap<String, Fractions> {
        let lp = Self::layer_override(plan, Some(layer.index));
        let mut out = BTreeMap::new();
        for t in &layer.tensors {
            let c = class_name(t.class);
            out.entry(c.to_owned())
                .or_insert_with(|| self.fractions_with_lp(plan, c, lp).clone());
        }
        out.insert("kv".into(), self.fractions_with_lp(plan, "kv", lp).clone());
        out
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
        self.layer_terms_with_load(layer, plan, state, &load)
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn layer_terms_with_load(
        &self,
        layer: &Layer,
        plan: &Plan,
        state: &State,
        load: &StepLoad,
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
        let kv_read = Self::kv_read_bytes_with_load(layer, load, state, plan);
        let kv_stored = f64::from(plan.groups_in_flight)
            * Self::stored_bytes_with_load(layer, load, state, plan);
        let (mut e_read, mut e_stored) = (0.0, 0.0);
        if let Some(moe) = layer.moe {
            let ep = Self::ep_size(plan);
            let per_e = self.expert_elements(moe, plan)
                * fmt_bytes(plan.experts_format())
                * if ep > 1 {
                    1.0
                } else {
                    1.0 / f64::from(plan.tp)
                };
            e_read = self.expert_emax_unmasked(layer, plan, state, load.ep_tokens, per_e)?;
            e_stored = f64::from(Self::expert_slots(moe, plan)) * per_e;
        }
        let t_comp = self.compute_time(layer, plan, state, load)?;
        let overhead = self.layer_overhead(layer, plan, state, load);
        let t_const = self.sync_time(layer, plan, state, load)?
            + overhead
            + self.expert_dispatch_time(layer, plan, state, load.ep_tokens)?;
        let requests = load.slow_len() as f64 + if load.prefill { 1.0 } else { 0.0 };
        let lora_read = Self::lora_read_bytes(layer, plan, requests);
        let lora_stored = Self::lora_stored_bytes(layer, plan);
        Ok(LayerTerms {
            read: [dense + lora_read, e_read, kv_read],
            stored: [dense + lora_stored, e_stored, kv_stored],
            t_comp,
            t_const,
        })
    }

    /// LM head terms: `(bytes per device, compute seconds, max query tokens on a rank)`.
    pub fn head_terms(&self, plan: &Plan, state: &State) -> (f64, f64, f64) {
        let load = StepLoad::new(state, plan);
        self.head_terms_with_load(plan, &load)
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn head_terms_with_load(&self, plan: &Plan, load: &StepLoad) -> (f64, f64, f64) {
        let v = if self.model.holds_head {
            self.model.vocab as f64
        } else {
            0.0
        };
        let h = self.model.head_width as f64;
        let bytes = v * h * fmt_bytes(plan.weight_format) / f64::from(plan.tp);
        let max_tok = load.max_tok;
        let flops = 2.0 * max_tok * v * h / f64::from(plan.tp);
        let comp = flops / (self.dense_peak(plan) * self.mv.m.device.compute.efficiency.decode);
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
            let ti = self.mv.tier_idx(tier)?;
            read += bytes * f / self.mv.tier_bw_idx(ti);
        }
        Ok(comp.max(read))
    }

    /// Speculative drafts (§5): `k_s` sequential passes of the drafter (the draft model's
    /// layers and head, else the MTP layers and the shared head), on the last stage.
    fn draft_time(&self, plan: &Plan, state: &State, hal: bool) -> Result<f64, CostError> {
        if state.spec_k == 0 || !self.model.holds_head {
            return Ok(0.0);
        }
        let d = self
            .drafter()
            .ok_or_else(|| CostError::State(NO_DRAFTER.into()))?;
        let dplan = Self::drafter_plan(plan, d.own_head);
        let draft = Self::drafter_state(state, d.own_head);
        let draft_load = StepLoad::new(&draft, &dplan);
        let mut per_pass = 0.0;
        for m in d.layers {
            let lp = Self::layer_override(&dplan, Some(m.index));
            per_pass +=
                d.cm.layer_cost(
                    m,
                    &dplan,
                    lp,
                    &draft,
                    LayerInputs {
                        load: &draft_load,
                        emax: None,
                    },
                    hal,
                )?
                .0
                .t_layer;
        }
        per_pass += d.cm.head_time_with_load(&dplan, &draft_load)?;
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
        let load = StepLoad::new(state, plan);
        self.hop_time_with_max_tok(plan, load.max_tok)
    }

    pub(crate) fn hop_time_with_max_tok(
        &self,
        plan: &Plan,
        max_tok: f64,
    ) -> Result<f64, CostError> {
        if plan.pp <= 1 {
            return Ok(0.0);
        }
        let (a, b) = self.mv.level_for(2 * plan.tp * plan.dp)?;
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
        self.step_with_cache(plan, state, hal, None)
    }

    pub(super) fn step_with_cache(
        &self,
        plan: &Plan,
        state: &State,
        hal: bool,
        emax: Option<&UniformEmaxCache>,
    ) -> Result<StepResult, CostError> {
        let Some((b, sq)) = self.bucket(state)? else {
            return self.step_inner(plan, state, hal, None, emax);
        };
        let padded = State {
            contexts: vec![f64::from(sq); b as usize],
            ..state.clone()
        };
        let mut r = self.step_inner(plan, &padded, hal, None, emax)?;
        #[allow(clippy::cast_precision_loss)]
        let real = state.batch() as f64;
        r.throughput = f64::from(plan.groups_in_flight) * real * r.tokens_per_step / r.cycle;
        r.padding_waste = 1.0 - state.contexts.iter().sum::<f64>() / (f64::from(b) * f64::from(sq));
        Ok(r)
    }

    /// Generation step with vocabulary tables in activation precision. Project the last
    /// scheduled position of each request, including each prompt in the prefill aggregate.
    /// The transformer still processes every input token. Used for public calibration.
    ///
    /// # Errors
    /// Requires plain TP generation without speculative tokens, padding or prompt logprobs.
    /// Each prefill request must account for at least one scheduled token.
    pub fn sampled_step(
        &self,
        plan: &Plan,
        state: &State,
        prompts: u64,
    ) -> Result<StepResult, CostError> {
        if plan.dp != 1 || plan.pp != 1 || state.spec_k != 0 || self.bucket(state)?.is_some() {
            return Err(CostError::Plan(
                "sampling needs unpadded TP generation".into(),
            ));
        }
        if (prompts == 0) != (state.prefill_tokens == 0) || prompts > state.prefill_tokens {
            return Err(CostError::Plan("invalid prefill request count".into()));
        }
        #[allow(clippy::cast_precision_loss)]
        let rows = state.contexts.len() as f64 + prompts as f64;
        self.step_inner(plan, state, false, Some(rows), None)
    }

    #[allow(clippy::too_many_lines)]
    fn step_inner(
        &self,
        plan: &Plan,
        state: &State,
        hal: bool,
        sampled_rows: Option<f64>,
        emax: Option<&UniformEmaxCache>,
    ) -> Result<StepResult, CostError> {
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
        let load = StepLoad::new(state, plan);
        let nt = self.mv.num_tiers();
        let has_lp = !plan.layer_placement.is_empty();
        // Cache per unique (layer_type_id, layer_placement_override).
        let mut cache: Vec<CachedLayerEntry<'_>> = Vec::new();
        let mut costs = Vec::with_capacity(self.model.layers.len());
        let mut engine_ok = true;
        let mut stage_times = Vec::with_capacity(sizes.len());
        let mut worst_cap = vec![0.0_f64; nt];
        let mut stage_cap = vec![0.0_f64; nt];
        let last_stage = sizes.len() - 1;
        let norms = self.outer_norms(plan, state, &load);
        let layer_types = &self.layer_groups(state).ids;
        let vocab_format = if sampled_rows.is_some() {
            plan.act_format
        } else {
            plan.weight_format
        };
        let (emb, head) = self.vocab_bytes(plan, vocab_format);
        let mut idx = 0usize;
        for (s, &n) in sizes.iter().enumerate() {
            let mut total = 0.0;
            stage_cap.fill(0.0);
            for offset in 0..n as usize {
                let li = idx + offset;
                let layer = &self.model.layers[li];
                let tid = layer_types[li];
                let lp = if has_lp {
                    Self::layer_override(plan, Some(layer.index))
                } else {
                    None
                };
                let entry_idx = if let Some(pos) = cache
                    .iter()
                    .position(|(t, l, _, _, _)| *t == tid && lp_eq(*l, lp))
                {
                    pos
                } else {
                    let (c, not_ok) = self.layer_cost(
                        layer,
                        plan,
                        lp,
                        state,
                        LayerInputs { load: &load, emax },
                        hal,
                    )?;
                    let cap_adds = self.layer_capacity_adds(layer, plan, lp, &load, state);
                    cache.push((tid, lp, c, not_ok, cap_adds));
                    cache.len() - 1
                };
                let (_, _, c, not_ok, cap_adds) = &cache[entry_idx];
                costs.push(LayerCost {
                    index: layer.index,
                    ..c.clone()
                });
                engine_ok &= !*not_ok;
                total += c.t_layer;
                for &(ti, delta) in cap_adds {
                    stage_cap[ti] += delta;
                }
            }
            idx += n as usize;
            total += norms.stage(s == 0, s == last_stage);
            if s == 0 && self.model.holds_embedding {
                let bytes = emb + self.vision_bytes(plan);
                for (tier, f) in self.fractions(plan, "embedding", None) {
                    stage_cap[self.mv.tier_idx(tier).expect("validated tier")] += bytes * f;
                }
            }
            if s == last_stage {
                total += if let Some(rows) = sampled_rows {
                    self.projection_time(plan, vocab_format, self.mv.peak(vocab_format), rows)?
                        + self.vocab_sync(plan, load.tokens, rows)?
                } else {
                    self.head_time_with_load(plan, &load)?
                };
                if self.model.holds_head && !self.tied_shared(plan) {
                    for (tier, f) in self.fractions(plan, "lm_head", None) {
                        stage_cap[self.mv.tier_idx(tier).expect("validated tier")] += head * f;
                    }
                }
                for (ti, bytes) in self.drafter_capacity_adds(plan, state)? {
                    stage_cap[ti] += bytes;
                }
            }
            for (w, &u) in worst_cap.iter_mut().zip(&stage_cap) {
                *w = w.max(u);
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
        let hop = self.hop_time_with_max_tok(plan, load.max_tok)?;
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
        let feasible = worst_cap
            .iter()
            .zip(&self.tier_limits_by_idx)
            .all(|(&u, &l)| u <= l * (1.0 + 1e-9));
        let capacity_used = self
            .mv
            .tier_order()
            .zip(worst_cap)
            .map(|(n, u)| (n.to_owned(), u))
            .collect();
        let capacity_limit = self
            .mv
            .tier_order()
            .zip(self.tier_limits_by_idx.iter().copied())
            .map(|(n, l)| (n.to_owned(), l))
            .collect();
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

/// Indexer queries a prefill chunk of `n` tokens after `c0` cached ones scores, in entries of the
/// layer's index: every query scores the index keys before it for DeepSeek-V3.2; on a DeepSeek-V4
/// CSA layer, each query scores the compressed entries already pooled, `∫ floor(x / ratio) dx`
/// over the chunk. HCA and window-only layers have no indexer (0).
fn index_prefill_queries(n: f64, c0: f64, layer: &Layer) -> f64 {
    match layer.compressed {
        Some(cr) if layer.topk.is_some() => {
            let r = f64::from(cr.ratio.max(1));
            let f = |t: f64| {
                if t <= 0.0 {
                    return 0.0;
                }
                let m = (t / r).floor();
                r * m * (m - 1.0) / 2.0 + m * (t - m * r)
            };
            f(c0 + n) - f(c0)
        }
        Some(_) => 0.0,
        None => n * c0 + n * n / 2.0,
    }
}

fn same_layer_structure(a: &Layer, b: &Layer, profile: bool) -> bool {
    let Layer {
        index: _,
        prefill,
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
        compressed,
        compressed_entry,
        ssm_state,
        conv_state,
        state_flops,
        lora,
    } = a;
    (!profile || *prefill == b.prefill)
        && *tensors == b.tensors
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
        && *compressed == b.compressed
        && *compressed_entry == b.compressed_entry
        && *ssm_state == b.ssm_state
        && *conv_state == b.conv_state
        && *state_flops == b.state_flops
        && *lora == b.lora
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

/// Cached per-layer cost and ordered per-tier capacity increments for a unique `(type_id, lp)`.
type CachedLayerEntry<'p> = (
    usize,
    Option<&'p BTreeMap<String, Fractions>>,
    LayerCost,
    bool,
    Vec<(usize, f64)>,
);

impl PrefillAllreduce {
    /// Additional seconds for extending one BF16 message by the prompt payload.
    /// Reproduce the two slopes with experiments/public_calibration/prefill_allreduce.py.
    fn increment(self, tp: u32, decode: f64, prompt: f64, beta: f64) -> Option<f64> {
        // vLLM's custom buffer is at most 8 MiB. Interpolate to that boundary,
        // then use the measured large-message slope (payload, not bus bandwidth).
        const BOUNDARY: f64 = 8.0 * 1024.0 * 1024.0;
        let (us, gb_s) = match (self, tp) {
            (Self::Nvlink4, 2) => (41.2, 300.0),
            (Self::Nvlink4, 4) => (48.6, 224.0),
            (Self::Nvlink4, 8) => (46.1, 240.0),
            (Self::Nvlink5, 2) => (38.8, 550.0),
            (Self::Nvlink5, 4) => (36.4, 392.0),
            (Self::Nvlink5, 8) => (31.4, 357.0),
            _ => return None,
        };
        let first = prompt.min((BOUNDARY - decode).max(0.0));
        let small_rate = BOUNDARY / (us * 1e-6);
        Some(first / beta.min(small_rate) + (prompt - first) / beta.min(gb_s * 1e9))
    }
}

/// Best of ring and one-shot all-reduce (§6).
fn allreduce(nbytes: f64, n: u32, alpha: f64, beta: f64) -> f64 {
    let nf = f64::from(n);
    let ring = 2.0 * (nf - 1.0) * alpha + 2.0 * (nf - 1.0) / nf * nbytes / beta;
    let one_shot = alpha + (nf - 1.0) * nbytes / beta;
    ring.min(one_shot)
}

/// Relative margin within which two read limits are the same limit: rounding in how the times
/// are summed (per tier, or once per shared node) mustn't decide which one is named.
const TIE_REL: f64 = 1e-12;

/// Whether a limit of `t` seconds replaces the current `best` as the named bottleneck: only when
/// it is longer by more than [`TIE_REL`]; on a tie the first one found (paths, then nodes) stays.
fn outranks(t: f64, best: f64) -> bool {
    t > best * (1.0 + TIE_REL)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::cost::inventory::{LoraDims, Tensor};
    use crate::machine::Machine;
    use crate::model::ModelSpec;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    #[test]
    fn frozen_expert_moments_use_exact_groups_and_fall_back_on_a_miss() {
        let root = repo_root();
        let spec = ModelSpec::from_hf_config_path(root.join("models/kimi-k2/config.json"))
            .expect("kimi-k2");
        let inv = Inventory::from_spec(&spec);
        let machine = Machine::load(root.join("machines/h100x8-nvlink.yaml"))
            .expect("h100x8")
            .machine;
        let cm = CostModel::new(&inv, &machine, Calib::default());
        let plan = Plan {
            tp: 8,
            expert_parallel: true,
            weight_format: NumFormat::Fp8,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        let index = inv
            .layers
            .iter()
            .position(|l| l.moe.is_some())
            .expect("MoE");
        let mut scored = UniformEmaxCache::new();
        for batch in [256, 19] {
            let state = State {
                contexts: vec![4096.0; batch],
                ..State::default()
            };
            let direct = cm.step(&plan, &state, false).expect("direct");
            let check = |map: &UniformEmaxCache| {
                let replay = cm
                    .step_with_cache(&plan, &state, false, Some(map))
                    .expect("replay");
                assert_eq!(
                    replay.layers[index].t_read.to_bits(),
                    direct.layers[index].t_read.to_bits()
                );
                assert_eq!(replay.tpot.to_bits(), direct.tpot.to_bits());
            };
            // First an empty table, then a different token count for the same experts.
            check(&scored);
            let before = scored.len();
            cm.layer_terms_with_load_cached(
                &inv.layers[index],
                &plan,
                &state,
                &StepLoad::new(&state, &plan),
                Some(UniformMemo::Populate(&mut scored)),
            )
            .expect("score");
            assert_eq!(scored.len(), before + 1);
            check(&scored);
        }
    }

    #[test]
    fn busiest_load_and_uniform_step_load_sum_in_main_order() {
        let root = repo_root();
        let spec = ModelSpec::from_hf_config_path(root.join("models/kimi-k2/config.json"))
            .expect("kimi-k2");
        let inv = Inventory::from_spec(&spec);
        let machine = Machine::load(root.join("machines/h100x8-nvlink.yaml"))
            .expect("h100x8")
            .machine;
        let cm = CostModel::new(&inv, &machine, Calib::default());

        // Pin item 1: Kimi K2 at EP=8 has 384 experts, top_k=8 -> 48 experts/device.
        // Summing (8/384) 48 times gives 1.0000000000000007, whereas 48.0 * (8.0 / 384.0) is 1.0.
        let plan = Plan {
            tp: 8,
            dp: 1,
            pp: 1,
            expert_parallel: true,
            weight_format: NumFormat::Fp8,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        let state_uniform = State {
            contexts: vec![4096.0; 256],
            ..State::default()
        };
        let moe_idx = inv
            .layers
            .iter()
            .position(|l| l.moe.is_some())
            .expect("kimi-k2 has MoE layers");
        let moe_layer = &inv.layers[moe_idx];

        let busiest = CostModel::busiest_load(moe_layer, &plan, &state_uniform).expect("busiest");
        let expected_sum: f64 = std::iter::repeat_n(8.0_f64 / 384.0_f64, 48).sum();
        let naive_mul: f64 = 48.0_f64 * (8.0_f64 / 384.0_f64);
        assert_ne!(
            expected_sum.to_bits(),
            naive_mul.to_bits(),
            "sanity: repeated sum must differ from n * x on Kimi K2 EP=8"
        );
        assert_eq!(busiest.to_bits(), expected_sum.to_bits());
        assert_eq!(busiest, 1.000_000_000_000_000_7_f64);

        // Full step with uniform popularity (None) must match explicit uniform popularity bit-for-bit.
        let state_explicit = State {
            expert_popularity: Some(vec![8.0_f64 / 384.0_f64; 384]),
            ..state_uniform.clone()
        };
        let step_u = cm.step(&plan, &state_uniform, true).expect("step uniform");
        let step_e = cm
            .step(&plan, &state_explicit, true)
            .expect("step explicit");
        assert_eq!(step_u.tpot.to_bits(), step_e.tpot.to_bits());
        assert_eq!(
            step_u.layers[moe_idx].t_comp.to_bits(),
            step_e.layers[moe_idx].t_comp.to_bits()
        );

        // Also pin the uniform StepLoad paths (stored_bytes, kv_read_bytes, compute_time)
        // on a fractional context value where repeated summation differs from `n * x`.
        let c = 1000.0_f64 + 1.0_f64 / 3.0_f64;
        let repeat_n = 48usize;
        let rep_sum: f64 = std::iter::repeat_n(c, repeat_n).sum();
        #[allow(clippy::cast_precision_loss)]
        let mul_sum = repeat_n as f64 * c;
        assert_ne!(
            rep_sum.to_bits(),
            mul_sum.to_bits(),
            "sanity: repeated context sum must differ from n * c"
        );
        let frac_state = State {
            contexts: vec![c; repeat_n],
            ..State::default()
        };
        let uniform_load = StepLoad::new(&frac_state, &plan);
        assert!(uniform_load.uniform.is_some());
        let explicit_load = StepLoad {
            uniform: None,
            ranks: vec![vec![c; repeat_n]],
            slow_idx: 0,
            tokens: uniform_load.tokens,
            ep_tokens: uniform_load.ep_tokens,
            max_tok: uniform_load.max_tok,
            prefill: uniform_load.prefill,
        };
        let stored_u =
            CostModel::stored_bytes_with_load(moe_layer, &uniform_load, &frac_state, &plan);
        let stored_e =
            CostModel::stored_bytes_with_load(moe_layer, &explicit_load, &frac_state, &plan);
        assert_eq!(stored_u.to_bits(), stored_e.to_bits());

        let kv_u = CostModel::kv_read_bytes_with_load(moe_layer, &uniform_load, &frac_state, &plan);
        let kv_e =
            CostModel::kv_read_bytes_with_load(moe_layer, &explicit_load, &frac_state, &plan);
        assert_eq!(kv_u.to_bits(), kv_e.to_bits());

        let comp_u = cm
            .compute_time(moe_layer, &plan, &frac_state, &uniform_load)
            .expect("comp uniform");
        let comp_e = cm
            .compute_time(moe_layer, &plan, &frac_state, &explicit_load)
            .expect("comp explicit");
        assert_eq!(comp_u.to_bits(), comp_e.to_bits());
    }

    #[test]
    fn capacity_used_sums_weights_and_kv_in_main_order() {
        let root = repo_root();
        let machine = Machine::load(root.join("machines/h100x8-nvlink.yaml"))
            .expect("h100x8")
            .machine;
        // Build a minimal 2-layer model where each layer contributes one weight tensor `w` and
        // one KV term `kv` to the same tier such that `((S + w) + kv).to_bits() != (S + (w + kv)).to_bits()`:
        // With `w = 2^30` (ULP 2^-22) and `kv = 0.75 * 2^-22`:
        //   S = w + kv rounds up to 2^30 + 2^-22
        //   grouped: S + (w + kv) = 2^31 + 2^-21
        //   main:    (S + w) rounds ties-to-even down to 2^31, then + kv stays 2^31.
        let w_params: u64 = 1 << 29; // 2^30 bytes in bf16
        let ctx_len = 0.75 * 2.0_f64.powi(-23); // 0.75 * 2^-22 bytes with 1 kv elem in bf16
        let make_layer = |index: u32| Layer {
            index,
            prefill: crate::cost::PrefillShape::default(),
            tensors: vec![Tensor {
                class: TensorClass::Mlp,
                params: w_params,
                shard: Shard::Intermediate,
                count: 1,
            }],
            kv_elements_per_token: 1,
            kv_heads: 1,
            attn_flops_decode: 0,
            attn_flops_prefill: 0,
            moe: None,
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
        };
        let inv = Inventory {
            layers: vec![make_layer(0), make_layer(1)],
            mtp_layers: Vec::new(),
            draft: None,
            vocab: 1,
            hidden: 1,
            head_width: 1,
            tied: true,
            outer_norms: 0,
            holds_embedding: false,
            holds_head: false,
            vision: None,
            tp_units: Vec::new(),
            lora_targets: Vec::new(),
            model_type: String::new(),
        };
        let cm = CostModel::new(&inv, &machine, Calib::default());
        let plan = Plan {
            tp: 1,
            dp: 1,
            pp: 1,
            weight_format: NumFormat::Bf16,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        let state = State {
            contexts: vec![ctx_len],
            ..State::default()
        };
        #[allow(clippy::cast_precision_loss)]
        let w = w_params as f64 * 2.0;
        let kv = ctx_len * 2.0;
        let s = w + kv; // after layer 0
        let main_order = (s + w) + kv;
        let grouped_order = s + (w + kv);
        assert_ne!(
            main_order.to_bits(),
            grouped_order.to_bits(),
            "sanity: ((S + w) + kv) must differ from S + (w + kv)"
        );

        let res = cm.step(&plan, &state, true).expect("step");
        let tier = cm.mv.first_tier();
        assert_eq!(res.capacity_used[tier].to_bits(), main_order.to_bits());
        assert_ne!(res.capacity_used[tier].to_bits(), grouped_order.to_bits());
    }
}
