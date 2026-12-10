//! Split search (`architecture.md` §4.3): enumerate splits, bound, prune, place.
//!
//! Port of `python/lamport/reference/search.py`. Candidates are ordered by a cheap lower bound
//! and placed with the exact MILP; a candidate is skipped once its cheap bound, then its
//! LP-relaxation bound, reaches the incumbent, so the result equals full enumeration (trust
//! check D) while placing far fewer candidates. Errors from the solver propagate; only plan
//! errors (a split the machine can't host) skip a candidate.

use super::inventory::Inventory;
use super::placement::{Mode, Placed};
use super::{CostError, CostModel, Plan, State};

/// The declared split space (recorded in the plan's provenance).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitSpace {
    /// Devices to use.
    pub devices: u32,
    /// Largest pipeline depth, if limited.
    pub max_pp: Option<u32>,
    /// Allow attention data parallelism (MoE models).
    pub allow_dp: bool,
    /// Allow expert parallelism (MoE models).
    pub allow_ep: bool,
    /// In-flight groups to consider when `pp > 1`.
    pub groups: Vec<u32>,
    /// Redundant expert replicas per EP device to consider for EP splits (P18: hot-expert
    /// replication, balanced placement). `[0]` = contiguous experts only.
    pub redundant_per_rank: Vec<u32>,
    /// Rebalance the layers per pipeline stage of every placed candidate ([`balance_stages`]).
    /// A refinement after placement: the exact-pruning guarantee covers even splits only.
    pub uneven_pp: bool,
}

impl SplitSpace {
    /// All splits of `devices` with one group in flight.
    pub fn new(devices: u32) -> Self {
        Self {
            devices,
            max_pp: None,
            allow_dp: true,
            allow_ep: true,
            groups: vec![1],
            redundant_per_rank: vec![0],
            uneven_pp: false,
        }
    }
}

/// Paired-error band within which two plans' predictions are a tie (`cost-model.md` §12):
/// 10% until the paired error is measured.
pub const DEFAULT_TIE_BAND: f64 = 0.10;

/// A time-to-first-token limit on [`CostModel::search_within`]: a plan is eligible only if one
/// `prompt_tokens`-token request alone reaches its first token within `target_s`
/// ([`crate::analysis::unloaded_ttft`], on the plan's own placement).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TtftLimit {
    /// Prompt length, tokens.
    pub prompt_tokens: u64,
    /// Images encoded with the prompt (vision-language models).
    pub images: f64,
    /// Unloaded TTFT target, seconds.
    pub target_s: f64,
}

/// Best plan plus search statistics.
#[derive(Clone, Debug)]
pub struct SearchResult {
    /// Best feasible placed plan, if any.
    pub best: Option<Placed>,
    /// Other feasible plans within the tie band of the best (`tpot ≤ best·(1 + band)`), best
    /// first. Differences inside the band count as no difference (P17).
    pub ties: Vec<Placed>,
    /// Candidate splits.
    pub candidates: usize,
    /// Splits placed with the MILP.
    pub placed: usize,
    /// Splits pruned by a bound.
    pub pruned: usize,
}

fn divisors(n: u32) -> Vec<u32> {
    (1..=n).filter(|d| n.is_multiple_of(*d)).collect()
}

/// Splits with KV heads splitting evenly (or replicated a whole number of times),
/// `tp·dp·pp = devices`, `pp ≤ layers`, `G | batch` and `G ≤ pp`; EP splits also over the
/// redundant-replica options whose slots divide evenly. O(d(n)³·|groups|·|redundant|).
pub fn candidates(model: &Inventory, base: &Plan, space: &SplitSpace, batch: usize) -> Vec<Plan> {
    let first = &model.layers[0];
    let moe = model.layers.iter().any(|l| l.moe.is_some());
    let experts = model.layers.iter().find_map(|l| l.moe.map(|m| m.experts));
    #[allow(clippy::cast_possible_truncation)]
    let n_layers = model.layers.len() as u32;
    let mut out = Vec::new();
    for tp in divisors(space.devices) {
        let kvh = first.kv_heads;
        if kvh > 0 && (if tp <= kvh { kvh % tp } else { tp % kvh }) != 0 {
            continue;
        }
        let rest = space.devices / tp;
        let dps = if moe && space.allow_dp {
            divisors(rest)
        } else {
            vec![1]
        };
        for dp in dps {
            let pp = rest / dp;
            if pp > n_layers || space.max_pp.is_some_and(|m| pp > m) {
                continue;
            }
            let eps: &[bool] = if moe && space.allow_ep && tp * dp > 1 {
                &[false, true]
            } else {
                &[false]
            };
            for &ep in eps {
                let groups: Vec<u32> = if pp > 1 {
                    space.groups.clone()
                } else {
                    vec![1]
                };
                let ep_size = tp * dp;
                let redundant: Vec<u32> = if ep {
                    space
                        .redundant_per_rank
                        .iter()
                        .map(|r| r * ep_size)
                        .filter(|&r| {
                            r == 0
                                || experts.is_some_and(|e| {
                                    (e + r).is_multiple_of(ep_size) && r <= e * (ep_size - 1)
                                })
                        })
                        .collect()
                } else {
                    vec![0]
                };
                for g in groups {
                    if g > pp || !batch.is_multiple_of(g as usize) {
                        continue;
                    }
                    for &r in &redundant {
                        out.push(Plan {
                            tp,
                            dp,
                            pp,
                            expert_parallel: ep,
                            groups_in_flight: g,
                            redundant_experts: r,
                            placement: std::collections::BTreeMap::new(),
                            default_placement: None,
                            layer_placement: std::collections::BTreeMap::new(),
                            expert_tiers: None,
                            ..base.clone()
                        });
                    }
                }
            }
        }
    }
    out
}

/// The state of one in-flight group when `state` holds all concurrent requests.
pub fn group_state(state: &State, plan: &Plan) -> State {
    if plan.groups_in_flight <= 1 {
        return state.clone();
    }
    State {
        contexts: state
            .contexts
            .iter()
            .step_by(plan.groups_in_flight as usize)
            .copied()
            .collect(),
        ..state.clone()
    }
}

/// Layers per stage minimising the slowest stage, for per-layer times `t` and an extra `tail`
/// on the last stage (the LM head). Exact min–max contiguous partition by dynamic programming,
/// every stage at least one layer; ties prefer the earliest feasible cut. O(pp · L²).
///
/// # Panics
/// If `pp` is 0 or exceeds the layer count.
pub fn balance_stages(t: &[f64], tail: f64, pp: usize) -> Vec<u32> {
    let l = t.len();
    assert!(pp >= 1 && pp <= l, "1 <= pp <= layers");
    let mut prefix = vec![0.0; l + 1];
    for i in 0..l {
        prefix[i + 1] = prefix[i] + t[i];
    }
    // best[s][i]: minimal max stage time covering layers [0, i) with s stages (not the last).
    let inf = f64::INFINITY;
    let mut best = vec![vec![inf; l + 1]; pp];
    let mut cut = vec![vec![0usize; l + 1]; pp];
    best[0][0] = 0.0;
    for s in 1..pp {
        for i in s..=l - (pp - s) {
            for j in (s - 1)..i {
                let v = best[s - 1][j].max(prefix[i] - prefix[j]);
                if v < best[s][i] {
                    best[s][i] = v;
                    cut[s][i] = j;
                }
            }
        }
    }
    let (mut opt, mut end) = (inf, 0);
    for i in (pp - 1)..l {
        let v = best[pp - 1][i].max(prefix[l] - prefix[i] + tail);
        if v < opt {
            opt = v;
            end = i;
        }
    }
    let mut bounds = vec![l, end];
    let mut i = end;
    for s in (1..pp).rev() {
        i = cut[s][i];
        bounds.push(i);
    }
    bounds.reverse();
    #[allow(clippy::cast_possible_truncation)]
    bounds.windows(2).map(|w| (w[1] - w[0]) as u32).collect()
}

impl CostModel<'_> {
    /// Re-place `placed` with its stages rebalanced from its own per-layer times (up to three
    /// rounds); returns the better of the two.
    fn rebalance(
        &self,
        split: &Plan,
        mut placed: Placed,
        state: &State,
        mode: Mode,
    ) -> Result<Placed, CostError> {
        for _ in 0..3 {
            let step = &placed.step;
            let t: Vec<f64> = step.layers.iter().map(|lc| lc.t_layer).collect();
            #[allow(clippy::cast_possible_truncation)]
            let sizes = placed.plan.stages(t.len() as u32)?;
            let last: usize = sizes[..sizes.len() - 1].iter().map(|&n| n as usize).sum();
            let tail = (step.stage_times[sizes.len() - 1] - t[last..].iter().sum::<f64>()).max(0.0);
            let new = balance_stages(&t, tail, split.pp as usize);
            if new == sizes {
                break;
            }
            let cand = Plan {
                stage_layers: Some(new),
                ..split.clone()
            };
            match self.place(&cand, &group_state(state, &cand), mode) {
                Ok(Some(r)) if r.step.feasible && r.step.tpot < placed.step.tpot => placed = r,
                Ok(_) | Err(CostError::Plan(_)) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(placed)
    }

    fn pipeline_bound(
        &self,
        plan: &Plan,
        st: &State,
        stage_times: &[f64],
        total: f64,
    ) -> Result<f64, CostError> {
        #[allow(clippy::cast_precision_loss)]
        let t_cpu = self.calib.c0_s + self.calib.c1_s * st.batch() as f64;
        let hop = self.hop_time(plan, st)?;
        let g = f64::from(plan.groups_in_flight);
        let loop_t = if plan.pp > 1 {
            total + f64::from(plan.pp) * hop + t_cpu
        } else {
            total + t_cpu
        };
        let max_stage = stage_times
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        Ok((g * max_stage).max(g * t_cpu).max(loop_t) / st.tokens_per_step()?)
    }

    /// Cheap lower bound on TPOT for any placement of `plan`'s split: per layer,
    /// `max(t_comp, bytes / Σ path bandwidth) + sync + overhead`, plus head, hops and host time.
    ///
    /// # Errors
    /// If the split is inconsistent with the model or machine.
    pub fn split_bound(&self, plan: &Plan, state: &State) -> Result<f64, CostError> {
        let bw_all: f64 = self
            .mv
            .m
            .device
            .paths
            .iter()
            .map(|p| p.read_bytes_per_s.get())
            .sum();
        let st = self.padded(&group_state(state, plan))?;
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(self.model.layers.len() as u32)?;
        let bound = self.mv.weights_bound();
        let mut cache: Vec<(super::Layer, f64)> = Vec::new();
        let mut stage_times = Vec::with_capacity(sizes.len());
        let mut i = 0usize;
        for n in sizes {
            let mut total = 0.0;
            for layer in &self.model.layers[i..i + n as usize] {
                let key = super::Layer {
                    index: 0,
                    ..layer.clone()
                };
                let v = if let Some((_, v)) = cache.iter().find(|(k, _)| *k == key) {
                    *v
                } else {
                    let lt = self.layer_terms(layer, plan, &st)?;
                    let read = lt.read[2] + if bound { 0.0 } else { lt.read[0] + lt.read[1] };
                    let v = lt.t_comp.max(read / bw_all) + lt.t_const;
                    cache.push((key, v));
                    v
                };
                total += v;
            }
            stage_times.push(total);
            i += n as usize;
        }
        let (head_bytes, head_comp, _) = self.head_terms(plan, &st);
        let head_read = if bound { 0.0 } else { head_bytes / bw_all };
        if let Some(last) = stage_times.last_mut() {
            *last += head_comp.max(head_read);
        }
        let total: f64 = stage_times.iter().sum();
        self.pipeline_bound(plan, &st, &stage_times, total)
    }

    /// Tighter lower bound: the LP relaxation of placement (capacity included), with
    /// `max_stage ≥ Σ / pp`. `None` if nothing fits even fractionally.
    ///
    /// # Errors
    /// If the split is inconsistent or the solver fails.
    pub fn lp_bound(
        &self,
        plan: &Plan,
        state: &State,
        mode: Mode,
    ) -> Result<Option<f64>, CostError> {
        let st = group_state(state, plan);
        let Some(total) = self.placement_relaxation(plan, &st, mode)? else {
            return Ok(None);
        };
        let per_stage = total / f64::from(plan.pp);
        self.pipeline_bound(plan, &st, &[per_stage], total)
            .map(Some)
    }

    /// Minimise TPOT over the split space with the optimal placement for each split.
    /// `state` holds all concurrent requests; a plan with `G` groups serves them as `G` groups.
    ///
    /// # Errors
    /// If the solver fails. Splits the machine can't host are skipped.
    pub fn search(
        &self,
        base: &Plan,
        state: &State,
        space: &SplitSpace,
        mode: Mode,
        prune: bool,
    ) -> Result<SearchResult, CostError> {
        self.search_with_ties(base, state, space, mode, prune, 0.0)
    }

    /// As [`CostModel::search`], also returning every plan within `tie_band` of the best.
    /// Pruning compares bounds with `best·(1 + tie_band)`, so tied splits are not skipped.
    ///
    /// # Errors
    /// If the solver fails.
    pub fn search_with_ties(
        &self,
        base: &Plan,
        state: &State,
        space: &SplitSpace,
        mode: Mode,
        prune: bool,
        tie_band: f64,
    ) -> Result<SearchResult, CostError> {
        self.search_within(base, state, space, mode, prune, tie_band, None)
    }

    /// As [`CostModel::search_with_ties`], over the plans meeting `ttft` (if given): the
    /// lowest-TPOT plan whose unloaded TTFT is within the limit, each split on its
    /// TPOT-optimal placement. The bounds are TPOT bounds, so pruning stays exact.
    ///
    /// # Errors
    /// If the solver fails.
    #[allow(clippy::too_many_arguments)]
    pub fn search_within(
        &self,
        base: &Plan,
        state: &State,
        space: &SplitSpace,
        mode: Mode,
        prune: bool,
        tie_band: f64,
        ttft: Option<TtftLimit>,
    ) -> Result<SearchResult, CostError> {
        let cands = candidates(self.model, base, space, state.batch());
        let mut scored: Vec<(f64, usize, Plan)> = Vec::with_capacity(cands.len());
        for (i, p) in cands.into_iter().enumerate() {
            match self.split_bound(&p, state) {
                Ok(b) => scored.push((b, i, p)),
                Err(CostError::Plan(_)) => {}
                Err(e) => return Err(e),
            }
        }
        let n = scored.len();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let (mut best, mut placed, mut pruned): (Option<Placed>, usize, usize) = (None, 0, 0);
        let mut feasible: Vec<Placed> = Vec::new();
        for (bound, _, plan) in scored {
            if let (true, Some(b)) = (prune, &best) {
                let inc = b.step.tpot * (1.0 + tie_band) * (1.0 - 1e-9);
                if bound >= inc {
                    pruned += 1;
                    continue;
                }
                match self.lp_bound(&plan, state, mode)? {
                    Some(lp) if lp < inc => {}
                    _ => {
                        pruned += 1;
                        continue;
                    }
                }
            }
            let r = match self.place(&plan, &group_state(state, &plan), mode) {
                Ok(r) => r,
                Err(CostError::Plan(_)) => continue,
                Err(e) => return Err(e),
            };
            placed += 1;
            let Some(mut r) = r.filter(|r| r.step.feasible) else {
                continue;
            };
            if space.uneven_pp && plan.pp > 1 {
                r = self.rebalance(&plan, r, state, mode)?;
            }
            if let Some(l) = ttft {
                let t = crate::analysis::unloaded_ttft(
                    self,
                    &r.plan,
                    l.prompt_tokens,
                    l.images,
                    mode == Mode::Hal,
                )?;
                if t.is_nan() || t > l.target_s {
                    continue;
                }
            }
            if best.as_ref().is_none_or(|b| r.step.tpot < b.step.tpot) {
                if let Some(old) = best.replace(r) {
                    feasible.push(old);
                }
            } else if tie_band > 0.0 {
                feasible.push(r);
            }
        }
        let mut ties = Vec::new();
        if let Some(b) = &best {
            let limit = b.step.tpot * (1.0 + tie_band);
            ties = feasible
                .into_iter()
                .filter(|p| p.step.tpot <= limit)
                .collect();
            ties.sort_by(|a, b| a.step.tpot.total_cmp(&b.step.tpot));
        }
        Ok(SearchResult {
            best,
            ties,
            candidates: n,
            placed,
            pruned,
        })
    }
}
