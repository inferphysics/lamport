//! Split search (`architecture.md` §4.3): enumerate splits, bound, prune, place.
//!
//! Port of `python/lamport/reference/search.py`. Candidates are ordered by a cheap lower bound
//! and placed with the exact MILP; a candidate is skipped once its cheap bound, then its
//! LP-relaxation bound, reaches the incumbent, so the result equals full enumeration (trust
//! check D) while placing far fewer candidates. Errors from the solver propagate; only plan
//! errors (a split the machine can't host) skip a candidate.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use super::inventory::Inventory;
use super::placement::{
    Mode, Placed, PlacementContext, StageMilpCache, add_down, div_down, mul_down,
};
use super::step::{StepLoad, UniformEmaxCache, UniformMemo};
use super::{CostError, CostModel, Plan, State};

/// The declared split space (recorded in the plan's provenance).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitSpace {
    /// Devices to use.
    pub devices: u32,
    /// Largest pipeline depth, if limited.
    pub max_pp: Option<u32>,
    /// Allow data parallelism: attention data parallel within one engine for MoE models,
    /// independent replicas for dense models (decision 0012).
    pub allow_dp: bool,
    /// Allow expert parallelism (MoE models).
    pub allow_ep: bool,
    /// In-flight groups to consider when `pp > 1`.
    pub groups: Vec<u32>,
    /// Redundant expert replicas per EP device to consider for EP splits (P18: hot-expert
    /// replication, balanced placement). `[0]` = contiguous experts only.
    pub redundant_per_rank: Vec<u32>,
    /// How layers are divided among pipeline stages ([`Stages`]).
    pub stages: Stages,
    /// Engines the plan must launch on: splits any of them refuses are skipped
    /// ([`crate::profile::EngineTarget`]: the engine's profile).
    /// Empty = no engine rules beyond whole-unit sharding.
    pub targets: Vec<crate::profile::EngineTarget>,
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
            stages: Stages::Even,
            targets: Vec::new(),
        }
    }
}

/// How a split's layers are divided among its pipeline stages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stages {
    /// Even stages (remainder first); the search is exact over these.
    #[default]
    Even,
    /// Even stages, then each placed candidate rebalanced from its own per-layer times
    /// ([`balance_stages`]): a cheap heuristic refinement; exactness covers even stages only.
    Rebalanced,
    /// Every contiguous partition, exactly and jointly with placement
    /// ([`CostModel::exact_stages`]); pruning uses a bound that holds for every partition.
    /// Slower: seconds on dense models, minutes on large MoE models.
    Exact,
}

/// Paired-error band within which two plans' predictions are a tie (`cost-model.md` §12).
/// Measured on GPUs (`public-calibration.md`): predicted gaps of 10% or less are ordered
/// correctly 79% of the time (43 pairs), larger gaps 98.9% (1,237 pairs).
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
    /// Splits placed with the MILP in search order, excluding discarded lookahead.
    pub placed: usize,
    /// Splits pruned by a bound.
    pub pruned: usize,
}

fn divisors(n: u32) -> Vec<u32> {
    (1..=n).filter(|d| n.is_multiple_of(*d)).collect()
}

/// Splits whose TP splits every whole-unit dimension of every layer group evenly
/// ([`Inventory::tp_units`]: query heads, KV heads or a whole number of their copies,
/// linear-attention heads, MLP and expert intermediates), `tp·dp·pp = devices`, `pp ≤ layers`,
/// `G | batch` and `G ≤ pp`; EP splits also over the redundant-replica options whose slots
/// divide evenly. O(d(n)³·|groups|·|redundant| + d(n)·|units|).
pub fn candidates(model: &Inventory, base: &Plan, space: &SplitSpace, batch: usize) -> Vec<Plan> {
    let moe = model.layers.iter().any(|l| l.moe.is_some());
    let experts = model.layers.iter().find_map(|l| l.moe.map(|m| m.experts));
    #[allow(clippy::cast_possible_truncation)]
    let n_layers = model.layers.len() as u32;
    let mut out = Vec::new();
    for tp in divisors(space.devices) {
        let legal = |ep: bool| model.tp_units.iter().all(|u| u.admits(tp, ep));
        let (dense_ok, ep_ok) = (legal(false), moe && legal(true));
        if !dense_ok && !ep_ok {
            continue;
        }
        let rest = space.devices / tp;
        let dps = if space.allow_dp {
            divisors(rest)
        } else {
            vec![1]
        };
        for dp in dps {
            let pp = rest / dp;
            // A part with no decoder layers (the vision encoder) runs as one stage.
            if pp > n_layers.max(1) || space.max_pp.is_some_and(|m| pp > m) {
                continue;
            }
            let can_ep = moe && space.allow_ep && tp * dp > 1 && ep_ok;
            let eps: &[bool] = match (dense_ok, can_ep) {
                (true, true) => &[false, true],
                (true, false) => &[false],
                (false, true) => &[true],
                (false, false) => &[],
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
                        let plan = Plan {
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
                        };
                        if space.targets.iter().all(|t| t.accepts(&plan)) {
                            out.push(plan);
                        }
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
/// every stage at least one layer; ties prefer the earliest feasible cut. O(pp · L) for
/// non-negative layer times.
///
/// # Panics
/// If `pp` is 0 or exceeds the layer count.
pub fn balance_stages(t: &[f64], tail: f64, pp: usize) -> Vec<u32> {
    let l = t.len();
    assert!(pp >= 1 && pp <= l, "1 <= pp <= layers");
    let mut prefix = vec![0.0; l + 1];
    let mut non_neg = true;
    for i in 0..l {
        if t[i] < 0.0 {
            non_neg = false;
        }
        prefix[i + 1] = prefix[i] + t[i];
    }
    // best[s * stride + i]: minimal max stage time covering layers [0, i) with s stages (not the last).
    let inf = f64::INFINITY;
    let stride = l + 1;
    let mut best = vec![inf; pp * stride];
    let mut cut = vec![0usize; pp * stride];
    best[0] = 0.0;
    for s in 1..pp {
        let prev_row = (s - 1) * stride;
        let cur_row = s * stride;
        let mut start_j = s - 1;
        for i in s..=l - (pp - s) {
            let mut best_v = inf;
            let mut best_j = start_j;
            for j in start_j..i {
                let a = best[prev_row + j];
                if non_neg && a >= best_v {
                    break;
                }
                let v = a.max(prefix[i] - prefix[j]);
                if v < best_v {
                    best_v = v;
                    best_j = j;
                }
            }
            best[cur_row + i] = best_v;
            cut[cur_row + i] = best_j;
            if non_neg {
                start_j = best_j;
            }
        }
    }
    let last_row = (pp - 1) * stride;
    let (mut opt, mut end) = (inf, 0);
    for i in (pp - 1)..l {
        let v = best[last_row + i].max(prefix[l] - prefix[i] + tail);
        if v < opt {
            opt = v;
            end = i;
        }
    }
    let mut bounds = vec![l, end];
    let mut i = end;
    for s in (1..pp).rev() {
        i = cut[s * stride + i];
        bounds.push(i);
    }
    bounds.reverse();
    #[allow(clippy::cast_possible_truncation)]
    bounds.windows(2).map(|w| (w[1] - w[0]) as u32).collect()
}

impl CostModel<'_> {
    /// The exact best contiguous partition of the layers into `split.pp` stages, jointly with
    /// placement: `None` if no partition fits.
    ///
    /// Stages share no capacity and no placement rows, so a stage's optimum is its own
    /// one-stage placement ([`Inventory::stage`]: its layers, the embedding if first, the LM
    /// head if last), shared by every stage of the same layer composition. The step time
    /// ([`Self::pipeline_bound`]: the sum of the stages with one group in flight,
    /// `max(G·slowest, G·host, sum + hops + host)` with `G`) never decreases as a stage gets
    /// slower. So the search is lazy: every stage starts at a lower bound (its layers'
    /// roofline bounds, capacity ignored), the best partition under the current costs is
    /// found by dynamic programming, the stages it uses are placed exactly, and this repeats
    /// until the best partition uses exact costs only. No other partition can then beat it:
    /// its cost under the bounds is already no lower. Each round places at most `pp` stages.
    ///
    /// The best partition's cost under the current costs is a lower bound on the optimum, so
    /// the search stops (`None`) as soon as it reaches `limit` (TPOT, seconds): no partition
    /// of this split can then beat it.
    ///
    /// # Errors
    /// If the solver fails.
    pub fn exact_stages(
        &self,
        split: &Plan,
        state: &State,
        mode: Mode,
        limit: Option<f64>,
    ) -> Result<Option<Placed>, CostError> {
        let l = self.model.layers.len();
        let pp = split.pp as usize;
        if pp < 2 || pp > l {
            return Ok(None);
        }
        let st = group_state(state, split);
        let one = Plan {
            pp: 1,
            stage_layers: None,
            ..split.clone()
        };
        let StageKeys {
            index,
            range,
            mut cost,
        } = self.stage_keys(&one, &st, pp)?;
        let mut exact = vec![false; cost.len()];
        // Rank partitions by the cycle the step charges, engine stage overhead included (#493).
        let stage_c0 = self.stage_overhead(split, mode == Mode::Hal);
        let costs = |cost: &[f64]| -> Vec<Vec<f64>> {
            index
                .iter()
                .map(|row| {
                    row.iter()
                        .map(|&k| {
                            if k == usize::MAX {
                                f64::INFINITY
                            } else {
                                cost[k]
                            }
                        })
                        .collect()
                })
                .collect()
        };
        loop {
            let Some((lower, sizes)) =
                self.best_partition(split, &st, &costs(&cost), l, pp, stage_c0)?
            else {
                return Ok(None);
            };
            if limit.is_some_and(|x| lower >= x) {
                return Ok(None);
            }
            let mut placed_any = false;
            let mut a = 0;
            for &n in &sizes {
                let k = index[a][a + n];
                if !exact[k] {
                    let (i, j) = range[k];
                    let sub = self.model.stage(i..j, i == 0, j == l);
                    let cm = CostModel::new(&sub, self.mv.m, self.calib.clone());
                    let c = match cm.place(&one, &st, mode) {
                        Ok(Some(r)) if r.step.feasible => r.step.stage_times[0],
                        Ok(_) | Err(CostError::Plan(_)) => f64::INFINITY,
                        Err(e) => return Err(e),
                    };
                    // The bound must not exceed the exact cost, or a partition could be missed.
                    debug_assert!(c >= cost[k] * (1.0 - 1e-9), "stage bound above its cost");
                    cost[k] = c.max(cost[k]);
                    exact[k] = true;
                    placed_any = true;
                }
                a += n;
            }
            if !placed_any {
                #[allow(clippy::cast_possible_truncation)]
                let plan = Plan {
                    stage_layers: Some(sizes.iter().map(|&n| n as u32).collect()),
                    ..split.clone()
                };
                return match self.place(&plan, &st, mode) {
                    Ok(r) => Ok(r.filter(|r| r.step.feasible)),
                    Err(CostError::Plan(_)) => Ok(None),
                    Err(e) => Err(e),
                };
            }
        }
    }

    /// Every stage that can appear in a partition into `pp` stages, keyed by layer composition
    /// and ends, with each key's lower bound (its layers' roofline bounds, plus the LM head's
    /// on the last stage).
    fn stage_keys(&self, one: &Plan, st: &State, pp: usize) -> Result<StageKeys, CostError> {
        let l = self.model.layers.len();
        let bst = self.padded(st)?;
        let load = StepLoad::new(&bst, one);
        let groups = self.layer_groups(&bst);
        let type_of = &groups.ids;
        let unique = &groups.unique;
        let type_terms: Vec<super::LayerTerms> = unique
            .iter()
            .map(|&u| self.layer_terms_with_load(&self.model.layers[u], one, &bst, &load))
            .collect::<Result<_, _>>()?;
        let all_bw = self.mv.all_paths_bw();
        let weights_bound = self.mv.weights_bound();
        let layer_lb: Vec<f64> = type_terms
            .iter()
            .map(|lt| {
                let read = lt.read[2]
                    + if weights_bound {
                        0.0
                    } else {
                        lt.read[0] + lt.read[1]
                    };
                lt.t_comp.max(read / all_bw) + lt.t_const
            })
            .collect();
        let head_lb = self.head_bound_with_load(one, &load);
        let norms = self.outer_norms(one, &bst, &load);
        let forced = self.forced_read_bound_from_terms(&type_terms, one);
        let mut keys: HashMap<(Vec<usize>, bool, bool), usize> = HashMap::new();
        let mut out = StageKeys {
            index: vec![vec![usize::MAX; l + 1]; l + 1],
            range: Vec::new(),
            cost: Vec::new(),
        };
        for i in 0..l {
            for j in (i + 1)..=l {
                let (first, last) = (i == 0, j == l);
                // A stage appears in some partition into `pp` non-empty stages only if the
                // stages before it fit in `i` layers and those after it in `l - j`.
                let (before, after) = (i, l - j);
                let possible = if first {
                    after >= pp - 1
                } else if last {
                    before >= pp - 1
                } else {
                    pp >= 3 && before >= 1 && after >= 1 && before + after >= pp - 1
                };
                if !possible {
                    continue;
                }
                let k = (type_of[i..j].to_vec(), first, last);
                let id = *keys.entry(k).or_insert_with(|| {
                    let roofline: f64 = type_of[i..j].iter().map(|&t| layer_lb[t]).sum::<f64>()
                        + norms.stage(first, last)
                        + if last { head_lb } else { 0.0 };
                    let lb = forced
                        .as_ref()
                        .map_or(roofline, |f| roofline.max(f.bound(&type_of[i..j])));
                    out.range.push((i, j));
                    out.cost.push(lb);
                    out.cost.len() - 1
                });
                out.index[i][j] = id;
            }
        }
        Ok(out)
    }

    /// The capacity-forced read bound of [`ForcedReads`], when it applies: not on machines
    /// that read weights in place (dataflow) and not with LoRA slots (stored, not all read).
    fn forced_read_bound_from_terms(
        &self,
        type_terms: &[super::LayerTerms],
        one: &Plan,
    ) -> Option<ForcedReads> {
        if self.mv.weights_bound() || one.lora.is_some() {
            return None;
        }
        let dense: Vec<f64> = type_terms.iter().map(|lt| lt.read[0]).collect();
        let fixed: Vec<f64> = type_terms.iter().map(|lt| lt.t_const).collect();
        let limits = self.tier_limits_slice();
        let mut paths: Vec<(f64, f64)> = Vec::new();
        for p in 0..self.mv.num_paths() {
            let mut others = 0.0;
            let mut bw: f64 = 0.0;
            for (t, &cap) in limits.iter().enumerate() {
                if self.mv.tier_path_idx(t) == p {
                    bw = bw.max(self.mv.tier_bw_idx(t));
                } else {
                    others += cap;
                }
            }
            if bw > 0.0 {
                paths.push((others, bw));
            }
        }
        Some(ForcedReads {
            dense,
            fixed,
            paths,
        })
    }

    /// The partition of `l` layers into `pp` stages minimising the step time for stage costs
    /// `cost[i][j]` (layers `[i, j)`): a min-sum programme with one group in flight; with `G`
    /// groups, every distinct stage cost tried as the largest allowed. `stage_c0` is the engine
    /// overhead each stage pays ([`CostModel::stage_overhead`]), so the objective is the cycle
    /// the step charges; the cycle rises with both the slowest stage and the sum, so the
    /// min-sum partition under each cap still reaches its optimum.
    fn best_partition(
        &self,
        split: &Plan,
        st: &State,
        cost: &[Vec<f64>],
        l: usize,
        pp: usize,
        stage_c0: f64,
    ) -> Result<Option<(f64, Vec<usize>)>, CostError> {
        let caps: Vec<f64> = if split.groups_in_flight <= 1 {
            vec![f64::INFINITY]
        } else {
            let mut v: Vec<f64> = cost
                .iter()
                .flatten()
                .copied()
                .filter(|c| c.is_finite())
                .collect();
            v.sort_by(f64::total_cmp);
            v.dedup();
            v
        };
        let mut best: Option<(f64, Vec<usize>)> = None;
        for cap in caps {
            let Some(sizes) = min_sum_partition(cost, l, pp, cap) else {
                continue;
            };
            let mut times = Vec::with_capacity(pp);
            let mut a = 0;
            for &n in &sizes {
                times.push(cost[a][a + n]);
                a += n;
            }
            let total: f64 = times.iter().sum();
            let obj = self.pipeline_cycle_bound(split, st, &times, total, stage_c0)?;
            if best.as_ref().is_none_or(|(b, _)| obj < *b) {
                best = Some((obj, sizes));
            }
        }
        Ok(best)
    }

    /// [`Self::split_bound`] with the slowest stage bounded by the mean stage, so it holds for
    /// every contiguous partition of the layers (for searches over uneven stages).
    ///
    /// # Errors
    /// If the plan doesn't fit the model or machine.
    pub fn partition_free_bound(&self, plan: &Plan, state: &State) -> Result<f64, CostError> {
        let (st, times) = self.bound_stage_times(plan, state)?;
        let total: f64 = times.iter().sum();
        self.pipeline_bound(plan, &st, &[total / f64::from(plan.pp)], total)
    }

    /// Re-place `placed` with its stages rebalanced from its own per-layer times (up to three
    /// rounds); returns the better of the two. Reuses `ctx`'s precomputed terms.
    #[allow(dead_code)]
    fn rebalance_with_ctx(
        split: &Plan,
        placed: Placed,
        eval_state: &State,
        ctx: &PlacementContext<'_, '_>,
    ) -> Result<Placed, CostError> {
        let mut stage_cache = StageMilpCache::new();
        Self::rebalance_with_ctx_cached(split, placed, eval_state, ctx, &mut stage_cache)
    }

    fn rebalance_with_ctx_cached(
        split: &Plan,
        mut placed: Placed,
        eval_state: &State,
        ctx: &PlacementContext<'_, '_>,
        stage_cache: &mut StageMilpCache,
    ) -> Result<Placed, CostError> {
        for _ in 0..3 {
            let step = &placed.step;
            let mut t: Vec<f64> = step.layers.iter().map(|lc| lc.t_layer).collect();
            // The tail below already includes the head norm.
            if let Some(first) = t.first_mut() {
                *first += ctx.norms.embedding;
            }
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
            match ctx.place_for_stages_cached(&cand, eval_state, stage_cache) {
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
        self.pipeline_cycle_bound(plan, st, stage_times, total, 0.0)
    }

    /// TPOT of the pipeline cycle `step` charges for these stage times:
    /// `max(G·(slowest + c0), G·host, sum + hops + host + (pp − 1)·c0)` with `c0 = stage_c0`.
    /// [`Self::pipeline_bound`] passes zero, a lower bound in every mode.
    fn pipeline_cycle_bound(
        &self,
        plan: &Plan,
        st: &State,
        stage_times: &[f64],
        total: f64,
        stage_c0: f64,
    ) -> Result<f64, CostError> {
        #[allow(clippy::cast_precision_loss)]
        let t_cpu = self.calib.c0_s + self.calib.c1_s * st.batch() as f64;
        let hop = self.hop_time(plan, st)?;
        let g = f64::from(plan.groups_in_flight);
        let loop_t = if plan.pp > 1 {
            total + f64::from(plan.pp) * hop + t_cpu + f64::from(plan.pp - 1) * stage_c0
        } else {
            total + t_cpu
        };
        let max_stage = stage_times
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        Ok((g * (max_stage + stage_c0)).max(g * t_cpu).max(loop_t) / st.tokens_per_step()?)
    }

    /// Directed-downward-rounded [`Self::pipeline_bound`], guaranteeing the returned TPOT bound
    /// is `<=` the exact real pipeline lower bound so pruning can never drop an exact tie.
    fn pipeline_bound_down(
        &self,
        plan: &Plan,
        st: &State,
        stage_times: &[f64],
        total: f64,
    ) -> Result<f64, CostError> {
        #[allow(clippy::cast_precision_loss)]
        let t_cpu = add_down(
            self.calib.c0_s,
            mul_down(self.calib.c1_s, st.batch() as f64),
        );
        let hop = self.hop_time(plan, st)?.next_down().max(0.0);
        let g = f64::from(plan.groups_in_flight);
        let loop_t = if plan.pp > 1 {
            add_down(add_down(total, mul_down(f64::from(plan.pp), hop)), t_cpu)
        } else {
            add_down(total, t_cpu)
        };
        let max_stage = stage_times
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let num = mul_down(g, max_stage).max(mul_down(g, t_cpu)).max(loop_t);
        Ok(div_down(num, st.tokens_per_step()?))
    }

    /// Cheap lower bound on TPOT for any placement of `plan`'s split: per layer,
    /// `max(t_comp, bytes / Σ path bandwidth) + sync + overhead`, plus head, hops and host time.
    ///
    /// # Errors
    /// If the split is inconsistent with the model or machine.
    pub fn split_bound(&self, plan: &Plan, state: &State) -> Result<f64, CostError> {
        let (st, stage_times) = self.bound_stage_times(plan, state)?;
        let total: f64 = stage_times.iter().sum();
        self.pipeline_bound(plan, &st, &stage_times, total)
    }

    /// Per-stage lower bounds of the plan's stages (reads at the sum of every path's
    /// bandwidth, capacity ignored), and the padded group state.
    fn bound_stage_times(
        &self,
        plan: &Plan,
        state: &State,
    ) -> Result<(State, Vec<f64>), CostError> {
        self.bound_stage_times_cached(plan, state, None)
    }

    fn bound_stage_times_cached(
        &self,
        plan: &Plan,
        state: &State,
        mut emax_cache: Option<&mut UniformEmaxCache>,
    ) -> Result<(State, Vec<f64>), CostError> {
        let st = self.padded(&group_state(state, plan))?;
        let load = StepLoad::new(&st, plan);
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(self.model.layers.len() as u32)?;
        let all_bw = self.mv.all_paths_bw();
        let weights_bound = self.mv.weights_bound();
        let groups = self.layer_groups(&st);
        let mut type_lb = Vec::with_capacity(groups.unique.len());
        for &u in &groups.unique {
            let lt = self.layer_terms_with_load_cached(
                &self.model.layers[u],
                plan,
                &st,
                &load,
                emax_cache.as_deref_mut().map(UniformMemo::Populate),
            )?;
            let read = lt.read[2]
                + if weights_bound {
                    0.0
                } else {
                    lt.read[0] + lt.read[1]
                };
            type_lb.push(lt.t_comp.max(read / all_bw) + lt.t_const);
        }
        let layer_types = &groups.ids;
        let mut stage_times = Vec::with_capacity(sizes.len());
        let mut i = 0usize;
        for n in sizes {
            let mut total = 0.0;
            for &tid in &layer_types[i..i + n as usize] {
                total += type_lb[tid];
            }
            stage_times.push(total);
            i += n as usize;
        }
        let head = self.head_bound_with_load(plan, &load);
        let norms = self.outer_norms(plan, &st, &load);
        if let Some(first) = stage_times.first_mut() {
            *first += norms.embedding;
        }
        if let Some(last) = stage_times.last_mut() {
            *last += head + norms.head;
        }
        Ok((st, stage_times))
    }

    /// A lower bound on the LM head's time, as [`Self::bound_stage_times`].
    fn head_bound_with_load(&self, plan: &Plan, load: &StepLoad) -> f64 {
        let (head_bytes, head_comp, _) = self.head_terms_with_load(plan, load);
        let head_read = if self.mv.weights_bound() {
            0.0
        } else {
            head_bytes / self.mv.all_paths_bw()
        };
        head_comp.max(head_read)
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
        let per_stage = div_down(total, f64::from(plan.pp));
        self.pipeline_bound_down(plan, &st, &[per_stage], total)
            .map(Some)
    }

    fn capacity_bound(
        &self,
        ctx: &PlacementContext<'_, '_>,
        plan: &Plan,
        padded: &State,
        sizes: &[u32],
    ) -> Result<Option<f64>, CostError> {
        let Some(total) = ctx.capacity_lower_bound(sizes) else {
            return Ok(None);
        };
        self.pipeline_bound_down(plan, padded, &[div_down(total, f64::from(plan.pp))], total)
            .map(Some)
    }

    // The caller and lookahead worker use the same cutoffs. A tighter
    // incumbent can reject the result of either check at replay.
    fn solve_bounds(
        &self,
        ctx: &PlacementContext<'_, '_>,
        plan: &Plan,
        padded: &State,
        sizes: &[u32],
        limit: f64,
        capacity: f64,
    ) -> Result<Option<SplitBounds>, CostError> {
        if capacity >= limit {
            return Ok(None);
        }
        let Some(total) = ctx.relaxation_for_stages(sizes)? else {
            return Ok(None);
        };
        let lp =
            self.pipeline_bound_down(plan, padded, &[div_down(total, f64::from(plan.pp))], total)?;
        Ok(SplitBounds { capacity, lp }.at_limit(limit))
    }

    /// The lower bound on a candidate split's TPOT that the search sorts and prunes by.
    fn candidate_bound(
        &self,
        p: &Plan,
        state: &State,
        space: &SplitSpace,
        cache: &mut UniformEmaxCache,
    ) -> Result<f64, CostError> {
        let (st, times) = self.bound_stage_times_cached(p, state, Some(cache))?;
        let total: f64 = times.iter().sum();
        if space.stages == Stages::Exact && p.pp > 1 {
            self.pipeline_bound(p, &st, &[total / f64::from(p.pp)], total)
        } else {
            self.pipeline_bound(p, &st, &times, total)
        }
    }

    // Distribute independent split bounds, not the arithmetic within a bound.
    // With a fixed device count, equal PP gives equal TP * DP for EP plans.
    // Otherwise TP controls sharding. Keep each group on one thread to reuse
    // expert moments. These routing keys are never used as cache keys.
    fn score_expert_splits(
        &self,
        plans: &[Plan],
        state: &State,
        space: &SplitSpace,
        workers: usize,
        cache: &mut UniformEmaxCache,
    ) -> Vec<Option<Result<f64, CostError>>> {
        let mut bounds: Vec<_> = plans.iter().map(|_| None).collect();
        let mut batches: Vec<Vec<_>> = (0..=workers).map(|_| Vec::new()).collect();
        let mut lanes = std::collections::HashMap::new();
        for (plan, slot) in plans.iter().zip(&mut bounds) {
            let width = if plan.expert_parallel {
                plan.pp
            } else {
                plan.tp
            };
            let next = lanes.len() % batches.len();
            let lane = *lanes.entry((plan.expert_parallel, width)).or_insert(next);
            batches[lane].push((plan, slot));
        }
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            // Start helpers first. The caller takes batch zero.
            for (lane, batch) in batches.into_iter().enumerate().rev() {
                if batch.is_empty() {
                    continue;
                }
                let score = move || {
                    let mut local = UniformEmaxCache::new();
                    for (plan, slot) in batch {
                        *slot = Some(self.candidate_bound(plan, state, space, &mut local));
                    }
                    local
                };
                if lane == 0 {
                    cache.extend(score());
                } else if let Ok(handle) = std::thread::Builder::new().spawn_scoped(scope, score) {
                    handles.push(handle);
                }
            }
            for handle in handles {
                if let Ok(local) = handle.join() {
                    cache.extend(local);
                }
            }
        });
        bounds
    }

    /// A lower bound on the TPOT of every plan [`CostModel::search`] can return for `state`
    /// over `space`: the least of the bounds the search prunes by, before any placement (no
    /// MILP). None if no candidate split is valid. A caller choosing among states (a decode
    /// pool's batch sizes, #365) can skip a state whose best possible rate this rules out,
    /// without changing the answer.
    ///
    /// # Errors
    /// If the solver fails.
    pub fn tpot_floor(
        &self,
        base: &Plan,
        state: &State,
        space: &SplitSpace,
    ) -> Result<Option<f64>, CostError> {
        self.tpot_floor_within(base, state, space, Mode::Engine, None, &[])
    }

    /// As [`CostModel::tpot_floor`], tightened where it matters: a candidate split whose cheap
    /// bound is below `limit` also takes the capacity-aware LP relaxation of its placement
    /// ([`CostModel::lp_bound`], the bound the search itself prunes by), and a split that
    /// nothing fits even fractionally drops out. Every term is a lower bound on that split's
    /// TPOT, so the result still bounds every plan the search can return. The cheap bound
    /// ignores tier capacity, so on a machine whose weights spill to a slow tier it can sit
    /// orders of magnitude below the real TPOT; the LP does not (#365). With `limit` `None`
    /// this is the cheap floor. None if no candidate split is valid or fits.
    ///
    /// With `eval` states, the candidates are still the splits the search for `state` can
    /// return, but each is bounded at every `eval` state and keeps the least: a lower bound on
    /// the TPOT of any placement of that split at any of those states. A colocated instance
    /// runs its batch-`b` plan at fewer decodes than `b`, so its TPOT is bounded this way over
    /// the states it is priced at (#365). A split that cannot be evaluated at an `eval` state,
    /// or that nothing fits there, bounds nothing and counts as zero.
    ///
    /// # Errors
    /// If the solver fails.
    pub fn tpot_floor_within(
        &self,
        base: &Plan,
        state: &State,
        space: &SplitSpace,
        mode: Mode,
        limit: Option<f64>,
        eval: &[State],
    ) -> Result<Option<f64>, CostError> {
        let mut cache = UniformEmaxCache::new();
        let mut floor: Option<f64> = None;
        for p in candidates(self.model, base, space, state.batch()) {
            let b = if eval.is_empty() {
                match self.split_floor(&p, state, space, mode, limit, &mut cache)? {
                    Some(b) => b,
                    None => continue,
                }
            } else {
                // Only a split the search for `state` could return counts.
                match self.candidate_bound(&p, state, space, &mut cache) {
                    Ok(_) => {}
                    Err(CostError::Plan(_)) => continue,
                    Err(e) => return Err(e),
                }
                let mut least = f64::INFINITY;
                for e in eval {
                    let at = self.split_floor(&p, e, space, mode, limit, &mut cache)?;
                    least = least.min(at.unwrap_or(0.0));
                }
                least
            };
            floor = Some(floor.map_or(b, |f| f.min(b)));
        }
        Ok(floor)
    }

    /// One split's TPOT lower bound at `state`: the cheap bound, and where it is below `limit`
    /// the LP relaxation too. None if the split is invalid for `state` or nothing fits.
    fn split_floor(
        &self,
        p: &Plan,
        state: &State,
        space: &SplitSpace,
        mode: Mode,
        limit: Option<f64>,
        cache: &mut UniformEmaxCache,
    ) -> Result<Option<f64>, CostError> {
        let cheap = match self.candidate_bound(p, state, space, cache) {
            Ok(b) => b,
            Err(CostError::Plan(_)) => return Ok(None),
            Err(e) => return Err(e),
        };
        match limit {
            Some(lim) if cheap < lim => match self.lp_bound(p, state, mode) {
                Ok(Some(lp)) => Ok(Some(lp.max(cheap))),
                Ok(None) | Err(CostError::Plan(_)) => Ok(None),
                Err(e) => Err(e),
            },
            _ => Ok(Some(cheap)),
        }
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
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
        // HiGHS maintains a scheduler per thread. Never queue a search
        // behind another caller or multiply helper pools across callers.
        static WINDOW: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let cands = candidates(self.model, base, space, state.batch());
        // Aggregated HAL placements are small independent problems. Let at most
        // three helpers share the same permit on hosts with spare CPUs. Keep
        // the original two-neighbour window for whole-layer placements and
        // for machines that can exceed the five-path aggregation limit.
        let stage_workers = mode == Mode::Hal && self.mv.num_paths() <= 5;
        let workers =
            if cands.len() > 1 && prune && space.stages == Stages::Rebalanced && tie_band > 0.0 {
                std::thread::available_parallelism()
                    .map_or(0, |n| (n.get() - 1).min(if stage_workers { 3 } else { 2 }))
            } else {
                0
            };
        let mut emax_cache = UniformEmaxCache::new();
        let mut scored: Vec<(f64, usize, Plan)> = Vec::with_capacity(cands.len());
        // Scoring and placement borrow the same helper budget in disjoint
        // scopes. Keep short or dense lists on the ordinary serial path.
        let mut early = if workers > 0
            && cands.len() >= 8 * (workers + 1)
            && cands.iter().any(|p| p.expert_parallel)
            && let Ok(_permit) = WINDOW.try_lock()
        {
            self.score_expert_splits(&cands, state, space, workers, &mut emax_cache)
        } else {
            Vec::new()
        };
        // Observe invalid plans and errors in the original enumeration order.
        // Unstarted or interrupted work leaves a slot for the caller to fill.
        for (i, p) in cands.into_iter().enumerate() {
            match early
                .get_mut(i)
                .and_then(Option::take)
                .unwrap_or_else(|| self.candidate_bound(&p, state, space, &mut emax_cache))
            {
                Ok(b) => scored.push((b, i, p)),
                Err(CostError::Plan(_)) => {}
                Err(e) => return Err(e),
            }
        }
        let reuse = (!emax_cache.is_empty()).then_some(&emax_cache);
        let n = scored.len();
        let workers = if n > 1 { workers } else { 0 };
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let (mut best, mut placed, mut pruned): (Option<Placed>, usize, usize) = (None, 0, 0);
        let mut feasible: Vec<Placed> = Vec::new();

        // Best-first branch-and-bound on the certified downward-rounded LP relaxation when pruning
        // even-stage searches: the even-split LP strictly bounds every even-stage placement.
        // Rebalanced and exact-stage modes iterate in `scored` order, since even-split LP bounds
        // do not bound rebalanced placements.
        let use_best_first = prune && space.stages == Stages::Even;
        if use_best_first {
            let mut best_tpot: Option<f64> = None;
            let mut best_order = usize::MAX;
            let mut evaluated: Vec<EvaluatedCandidate> = Vec::new();
            let mut heap: BinaryHeap<LpCandidate<'_, '_>> = BinaryHeap::new();
            let mut iter = scored.into_iter().enumerate().peekable();
            let can_prune_bf = |bound: f64,
                                order: usize,
                                lim_after: Option<f64>,
                                lim_before: Option<f64>,
                                best_ord: usize| {
                if order > best_ord {
                    lim_after.is_some_and(|lim| bound >= lim)
                } else {
                    lim_before.is_some_and(|lim| bound > lim)
                }
            };
            loop {
                let lim_after = best_tpot.map(|t| t * (1.0 + tie_band));
                let lim_before = lim_after.map(|lim| lim * (1.0 + 1e-8));
                while let Some(&(idx, (split_lb, _, _))) = iter.peek() {
                    if can_prune_bf(split_lb, idx, lim_after, lim_before, best_order) {
                        pruned += n - idx;
                        iter.by_ref().for_each(drop);
                        break;
                    }
                    if heap.peek().is_some_and(|top| top.lp_bound <= split_lb) {
                        break;
                    }
                    let Some((order, (split_lb, _, plan))) = iter.next() else {
                        break;
                    };
                    let gst = group_state(state, &plan);
                    let padded = self.padded(&gst)?;
                    #[allow(clippy::cast_possible_truncation)]
                    let even_sizes = plan.stages(self.model.layers.len() as u32)?;
                    let ctx =
                        match PlacementContext::new_with_cache(self, &plan, &padded, mode, reuse) {
                            Ok(c) => c,
                            Err(CostError::Plan(_)) => continue,
                            Err(e) => return Err(e),
                        };
                    let Some(cap_total) = ctx.capacity_lower_bound(&even_sizes) else {
                        pruned += 1;
                        continue;
                    };
                    if lim_after.is_some() {
                        let cap_tpot = self.pipeline_bound_down(
                            &plan,
                            &padded,
                            &[div_down(cap_total, f64::from(plan.pp))],
                            cap_total,
                        )?;
                        if can_prune_bf(cap_tpot, order, lim_after, lim_before, best_order) {
                            pruned += 1;
                            continue;
                        }
                    }
                    let Some(lp_total) = ctx.relaxation_for_stages(&even_sizes)? else {
                        pruned += 1;
                        continue;
                    };
                    let lp_bound = self.pipeline_bound_down(
                        &plan,
                        &padded,
                        &[div_down(lp_total, f64::from(plan.pp))],
                        lp_total,
                    )?;
                    if can_prune_bf(lp_bound, order, lim_after, lim_before, best_order) {
                        pruned += 1;
                        continue;
                    }
                    heap.push(LpCandidate {
                        lp_bound,
                        split_bound: split_lb,
                        order,
                        plan,
                        gst,
                        ctx,
                    });
                }
                let Some(cand) = heap.pop() else {
                    break;
                };
                if lim_before.is_some_and(|lim| cand.lp_bound > lim) {
                    pruned += 1 + heap.len();
                    heap.clear();
                    if iter.peek().is_none_or(|&(idx, (split_lb, _, _))| {
                        can_prune_bf(split_lb, idx, lim_after, lim_before, best_order)
                    }) {
                        if let Some(&(idx, _)) = iter.peek() {
                            pruned += n - idx;
                        }
                        break;
                    }
                    continue;
                }
                if can_prune_bf(cand.lp_bound, cand.order, lim_after, lim_before, best_order) {
                    pruned += 1;
                    continue;
                }
                let r = match cand.ctx.place_for_stages(&cand.plan, &cand.gst) {
                    Ok(r) => r,
                    Err(CostError::Plan(_)) => continue,
                    Err(e) => return Err(e),
                };
                placed += 1;
                let Some(r) = r.filter(|r| r.step.feasible) else {
                    continue;
                };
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
                let better = best_tpot.is_none_or(|bt| {
                    r.step.tpot < bt
                        || (r.step.tpot.to_bits() == bt.to_bits() && cand.order < best_order)
                });
                if better {
                    best_tpot = Some(r.step.tpot);
                    best_order = cand.order;
                }
                evaluated.push(EvaluatedCandidate {
                    order: cand.order,
                    split_bound: cand.split_bound,
                    lp_bound: cand.lp_bound,
                    placed: r,
                });
            }
            // Replay evaluated candidates in `scored` order to preserve main's exact 1e-9 pruning
            // margin and `feasible` push order for equal-TPOT ties.
            evaluated.sort_by_key(|e| e.order);
            for e in evaluated {
                if let Some(b) = &best {
                    let inc = b.step.tpot * (1.0 + tie_band) * (1.0 - 1e-9);
                    if e.split_bound >= inc || e.lp_bound >= inc {
                        continue;
                    }
                }
                if best
                    .as_ref()
                    .is_none_or(|b| e.placed.step.tpot < b.step.tpot)
                {
                    if let Some(old) = best.replace(e.placed) {
                        feasible.push(old);
                    }
                } else if tie_band > 0.0 {
                    feasible.push(e.placed);
                }
            }
        } else {
            std::thread::scope(|scope| -> Result<(), CostError> {
                let mut window = Lookahead {
                    reuse,
                    cm: self,
                    state,
                    mode,
                    workers,
                    pending_limit: (stage_workers && workers > 1).then_some(f64::INFINITY),
                    permit: None,
                    ready: std::collections::VecDeque::new(),
                };
                let mut splits = scored.into_iter();
                while let Some((bound, _, plan)) = splits.next() {
                    // Replay every bound and error in scored order. Jobs may skip
                    // over neighbours, so match them by the remaining tail length.
                    let ready = window.advance(splits.len());
                    let inc = if let (true, Some(b)) = (prune, &best) {
                        let lim = b.step.tpot * (1.0 + tie_band) * (1.0 - 1e-9);
                        if bound >= lim {
                            pruned += 1 + splits.len();
                            break;
                        }
                        Some(lim)
                    } else {
                        None
                    };
                    let gst = group_state(state, &plan);
                    let padded = self.padded(&gst)?;
                    #[allow(clippy::cast_possible_truncation)]
                    let even_sizes = plan.stages(self.model.layers.len() as u32)?;
                    let ctx =
                        match PlacementContext::new_with_cache(self, &plan, &padded, mode, reuse) {
                            Ok(c) => c,
                            Err(CostError::Plan(_)) => continue,
                            Err(e) => return Err(e),
                        };
                    let exact = space.stages == Stages::Exact && plan.pp > 1;
                    let mut estimate = bound;
                    if let Some(lim) = inc
                        && !exact
                    {
                        let bounds = if let Some((bounds, _)) = &ready {
                            bounds.at_limit(lim)
                        } else {
                            match self.capacity_bound(&ctx, &plan, &padded, &even_sizes)? {
                                Some(cap) => {
                                    self.solve_bounds(&ctx, &plan, &padded, &even_sizes, lim, cap)?
                                }
                                None => None,
                            }
                        };
                        let Some(bounds) = bounds else {
                            pruned += 1;
                            continue;
                        };
                        estimate = bounds.lp;
                    }
                    // Until we have an incumbent the cheap split bound may
                    // miss most of the cost of spilling into slower tiers.
                    // Use the same capacity estimate as the scan for its
                    // budget only. Never prune the current split here.
                    if workers > 0
                        && !splits.as_slice().is_empty()
                        && inc.is_none()
                        && let Ok(Some(cap)) =
                            self.capacity_bound(&ctx, &plan, &padded, &even_sizes)
                    {
                        estimate = estimate.max(cap);
                    }
                    let predicted = (estimate * (1.0 + tie_band)).min(inc.unwrap_or(f64::INFINITY));
                    let from_worker = ready.is_some();
                    let mut stage_cache = StageMilpCache::new();
                    let result = if let Some((_, p)) = ready {
                        // Reuse a vacated slot only while another split is still
                        // running. Never start a new wave just to wait on it.
                        if window.pending_limit.is_some()
                            && window.ready.iter().any(|(_, job)| !job.is_finished())
                        {
                            window.fill(
                                scope,
                                &WINDOW,
                                splits.as_slice(),
                                predicted,
                                tie_band,
                                false,
                            );
                        }
                        Ok(Some(p))
                    } else {
                        if workers > 0 && !splits.as_slice().is_empty() {
                            // Prefer the caller's own stages to another divisible
                            // job when the first placement spills.
                            let reserve = stage_workers
                                && workers > 1
                                && plan.pp > 1
                                && inc.is_none()
                                && estimate > bound;
                            window.fill(
                                scope,
                                &WINDOW,
                                splits.as_slice(),
                                predicted,
                                tie_band,
                                reserve,
                            );
                        }
                        // Borrow only unoccupied slots. Keep the permit until the
                        // final stage helper has joined. Other callers stay serial.
                        let spare = if stage_workers
                            && workers > 0
                            && plan.pp > 1
                            && window.permit.is_none()
                        {
                            WINDOW.try_lock().ok()
                        } else {
                            None
                        };
                        let idle = if stage_workers && (spare.is_some() || window.permit.is_some())
                        {
                            workers
                                - window
                                    .ready
                                    .iter()
                                    .filter(|(_, j)| !j.is_finished())
                                    .count()
                        } else {
                            0
                        };
                        ctx.prime_stages(&even_sizes, &mut stage_cache, idle)
                            .and_then(|()| {
                                ctx.place_for_stages_cached(&plan, &gst, &mut stage_cache)
                            })
                    };
                    let r = match result {
                        Ok(r) => r,
                        Err(CostError::Plan(_)) => continue,
                        Err(e) => return Err(e),
                    };
                    placed += 1;
                    let mut r = r.filter(|r| r.step.feasible);
                    let exact_res = if exact {
                        let even = r.as_ref().map(|e| e.step.tpot);
                        let inc = best.as_ref().map(|b| b.step.tpot * (1.0 + tie_band));
                        let limit = match (even, inc) {
                            (Some(a), Some(b)) => Some(a.min(b)),
                            (a, b) => a.or(b),
                        };
                        self.exact_stages(&plan, state, mode, limit)?
                    } else {
                        None
                    };
                    if let Some(x) =
                        exact_res.filter(|x| r.as_ref().is_none_or(|e| x.step.tpot < e.step.tpot))
                    {
                        r = Some(x);
                    }
                    let Some(mut r) = r else {
                        continue;
                    };
                    if !from_worker && space.stages == Stages::Rebalanced && plan.pp > 1 {
                        // The first split bound can leave the queue empty.
                        // If the even placement was slower, its stage helpers
                        // have now joined. Try the next splits while the caller
                        // rebalances this one, still within the same budget.
                        if window.pending_limit.is_some()
                            && window.ready.is_empty()
                            && !splits.as_slice().is_empty()
                        {
                            let even =
                                (r.step.tpot * (1.0 + tie_band)).min(inc.unwrap_or(f64::INFINITY));
                            if even > predicted {
                                window.fill(
                                    scope,
                                    &WINDOW,
                                    splits.as_slice(),
                                    even,
                                    tie_band,
                                    false,
                                );
                            }
                        }
                        r = Self::rebalance_with_ctx_cached(
                            &plan,
                            r,
                            &gst,
                            &ctx,
                            &mut stage_cache,
                        )?;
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
                Ok(())
            })?;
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

/// The two checks for one split. A scheduling limit can be looser than the
/// incumbent at replay. Neither estimate is a substitute for the other.
#[derive(Clone, Copy)]
struct SplitBounds {
    capacity: f64,
    lp: f64,
}

impl SplitBounds {
    fn at_limit(self, limit: f64) -> Option<Self> {
        if self.capacity >= limit || self.lp >= limit {
            None
        } else {
            Some(self)
        }
    }
}

type PlacementJob<'s> = std::thread::ScopedJoinHandle<'s, Option<(SplitBounds, Placed)>>;

/// Carry fully evaluated rebalanced placements with their split bounds.
/// Only the caller can prune, in scored order against its current limit.
struct Lookahead<'s, 'a> {
    reuse: Option<&'s UniformEmaxCache>,
    cm: &'s CostModel<'a>,
    state: &'s State,
    mode: Mode,
    workers: usize,
    // Only for multi-worker HAL. While jobs remain, keep the scheduling
    // estimate at the tail of the queue. Never use it for pruning.
    pending_limit: Option<f64>,
    permit: Option<std::sync::MutexGuard<'s, ()>>,
    ready: std::collections::VecDeque<(usize, PlacementJob<'s>)>,
}

impl<'s> Lookahead<'s, '_> {
    fn advance(&mut self, remaining: usize) -> Option<(SplitBounds, Placed)> {
        let &(key, _) = self.ready.front()?;
        if key != remaining {
            return None;
        }
        // Worker failure leaves the normal caller path in charge of errors.
        let placed = self.ready.pop_front()?.1.join().ok().flatten();
        if self.ready.is_empty() {
            self.permit = None;
        }
        placed
    }

    fn fill(
        &mut self,
        scope: &'s std::thread::Scope<'s, '_>,
        gate: &'s std::sync::Mutex<()>,
        rest: &[(f64, usize, Plan)],
        mut limit: f64,
        tie_band: f64,
        reserve: bool,
    ) {
        const MAX_SCAN: usize = 16;
        // A caller with no outstanding work may try again on the next
        // split. Do not monopolise the permit for an entire search.
        if self.permit.is_none() {
            let Ok(permit) = gate.try_lock() else { return };
            self.permit = Some(permit);
        }
        let (cm, state, mode) = (self.cm, self.state, self.mode);
        let running = self.ready.iter().filter(|(_, j)| !j.is_finished()).count();
        // Retain at most one extra completed placement. Even if every
        // candidate fits, this queue and the speculative budget stay bounded.
        let slots = (self.workers - running).min(self.workers + 1 - self.ready.len());
        // On a spill, look one window farther for an indivisible split.
        // It cannot use stage helpers later. Otherwise leave that last
        // slot for the caller. Do not expand the general scan.
        let scan = if reserve { 2 * MAX_SCAN } else { MAX_SCAN };
        if let Some(hint) = self.pending_limit
            && !self.ready.is_empty()
        {
            limit = limit.min(hint);
        }
        // Capacity is cheap. Leave the relaxation and all placement
        // solves to the worker so they can overlap the caller's work.
        let prefer_single = self.workers == 1 && mode == Mode::Hal && cm.mv.num_paths() <= 5;
        let mut first = None;
        let mut batch = Vec::new();
        for (i, (lb, _, next)) in rest.iter().enumerate().take(scan) {
            if batch.len() == slots || *lb >= limit {
                break;
            }
            let key = rest.len() - i - 1;
            if self.ready.iter().any(|&(k, _)| k == key) {
                continue;
            }
            if reserve && next.pp > 1 && (batch.len() + 1 == slots || i >= MAX_SCAN) {
                continue;
            }
            let gst = group_state(state, next);
            let Ok(padded) = cm.padded(&gst) else {
                continue;
            };
            #[allow(clippy::cast_possible_truncation)]
            let Ok(sizes) = next.stages(cm.model.layers.len() as u32) else {
                continue;
            };
            let Ok(ctx) = PlacementContext::new_with_cache(cm, next, &padded, mode, self.reuse)
            else {
                continue;
            };
            let Ok(Some(capacity)) = cm.capacity_bound(&ctx, next, &padded, &sizes) else {
                continue;
            };
            if capacity >= limit {
                continue;
            }
            let candidate = (key, next, ctx, sizes, padded, gst, limit, capacity);
            limit = limit.min(capacity * (1.0 + tie_band));
            if prefer_single && next.pp > 1 {
                // One large stage cannot use spare helpers later.
                // Prefer it to an earlier, divisible job. Keep the first
                // option if the bounded scan finds no such stage.
                if first.is_none() {
                    first = Some(candidate);
                }
                continue;
            }
            batch.push(candidate);
        }
        if batch.is_empty() {
            batch.extend(first);
        }
        for (key, next, ctx, sizes, padded, gst, budget, capacity) in batch {
            let plan = next.clone();
            let Ok(job) = std::thread::Builder::new().spawn_scoped(scope, move || {
                let bounds = cm
                    .solve_bounds(&ctx, &plan, &padded, &sizes, budget, capacity)
                    .ok()??;
                let mut cache = StageMilpCache::new();
                let mut placed = ctx
                    .place_for_stages_cached(&plan, &gst, &mut cache)
                    .ok()??;
                if placed.step.feasible && plan.pp > 1 {
                    if mode != Mode::Hal || cm.mv.num_paths() > 5 {
                        cache.clear();
                    }
                    placed =
                        CostModel::rebalance_with_ctx_cached(&plan, placed, &gst, &ctx, &mut cache)
                            .ok()?;
                }
                Some((bounds, placed))
            }) else {
                break;
            };
            // A later single stage may already be queued. Fill gaps before
            // it without changing the order in which advance consumes jobs.
            let index = self.ready.partition_point(|&(k, _)| k > key);
            self.ready.insert(index, (key, job));
            if let Some(hint) = &mut self.pending_limit {
                *hint = limit;
            }
        }
        if self.ready.is_empty() {
            self.permit = None;
        }
    }
}

impl Drop for Lookahead<'_, '_> {
    fn drop(&mut self) {
        // Early pruning or errors must still join workers. A panic in
        // discarded speculative work must not escape the thread scope.
        for (_, job) in self.ready.drain(..) {
            let _ = job.join();
        }
    }
}

/// Candidate evaluated during best-first search, buffered so final selection replays `scored` order.
struct EvaluatedCandidate {
    order: usize,
    split_bound: f64,
    lp_bound: f64,
    placed: Placed,
}

/// Priority-queue entry ordered by smallest `(lp_bound, order)` (min-heap via reversed `Ord`).
struct LpCandidate<'c, 'a> {
    lp_bound: f64,
    split_bound: f64,
    order: usize,
    plan: Plan,
    gst: State,
    ctx: PlacementContext<'c, 'a>,
}

impl PartialEq for LpCandidate<'_, '_> {
    fn eq(&self, other: &Self) -> bool {
        self.lp_bound.to_bits() == other.lp_bound.to_bits() && self.order == other.order
    }
}

impl Eq for LpCandidate<'_, '_> {}

impl PartialOrd for LpCandidate<'_, '_> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for LpCandidate<'_, '_> {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .lp_bound
            .total_cmp(&self.lp_bound)
            .then(other.order.cmp(&self.order))
    }
}

/// A stage's dense weights are read every step, and what the tiers off a path can't hold
/// must sit on that path. A layer reads at least its bytes on each path over that path's
/// bandwidth, so a stage takes at least, for every path `p`,
/// `(stage dense bytes - capacity of the tiers not on p) / bandwidth of p` plus its layers'
/// fixed time (sync, overhead). Other classes and the embedding only take more capacity, so
/// leaving them out keeps the bound valid.
struct ForcedReads {
    /// Dense weight bytes read per step, per layer type and device.
    dense: Vec<f64>,
    /// Fixed time per layer type (sync plus per-layer overhead).
    fixed: Vec<f64>,
    /// Per path: usable capacity of the tiers not on it, and its fastest tier bandwidth.
    paths: Vec<(f64, f64)>,
}

impl ForcedReads {
    fn bound(&self, types: &[usize]) -> f64 {
        let bytes: f64 = types.iter().map(|&t| self.dense[t]).sum();
        let fixed: f64 = types.iter().map(|&t| self.fixed[t]).sum();
        let read = self
            .paths
            .iter()
            .map(|&(others, bw)| (bytes - others).max(0.0) / bw)
            .fold(0.0, f64::max);
        read + fixed
    }
}

/// Stages that can appear in a partition: `index[i][j]` (layers `[i, j)`, `usize::MAX` if
/// none) indexes `range` (a representative range) and `cost` (its bound, then its exact cost).
struct StageKeys {
    index: Vec<Vec<usize>>,
    range: Vec<(usize, usize)>,
    cost: Vec<f64>,
}

/// Stage sizes minimising the sum of `cost[i][j]` (stage of layers `[i, j)`) over contiguous
/// partitions of `l` layers into `pp` non-empty stages, using only stages costing at most
/// `cap`; `None` if no such partition exists. O(pp · l²).
fn min_sum_partition(cost: &[Vec<f64>], l: usize, pp: usize, cap: f64) -> Option<Vec<usize>> {
    let inf = f64::INFINITY;
    // f[s][j]: least sum covering layers [0, j) with s stages.
    let mut f = vec![vec![inf; l + 1]; pp + 1];
    let mut from = vec![vec![0usize; l + 1]; pp + 1];
    f[0][0] = 0.0;
    for s in 1..=pp {
        for j in s..=l {
            for i in (s - 1)..j {
                let c = cost[i][j];
                if f[s - 1][i].is_finite() && c <= cap {
                    let v = f[s - 1][i] + c;
                    if v < f[s][j] {
                        f[s][j] = v;
                        from[s][j] = i;
                    }
                }
            }
        }
    }
    if !f[pp][l].is_finite() {
        return None;
    }
    let mut sizes = Vec::with_capacity(pp);
    let mut j = l;
    for s in (1..=pp).rev() {
        let i = from[s][j];
        sizes.push(j - i);
        j = i;
    }
    sizes.reverse();
    Some(sizes)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::cost::Calib;
    use crate::cost::inventory::{Layer, LoraDims, Shard, Tensor, TpUnit};
    use crate::machine::{Machine, NumFormat};
    use crate::model::TensorClass;
    use crate::units::{Bytes, BytesPerS, Nanos};

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    fn two_tier_machine(
        devices: u32,
        hbm_bytes: f64,
        hbm_bw: f64,
        host_bw: f64,
        hop_ns: f64,
    ) -> Machine {
        let mut m = Machine::load(repo_root().join("machines/h100-host.yaml"))
            .expect("h100-host")
            .machine;
        m.device_count = devices;
        m.shared_nodes.clear();
        m.device.paths.truncate(2);
        m.device.paths[0].read_bytes_per_s = BytesPerS(hbm_bw);
        m.device.paths[0].latency_ns = Nanos(0.0);
        m.device.paths[1].read_bytes_per_s = BytesPerS(host_bw);
        m.device.paths[1].latency_ns = Nanos(0.0);
        m.device.paths[1].via.clear();
        m.device.tiers.truncate(2);
        m.device.tiers[0].capacity_bytes = Bytes(hbm_bytes);
        m.device.tiers[1].capacity_bytes = Bytes(1e15);
        m.topology[0].devices = devices;
        m.topology[0].bytes_per_s = BytesPerS(1e12);
        m.topology[0].hop_ns = Nanos(hop_ns);
        m
    }

    fn homogeneous_inventory(
        num_layers: u32,
        layer_params: u64,
        vocab: u64,
        hidden: u64,
        holds_head: bool,
    ) -> Inventory {
        let layers = (0..num_layers)
            .map(|index| Layer {
                index,
                prefill: crate::cost::PrefillShape::default(),
                tensors: vec![Tensor {
                    class: TensorClass::Mlp,
                    params: layer_params,
                    shard: Shard::Replicate,
                    count: 1,
                }],
                kv_elements_per_token: 0,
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
            })
            .collect();
        Inventory {
            layers,
            mtp_layers: Vec::new(),
            draft: None,
            vocab,
            hidden,
            word_width: hidden,
            head_width: hidden,
            tied: false,
            outer_norms: 0,
            holds_embedding: false,
            holds_head,
            vision: None,
            tp_units: vec![TpUnit {
                what: "query heads",
                count: 1,
                replicable: false,
                without_ep: false,
            }],
            lora_targets: Vec::new(),
            model_type: String::new(),
        }
    }

    /// Reference `main` search loop in `scored` order (with the 1e-9 margin and main's exact
    /// `feasible` push order).
    fn main_search_reference(
        cm: &CostModel<'_>,
        base: &Plan,
        state: &State,
        space: &SplitSpace,
        mode: Mode,
        prune: bool,
        tie_band: f64,
    ) -> SearchResult {
        let cands = candidates(cm.model, base, space, state.batch());
        let mut scored: Vec<(f64, usize, Plan)> = Vec::new();
        for (i, p) in cands.into_iter().enumerate() {
            let bound = if space.stages == Stages::Exact && p.pp > 1 {
                cm.partition_free_bound(&p, state)
            } else {
                cm.split_bound(&p, state)
            };
            if let Ok(b) = bound {
                scored.push((b, i, p));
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
                if !(space.stages == Stages::Exact && plan.pp > 1) {
                    match cm.lp_bound(&plan, state, mode).expect("lp") {
                        Some(lp) if lp < inc => {}
                        _ => {
                            pruned += 1;
                            continue;
                        }
                    }
                }
            }
            let Ok(r) = cm.place(&plan, &group_state(state, &plan), mode) else {
                continue;
            };
            placed += 1;
            let Some(mut r) = r.filter(|r| r.step.feasible) else {
                continue;
            };
            if space.stages == Stages::Rebalanced && plan.pp > 1 {
                let gst = group_state(state, &plan);
                let padded = cm.padded(&gst).expect("padded");
                let ctx = PlacementContext::new(cm, &plan, &padded, mode).expect("ctx");
                r = CostModel::rebalance_with_ctx(&plan, r, &gst, &ctx).expect("rebalance");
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
        SearchResult {
            best,
            ties,
            candidates: n,
            placed,
            pruned,
        }
    }

    #[test]
    fn ties_preserve_main_push_order_and_1e9_margin() {
        // 4 layers x 10 GB each; HBM holds 10 GB (fits pp=4 with 1 layer/stage, spills 10 GB/stage
        // on pp=2). With zero host/overhead constants and positive hop time, pp=2 with G=1 and G=2
        // both hit `loop_t = 2*T_s + 2*hop > G*T_s`, so they share bit-identical `split_bound` and
        // `tpot`, and precede pp=4 (4*hop > 2*hop) in `scored` order, while pp=4 has strictly lower
        // actual TPOT. Main pushes (pp=2, G=2) BEFORE (pp=4, G=1) displaces (pp=2, G=1) into
        // `feasible`, so equal-TPOT ties must appear with G=2 BEFORE G=1.
        let m = two_tier_machine(4, 10e9, 1e12, 1e11, 1e5);
        let inv = homogeneous_inventory(4, 5_000_000_000, 1, 0, false);
        let calib = Calib {
            c0_s: 0.0,
            c1_s: 0.0,
            overhead_layer_s: 0.0,
            reserve_fraction: std::collections::BTreeMap::new(),
            ..Calib::default()
        };
        let cm = CostModel::new(&inv, &m, calib.clone());
        let base = Plan {
            weight_format: NumFormat::Bf16,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        let state = State {
            contexts: vec![1.0; 4],
            ..State::default()
        };
        let space = SplitSpace {
            allow_dp: true,
            max_pp: Some(4),
            groups: vec![1, 2],
            stages: Stages::Even,
            ..SplitSpace::new(4)
        };

        let got = cm
            .search_with_ties(&base, &state, &space, Mode::Hal, true, 5.0)
            .expect("search");
        let want = main_search_reference(&cm, &base, &state, &space, Mode::Hal, true, 5.0);

        let got_best = got.best.as_ref().expect("best");
        let want_best = want.best.as_ref().expect("want best");
        assert_eq!(got_best.plan.pp, 4);
        assert_eq!(got_best.step.tpot.to_bits(), want_best.step.tpot.to_bits());
        assert_eq!(got.ties.len(), want.ties.len());

        // Pin that equal-TPOT ties actually appear in main's displaced push order (G=2 before G=1).
        let pp2_ties: Vec<(u32, u64)> = got
            .ties
            .iter()
            .filter(|p| p.plan.pp == 2)
            .map(|p| (p.plan.groups_in_flight, p.step.tpot.to_bits()))
            .collect();
        assert_eq!(pp2_ties.len(), 2);
        assert_eq!(pp2_ties[0].1, pp2_ties[1].1, "equal TPOT required");
        assert_eq!(
            (pp2_ties[0].0, pp2_ties[1].0),
            (2, 1),
            "main pushes G=2 before pp=4 displaces G=1"
        );
        for (g, w) in got.ties.iter().zip(&want.ties) {
            assert_eq!(
                (g.plan.tp, g.plan.dp, g.plan.pp, g.plan.groups_in_flight),
                (w.plan.tp, w.plan.dp, w.plan.pp, w.plan.groups_in_flight)
            );
            assert_eq!(g.step.tpot.to_bits(), w.step.tpot.to_bits());
        }

        // Pin the 1e-9 pruning margin: on a 1-tier-fitting machine where pp=1 is fastest (order 0)
        // and pp=2 is slightly slower (order 1, lp == split_bound == tpot), pick `tie_band` so
        // `best * (1 + tie_band) >= tpot(pp=2)` while `best * (1 + tie_band) * (1 - 1e-9) < tpot(pp=2)`.
        // Main prunes pp=2 (empty `ties`); removing the 1e-9 margin would add pp=2 to `ties`.
        let m_fit = two_tier_machine(2, 100e9, 1e12, 1e11, 1e5);
        let cm_fit = CostModel::new(&inv, &m_fit, calib);
        let space_fit = SplitSpace {
            allow_dp: true,
            max_pp: Some(2),
            groups: vec![1],
            stages: Stages::Even,
            ..SplitSpace::new(2)
        };
        let all = cm_fit
            .search_with_ties(&base, &state, &space_fit, Mode::Hal, false, 10.0)
            .expect("unpruned");
        let t_fast = all.best.as_ref().expect("fast").step.tpot;
        let t_slow = all.ties[0].step.tpot;
        assert!(t_slow > t_fast);
        let boundary_band = (t_slow / t_fast) * (1.0 + 1e-12) - 1.0;
        assert!(t_fast * (1.0 + boundary_band) >= t_slow);
        assert!(t_fast * (1.0 + boundary_band) * (1.0 - 1e-9) < t_slow);

        for stages in [Stages::Even, Stages::Rebalanced] {
            let sp = SplitSpace {
                stages,
                ..space_fit.clone()
            };
            let got_b = cm_fit
                .search_with_ties(&base, &state, &sp, Mode::Hal, true, boundary_band)
                .expect("boundary");
            let want_b =
                main_search_reference(&cm_fit, &base, &state, &sp, Mode::Hal, true, boundary_band);
            assert!(
                want_b.ties.is_empty(),
                "main prunes boundary candidate via 1e-9 margin"
            );
            assert_eq!(got_b.ties.len(), want_b.ties.len());
        }
    }

    #[test]
    fn lookahead_crosses_a_gap_and_returns_the_permit() {
        // One worker even on a single CPU, with a private permit so other
        // concurrently running searches cannot turn this into a serial test.
        let gate = std::sync::Mutex::new(());
        let m = two_tier_machine(4, 30e9, 1e12, 1e10, 1e6);
        let inv = homogeneous_inventory(4, 5_000_000_000, 7_500_000, 1_000, true);
        let cm = CostModel::new(
            &inv,
            &m,
            Calib {
                reserve_fraction: std::collections::BTreeMap::new(),
                ..Calib::default()
            },
        );
        let state = State {
            contexts: vec![1.0; 2],
            ..State::default()
        };
        let first = Plan {
            dp: 2,
            pp: 2,
            weight_format: NumFormat::Bf16,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        let next = Plan {
            dp: 1,
            pp: 4,
            ..first.clone()
        };
        let mode = Mode::Hal;
        // Use the same conservative split bound for both entries. The
        // capacity screen should skip the first and schedule the second.
        let lp = |p| cm.lp_bound(p, &state, mode).expect("LP").expect("fits");
        let (a, b) = (lp(&first), lp(&next));
        assert_ne!(a.to_bits(), b.to_bits());
        let (bad, good) = if a > b { (first, next) } else { (next, first) };
        let limit = a.midpoint(b);
        let rest = [(0.0, 1, bad), (0.0, 2, good)];
        let p = &rest[1].2;
        let gst = group_state(&state, p);
        let padded = cm.padded(&gst).expect("padded");
        let ctx = PlacementContext::new(&cm, p, &padded, mode).expect("ctx");
        let even = cm
            .place(p, &gst, mode)
            .expect("serial neighbour")
            .expect("feasible");
        let expected = CostModel::rebalance_with_ctx(p, even, &gst, &ctx).expect("rebalance");
        std::thread::scope(|scope| {
            let mut window = Lookahead {
                reuse: None,
                cm: &cm,
                state: &state,
                mode,
                workers: 1,
                pending_limit: None,
                permit: None,
                ready: std::collections::VecDeque::new(),
            };
            let held = gate.lock().expect("private permit");
            window.fill(scope, &gate, &rest, limit, DEFAULT_TIE_BAND, false);
            assert!(window.ready.is_empty());
            drop(held);

            window.fill(scope, &gate, &rest[..1], limit, DEFAULT_TIE_BAND, false);
            assert!(window.ready.is_empty());
            assert!(gate.try_lock().is_ok());
            window.fill(scope, &gate, &rest, limit, DEFAULT_TIE_BAND, false);
            assert_eq!(window.ready.len(), 1);
            assert!(gate.try_lock().is_err());
            assert!(window.advance(1).is_none());
            let (bounds, actual) = window.advance(0).expect("worker placed the second split");
            assert_eq!(bounds.lp.to_bits(), a.min(b).to_bits());
            assert!(bounds.at_limit(limit).is_some());
            assert!(bounds.at_limit(bounds.lp).is_none());
            assert!(bounds.at_limit(bounds.capacity).is_none());
            assert!(window.ready.is_empty());
            assert!(gate.try_lock().is_ok());
            assert_eq!(actual.plan, expected.plan);
            assert_eq!(actual.step, expected.step);
            assert_eq!(actual.objective_s.to_bits(), expected.objective_s.to_bits());

            // With no competing limit, the skipped neighbour must come back
            // rebalanced. Its initial [2, 2] placement spills the output head.
            window.fill(
                scope,
                &gate,
                &rest[..1],
                f64::INFINITY,
                DEFAULT_TIE_BAND,
                false,
            );
            let (_, shifted) = window
                .advance(0)
                .expect("worker rebalanced the first split");
            assert_eq!(shifted.plan.stage_layers.as_deref(), Some(&[3, 1][..]));
            assert!(gate.try_lock().is_ok());
        });
    }

    #[test]
    fn one_helper_can_take_a_later_unsplittable_stage() {
        let gate = std::sync::Mutex::new(());
        let m = two_tier_machine(4, 80e9, 1e12, 1e10, 1e3);
        let inv = homogeneous_inventory(4, 5_000_000_000, 7_500_000, 1_000, true);
        let cm = CostModel::new(&inv, &m, Calib::default());
        let state = State {
            contexts: vec![1.0; 4],
            ..State::default()
        };
        let mode = Mode::Hal;
        let multi = Plan {
            dp: 2,
            pp: 2,
            weight_format: NumFormat::Bf16,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        let single = Plan {
            dp: 4,
            pp: 1,
            ..multi.clone()
        };
        let rest = [(0.0, 1, multi), (0.0, 2, single)];
        let p = &rest[1].2;
        let expected = cm.place(p, &state, mode).expect("placement").expect("fits");
        std::thread::scope(|scope| {
            let mut window = Lookahead {
                reuse: None,
                cm: &cm,
                state: &state,
                mode,
                workers: 1,
                pending_limit: None,
                permit: None,
                ready: std::collections::VecDeque::new(),
            };
            window.fill(scope, &gate, &rest, f64::INFINITY, 8.0, false);
            assert!(window.advance(1).is_none());
            assert!(gate.try_lock().is_err());
            let (bounds, actual) = window.advance(0).expect("single-stage worker");
            assert_eq!(
                bounds.lp.to_bits(),
                cm.lp_bound(p, &state, mode).unwrap().unwrap().to_bits()
            );
            assert_eq!(expected.plan, actual.plan);
            assert_eq!(expected.step, actual.step);
            assert!(gate.try_lock().is_ok());
        });
    }

    #[test]
    fn parallel_scores_keep_candidate_order_errors_and_cache() {
        let m = two_tier_machine(16, 80e9, 1e12, 1e10, 1e3);
        let spec = crate::model::ModelSpec::from_hf_config_path(
            repo_root().join("models/kimi-k2/config.json"),
        )
        .expect("model");
        let inv = Inventory::from_spec(&spec);
        let cm = CostModel::new(&inv, &m, Calib::default());
        let state = State {
            contexts: vec![4096.0; 64],
            ..State::default()
        };
        let space = SplitSpace {
            groups: vec![1, 2, 4],
            stages: Stages::Rebalanced,
            ..SplitSpace::new(m.device_count)
        };
        let mut plans = candidates(&inv, &Plan::default(), &space, state.batch());
        assert!(plans.iter().any(|p| p.expert_parallel));
        plans[1].stage_layers = Some(vec![0]);
        let mut serial = UniformEmaxCache::new();
        let bits = |r: Result<f64, CostError>| r.map(f64::to_bits).map_err(|e| e.to_string());
        let expected: Vec<_> = plans
            .iter()
            .map(|p| bits(cm.candidate_bound(p, &state, &space, &mut serial)))
            .collect();
        assert!(expected[1].is_err());
        assert!(expected.iter().any(Result::is_ok));
        assert!(!serial.is_empty());
        for workers in 1..=3 {
            let mut shared = UniformEmaxCache::new();
            let actual = cm.score_expert_splits(&plans, &state, &space, workers, &mut shared);
            assert_eq!(actual.len(), expected.len());
            for (item, want) in actual.into_iter().zip(&expected) {
                assert_eq!(&bits(item.expect("scored")), want);
            }
            assert_eq!(shared, serial);
        }
    }

    #[test]
    fn spill_window_backfills_before_a_distant_single_stage() {
        let gate = std::sync::Mutex::new(());
        let m = two_tier_machine(4, 80e9, 1e12, 1e10, 1e3);
        let inv = homogeneous_inventory(4, 5_000_000_000, 7_500_000, 1_000, true);
        let cm = CostModel::new(&inv, &m, Calib::default());
        let state = State {
            contexts: vec![1.0; 4],
            ..State::default()
        };
        let multi = Plan {
            dp: 2,
            pp: 2,
            weight_format: NumFormat::Bf16,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        let single = Plan {
            dp: 4,
            pp: 1,
            ..multi.clone()
        };
        let mut rest = vec![(0.0, 0, multi.clone()); 16];
        rest.push((0.0, 16, single.clone()));
        std::thread::scope(|scope| {
            let mut window = Lookahead {
                reuse: None,
                cm: &cm,
                state: &state,
                mode: Mode::Hal,
                workers: 2,
                pending_limit: Some(f64::INFINITY),
                permit: None,
                ready: std::collections::VecDeque::new(),
            };
            // No indivisible work: keep a helper for the caller's own stages.
            window.fill(scope, &gate, &rest[..2], f64::INFINITY, 8.0, true);
            assert_eq!(window.ready.len(), 1);
            assert!(window.advance(1).is_some());
            // A long job in the second part of the scan leaves a gap.
            window.fill(scope, &gate, &rest, f64::INFINITY, 8.0, true);
            assert_eq!(window.ready.len(), 2);
            assert!(window.advance(16).is_some());
            assert_eq!(window.ready.front().unwrap().0, 0);
            assert!(gate.try_lock().is_err());
            // Refill the last gap without scheduling that long job again.
            window.fill(scope, &gate, &rest[15..], f64::INFINITY, 8.0, false);
            assert_eq!(window.ready.len(), 2);
            let (_, near) = window.advance(1).expect("earlier split");
            assert_eq!(near.plan.pp, multi.pp);
            let (_, far) = window.advance(0).expect("single stage");
            assert_eq!(far.plan.pp, single.pp);
            assert!(window.ready.is_empty());
            assert!(gate.try_lock().is_ok());
        });
    }

    #[test]
    fn rebalanced_lookahead_replays_pruning_and_full_ties() {
        // An even split spills its head to host memory. Rebalancing it can
        // tighten the incumbent *after* work on a neighbour has started.
        let m = two_tier_machine(4, 30e9, 1e12, 1e10, 1e6);
        let inv = homogeneous_inventory(4, 5_000_000_000, 7_500_000, 1_000, true);
        let cm = CostModel::new(
            &inv,
            &m,
            Calib {
                c0_s: 0.0,
                c1_s: 0.0,
                overhead_layer_s: 0.0,
                reserve_fraction: std::collections::BTreeMap::new(),
                ..Calib::default()
            },
        );
        let base = Plan {
            weight_format: NumFormat::Bf16,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        let state = State {
            contexts: vec![1.0; 4],
            ..State::default()
        };
        let space = SplitSpace {
            groups: vec![1, 2, 4],
            stages: Stages::Rebalanced,
            ..SplitSpace::new(4)
        };
        for band in [1e-6, DEFAULT_TIE_BAND, 5.0] {
            let want = main_search_reference(&cm, &base, &state, &space, Mode::Hal, true, band);
            let got = cm
                .search_with_ties(&base, &state, &space, Mode::Hal, true, band)
                .expect("search");
            assert_eq!(
                (got.candidates, got.placed, got.pruned),
                (want.candidates, want.placed, want.pruned)
            );
            assert_eq!(got.ties.len(), want.ties.len());
            assert!(got.best.is_some());
            if band < DEFAULT_TIE_BAND {
                assert!(got.pruned > 0);
            } else if band > DEFAULT_TIE_BAND {
                assert!(got.ties.len() >= 2);
            }
            let actual = got.best.iter().chain(&got.ties);
            let expected = want.best.iter().chain(&want.ties);
            for (a, b) in actual.zip(expected) {
                assert_eq!(a.plan, b.plan);
                assert_eq!(a.step, b.step);
                assert_eq!(a.objective_s.to_bits(), b.objective_s.to_bits());
            }
        }
    }

    #[test]
    fn rebalanced_search_does_not_prune_via_even_split_best_first() {
        // Homogeneous 4-layer model (single layer type) with a 15 GB LM head on the last stage:
        // HBM = 30 GB (with 0% reserve).
        // - Candidate A (dp=2, pp=2, order 0 in scored): even split [2, 2] needs 35 GB on stage 1
        //   (spills 5 GB to slow DRAM -> high even-split LP bound), but rebalanced [3, 1] needs
        //   [30 GB, 25 GB] -> 0 DRAM spill and only 2 hops.
        // - Candidate B (dp=1, pp=4, order 1 in scored): even split [1, 1, 1, 1] fits in HBM with 4 hops.
        // Because `lp(B) <= tpot(B) < lp(A)` and `rebalanced_tpot(A) < tpot(B)`, running best-first
        // on even-split LP bounds in rebalanced mode would pop B first and falsely prune A.
        let m = two_tier_machine(4, 30e9, 1e12, 1e10, 1e6);
        let inv = homogeneous_inventory(4, 5_000_000_000, 7_500_000, 1_000, true);
        let calib = Calib {
            c0_s: 0.0,
            c1_s: 0.0,
            overhead_layer_s: 0.0,
            reserve_fraction: std::collections::BTreeMap::new(),
            ..Calib::default()
        };
        let cm = CostModel::new(&inv, &m, calib);
        assert_eq!(
            cm.layer_groups(&State::default()).unique.len(),
            1,
            "must be homogeneous to pin the old best-first guard"
        );
        let base = Plan {
            weight_format: NumFormat::Bf16,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        let state = State {
            contexts: vec![1.0; 2],
            ..State::default()
        };
        let plan_a = Plan {
            tp: 1,
            dp: 2,
            pp: 2,
            ..base.clone()
        };
        let plan_b = Plan {
            tp: 1,
            dp: 1,
            pp: 4,
            ..base.clone()
        };
        let sb_a = cm.split_bound(&plan_a, &state).expect("sb_a");
        let sb_b = cm.split_bound(&plan_b, &state).expect("sb_b");
        assert!(sb_a < sb_b, "A must precede B in scored order");

        let lp_a = cm
            .lp_bound(&plan_a, &state, Mode::Hal)
            .expect("lp_a")
            .expect("some");
        let lp_b = cm
            .lp_bound(&plan_b, &state, Mode::Hal)
            .expect("lp_b")
            .expect("some");
        let tpot_b = cm
            .place(&plan_b, &state, Mode::Hal)
            .expect("place_b")
            .expect("feasible_b")
            .step
            .tpot;
        assert!(
            lp_b <= tpot_b && tpot_b < lp_a,
            "must trigger even-split LP inversion: lp_b={lp_b}, tpot_b={tpot_b}, lp_a={lp_a}"
        );

        let space = SplitSpace {
            allow_dp: true,
            max_pp: Some(4),
            groups: vec![1],
            stages: Stages::Rebalanced,
            ..SplitSpace::new(4)
        };
        let pruned = cm
            .search(&base, &state, &space, Mode::Hal, true)
            .expect("pruned");
        let unpruned = cm
            .search(&base, &state, &space, Mode::Hal, false)
            .expect("unpruned");
        let pb = pruned.best.expect("pruned best");
        let ub = unpruned.best.expect("unpruned best");
        assert_eq!(pb.plan.pp, 2);
        assert_eq!(pb.plan.stage_layers.as_deref(), Some(&[3, 1][..]));
        assert!(pb.step.tpot < tpot_b);
        assert_eq!(pb.step.tpot.to_bits(), ub.step.tpot.to_bits());
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn rebalance_does_not_skip_round_on_small_fraction_drop() {
        // 4 layers x 10 GB each (10 ms/layer on 1 TB/s HBM) + a 2 GB LM head whose compute time
        // is just above 10 ms (~10.00001 ms) so `balance_stages` proposes [3, 1] over [2, 2] for
        // a ~10 ns gain per stage. Put both `hbm` (1 TB/s) and `host` (10 MB/s) on the same path
        // so any spill strictly increases read time:
        // - Even split [2, 2]: stage 0 = 20 GB, stage 1 = 22 GB -> both fit cleanly in HBM.
        // - Rebalanced [3, 1]: stage 0 = 30_000_000_060 B = hbm * (1 + 5e-10).
        //   In the LP/MILP (CAP_RHS = 1 - 1e-9), stage 0 must spill ~1.5e-9 (< 1e-6) to 10 MB/s
        //   host, adding ~4.5 us to the LP bound so `lp_tpot([3, 1]) > even.step.tpot` (which
        //   would trigger an LP early exit). In `place_for_stages`, fractions < 1e-6 are dropped
        //   to 0 and renormalized to 100% HBM, and `step()` accepts `1 + 5e-10 <= 1 + 1e-9`,
        //   yielding a strictly faster feasible plan.
        // 3 layers x (10 GB weights + 2 groups * 5 reqs * 2 B KV = 20 B KV) = 30_000_000_060 B.
        // Set HBM = 30_000_000_060 / (1 + 5e-10) so stage 0 of [3, 1] is 1 + 5e-10 of HBM
        // (feasible in `step()` which allows 1 + 1e-9, but overflows CAP_RHS = 1 - 1e-9 in the LP).
        let hbm = 30_000_000_060.0 / (1.0 + 5e-10);
        let mut m = two_tier_machine(2, hbm, 1e12, 1e7, 0.0);
        // Put both tiers on the same path so moving any fraction to `host` strictly increases
        // read time (no parallel-path discount), and give `host` a slow per-tier bandwidth.
        m.device.paths.truncate(1);
        m.device.tiers[1].path = m.device.paths[0].id.clone();
        m.device.tiers[1].read_bytes_per_s = Some(BytesPerS(1e7));
        // LM head: 1e9 params (2 GB), batch=5/group -> 2 * 5 * 1e9 = 1e10 FLOPs.
        // Choose bf16 peak so 1e10 / (peak * 0.7) = 0.01000001 s (~10.00001 ms, 10 ns > 10 ms).
        let peak = 1e10 / (0.7 * 0.010_000_01);
        m.device
            .compute
            .peak_flops_per_s
            .insert(NumFormat::Bf16, crate::units::FlopsPerS(peak));
        let layers = (0..4)
            .map(|index| Layer {
                index,
                prefill: crate::cost::PrefillShape::default(),
                tensors: vec![Tensor {
                    class: TensorClass::Norm,
                    params: 5_000_000_000,
                    shard: Shard::Replicate,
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
            })
            .collect();
        let inv = Inventory {
            layers,
            mtp_layers: Vec::new(),
            draft: None,
            vocab: 1_000_000,
            hidden: 1_000,
            word_width: 1_000,
            head_width: 1_000,
            tied: false,
            outer_norms: 0,
            holds_embedding: false,
            holds_head: true,
            vision: None,
            tp_units: vec![TpUnit {
                what: "query heads",
                count: 1,
                replicable: false,
                without_ep: false,
            }],
            lora_targets: Vec::new(),
            model_type: String::new(),
        };
        let calib = Calib {
            c0_s: 0.0,
            c1_s: 0.0,
            overhead_layer_s: 0.0,
            reserve_fraction: std::collections::BTreeMap::new(),
            ..Calib::default()
        };
        let cm = CostModel::new(&inv, &m, calib);
        let split = Plan {
            tp: 1,
            dp: 1,
            pp: 2,
            groups_in_flight: 2,
            weight_format: NumFormat::Bf16,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        let state = State {
            contexts: vec![1.0; 10], // 5 per group
            ..State::default()
        };
        let gst = group_state(&state, &split);
        let padded = cm.padded(&gst).expect("padded");
        let ctx = PlacementContext::new(&cm, &split, &padded, Mode::Hal).expect("ctx");

        let even = ctx
            .place_for_stages(&split, &gst)
            .expect("place even")
            .expect("even feasible");
        assert!(even.step.feasible);

        // Confirm the per-stage LP lower bound on [3, 1] strictly exceeds `even.step.tpot`, so an
        // LP early exit would skip this rebalance round.
        let stage_lp_3_1 = ctx
            .relaxation_stage_times(&[3, 1])
            .expect("lp [3, 1]")
            .expect("lp feasible");
        let lp_total_3_1: f64 = stage_lp_3_1.iter().copied().fold(0.0, add_down);
        let lp_tpot_3_1 = cm
            .pipeline_bound_down(&split, &gst, &stage_lp_3_1, lp_total_3_1)
            .expect("lp_tpot");
        assert!(
            lp_tpot_3_1 > even.step.tpot,
            "sanity: per-stage LP bound on [3, 1] ({lp_tpot_3_1}) must exceed even TPOT ({})",
            even.step.tpot
        );

        let rebalanced =
            CostModel::rebalance_with_ctx(&split, even.clone(), &gst, &ctx).expect("rebalance");
        assert_eq!(rebalanced.plan.stage_layers.as_deref(), Some(&[3, 1][..]));
        assert!(rebalanced.step.feasible);
        assert!(
            rebalanced.step.tpot < even.step.tpot,
            "rebalanced TPOT ({}) must beat even TPOT ({})",
            rebalanced.step.tpot,
            even.step.tpot
        );
    }

    /// `tpot_floor` is at most the TPOT of every plan the search returns, in every stage mode
    /// and at every batch, so a caller may skip a state it rules out (#365).
    #[test]
    fn tpot_floor_bounds_every_search() {
        let m = two_tier_machine(4, 30e9, 1e12, 1e10, 1e6);
        let inv = homogeneous_inventory(4, 5_000_000_000, 7_500_000, 1_000, true);
        let cm = CostModel::new(&inv, &m, Calib::default());
        let base = Plan {
            weight_format: NumFormat::Bf16,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        for stages in [Stages::Even, Stages::Rebalanced, Stages::Exact] {
            let space = SplitSpace {
                allow_dp: true,
                max_pp: Some(4),
                groups: vec![1],
                stages,
                ..SplitSpace::new(4)
            };
            for batch in [1usize, 2, 8, 32] {
                let state = State {
                    contexts: vec![512.0; batch],
                    ..State::default()
                };
                let floor = cm.tpot_floor(&base, &state, &space).expect("floor");
                let tight = cm
                    .tpot_floor_within(&base, &state, &space, Mode::Hal, Some(f64::INFINITY), &[])
                    .expect("tight floor");
                let best = cm
                    .search(&base, &state, &space, Mode::Hal, true)
                    .expect("search")
                    .best;
                if let Some(b) = best {
                    let f = floor.expect("a feasible plan has a valid split");
                    assert!(
                        f <= b.step.tpot,
                        "{stages:?} batch {batch}: {f} > {}",
                        b.step.tpot
                    );
                    assert!(f > 0.0);
                    let t = tight.expect("a feasible plan fits fractionally");
                    assert!(t >= f, "{stages:?} batch {batch}: tight {t} < cheap {f}");
                    assert!(
                        t <= b.step.tpot,
                        "{stages:?} batch {batch}: tight {t} > {}",
                        b.step.tpot
                    );
                    // Bounded at fewer decodes, the floor is at most the chosen plan's TPOT
                    // there, as a colocated instance prices it.
                    let fewer: Vec<State> = [1usize, batch.div_ceil(2)]
                        .iter()
                        .map(|&k| State {
                            contexts: vec![512.0; k],
                            ..State::default()
                        })
                        .collect();
                    let at_fewer = cm
                        .tpot_floor_within(
                            &base,
                            &state,
                            &space,
                            Mode::Hal,
                            Some(f64::INFINITY),
                            &fewer,
                        )
                        .expect("eval floor")
                        .expect("a candidate split");
                    for e in &fewer {
                        let got = cm.step(&b.plan, e, true).expect("step").tpot;
                        assert!(
                            at_fewer <= got,
                            "{stages:?} batch {batch} at {}: {at_fewer} > {got}",
                            e.contexts.len()
                        );
                    }
                }
            }
        }
    }
}
