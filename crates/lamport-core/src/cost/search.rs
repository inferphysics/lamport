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
use super::placement::{Mode, Placed, PlacementContext, add_down, div_down, mul_down};
use super::step::StepLoad;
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
/// correctly 67% of the time, larger gaps 98.7%.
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
            if pp > n_layers || space.max_pp.is_some_and(|m| pp > m) {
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
            let Some((lower, sizes)) = self.best_partition(split, &st, &costs(&cost), l, pp)?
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
        let type_of = self.layer_types();
        let unique = self.unique_layers();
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
    /// groups, every distinct stage cost tried as the largest allowed.
    fn best_partition(
        &self,
        split: &Plan,
        st: &State,
        cost: &[Vec<f64>],
        l: usize,
        pp: usize,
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
            let obj = self.pipeline_bound(split, st, &times, total)?;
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
    /// rounds); returns the better of the two. Reuses `ctx`'s precomputed terms and skips rounds
    /// whose exact LP relaxation already cannot beat the incumbent `placed.step.tpot`.
    fn rebalance_with_ctx(
        &self,
        split: &Plan,
        mut placed: Placed,
        eval_state: &State,
        ctx: &PlacementContext<'_, '_>,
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
            // Fast exact per-stage LP lower-bound check before running a full rebalance MILP:
            // every stage's MILP time is >= its certified downward-rounded LP relaxation time,
            // so `lp_tpot > placed.step.tpot` strictly proves no improving placement exists.
            let Some(stage_lp) = ctx.relaxation_stage_times(&new)? else {
                break;
            };
            let lp_total: f64 = stage_lp.iter().copied().fold(0.0, add_down);
            let lp_tpot = self.pipeline_bound_down(split, eval_state, &stage_lp, lp_total)?;
            if lp_tpot > placed.step.tpot {
                break;
            }
            let cand = Plan {
                stage_layers: Some(new),
                ..split.clone()
            };
            match ctx.place_for_stages(&cand, eval_state) {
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
        let st = self.padded(&group_state(state, plan))?;
        let load = StepLoad::new(&st, plan);
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(self.model.layers.len() as u32)?;
        let all_bw = self.mv.all_paths_bw();
        let weights_bound = self.mv.weights_bound();
        let type_lb: Vec<f64> = self
            .unique_layers()
            .iter()
            .map(|&u| {
                let lt = self.layer_terms_with_load(&self.model.layers[u], plan, &st, &load)?;
                let read = lt.read[2]
                    + if weights_bound {
                        0.0
                    } else {
                        lt.read[0] + lt.read[1]
                    };
                Ok(lt.t_comp.max(read / all_bw) + lt.t_const)
            })
            .collect::<Result<_, CostError>>()?;
        let layer_types = self.layer_types();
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
        if let Some(last) = stage_times.last_mut() {
            *last += head;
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
        let cands = candidates(self.model, base, space, state.batch());
        let mut scored: Vec<(f64, usize, Plan)> = Vec::with_capacity(cands.len());
        for (i, p) in cands.into_iter().enumerate() {
            let bound = if space.stages == Stages::Exact && p.pp > 1 {
                self.partition_free_bound(&p, state)
            } else {
                self.split_bound(&p, state)
            };
            match bound {
                Ok(b) => scored.push((b, i, p)),
                Err(CostError::Plan(_)) => {}
                Err(e) => return Err(e),
            }
        }
        let n = scored.len();
        scored.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let (mut best, mut placed, mut pruned): (Option<Placed>, usize, usize) = (None, 0, 0);
        let mut best_order = usize::MAX;
        let mut feasible: Vec<(usize, Placed)> = Vec::new();

        let can_prune_certified = |bound: f64, order: usize, inc: Option<f64>, best_ord: usize| {
            let Some(lim) = inc else {
                return false;
            };
            if tie_band == 0.0 && order > best_ord {
                bound >= lim
            } else {
                bound > lim
            }
        };

        // Best-first branch-and-bound on the certified downward-rounded LP relaxation when pruning:
        // - always exact for `Stages::Even`,
        // - also exact for `Stages::Rebalanced` on homogeneous models (single layer type),
        //   where even-stage LP order never skips a hybrid rebalancing win.
        let use_best_first = prune
            && (space.stages == Stages::Even
                || (space.stages == Stages::Rebalanced && self.unique_layers().len() == 1));
        if use_best_first {
            let mut heap: BinaryHeap<LpCandidate<'_, '_>> = BinaryHeap::new();
            let mut iter = scored.into_iter().enumerate().peekable();
            loop {
                let inc = best.as_ref().map(|b| b.step.tpot * (1.0 + tie_band));
                while let Some(&(idx, (split_lb, _, _))) = iter.peek() {
                    if inc.is_some_and(|lim| split_lb > lim * (1.0 + 1e-12)) {
                        pruned += n - idx;
                        iter.by_ref().for_each(drop);
                        break;
                    }
                    if heap.peek().is_some_and(|top| top.lp_bound <= split_lb) {
                        break;
                    }
                    let Some((order, (_, _, plan))) = iter.next() else {
                        break;
                    };
                    let gst = group_state(state, &plan);
                    let padded = self.padded(&gst)?;
                    #[allow(clippy::cast_possible_truncation)]
                    let even_sizes = plan.stages(self.model.layers.len() as u32)?;
                    let ctx = match PlacementContext::new(self, &plan, &padded, mode) {
                        Ok(c) => c,
                        Err(CostError::Plan(_)) => continue,
                        Err(e) => return Err(e),
                    };
                    let Some(cap_total) = ctx.capacity_lower_bound(&even_sizes) else {
                        pruned += 1;
                        continue;
                    };
                    if inc.is_some() {
                        let cap_tpot = self.pipeline_bound_down(
                            &plan,
                            &gst,
                            &[div_down(cap_total, f64::from(plan.pp))],
                            cap_total,
                        )?;
                        if can_prune_certified(cap_tpot, order, inc, best_order) {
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
                        &gst,
                        &[div_down(lp_total, f64::from(plan.pp))],
                        lp_total,
                    )?;
                    if can_prune_certified(lp_bound, order, inc, best_order) {
                        pruned += 1;
                        continue;
                    }
                    heap.push(LpCandidate {
                        lp_bound,
                        order,
                        plan,
                        gst,
                        ctx,
                    });
                }
                let Some(cand) = heap.pop() else {
                    break;
                };
                if inc.is_some_and(|lim| cand.lp_bound > lim) {
                    pruned += 1 + heap.len();
                    heap.clear();
                    if iter.peek().is_none_or(|&(_, (split_lb, _, _))| {
                        inc.is_some_and(|lim| split_lb > lim * (1.0 + 1e-12))
                    }) {
                        if let Some(&(idx, _)) = iter.peek() {
                            pruned += n - idx;
                        }
                        break;
                    }
                    continue;
                }
                if can_prune_certified(cand.lp_bound, cand.order, inc, best_order) {
                    pruned += 1;
                    continue;
                }
                let r = match cand.ctx.place_for_stages(&cand.plan, &cand.gst) {
                    Ok(r) => r,
                    Err(CostError::Plan(_)) => continue,
                    Err(e) => return Err(e),
                };
                placed += 1;
                let Some(mut r) = r.filter(|r| r.step.feasible) else {
                    continue;
                };
                if space.stages == Stages::Rebalanced && cand.plan.pp > 1 {
                    r = self.rebalance_with_ctx(&cand.plan, r, &cand.gst, &cand.ctx)?;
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
                let better = best.as_ref().is_none_or(|b| {
                    r.step.tpot < b.step.tpot
                        || (r.step.tpot.to_bits() == b.step.tpot.to_bits()
                            && cand.order < best_order)
                });
                if better {
                    if let Some(old) = best.replace(r) {
                        feasible.push((best_order, old));
                    }
                    best_order = cand.order;
                } else if tie_band > 0.0 {
                    feasible.push((cand.order, r));
                }
            }
        } else {
            for (idx, (bound, _, plan)) in scored.into_iter().enumerate() {
                let inc = if let (true, Some(b)) = (prune, &best) {
                    let lim = b.step.tpot * (1.0 + tie_band);
                    if bound > lim * (1.0 + 1e-12) {
                        pruned += n - idx;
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
                let ctx = match PlacementContext::new(self, &plan, &padded, mode) {
                    Ok(c) => c,
                    Err(CostError::Plan(_)) => continue,
                    Err(e) => return Err(e),
                };
                let exact = space.stages == Stages::Exact && plan.pp > 1;
                if inc.is_some() && !exact {
                    let Some(cap_total) = ctx.capacity_lower_bound(&even_sizes) else {
                        pruned += 1;
                        continue;
                    };
                    let cap_tpot = self.pipeline_bound_down(
                        &plan,
                        &gst,
                        &[div_down(cap_total, f64::from(plan.pp))],
                        cap_total,
                    )?;
                    if can_prune_certified(cap_tpot, idx, inc, best_order) {
                        pruned += 1;
                        continue;
                    }
                    if let Some(total) = ctx.relaxation_for_stages(&even_sizes)? {
                        let lp = self.pipeline_bound_down(
                            &plan,
                            &gst,
                            &[div_down(total, f64::from(plan.pp))],
                            total,
                        )?;
                        if can_prune_certified(lp, idx, inc, best_order) {
                            pruned += 1;
                            continue;
                        }
                    } else {
                        pruned += 1;
                        continue;
                    }
                }
                let r = match ctx.place_for_stages(&plan, &gst) {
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
                if space.stages == Stages::Rebalanced && plan.pp > 1 {
                    r = self.rebalance_with_ctx(&plan, r, &gst, &ctx)?;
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
                        feasible.push((best_order, old));
                    }
                    best_order = idx;
                } else if tie_band > 0.0 {
                    feasible.push((idx, r));
                }
            }
        }
        let mut ties = Vec::new();
        if let Some(b) = &best {
            let limit = b.step.tpot * (1.0 + tie_band);
            let mut kept: Vec<(usize, Placed)> = feasible
                .into_iter()
                .filter(|(_, p)| p.step.tpot <= limit)
                .collect();
            kept.sort_by(|a, b| a.1.step.tpot.total_cmp(&b.1.step.tpot).then(a.0.cmp(&b.0)));
            ties = kept.into_iter().map(|(_, p)| p).collect();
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

/// Priority-queue entry ordered by smallest `(lp_bound, order)` (min-heap via reversed `Ord`).
struct LpCandidate<'c, 'a> {
    lp_bound: f64,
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
