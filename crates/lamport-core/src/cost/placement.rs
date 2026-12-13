//! Placement MILP (`architecture.md` §4.3): tier fractions per layer for one split.
//!
//! Port of `python/lamport/reference/placement.py`; the parity test compares objectives. For a
//! fixed split and state, minimise `Σ_l z_l + z_head` subject to
//! `z_l ≥ t_comp_l`, `z_l ≥ Σ_{t on p} bytes_{l,t}/bw_t + lat_p·u_{l,p}` per path,
//! `z_l ≥ sharers·Σ_{t via n} bytes_{l,t}/bw_n` per shared node, and per-stage capacity, with
//! binary path-use indicators `u`. Exact for the cost model up to the MIP gap (1e-6).
//!
//! Because pipeline stages share no capacity and no constraints, the problem decomposes into
//! independent per-stage subproblems, deduplicated by `(layer_type_counts, has_head, has_emb)`.
//! Within each stage:
//! - When capacity does not bind, the exact unconstrained per-layer optimum (verified to fit all
//!   tier capacities with exact post-sliver timing within `1e-10` of the unconstrained lower bound)
//!   provides a zero-gap primal-dual certificate without invoking the MILP solver.
//! - Otherwise, identical layers of the same structural type within a stage are aggregated by
//!   their discrete path/tier configuration (exact by convexity of the linear constraints),
//!   reducing O(L) binary variables to O(2^P) integer counts; LP relaxations collapse identical
//!   layers to one scaled representative per layer type.

use std::collections::{BTreeMap, HashMap};
use std::ops::RangeBounds;

use highs::{Col, HighsModelStatus, RowProblem, Sense};

use super::inventory::Shard;
use super::step::StepLoad;
use super::{CostError, CostModel, Fractions, LayerTerms, Plan, State, StepResult};
use crate::machine::{TierKind, Use};

/// Column handle together with its dense solution index.
#[derive(Clone, Copy)]
struct Var {
    col: Col,
    idx: usize,
}

/// Thin wrapper around [`RowProblem`] that tracks dense column indices alongside [`Col`].
#[derive(Default)]
struct IndexedProblem {
    pb: RowProblem,
    n_cols: usize,
}

impl IndexedProblem {
    fn add_col<B: RangeBounds<f64>>(&mut self, cost: f64, bounds: B, integral: bool) -> Var {
        let col = if integral {
            self.pb.add_column_with_integrality(cost, bounds, true)
        } else {
            self.pb.add_column(cost, bounds)
        };
        let idx = self.n_cols;
        self.n_cols += 1;
        Var { col, idx }
    }

    fn add_row<B: RangeBounds<f64>>(
        &mut self,
        bounds: B,
        factors: impl IntoIterator<Item = (Col, f64)>,
    ) {
        self.pb.add_row(bounds, factors);
    }

    fn into_inner(self) -> RowProblem {
        self.pb
    }
}

/// Seconds → microseconds, for conditioning.
const US: f64 = 1e6;

/// Capacity margin for sliver removal in decode (matches the reference).
const CAP_RHS: f64 = 1.0 - 1e-6;

/// Placement mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// HAL L1+: fractions are realised exactly.
    Hal,
    /// vLLM/SGLang: whole layers per tier; active KV off host unless the machine decodes from host.
    Engine,
}

/// The placed plan, its evaluation, and the solver's objective (one group's loop time without
/// host time; equals `step.cycle − step.t_cpu` with one group in flight).
#[derive(Clone, Debug)]
pub struct Placed {
    /// Plan with per-layer placement.
    pub plan: Plan,
    /// Cost-model evaluation of the placed plan.
    pub step: StepResult,
    /// Solver objective, seconds.
    pub objective_s: f64,
}

/// Independent stage problem signature (stages with identical specs share the exact same optimum).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct StageSpec {
    /// `(layer_type_id, count)` pairs in ascending `layer_type_id` order.
    counts: Vec<(usize, usize)>,
    has_head: bool,
    has_emb: bool,
}

/// One layer group in a decoded stage solution: `(count, [weights, expert, kv])`.
type PlacementGroup = (usize, [Fractions; 3]);

/// Decoded placement for one stage: per layer type, a list of `(count, [w, e, kv])` groups.
#[derive(Clone, Debug)]
struct StageSolution {
    obj_us: f64,
    /// Indexed parallel to `StageSpec::counts`: `(layer_type_id, groups)`.
    by_type: Vec<(usize, Vec<PlacementGroup>)>,
    head: Option<Fractions>,
    emb: Option<Fractions>,
}

struct LpTypeCols {
    tid: usize,
    count: f64,
    x: [Option<Vec<Col>>; 3],
}

enum ClassCol {
    /// Class has 0 read & 0 stored: fixed to a single default tier.
    Dummy(usize),
    /// Singleton allowed tier `t`: `X[t] == n_var` directly.
    Singleton(usize),
    /// Multiple allowed tiers: `(tier_index, var)` pairs summing to `n_var`.
    Multi(Vec<(usize, Var)>),
}

enum BalasOutcome {
    Solved(StageSolution),
    Infeasible,
    NeedMip,
}

type HalMaskEntry = (Var, [ClassCol; 3]);

struct HalAggProblem {
    pb: RowProblem,
    encodings: Vec<(usize, usize, Vec<HalMaskEntry>)>,
    xh: Option<Vec<Var>>,
    xe: Option<Vec<Var>>,
}

enum TypeEncoding {
    /// Aggregated Engine configs: each entry holds `(n_var, t_w, t_e, kv_enc)`.
    EngineAgg(Vec<(Var, usize, usize, ClassCol)>),
    /// Direct per-layer encoding (`count` copies).
    Direct(Vec<[Option<Vec<Var>>; 3]>),
}

/// Reusable placement context for one `(model, machine, plan_split, padded_state, mode)`.
/// Shares precomputed `LayerTerms` and solved stage subproblems across `lp_bound`, `place`,
/// and `rebalance`.
pub(crate) struct PlacementContext<'c, 'a> {
    cm: &'c CostModel<'a>,
    plan: &'c Plan,
    mode: Mode,
    nt: usize,
    np: usize,
    nn: usize,
    /// One `LayerTerms` per unique structural layer type (`cm.unique_layers`).
    type_terms: Vec<LayerTerms>,
    /// Usable capacity in bytes for each tier.
    tier_limits: Vec<f64>,
    /// Seconds per byte of class `c` read from tier `t` (0 for resident IMC weights).
    read_cost: Vec<[f64; 3]>,
    /// Upper bound (0.0 or 1.0) on `x[*, c, t]` for tier `t`, class `c`.
    hi: Vec<[f64; 3]>,
    /// Upper bound (0.0 or 1.0) for weight-only tiers (head, embedding).
    weight_hi: Vec<f64>,
    /// Shared node factor `sharers / bytes_per_s * US` per shared node.
    node_k: Vec<f64>,
    /// True if every shared node is traversed by at most one access path.
    disjoint_path_nodes: bool,
    head_bytes: f64,
    emb_bytes: f64,
    head_comp: f64,
    max_tokens: f64,
    first_weight_tier: Option<usize>,
    first_kv_tier: Option<usize>,
    /// Cached per-stage LP relaxation objectives (in microseconds).
    lp_cache: HashMap<StageSpec, Option<f64>>,
    /// Cached per-stage MILP solutions.
    milp_cache: HashMap<StageSpec, Option<StageSolution>>,
}

impl<'c, 'a> PlacementContext<'c, 'a> {
    pub(crate) fn new(
        cm: &'c CostModel<'a>,
        plan: &'c Plan,
        padded_state: &State,
        mode: Mode,
    ) -> Result<Self, CostError> {
        let mv = &cm.mv;
        let nt = mv.m.device.tiers.len();
        let np = mv.m.device.paths.len();
        let nn = mv.m.shared_nodes.len();
        let load = StepLoad::new(padded_state, plan);

        let mut type_terms = Vec::with_capacity(cm.unique_layers.len());
        for &rep in &cm.unique_layers {
            type_terms.push(cm.layer_terms_with_load(
                &cm.model.layers[rep],
                plan,
                padded_state,
                &load,
                true,
            )?);
        }

        let tier_limits = cm.tier_limits_vec();
        let weights_bound = mv.weights_bound();
        let engine = mode == Mode::Engine;
        let no_host_kv = engine && !mv.m.capabilities.decode_from_host;

        let mut read_cost = Vec::with_capacity(nt);
        let mut hi = Vec::with_capacity(nt);
        let mut weight_hi = Vec::with_capacity(nt);
        let mut first_weight_tier = None;
        let mut first_kv_tier = None;
        for t in 0..nt {
            let inv_bw = 1.0 / mv.tier_bw_vec[t];
            read_cost.push([
                if weights_bound && t == 0 { 0.0 } else { inv_bw },
                if weights_bound && t == 0 { 0.0 } else { inv_bw },
                inv_bw,
            ]);
            let tr = &mv.m.device.tiers[t];
            let w_ok = tr.uses.contains(&Use::Weights);
            let kv_ok = tr.uses.contains(&Use::Kv)
                && !(no_host_kv
                    && matches!(
                        tr.kind,
                        TierKind::Host | TierKind::Nvme | TierKind::RemoteStore
                    ));
            if w_ok && first_weight_tier.is_none() {
                first_weight_tier = Some(t);
            }
            if kv_ok && first_kv_tier.is_none() {
                first_kv_tier = Some(t);
            }
            hi.push([
                if w_ok { 1.0 } else { 0.0 },
                if w_ok { 1.0 } else { 0.0 },
                if kv_ok { 1.0 } else { 0.0 },
            ]);
            weight_hi.push(if w_ok { 1.0 } else { 0.0 });
        }

        let dev_count = plan.devices();
        let node_k: Vec<f64> =
            mv.m.shared_nodes
                .iter()
                .map(|n| mv.node_sharers(n, dev_count) / n.bytes_per_s.get() * US)
                .collect();

        let mut node_path_count = vec![0usize; nn];
        for p_nodes in &mv.path_nodes {
            for &ni in p_nodes {
                node_path_count[ni] += 1;
            }
        }
        let disjoint_path_nodes = node_path_count.iter().all(|&c| c <= 1);

        let (head_bytes, head_comp, max_tokens) = cm.head_terms_with_load(plan, &load);
        Ok(Self {
            cm,
            plan,
            mode,
            nt,
            np,
            nn,
            type_terms,
            tier_limits,
            read_cost,
            hi,
            weight_hi,
            node_k,
            disjoint_path_nodes,
            head_bytes,
            emb_bytes: cm.embedding_bytes(plan),
            head_comp,
            max_tokens,
            first_weight_tier,
            first_kv_tier,
            lp_cache: HashMap::new(),
            milp_cache: HashMap::new(),
        })
    }

    fn t_const_sum(&self) -> f64 {
        self.cm
            .layer_type_id
            .iter()
            .map(|&tid| self.type_terms[tid].t_const)
            .sum()
    }

    fn constant(&self) -> Result<f64, CostError> {
        let mut c = self.t_const_sum();
        if self.plan.pp > 1 {
            let (alpha, beta) = self.cm.mv.level_for(2 * self.plan.tp * self.plan.dp)?;
            #[allow(clippy::cast_precision_loss)]
            let h = self.cm.model.hidden as f64;
            c += f64::from(self.plan.pp)
                * (alpha + self.max_tokens * h * self.plan.act_format.bits() / 8.0 / beta);
        }
        Ok(c)
    }

    fn stage_specs(&self, sizes: &[u32]) -> Vec<StageSpec> {
        let last = sizes.len().saturating_sub(1);
        let tied_shared = self.cm.tied_shared(self.plan);
        let n_types = self.type_terms.len();
        let mut out = Vec::with_capacity(sizes.len());
        let mut start = 0usize;
        let mut type_counts = vec![0usize; n_types];
        for (s, &n) in sizes.iter().enumerate() {
            let end = start + n as usize;
            type_counts.fill(0);
            for &tid in &self.cm.layer_type_id[start..end] {
                type_counts[tid] += 1;
            }
            let counts: Vec<(usize, usize)> = type_counts
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c > 0)
                .map(|(tid, &c)| (tid, c))
                .collect();
            out.push(StageSpec {
                counts,
                has_head: s == last,
                has_emb: s == 0 && !tied_shared,
            });
            start = end;
        }
        out
    }

    /// Cheap total-capacity infeasibility pre-check for one stage. Returns `false` if no
    /// fractional placement can possibly fit.
    #[allow(clippy::cast_precision_loss)]
    fn stage_capacity_possible(&self, spec: &StageSpec) -> bool {
        if self.first_weight_tier.is_none() || self.first_kv_tier.is_none() {
            return false;
        }
        let mut w_bytes = 0.0;
        let mut kv_bytes = 0.0;
        for &(tid, count) in &spec.counts {
            let lt = &self.type_terms[tid];
            let k = count as f64;
            w_bytes += k * (lt.stored[0] + lt.stored[1]);
            kv_bytes += k * lt.stored[2];
        }
        if spec.has_head {
            w_bytes += self.head_bytes;
        }
        if spec.has_emb {
            w_bytes += self.emb_bytes;
        }
        let mut cap_w = 0.0;
        let mut cap_kv = 0.0;
        let mut cap_all = 0.0;
        for t in 0..self.nt {
            let lim = self.tier_limits[t];
            let w_ok = self.weight_hi[t] > 0.0;
            let kv_ok = self.hi[t][2] > 0.0;
            if w_ok {
                cap_w += lim;
            }
            if kv_ok {
                cap_kv += lim;
            }
            if w_ok || kv_ok {
                cap_all += lim;
            }
        }
        // Strictly above CAP_RHS (1 - 1e-6) with generous 1e-7 guard to avoid false infeasibility.
        let guard = 1.0 - 1e-7;
        w_bytes <= cap_w * guard
            && kv_bytes <= cap_kv * guard
            && (w_bytes + kv_bytes) <= cap_all * guard
    }

    fn frac_from_slice(&self, vals: &[f64]) -> Fractions {
        let mut cleaned = [0.0_f64; 8];
        let mut heap = Vec::new();
        let slice: &mut [f64] = if self.nt <= 8 {
            &mut cleaned[..self.nt]
        } else {
            heap.resize(self.nt, 0.0);
            &mut heap
        };
        let mut s = 0.0;
        for (i, &x) in vals.iter().enumerate() {
            let v = if x < 1e-6 { 0.0 } else { x };
            slice[i] = v;
            s += v;
        }
        let tiers = &self.cm.mv.m.device.tiers;
        let mut out = BTreeMap::new();
        for (t, &v) in slice.iter().enumerate() {
            if v > 0.0 {
                out.insert(tiers[t].name.clone(), v / s);
            }
        }
        out
    }

    fn single_tier_frac(&self, t: usize) -> Fractions {
        let mut out = BTreeMap::new();
        out.insert(self.cm.mv.m.device.tiers[t].name.clone(), 1.0);
        out
    }

    /// Analytical capacity-aware lower bound on total layer+head+const time (seconds) across
    /// all stages, proven `<= relaxation_for_stages(sizes)` with zero solver calls.
    ///
    /// For every fast-tier prefix `F = 0..k`, any feasible fractional placement stores at most
    /// `C_F = Σ_{t < k} limit_t` bytes in `F`, so by fractional knapsack it reads at most
    /// `R_max(C_F)` bytes from `F`; the remaining read bytes must traverse paths of `F̄ = k..nt`,
    /// taking at least `(R_total - R_max(C_F)) / BW(F̄)` seconds.
    /// Returns `None` if a stage fails the total-capacity pre-check (proven infeasible).
    #[allow(clippy::cast_precision_loss, clippy::needless_range_loop)]
    pub(crate) fn capacity_lower_bound(&self, sizes: &[u32]) -> Option<f64> {
        if self.first_weight_tier.is_none() || self.first_kv_tier.is_none() {
            return None;
        }
        let mv = &self.cm.mv;
        let specs = self.stage_specs(sizes);
        let mut total_s = 0.0;
        let mut items: Vec<(f64, f64, f64)> = Vec::with_capacity(16); // (ratio, read, stored)

        for spec in &specs {
            if !self.stage_capacity_possible(spec) {
                return None;
            }
            // Roofline lower bound for this stage (ignoring capacity).
            let mut stage_lb = 0.0;
            for &(tid, count) in &spec.counts {
                let lt = &self.type_terms[tid];
                let r = lt.read[2]
                    + if mv.weights_bound() {
                        0.0
                    } else {
                        lt.read[0] + lt.read[1]
                    };
                stage_lb += count as f64 * lt.t_comp.max(r / mv.all_paths_bw);
            }
            if spec.has_head {
                let hr = if mv.weights_bound() {
                    0.0
                } else {
                    self.head_bytes / mv.all_paths_bw
                };
                stage_lb += self.head_comp.max(hr);
            }

            // Prefix capacity-forced read bounds over `F = 0..k` for `k in 1..nt`.
            if self.nt >= 2 {
                items.clear();
                let mut r_total = 0.0;
                for &(tid, count) in &spec.counts {
                    let lt = &self.type_terms[tid];
                    let k = count as f64;
                    for c in 0..3 {
                        let r = k * lt.read[c];
                        let s = k * lt.stored[c];
                        if r > 0.0 && s > 0.0 {
                            items.push((r / s, r, s));
                            r_total += r;
                        }
                    }
                }
                if spec.has_head && self.head_bytes > 0.0 {
                    items.push((1.0, self.head_bytes, self.head_bytes));
                    r_total += self.head_bytes;
                }
                items.sort_by(|a, b| b.0.total_cmp(&a.0));

                let mut c_prefix = 0.0;
                for k in 1..self.nt {
                    c_prefix += self.tier_limits[k - 1];
                    // Sum bandwidth of all distinct paths that host at least one tier in `k..nt`.
                    let mut seen_paths = 0u64;
                    let mut bw_rest = 0.0;
                    for t in k..self.nt {
                        let pi = mv.tier_path[t];
                        if pi < 64 {
                            if (seen_paths >> pi) & 1 == 0 {
                                seen_paths |= 1u64 << pi;
                                bw_rest += mv.m.device.paths[pi].read_bytes_per_s.get();
                            }
                        } else {
                            bw_rest = mv.all_paths_bw;
                            break;
                        }
                    }
                    if bw_rest <= 0.0 {
                        continue;
                    }
                    let mut rem = c_prefix;
                    let mut r_in_f = 0.0;
                    for &(_, r, s) in &items {
                        if rem <= 0.0 {
                            break;
                        }
                        if s <= rem {
                            r_in_f += r;
                            rem -= s;
                        } else {
                            r_in_f += r * (rem / s);
                            rem = 0.0;
                        }
                    }
                    let forced_s = (r_total - r_in_f).max(0.0) / bw_rest;
                    stage_lb = stage_lb.max(forced_s);
                }
            }
            total_s += stage_lb;
        }
        Some(total_s + self.t_const_sum())
    }

    /// Try to certify every stage via the zero-gap unconstrained fast path (populating
    /// `milp_cache`). Returns `Some(total_s)` (summed layer + head + const time, in seconds)
    /// when every stage is unconstrained-optimal, allowing `search_within` to prune or proceed
    /// without invoking HiGHS LP or MILP.
    pub(crate) fn try_unconstrained_total(&mut self, sizes: &[u32]) -> Option<f64> {
        if self.first_weight_tier.is_none() || self.first_kv_tier.is_none() {
            return None;
        }
        let specs = self.stage_specs(sizes);
        let mut total_us = 0.0;
        for spec in specs {
            if let Some(cached) = self.milp_cache.get(&spec) {
                let sol = cached.as_ref()?;
                total_us += sol.obj_us;
                continue;
            }
            let sol = self.try_unconstrained_stage(&spec)?;
            total_us += sol.obj_us;
            self.milp_cache.insert(spec, Some(sol));
        }
        Some(total_us / US + self.t_const_sum())
    }

    /// Exact LP relaxation for the given stage sizes (seconds, excluding pipeline hops).
    pub(crate) fn relaxation_for_stages(
        &mut self,
        sizes: &[u32],
    ) -> Result<Option<f64>, CostError> {
        if self.first_weight_tier.is_none() || self.first_kv_tier.is_none() {
            return Ok(None);
        }
        let specs = self.stage_specs(sizes);
        let mut total_us = 0.0;
        for spec in specs {
            if let Some(&cached) = self.lp_cache.get(&spec) {
                let Some(v) = cached else {
                    return Ok(None);
                };
                total_us += v;
                continue;
            }
            let res = self.solve_stage_lp(&spec)?;
            self.lp_cache.insert(spec, res);
            let Some(v) = res else {
                return Ok(None);
            };
            total_us += v;
        }
        Ok(Some(total_us / US + self.t_const_sum()))
    }

    /// Exact LP relaxation for one stage, collapsing identical layers of each type into one
    /// representative layer scaled by `count` (exact by convexity of linear constraints).
    #[allow(
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::too_many_lines
    )]
    fn solve_stage_lp(&self, spec: &StageSpec) -> Result<Option<f64>, CostError> {
        if !self.stage_capacity_possible(spec) {
            return Ok(None);
        }
        let mv = &self.cm.mv;
        let (nt, np) = (self.nt, self.np);
        let mut pb = RowProblem::default();

        // Representative variables per distinct layer type in this stage.
        let mut tcols: Vec<LpTypeCols> = Vec::with_capacity(spec.counts.len());
        let mut row_buf: Vec<(Col, f64)> = Vec::with_capacity(3 * nt + 2);

        for &(tid, count) in &spec.counts {
            let lt = &self.type_terms[tid];
            let k = count as f64;
            let mut x: [Option<Vec<Col>>; 3] = [None, None, None];
            for c in 0..3 {
                if lt.read[c] == 0.0 && lt.stored[c] == 0.0 {
                    continue;
                }
                let cols: Vec<Col> = (0..nt)
                    .map(|t| pb.add_column(0.0, 0.0..=self.hi[t][c]))
                    .collect();
                row_buf.clear();
                for &col in &cols {
                    row_buf.push((col, 1.0));
                }
                pb.add_row(1.0..=1.0, &row_buf);
                x[c] = Some(cols);
            }
            let z = pb.add_column(k, lt.t_comp * US..);
            let u: Vec<Col> = (0..np).map(|_| pb.add_column(0.0, 0.0..=1.0)).collect();

            for pi in 0..np {
                row_buf.clear();
                row_buf.push((z, 1.0));
                let lat_us = mv.path_latency[pi] * US;
                if lat_us != 0.0 {
                    row_buf.push((u[pi], -lat_us));
                }
                for t in 0..nt {
                    if mv.tier_path[t] != pi {
                        continue;
                    }
                    for c in 0..3 {
                        let Some(xc) = &x[c] else { continue };
                        let coef = lt.read[c] * self.read_cost[t][c] * US;
                        if coef != 0.0 {
                            row_buf.push((xc[t], -coef));
                            pb.add_row(0.0.., [(u[pi], 1.0), (xc[t], -1.0)]);
                        }
                    }
                }
                pb.add_row(0.0.., &row_buf);
            }
            for ni in 0..self.nn {
                let nk = self.node_k[ni];
                row_buf.clear();
                row_buf.push((z, 1.0));
                for t in 0..nt {
                    if mv.path_nodes[mv.tier_path[t]].contains(&ni) {
                        for c in 0..3 {
                            let Some(xc) = &x[c] else { continue };
                            let coef = lt.read[c] * nk;
                            if coef != 0.0 {
                                row_buf.push((xc[t], -coef));
                            }
                        }
                    }
                }
                if row_buf.len() > 1 {
                    pb.add_row(0.0.., &row_buf);
                }
            }
            tcols.push(LpTypeCols { tid, count: k, x });
        }

        let xh: Option<Vec<Col>> = if spec.has_head {
            let cols: Vec<Col> = (0..nt)
                .map(|t| pb.add_column(0.0, 0.0..=self.weight_hi[t]))
                .collect();
            let zh = pb.add_column(1.0, self.head_comp * US..);
            row_buf.clear();
            for &col in &cols {
                row_buf.push((col, 1.0));
            }
            pb.add_row(1.0..=1.0, &row_buf);
            row_buf.clear();
            row_buf.push((zh, 1.0));
            for (t, &col) in cols.iter().enumerate() {
                let coef = self.head_bytes * self.read_cost[t][0] * US;
                if coef != 0.0 {
                    row_buf.push((col, -coef));
                }
            }
            pb.add_row(0.0.., &row_buf);
            Some(cols)
        } else {
            None
        };

        let xe: Option<Vec<Col>> = if spec.has_emb {
            let cols: Vec<Col> = (0..nt)
                .map(|t| pb.add_column(0.0, 0.0..=self.weight_hi[t]))
                .collect();
            row_buf.clear();
            for &col in &cols {
                row_buf.push((col, 1.0));
            }
            pb.add_row(1.0..=1.0, &row_buf);
            Some(cols)
        } else {
            None
        };

        for t in 0..nt {
            let limit = self.tier_limits[t];
            row_buf.clear();
            for tc in &tcols {
                let lt = &self.type_terms[tc.tid];
                for c in 0..3 {
                    let Some(xc) = &tc.x[c] else { continue };
                    let coef = tc.count * lt.stored[c] / limit;
                    if coef != 0.0 {
                        row_buf.push((xc[t], coef));
                    }
                }
            }
            if let Some(xh) = &xh
                && self.head_bytes != 0.0
            {
                row_buf.push((xh[t], self.head_bytes / limit));
            }
            if let Some(xe) = &xe
                && self.emb_bytes != 0.0
            {
                row_buf.push((xe[t], self.emb_bytes / limit));
            }
            if !row_buf.is_empty() {
                pb.add_row(..=CAP_RHS, &row_buf);
            }
        }

        Ok(solve_problem(pb, false)?.map(|(_, fun)| fun))
    }

    /// Optimal per-layer placement for the given stage sizes, evaluating on `eval_state`.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn place_for_stages(
        &mut self,
        plan: &Plan,
        eval_state: &State,
        sizes: &[u32],
    ) -> Result<Option<Placed>, CostError> {
        if self.first_weight_tier.is_none() || self.first_kv_tier.is_none() {
            return Ok(None);
        }
        let specs = self.stage_specs(sizes);
        let mut stage_sols: Vec<StageSolution> = Vec::with_capacity(specs.len());
        let mut total_us = 0.0;
        for spec in specs {
            if let Some(cached) = self.milp_cache.get(&spec) {
                let Some(sol) = cached else {
                    return Ok(None);
                };
                total_us += sol.obj_us;
                stage_sols.push(sol.clone());
                continue;
            }
            let res = self.solve_stage_milp(&spec)?;
            self.milp_cache.insert(spec, res.clone());
            let Some(sol) = res else {
                return Ok(None);
            };
            total_us += sol.obj_us;
            stage_sols.push(sol);
        }

        // Decode stage solutions into per-layer placement map.
        let mut layer_placement = BTreeMap::new();
        let mut pos = 0usize;
        let mut head_frac = None;
        let mut emb_frac = None;
        for (sol, &n) in stage_sols.iter().zip(sizes) {
            if let Some(h) = &sol.head {
                head_frac = Some(h.clone());
            }
            if let Some(e) = &sol.emb {
                emb_frac = Some(e.clone());
            }
            // Prebuild class maps for each unique `(tid, group)` in this stage, then clone once
            // per layer.
            let mut cursors: Vec<(usize, usize, usize)> =
                sol.by_type.iter().map(|&(tid, _)| (tid, 0, 0)).collect();
            let mut built_maps: Vec<Vec<BTreeMap<String, Fractions>>> = sol
                .by_type
                .iter()
                .map(|&(tid, ref groups)| {
                    let rep_layer = &self.cm.model.layers[self.cm.unique_layers[tid]];
                    groups
                        .iter()
                        .map(|(_, [w, e, kv])| {
                            let mut classes: BTreeMap<String, Fractions> = BTreeMap::new();
                            for t in &rep_layer.tensors {
                                if t.shard != Shard::Expert {
                                    classes.insert(
                                        super::step::class_name(t.class).to_owned(),
                                        w.clone(),
                                    );
                                }
                            }
                            classes.insert("expert".into(), e.clone());
                            classes.insert("kv".into(), kv.clone());
                            classes
                        })
                        .collect()
                })
                .collect();

            for _ in 0..n as usize {
                let layer = &self.cm.model.layers[pos];
                let tid = self.cm.layer_type_id[pos];
                let slot = cursors
                    .iter()
                    .position(|&(t, _, _)| t == tid)
                    .expect("stage layer type");
                let (_, grp, used_in_grp) = &mut cursors[slot];
                let groups = &sol.by_type[slot].1;
                while *used_in_grp >= groups[*grp].0 {
                    *grp += 1;
                    *used_in_grp = 0;
                }
                let classes = built_maps[slot][*grp].clone();
                *used_in_grp += 1;
                layer_placement.insert(layer.index.to_string(), classes);
                pos += 1;
            }
            // Drop temporary map cache cleanly.
            built_maps.clear();
        }

        let fw = self.first_weight_tier.expect("checked above");
        let mut placement = plan.placement.clone();
        let head_resolved = head_frac.unwrap_or_else(|| self.single_tier_frac(fw));
        let tied = self.cm.tied_shared(plan);
        let emb_resolved = if let Some(e) = emb_frac {
            if stage_sols.is_empty() {
                e
            } else {
                self.prefer_fastest_embedding_tier(&stage_sols[0], &head_resolved, tied, e)
            }
        } else if tied && !stage_sols.is_empty() {
            self.tied_embedding_frac(&stage_sols[0], &head_resolved)
        } else {
            self.single_tier_frac(fw)
        };
        placement.insert("lm_head".into(), head_resolved);
        placement.insert("embedding".into(), emb_resolved);
        let placed = Plan {
            layer_placement,
            placement,
            default_placement: Some(self.single_tier_frac(0)),
            expert_tiers: None,
            ..plan.clone()
        };
        let step = self.cm.step(&placed, eval_state, self.mode == Mode::Hal)?;
        let objective_s = total_us / US + self.constant()?;
        Ok(Some(Placed {
            plan: placed,
            step,
            objective_s,
        }))
    }

    /// Accumulate stage-0 layer storage bytes per tier (excluding `"embedding"` and `"lm_head"`).
    #[allow(clippy::cast_precision_loss)]
    fn stage_layer_bytes(&self, stage: &StageSolution) -> Vec<f64> {
        let mut used = vec![0.0_f64; self.nt];
        for &(tid, ref groups) in &stage.by_type {
            let lt = &self.type_terms[tid];
            for &(cnt, ref fracs) in groups {
                let c_f = cnt as f64;
                for c in 0..3 {
                    let stored = lt.stored[c];
                    if stored <= 0.0 {
                        continue;
                    }
                    for (t_name, &f) in &fracs[c] {
                        if let Ok(ti) = self.cm.mv.tier_index(t_name) {
                            used[ti] += c_f * stored * f;
                        }
                    }
                }
            }
        }
        used
    }

    /// Because `"embedding"` has zero decode read cost, HiGHS presolve may place an unconstrained
    /// `xe` in a slow/host tier even when HBM/SRAM has headroom (triggering unnecessary host
    /// offload flags in engine launch exports). When a single faster weight tier fits `emb_bytes`
    /// cleanly within `CAP_RHS`, keep `"embedding"` there without altering cost or feasibility.
    fn prefer_fastest_embedding_tier(
        &self,
        stage0: &StageSolution,
        head_frac: &Fractions,
        tied_shared: bool,
        emb_frac: Fractions,
    ) -> Fractions {
        let Some(fw) = self.first_weight_tier else {
            return emb_frac;
        };
        if self.emb_bytes <= 0.0 {
            return emb_frac;
        }
        let fw_name = &self.cm.mv.m.device.tiers[fw].name;
        if emb_frac.len() == 1 && emb_frac.get(fw_name).is_some_and(|&f| f >= 1.0 - 1e-9) {
            return emb_frac;
        }
        let mut used = self.stage_layer_bytes(stage0);
        if stage0.head.is_some() && !tied_shared && self.head_bytes > 0.0 {
            for (t_name, &f) in head_frac {
                if let Ok(ti) = self.cm.mv.tier_index(t_name) {
                    used[ti] += self.head_bytes * f;
                }
            }
        }
        // Only move if we strictly improve the slowest tier currently holding embedding bytes.
        let current_slowest = emb_frac
            .keys()
            .filter_map(|name| self.cm.mv.tier_index(name).ok())
            .max()
            .unwrap_or(self.nt);
        for t in 0..current_slowest {
            if self.weight_hi[t] > 0.0 && used[t] + self.emb_bytes <= self.tier_limits[t] * CAP_RHS
            {
                return self.single_tier_frac(t);
            }
        }
        emb_frac
    }

    /// Resolve `"embedding"` placement when `tied_shared` is true (`model.tied && pp == 1`).
    ///
    /// In `step()`, stage 0 charges `emb_bytes` (`head_bytes + vision_bytes`) against `"embedding"`
    /// while skipping `"lm_head"` capacity; the solver constrained `head_bytes` via `xh`. Using
    /// `head_frac` matches `xh` identically for text-only tied models (`emb_bytes == head_bytes`).
    /// For multimodal tied models (`vision_bytes > 0`) where `head_frac` alone would overflow a
    /// stage-0 tier, fall back to remaining free weight-tier capacity from slowest to fastest.
    fn tied_embedding_frac(&self, stage0: &StageSolution, head_frac: &Fractions) -> Fractions {
        if self.emb_bytes <= 0.0 {
            return head_frac.clone();
        }
        let used = self.stage_layer_bytes(stage0);
        let fits_head = head_frac.iter().all(|(t_name, &f)| {
            self.cm.mv.tier_index(t_name).is_ok_and(|ti| {
                used[ti] + self.emb_bytes * f <= self.tier_limits[ti] * (1.0 + 1e-9)
            })
        });
        if fits_head {
            return head_frac.clone();
        }
        for t in (0..self.nt).rev() {
            if self.weight_hi[t] > 0.0
                && used[t] + self.emb_bytes <= self.tier_limits[t] * (1.0 + 1e-9)
            {
                return self.single_tier_frac(t);
            }
        }
        if self.mode == Mode::Hal {
            let mut rem = self.emb_bytes;
            let mut vals = vec![0.0_f64; self.nt];
            for t in (0..self.nt).rev() {
                if self.weight_hi[t] <= 0.0 || rem <= 0.0 {
                    continue;
                }
                let free = (self.tier_limits[t] * CAP_RHS - used[t]).max(0.0);
                let take = rem.min(free);
                if take > 0.0 {
                    vals[t] = take / self.emb_bytes;
                    rem -= take;
                }
            }
            if rem <= self.emb_bytes * 1e-9 {
                let f = self.frac_from_slice(&vals);
                if !f.is_empty() {
                    return f;
                }
            }
        }
        head_frac.clone()
    }

    /// Exact MILP solver for one stage: tries the self-certifying zero-gap unconstrained fast
    /// path, then the exact Balas disjunctive LP with zero-gap rounding certificate, and finally
    /// the aggregated stage MILP via HiGHS.
    fn solve_stage_milp(&self, spec: &StageSpec) -> Result<Option<StageSolution>, CostError> {
        if !self.stage_capacity_possible(spec) {
            return Ok(None);
        }
        if let Some(sol) = self.try_unconstrained_stage(spec) {
            return Ok(Some(sol));
        }
        match self.try_hal_balas_lp_stage(spec)? {
            BalasOutcome::Solved(sol) => return Ok(Some(sol)),
            BalasOutcome::Infeasible => return Ok(None),
            BalasOutcome::NeedMip => {}
        }
        self.solve_stage_milp_highs(spec)
    }

    /// Build the exact aggregated HAL formulation (with `n_m` either integer or relaxed continuous).
    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        clippy::cast_precision_loss
    )]
    fn build_hal_agg_problem(&self, spec: &StageSpec, integral: bool) -> Option<HalAggProblem> {
        let mv = &self.cm.mv;
        let (nt, np) = (self.nt, self.np);
        let fw = self.first_weight_tier?;
        let fk = self.first_kv_tier?;
        let mut pb = IndexedProblem::default();
        let mut row_buf: Vec<(Col, f64)> = Vec::with_capacity(64);
        let mut cap_rows: Vec<Vec<(Col, f64)>> = (0..nt).map(|_| Vec::new()).collect();
        let mut encodings = Vec::with_capacity(spec.counts.len());

        for &(tid, count) in &spec.counts {
            let lt = &self.type_terms[tid];
            let active = [
                lt.read[0] > 0.0 || lt.stored[0] > 0.0,
                lt.read[1] > 0.0 || lt.stored[1] > 0.0,
                lt.read[2] > 0.0 || lt.stored[2] > 0.0,
            ];
            let mut masks = Vec::new();
            for mask in 0..(1u32 << np) {
                let mut allowed: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
                let mut ok = true;
                for c in 0..3 {
                    if !active[c] {
                        continue;
                    }
                    for t in 0..nt {
                        if self.hi[t][c] == 0.0 {
                            continue;
                        }
                        let coef = lt.read[c] * self.read_cost[t][c] * US;
                        if coef == 0.0 || ((mask >> mv.tier_path[t]) & 1 == 1) {
                            allowed[c].push(t);
                        }
                    }
                    if allowed[c].is_empty() {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    masks.push((mask, allowed));
                }
            }
            if masks.is_empty() {
                return None;
            }
            if let Some(p0) = (0..np).find(|&p| p != mv.tier_path[0]) {
                // Match main's symmetry breaking (`u[m, p0] >= u[l, p0]`): layers using the
                // first slow path come before fast-only layers.
                masks.sort_by_key(|(mask, _)| usize::from((mask >> p0) & 1 == 0));
            }
            let mut mask_entries = Vec::with_capacity(masks.len());
            let mut n_sum_row = Vec::with_capacity(masks.len());
            let max_n = count as f64;
            for (mask, allowed) in masks {
                let n_var = pb.add_col(0.0, 0.0..=max_n, integral);
                n_sum_row.push((n_var.col, 1.0));
                let z_var = pb.add_col(1.0, 0.0.., false);
                if lt.t_comp != 0.0 {
                    pb.add_row(0.0.., [(z_var.col, 1.0), (n_var.col, -lt.t_comp * US)]);
                }
                let mut class_cols = [
                    ClassCol::Dummy(fw),
                    ClassCol::Dummy(fw),
                    ClassCol::Dummy(fk),
                ];
                let mut n_cap = [0.0_f64; 8];
                for c in 0..3 {
                    if !active[c] {
                        continue;
                    }
                    if allowed[c].len() == 1 {
                        let t = allowed[c][0];
                        if lt.stored[c] != 0.0 {
                            n_cap[t] += lt.stored[c] / self.tier_limits[t];
                        }
                        class_cols[c] = ClassCol::Singleton(t);
                    } else {
                        let mut pairs = Vec::with_capacity(allowed[c].len());
                        row_buf.clear();
                        row_buf.push((n_var.col, -1.0));
                        for &t in &allowed[c] {
                            let v = pb.add_col(0.0, 0.0..=max_n, false);
                            pairs.push((t, v));
                            row_buf.push((v.col, 1.0));
                            if lt.stored[c] != 0.0 {
                                cap_rows[t].push((v.col, lt.stored[c] / self.tier_limits[t]));
                            }
                        }
                        pb.add_row(0.0..=0.0, row_buf.iter().copied());
                        class_cols[c] = ClassCol::Multi(pairs);
                    }
                }
                for t in 0..nt {
                    if n_cap[t] != 0.0 {
                        cap_rows[t].push((n_var.col, n_cap[t]));
                    }
                }
                for pi in 0..np {
                    if (mask >> pi) & 1 == 0 {
                        continue;
                    }
                    row_buf.clear();
                    row_buf.push((z_var.col, 1.0));
                    let mut n_coef = -(mv.path_latency[pi] * US);
                    for c in 0..3 {
                        match &class_cols[c] {
                            ClassCol::Dummy(_) => {}
                            &ClassCol::Singleton(t) => {
                                if mv.tier_path[t] == pi {
                                    n_coef -= lt.read[c] * self.read_cost[t][c] * US;
                                }
                            }
                            ClassCol::Multi(pairs) => {
                                for &(t, v) in pairs {
                                    if mv.tier_path[t] == pi {
                                        let coef = lt.read[c] * self.read_cost[t][c] * US;
                                        if coef != 0.0 {
                                            row_buf.push((v.col, -coef));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if n_coef != 0.0 {
                        row_buf.push((n_var.col, n_coef));
                    }
                    pb.add_row(0.0.., row_buf.iter().copied());
                }
                for ni in 0..self.nn {
                    let nk = self.node_k[ni];
                    row_buf.clear();
                    row_buf.push((z_var.col, 1.0));
                    let mut n_coef = 0.0;
                    for c in 0..3 {
                        if lt.read[c] == 0.0 {
                            continue;
                        }
                        match &class_cols[c] {
                            ClassCol::Dummy(_) => {}
                            &ClassCol::Singleton(t) => {
                                if mv.path_nodes[mv.tier_path[t]].contains(&ni) {
                                    n_coef -= lt.read[c] * nk;
                                }
                            }
                            ClassCol::Multi(pairs) => {
                                for &(t, v) in pairs {
                                    if mv.path_nodes[mv.tier_path[t]].contains(&ni) {
                                        row_buf.push((v.col, -(lt.read[c] * nk)));
                                    }
                                }
                            }
                        }
                    }
                    if n_coef != 0.0 {
                        row_buf.push((n_var.col, n_coef));
                    }
                    if row_buf.len() > 1 {
                        pb.add_row(0.0.., row_buf.iter().copied());
                    }
                }
                mask_entries.push((n_var, class_cols));
            }
            pb.add_row(max_n..=max_n, n_sum_row);
            encodings.push((tid, count, mask_entries));
        }

        let xh = if spec.has_head {
            let cols: Vec<Var> = (0..nt)
                .map(|t| pb.add_col(0.0, 0.0..=self.weight_hi[t], false))
                .collect();
            let zh = pb.add_col(1.0, self.head_comp * US.., false);
            row_buf.clear();
            for (t, &v) in cols.iter().enumerate() {
                row_buf.push((v.col, 1.0));
                if self.head_bytes != 0.0 {
                    cap_rows[t].push((v.col, self.head_bytes / self.tier_limits[t]));
                }
            }
            pb.add_row(1.0..=1.0, row_buf.iter().copied());
            row_buf.clear();
            row_buf.push((zh.col, 1.0));
            for (t, &v) in cols.iter().enumerate() {
                let coef = self.head_bytes * self.read_cost[t][0] * US;
                if coef != 0.0 {
                    row_buf.push((v.col, -coef));
                }
            }
            pb.add_row(0.0.., row_buf.iter().copied());
            Some(cols)
        } else {
            None
        };

        let xe = if spec.has_emb {
            let cols: Vec<Var> = (0..nt)
                .map(|t| pb.add_col(0.0, 0.0..=self.weight_hi[t], false))
                .collect();
            row_buf.clear();
            for (t, &v) in cols.iter().enumerate() {
                row_buf.push((v.col, 1.0));
                if self.emb_bytes != 0.0 {
                    cap_rows[t].push((v.col, self.emb_bytes / self.tier_limits[t]));
                }
            }
            pb.add_row(1.0..=1.0, row_buf.iter().copied());
            Some(cols)
        } else {
            None
        };

        for t in 0..nt {
            if !cap_rows[t].is_empty() {
                pb.add_row(..=CAP_RHS, cap_rows[t].iter().copied());
            }
        }
        Some(HalAggProblem {
            pb: pb.into_inner(),
            encodings,
            xh,
            xe,
        })
    }

    /// Solve the continuous Balas disjunctive LP for `Mode::Hal`:
    /// - [`BalasOutcome::Infeasible`] if LP is infeasible (proving the MILP is infeasible);
    /// - [`BalasOutcome::Solved`] if the LP solution is already integer OR union-averaging
    ///   produces a feasible placement whose exact post-sliver objective is within `1e-10`
    ///   of the Balas LP lower bound;
    /// - [`BalasOutcome::NeedMip`] if full MILP branching is required.
    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn try_hal_balas_lp_stage(&self, spec: &StageSpec) -> Result<BalasOutcome, CostError> {
        if self.mode != Mode::Hal || self.np > 5 || self.nt > 8 {
            return Ok(BalasOutcome::NeedMip);
        }
        let Some(HalAggProblem {
            pb,
            encodings,
            xh,
            xe,
        }) = self.build_hal_agg_problem(spec, false)
        else {
            return Ok(BalasOutcome::Infeasible);
        };
        let Some((xs, obj_lp)) = solve_problem(pb, false)? else {
            return Ok(BalasOutcome::Infeasible);
        };

        let nt = self.nt;
        let col_val = |v: Var| xs[v.idx];

        // Clean head & embedding (already continuous in HAL mode).
        let mut used_fixed = [0.0_f64; 8];
        let mut zh_actual = 0.0;
        let head = if let Some(cols) = &xh {
            let mut raw = [0.0_f64; 8];
            for (t, &v) in cols.iter().enumerate() {
                raw[t] = col_val(v);
            }
            let Some(clean) = self.clean_raw(&raw) else {
                return Ok(BalasOutcome::NeedMip);
            };
            let mut hr = 0.0;
            for t in 0..nt {
                used_fixed[t] += self.head_bytes * clean[t];
                hr += self.head_bytes * self.read_cost[t][0] * US * clean[t];
            }
            zh_actual = (self.head_comp * US).max(hr);
            Some(self.frac_from_slice(&clean[..nt]))
        } else {
            None
        };
        let emb = if let Some(cols) = &xe {
            let mut raw = [0.0_f64; 8];
            for (t, &v) in cols.iter().enumerate() {
                raw[t] = col_val(v);
            }
            let Some(clean) = self.clean_raw(&raw) else {
                return Ok(BalasOutcome::NeedMip);
            };
            for t in 0..nt {
                used_fixed[t] += self.emb_bytes * clean[t];
            }
            Some(self.frac_from_slice(&clean[..nt]))
        } else {
            None
        };

        // Check if every mask count `n_m` is already integral.
        let all_integral = encodings.iter().all(|(_, _, entries)| {
            entries.iter().all(|(n_var, _)| {
                let v = col_val(*n_var);
                (v - v.round()).abs() <= 1e-6
            })
        });

        let mut used = used_fixed;
        let mut z_primal = zh_actual;
        let mut by_type = Vec::with_capacity(encodings.len());

        if all_integral {
            for (tid, count, entries) in &encodings {
                let lt = &self.type_terms[*tid];
                let mut groups: Vec<PlacementGroup> = Vec::new();
                let mut assigned = 0usize;
                for (n_var, class_cols) in entries {
                    let n_raw = col_val(*n_var);
                    let cnt = n_raw.round().max(0.0) as usize;
                    if cnt == 0 {
                        continue;
                    }
                    let denom = n_raw.max(1e-9);
                    let mut clean_x = [[0.0_f64; 8]; 3];
                    for c in 0..3 {
                        let mut raw = [0.0_f64; 8];
                        match &class_cols[c] {
                            &ClassCol::Dummy(t) | &ClassCol::Singleton(t) => raw[t] = 1.0,
                            ClassCol::Multi(pairs) => {
                                for &(t, v) in pairs {
                                    raw[t] = col_val(v) / denom;
                                }
                            }
                        }
                        let Some(cl) = self.clean_raw(&raw) else {
                            return Ok(BalasOutcome::NeedMip);
                        };
                        clean_x[c] = cl;
                    }
                    let k = cnt as f64;
                    z_primal += k * self.eval_layer_us(*tid, &clean_x);
                    for c in 0..3 {
                        for t in 0..nt {
                            used[t] += k * lt.stored[c] * clean_x[c][t];
                        }
                    }
                    let fracs = [
                        self.frac_from_slice(&clean_x[0][..nt]),
                        self.frac_from_slice(&clean_x[1][..nt]),
                        self.frac_from_slice(&clean_x[2][..nt]),
                    ];
                    groups.push((cnt, fracs));
                    assigned += cnt;
                }
                if assigned != *count {
                    return Ok(BalasOutcome::NeedMip);
                }
                by_type.push((*tid, groups));
            }
        } else {
            // Union-averaging across masks: preserves exact total tier storage and certifies
            // optimality whenever the latency overhead of averaging stays within 1e-10 of `obj_lp`.
            for (tid, count, entries) in &encodings {
                let lt = &self.type_terms[*tid];
                let k = *count as f64;
                let mut sum_x = [[0.0_f64; 8]; 3];
                for (n_var, class_cols) in entries {
                    let n_val = col_val(*n_var);
                    if n_val <= 0.0 {
                        continue;
                    }
                    for c in 0..3 {
                        match &class_cols[c] {
                            &ClassCol::Dummy(t) | &ClassCol::Singleton(t) => sum_x[c][t] += n_val,
                            ClassCol::Multi(pairs) => {
                                for &(t, v) in pairs {
                                    sum_x[c][t] += col_val(v);
                                }
                            }
                        }
                    }
                }
                let mut clean_x = [[0.0_f64; 8]; 3];
                for c in 0..3 {
                    let mut avg = [0.0_f64; 8];
                    for t in 0..nt {
                        avg[t] = sum_x[c][t] / k;
                    }
                    let Some(cl) = self.clean_raw(&avg) else {
                        return Ok(BalasOutcome::NeedMip);
                    };
                    clean_x[c] = cl;
                }
                z_primal += k * self.eval_layer_us(*tid, &clean_x);
                for c in 0..3 {
                    for t in 0..nt {
                        used[t] += k * lt.stored[c] * clean_x[c][t];
                    }
                }
                let fracs = [
                    self.frac_from_slice(&clean_x[0][..nt]),
                    self.frac_from_slice(&clean_x[1][..nt]),
                    self.frac_from_slice(&clean_x[2][..nt]),
                ];
                by_type.push((*tid, vec![(*count, fracs)]));
            }
        }

        // Certify exact post-sliver capacity (matches `step()` feasibility `<= 1.0`, since
        // `CAP_RHS = 1 - 1e-6` in the LP already reserved margin for sliver removal) and
        // zero gap (<= 1e-10) against the Balas LP lower bound.
        for t in 0..nt {
            if used[t] / self.tier_limits[t] > 1.0 {
                return Ok(BalasOutcome::NeedMip);
            }
        }
        if z_primal <= obj_lp * (1.0 + 1e-10) + 1e-9 {
            return Ok(BalasOutcome::Solved(StageSolution {
                obj_us: z_primal,
                by_type,
                head,
                emb,
            }));
        }
        Ok(BalasOutcome::NeedMip)
    }

    /// Exact minimum layer time (microseconds) and raw fractions `x[c][t]` for one unconstrained
    /// layer of type `tid` in `Mode::Hal` (no capacity constraints), when shared nodes don't span
    /// multiple paths and `np <= 5`.
    #[allow(clippy::needless_range_loop, clippy::too_many_lines)]
    fn unconstrained_hal_layer(&self, tid: usize) -> Option<(f64, [[f64; 8]; 3])> {
        if self.mode != Mode::Hal || !self.disjoint_path_nodes || self.np > 5 || self.nt > 8 {
            return None;
        }
        let lt = &self.type_terms[tid];
        let mv = &self.cm.mv;
        let (nt, np) = (self.nt, self.np);
        let fw = self.first_weight_tier?;
        let fk = self.first_kv_tier?;

        let mut best_lb = f64::INFINITY;
        let mut best_x = [[0.0_f64; 8]; 3];
        let mut found = false;

        // Precompute per-path effective node bandwidth cap (bytes / us).
        let mut path_node_bw = [f64::INFINITY; 8];
        for p in 0..np {
            let mut nb = f64::INFINITY;
            for &ni in &mv.path_nodes[p] {
                if self.node_k[ni] > 0.0 {
                    nb = nb.min(1.0 / self.node_k[ni]);
                }
            }
            path_node_bw[p] = nb;
        }

        for mask in 0..(1u32 << np) {
            let mut x = [[0.0_f64; 8]; 3];
            let mut active_classes = [false; 3];
            let mut total_r = 0.0;
            let mut mask_ok = true;

            for c in 0..3 {
                if lt.read[c] == 0.0 && lt.stored[c] == 0.0 {
                    let t0 = if c < 2 { fw } else { fk };
                    x[c][t0] = 1.0;
                    continue;
                }
                // Check for a zero-cost allowed tier (e.g. read[c] == 0 or IMC resident weight
                // with no shared node).
                let zero_tier = (0..nt).find(|&t| {
                    self.hi[t][c] > 0.0
                        && (lt.read[c] == 0.0
                            || (self.read_cost[t][c] == 0.0
                                && mv.path_nodes[mv.tier_path[t]].is_empty()))
                });
                if let Some(t0) = zero_tier {
                    x[c][t0] = 1.0;
                    continue;
                }
                // Otherwise class `c` needs active paths in `mask`.
                let any_allowed =
                    (0..nt).any(|t| self.hi[t][c] > 0.0 && ((mask >> mv.tier_path[t]) & 1 == 1));
                if !any_allowed {
                    mask_ok = false;
                    break;
                }
                active_classes[c] = true;
                total_r += lt.read[c];
            }
            if !mask_ok {
                continue;
            }

            let mut z_min = lt.t_comp * US;
            for p in 0..np {
                if (mask >> p) & 1 == 1 {
                    z_min = z_min.max(mv.path_latency[p] * US);
                }
            }

            if total_r == 0.0 {
                if z_min < best_lb {
                    best_lb = z_min;
                    best_x = x;
                    found = true;
                }
                continue;
            }

            // For each active path `p` in `mask`, check that every active class has an allowed
            // tier on `p` with the same maximum bandwidth `bw_p`.
            let mut path_list = [0usize; 8];
            let mut path_bw = [0.0_f64; 8]; // bytes / us
            let mut path_lat = [0.0_f64; 8]; // us
            let mut path_nb = [0.0_f64; 8]; // bytes / us
            let mut best_tier_pc = [[0usize; 3]; 8];
            let mut n_active_p = 0usize;

            for p in 0..np {
                if (mask >> p) & 1 == 0 {
                    continue;
                }
                let mut common_bw: Option<f64> = None;
                let mut p_ok = true;
                for c in 0..3 {
                    if !active_classes[c] {
                        continue;
                    }
                    let best_t = (0..nt)
                        .filter(|&t| self.hi[t][c] > 0.0 && mv.tier_path[t] == p)
                        .max_by(|&a, &b| mv.tier_bw_vec[a].total_cmp(&mv.tier_bw_vec[b]));
                    let Some(bt) = best_t else {
                        p_ok = false;
                        break;
                    };
                    let bw_us = mv.tier_bw_vec[bt] / US;
                    if let Some(cb) = common_bw {
                        if (cb - bw_us).abs() > 1e-12 * cb.max(bw_us) {
                            return None;
                        }
                    } else {
                        common_bw = Some(bw_us);
                    }
                    best_tier_pc[n_active_p][c] = bt;
                }
                if !p_ok {
                    // Some active class can't use this path; bail to MILP rather than guessing.
                    return None;
                }
                path_list[n_active_p] = p;
                path_bw[n_active_p] = common_bw.expect("at least one active class");
                path_lat[n_active_p] = mv.path_latency[p] * US;
                path_nb[n_active_p] = path_node_bw[p];
                n_active_p += 1;
            }
            if n_active_p == 0 {
                continue;
            }

            // Capacity function of path k at time z >= z_min:
            //   C_k(z) = min((z - lat_k) * bw_k, z * nb_k)
            let cap_at = |z: f64| -> f64 {
                let mut sum = 0.0;
                for k in 0..n_active_p {
                    let c1 = (z - path_lat[k]) * path_bw[k];
                    let c2 = z * path_nb[k];
                    sum += c1.min(c2).max(0.0);
                }
                sum
            };

            let z_star = if cap_at(z_min) >= total_r {
                z_min
            } else {
                // Collect sorted breakpoints strictly above z_min.
                let mut bps = [0.0_f64; 10];
                bps[0] = z_min;
                let mut n_bp = 1usize;
                for k in 0..n_active_p {
                    if path_nb[k].is_finite() && path_nb[k] < path_bw[k] {
                        let z_br = (path_lat[k] * path_bw[k]) / (path_bw[k] - path_nb[k]);
                        if z_br > z_min {
                            bps[n_bp] = z_br;
                            n_bp += 1;
                        }
                    }
                }
                bps[..n_bp].sort_by(f64::total_cmp);

                // Find the unique interval [bps[idx], bps[idx+1]) containing total_r.
                let mut lo_z = bps[0];
                for j in 1..n_bp {
                    if cap_at(bps[j]) < total_r {
                        lo_z = bps[j];
                    } else {
                        break;
                    }
                }
                // On (lo_z, next_bp), each path is strictly linear: slope * z + intercept.
                let probe = lo_z + 1e-6 * lo_z.max(1.0);
                let mut slope = 0.0;
                let mut intercept = 0.0;
                for k in 0..n_active_p {
                    let c1 = (probe - path_lat[k]) * path_bw[k];
                    let c2 = probe * path_nb[k];
                    if c2 < c1 {
                        slope += path_nb[k];
                    } else {
                        slope += path_bw[k];
                        intercept -= path_lat[k] * path_bw[k];
                    }
                }
                ((total_r - intercept) / slope).max(z_min)
            };

            if z_star >= best_lb {
                continue;
            }

            // Compute exact byte capacities per path at z_star and scale down to total_r if
            // compute-bound (so total assigned bytes == total_r).
            let mut budgets = [0.0_f64; 8];
            let mut sum_b = 0.0;
            for k in 0..n_active_p {
                let b = ((z_star - path_lat[k]) * path_bw[k])
                    .min(z_star * path_nb[k])
                    .max(0.0);
                budgets[k] = b;
                sum_b += b;
            }
            if sum_b <= 0.0 {
                continue;
            }
            // Sort active paths descending by budget so the largest-budget path absorbs slack
            // cleanly when compute-bound.
            let mut p_ord = [0usize; 8];
            for k in 0..n_active_p {
                p_ord[k] = k;
            }
            p_ord[..n_active_p].sort_by(|&a, &b| budgets[b].total_cmp(&budgets[a]));
            // Trim excess budget from smallest-budget paths first (avoids unnecessary tiny splits).
            let mut excess = (sum_b - total_r).max(0.0);
            for rev in (0..n_active_p).rev() {
                let k = p_ord[rev];
                let take = budgets[k].min(excess);
                budgets[k] -= take;
                excess -= take;
            }

            // Assign active classes (largest read[c] first) to paths (smallest non-zero budget
            // first so minor paths take a large fraction of the largest class, avoiding <1e-6
            // slivers).
            let mut c_ord = [0usize; 3];
            let mut n_ac = 0;
            for c in 0..3 {
                if active_classes[c] {
                    c_ord[n_ac] = c;
                    n_ac += 1;
                }
            }
            c_ord[..n_ac].sort_by(|&a, &b| lt.read[b].total_cmp(&lt.read[a]));

            let mut rem_c = [0.0_f64; 3];
            for &c in &c_ord[..n_ac] {
                rem_c[c] = lt.read[c];
            }
            // Fill paths from smallest budget to largest budget.
            for rev in (0..n_active_p).rev() {
                let k = p_ord[rev];
                let mut need = budgets[k];
                if need <= 0.0 {
                    continue;
                }
                for &c in &c_ord[..n_ac] {
                    if rem_c[c] <= 0.0 {
                        continue;
                    }
                    let take = rem_c[c].min(need);
                    let t = best_tier_pc[k][c];
                    x[c][t] += take / lt.read[c];
                    rem_c[c] -= take;
                    need -= take;
                    if need <= 1e-12 * total_r {
                        break;
                    }
                }
            }
            // Put any tiny floating-point remainder onto the largest-budget path.
            let main_k = p_ord[0];
            for &c in &c_ord[..n_ac] {
                if rem_c[c] > 0.0 {
                    let t = best_tier_pc[main_k][c];
                    x[c][t] += rem_c[c] / lt.read[c];
                }
            }

            best_lb = z_star;
            best_x = x;
            found = true;
        }

        if found { Some((best_lb, best_x)) } else { None }
    }

    /// Evaluate exact MILP layer time (microseconds) of post-sliver fractions `x[c][t]`.
    #[allow(clippy::needless_range_loop)]
    fn eval_layer_us(&self, tid: usize, x: &[[f64; 8]; 3]) -> f64 {
        let lt = &self.type_terms[tid];
        let mv = &self.cm.mv;
        let mut z = lt.t_comp * US;
        for pi in 0..self.np {
            let mut sum = 0.0;
            let mut used = false;
            for t in 0..self.nt {
                if mv.tier_path[t] != pi {
                    continue;
                }
                for c in 0..3 {
                    let coef = lt.read[c] * self.read_cost[t][c] * US;
                    if coef != 0.0 && x[c][t] > 0.0 {
                        used = true;
                        sum += coef * x[c][t];
                    }
                }
            }
            if used {
                z = z.max(sum + mv.path_latency[pi] * US);
            }
        }
        for ni in 0..self.nn {
            let nk = self.node_k[ni];
            let mut sum = 0.0;
            for t in 0..self.nt {
                if mv.path_nodes[mv.tier_path[t]].contains(&ni) {
                    for c in 0..3 {
                        sum += lt.read[c] * nk * x[c][t];
                    }
                }
            }
            z = z.max(sum);
        }
        z
    }

    /// Clean raw `[f64; 8]` fractions identically to `frac_from_slice` (dropping `< 1e-6`
    /// slivers and renormalizing) and return the cleaned array.
    fn clean_raw(&self, vals: &[f64]) -> Option<[f64; 8]> {
        let mut out = [0.0_f64; 8];
        let mut s = 0.0;
        for t in 0..self.nt {
            let v = if vals[t] < 1e-6 { 0.0 } else { vals[t] };
            out[t] = v;
            s += v;
        }
        if s <= 0.0 {
            return None;
        }
        for v in out.iter_mut().take(self.nt) {
            *v /= s;
        }
        Some(out)
    }

    /// Self-certifying zero-gap unconstrained fast path: solves each layer type and head without
    /// capacity constraints, cleans slivers, verifies exact layer times match the unconstrained
    /// lower bound within `1e-10`, and verifies every tier's stage capacity is <= `1 - 1e-6`.
    #[allow(clippy::cast_precision_loss, clippy::needless_range_loop)]
    fn try_unconstrained_stage(&self, spec: &StageSpec) -> Option<StageSolution> {
        if self.mode != Mode::Hal || !self.disjoint_path_nodes || self.np > 5 || self.nt > 8 {
            return None;
        }
        let mut used = [0.0_f64; 8];
        let mut obj_us = 0.0;
        let mut by_type = Vec::with_capacity(spec.counts.len());

        for &(tid, count) in &spec.counts {
            let (z_lb, raw_x) = self.unconstrained_hal_layer(tid)?;
            let mut clean_x = [[0.0_f64; 8]; 3];
            for c in 0..3 {
                clean_x[c] = self.clean_raw(&raw_x[c])?;
            }
            let z_actual = self.eval_layer_us(tid, &clean_x);
            // Certify post-sliver timing matches the unconstrained lower bound to <= 1e-10.
            if z_actual > z_lb * (1.0 + 1e-10) + 1e-9 {
                return None;
            }
            let lt = &self.type_terms[tid];
            let k = count as f64;
            for c in 0..3 {
                for t in 0..self.nt {
                    used[t] += k * lt.stored[c] * clean_x[c][t];
                }
            }
            obj_us += k * z_actual;
            let fracs = [
                self.frac_from_slice(&clean_x[0][..self.nt]),
                self.frac_from_slice(&clean_x[1][..self.nt]),
                self.frac_from_slice(&clean_x[2][..self.nt]),
            ];
            by_type.push((tid, vec![(count, fracs)]));
        }

        // Unconstrained optimal LM head: fastest allowed weight tier (minimum read_cost).
        let head = if spec.has_head {
            let best_th = (0..self.nt)
                .filter(|&t| self.weight_hi[t] > 0.0)
                .min_by(|&a, &b| self.read_cost[a][0].total_cmp(&self.read_cost[b][0]))?;
            used[best_th] += self.head_bytes;
            let zh = (self.head_comp * US).max(self.head_bytes * self.read_cost[best_th][0] * US);
            obj_us += zh;
            Some(self.single_tier_frac(best_th))
        } else {
            None
        };

        // Check non-embedding capacity first.
        for t in 0..self.nt {
            if used[t] / self.tier_limits[t] > CAP_RHS {
                return None;
            }
        }

        // Embedding has 0 read cost: place in the first weight tier that fits wholly, else split
        // greedily across weight tiers with remaining headroom.
        let emb = if spec.has_emb {
            if self.emb_bytes == 0.0 {
                Some(self.single_tier_frac(self.first_weight_tier?))
            } else if let Some(t0) = (0..self.nt).find(|&t| {
                self.weight_hi[t] > 0.0
                    && (used[t] + self.emb_bytes) / self.tier_limits[t] <= CAP_RHS
            }) {
                Some(self.single_tier_frac(t0))
            } else {
                let mut raw_e = [0.0_f64; 8];
                let mut rem = self.emb_bytes;
                for t in 0..self.nt {
                    if self.weight_hi[t] == 0.0 || rem <= 0.0 {
                        continue;
                    }
                    let room = (self.tier_limits[t] * CAP_RHS - used[t]).max(0.0);
                    let take = rem.min(room);
                    if take > 0.0 {
                        raw_e[t] = take / self.emb_bytes;
                        rem -= take;
                    }
                }
                if rem > 1e-6 * self.emb_bytes {
                    return None;
                }
                let clean_e = self.clean_raw(&raw_e)?;
                for t in 0..self.nt {
                    if (used[t] + self.emb_bytes * clean_e[t]) / self.tier_limits[t] > CAP_RHS {
                        return None;
                    }
                }
                Some(self.frac_from_slice(&clean_e[..self.nt]))
            }
        } else {
            None
        };

        Some(StageSolution {
            obj_us,
            by_type,
            head,
            emb,
        })
    }

    /// Exact aggregated MILP for one stage via HiGHS.
    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn solve_stage_milp_highs(&self, spec: &StageSpec) -> Result<Option<StageSolution>, CostError> {
        let mv = &self.cm.mv;
        let (nt, np) = (self.nt, self.np);
        let engine = self.mode == Mode::Engine;
        let fw = self.first_weight_tier.expect("checked");
        let fk = self.first_kv_tier.expect("checked");

        // Reuse the exact aggregated HAL builder when applicable.
        if !engine && np <= 5 && nt <= 8 {
            let Some(HalAggProblem {
                pb,
                encodings,
                xh,
                xe,
            }) = self.build_hal_agg_problem(spec, true)
            else {
                return Ok(None);
            };
            let Some((xs, obj_us)) = solve_problem(pb, true)? else {
                return Ok(None);
            };
            let col_val = |v: Var| xs[v.idx];
            let decode_class = |cc: &ClassCol, denom: f64| -> Fractions {
                match cc {
                    &ClassCol::Dummy(t) | &ClassCol::Singleton(t) => self.single_tier_frac(t),
                    ClassCol::Multi(pairs) => {
                        let mut vals = vec![0.0_f64; nt];
                        for &(t, v) in pairs {
                            vals[t] = col_val(v) / denom;
                        }
                        self.frac_from_slice(&vals)
                    }
                }
            };
            let mut by_type = Vec::with_capacity(encodings.len());
            for (tid, count, entries) in encodings {
                let mut groups: Vec<PlacementGroup> = Vec::new();
                let mut assigned = 0usize;
                for (n_var, class_cols) in entries {
                    let n_raw = col_val(n_var);
                    let cnt = n_raw.round().max(0.0) as usize;
                    if cnt == 0 {
                        continue;
                    }
                    let denom = n_raw.max(1e-9);
                    let fracs = [
                        decode_class(&class_cols[0], denom),
                        decode_class(&class_cols[1], denom),
                        decode_class(&class_cols[2], denom),
                    ];
                    groups.push((cnt, fracs));
                    assigned += cnt;
                }
                fix_group_counts(&mut groups, assigned, count);
                by_type.push((tid, groups));
            }
            let head = xh.map(|cols| {
                let vals: Vec<f64> = cols.iter().map(|&v| col_val(v)).collect();
                self.frac_from_slice(&vals)
            });
            let emb = xe.map(|cols| {
                let vals: Vec<f64> = cols.iter().map(|&v| col_val(v)).collect();
                self.frac_from_slice(&vals)
            });
            return Ok(Some(StageSolution {
                obj_us,
                by_type,
                head,
                emb,
            }));
        }

        let mut pb = IndexedProblem::default();
        let mut row_buf: Vec<(Col, f64)> = Vec::with_capacity(64);
        let mut cap_rows: Vec<Vec<(Col, f64)>> = (0..nt).map(|_| Vec::new()).collect();

        let mut encodings: Vec<(usize, usize, TypeEncoding)> =
            Vec::with_capacity(spec.counts.len());

        for &(tid, count) in &spec.counts {
            let lt = &self.type_terms[tid];
            let active = [
                lt.read[0] > 0.0 || lt.stored[0] > 0.0,
                lt.read[1] > 0.0 || lt.stored[1] > 0.0,
                lt.read[2] > 0.0 || lt.stored[2] > 0.0,
            ];

            if engine && count >= 2 && np <= 5 {
                // Aggregated Engine formulation: discrete `(t_w, t_e, full_mask)` configs.
                let tw_opts: Vec<usize> = if active[0] {
                    (0..nt).filter(|&t| self.hi[t][0] > 0.0).collect()
                } else {
                    vec![fw]
                };
                let te_opts: Vec<usize> = if active[1] {
                    (0..nt).filter(|&t| self.hi[t][1] > 0.0).collect()
                } else {
                    vec![fw]
                };
                let kv_tiers: Vec<usize> = (0..nt).filter(|&t| self.hi[t][2] > 0.0).collect();

                let mut configs: Vec<(usize, usize, u32, Vec<usize>)> = Vec::new();
                for &tw in &tw_opts {
                    for &te in &te_opts {
                        let mut base_mask = 0u32;
                        if active[0] && lt.read[0] * self.read_cost[tw][0] != 0.0 {
                            base_mask |= 1u32 << mv.tier_path[tw];
                        }
                        if active[1] && lt.read[1] * self.read_cost[te][1] != 0.0 {
                            base_mask |= 1u32 << mv.tier_path[te];
                        }
                        if !active[2] {
                            configs.push((tw, te, base_mask, Vec::new()));
                            continue;
                        }
                        // Extra KV paths not yet in `base_mask`.
                        let mut extra_paths: Vec<usize> = Vec::new();
                        for &t in &kv_tiers {
                            let p = mv.tier_path[t];
                            if lt.read[2] * self.read_cost[t][2] != 0.0
                                && ((base_mask >> p) & 1 == 0)
                                && !extra_paths.contains(&p)
                            {
                                extra_paths.push(p);
                            }
                        }
                        for sub in 0..(1u32 << extra_paths.len()) {
                            let mut mask = base_mask;
                            for (bit, &p) in extra_paths.iter().enumerate() {
                                if (sub >> bit) & 1 == 1 {
                                    mask |= 1u32 << p;
                                }
                            }
                            let allowed_kv: Vec<usize> = kv_tiers
                                .iter()
                                .copied()
                                .filter(|&t| {
                                    lt.read[2] * self.read_cost[t][2] == 0.0
                                        || ((mask >> mv.tier_path[t]) & 1 == 1)
                                })
                                .collect();
                            if !allowed_kv.is_empty() {
                                configs.push((tw, te, mask, allowed_kv));
                            }
                        }
                    }
                }

                if !configs.is_empty() && configs.len() <= 48 && configs.len() < count * 2 {
                    let mut cfg_entries = Vec::with_capacity(configs.len());
                    let mut n_sum_row = Vec::with_capacity(configs.len());
                    let max_n = count as f64;

                    for (tw, te, mask, allowed_kv) in configs {
                        let n_var = pb.add_col(0.0, 0.0..=max_n, true);
                        n_sum_row.push((n_var.col, 1.0));
                        let mut n_cap = vec![0.0_f64; nt];
                        if active[0] && lt.stored[0] != 0.0 {
                            n_cap[tw] += lt.stored[0] / self.tier_limits[tw];
                        }
                        if active[1] && lt.stored[1] != 0.0 {
                            n_cap[te] += lt.stored[1] / self.tier_limits[te];
                        }

                        let kv_col = if !active[2] {
                            ClassCol::Dummy(fk)
                        } else if allowed_kv.len() == 1 {
                            let tk = allowed_kv[0];
                            if lt.stored[2] != 0.0 {
                                n_cap[tk] += lt.stored[2] / self.tier_limits[tk];
                            }
                            ClassCol::Singleton(tk)
                        } else {
                            let mut pairs = Vec::with_capacity(allowed_kv.len());
                            row_buf.clear();
                            row_buf.push((n_var.col, -1.0));
                            for &tk in &allowed_kv {
                                let v = pb.add_col(0.0, 0.0..=max_n, false);
                                pairs.push((tk, v));
                                row_buf.push((v.col, 1.0));
                                if lt.stored[2] != 0.0 {
                                    cap_rows[tk].push((v.col, lt.stored[2] / self.tier_limits[tk]));
                                }
                            }
                            pb.add_row(0.0..=0.0, row_buf.iter().copied());
                            ClassCol::Multi(pairs)
                        };
                        for t in 0..nt {
                            if n_cap[t] != 0.0 {
                                cap_rows[t].push((n_var.col, n_cap[t]));
                            }
                        }

                        // Compute constant lower bound on z_per_layer if KV is fixed; otherwise
                        // add continuous `Z[cfg]`.
                        if let ClassCol::Dummy(_) | ClassCol::Singleton(_) = &kv_col {
                            let mut z_unit = lt.t_comp * US;
                            for pi in 0..np {
                                if (mask >> pi) & 1 == 0 {
                                    continue;
                                }
                                let mut pt = mv.path_latency[pi] * US;
                                if active[0] && mv.tier_path[tw] == pi {
                                    pt += lt.read[0] * self.read_cost[tw][0] * US;
                                }
                                if active[1] && mv.tier_path[te] == pi {
                                    pt += lt.read[1] * self.read_cost[te][1] * US;
                                }
                                if let ClassCol::Singleton(tk) = kv_col
                                    && mv.tier_path[tk] == pi
                                {
                                    pt += lt.read[2] * self.read_cost[tk][2] * US;
                                }
                                z_unit = z_unit.max(pt);
                            }
                            for ni in 0..self.nn {
                                let nk = self.node_k[ni];
                                let mut nt_s = 0.0;
                                if active[0] && mv.path_nodes[mv.tier_path[tw]].contains(&ni) {
                                    nt_s += lt.read[0] * nk;
                                }
                                if active[1] && mv.path_nodes[mv.tier_path[te]].contains(&ni) {
                                    nt_s += lt.read[1] * nk;
                                }
                                if let ClassCol::Singleton(tk) = kv_col
                                    && mv.path_nodes[mv.tier_path[tk]].contains(&ni)
                                {
                                    nt_s += lt.read[2] * nk;
                                }
                                z_unit = z_unit.max(nt_s);
                            }
                            let z_var = pb.add_col(1.0, 0.0.., false);
                            pb.add_row(0.0.., [(z_var.col, 1.0), (n_var.col, -z_unit)]);
                        } else {
                            let z_var = pb.add_col(1.0, 0.0.., false);
                            if lt.t_comp != 0.0 {
                                pb.add_row(0.0.., [(z_var.col, 1.0), (n_var.col, -lt.t_comp * US)]);
                            }
                            for pi in 0..np {
                                if (mask >> pi) & 1 == 0 {
                                    continue;
                                }
                                row_buf.clear();
                                row_buf.push((z_var.col, 1.0));
                                let mut n_coef = -(mv.path_latency[pi] * US);
                                if active[0] && mv.tier_path[tw] == pi {
                                    n_coef -= lt.read[0] * self.read_cost[tw][0] * US;
                                }
                                if active[1] && mv.tier_path[te] == pi {
                                    n_coef -= lt.read[1] * self.read_cost[te][1] * US;
                                }
                                if let ClassCol::Multi(pairs) = &kv_col {
                                    for &(tk, v) in pairs {
                                        if mv.tier_path[tk] == pi {
                                            let coef = lt.read[2] * self.read_cost[tk][2] * US;
                                            if coef != 0.0 {
                                                row_buf.push((v.col, -coef));
                                            }
                                        }
                                    }
                                }
                                if n_coef != 0.0 {
                                    row_buf.push((n_var.col, n_coef));
                                }
                                pb.add_row(0.0.., row_buf.iter().copied());
                            }
                            for ni in 0..self.nn {
                                let nk = self.node_k[ni];
                                row_buf.clear();
                                row_buf.push((z_var.col, 1.0));
                                let mut n_coef = 0.0;
                                if active[0] && mv.path_nodes[mv.tier_path[tw]].contains(&ni) {
                                    n_coef -= lt.read[0] * nk;
                                }
                                if active[1] && mv.path_nodes[mv.tier_path[te]].contains(&ni) {
                                    n_coef -= lt.read[1] * nk;
                                }
                                if let ClassCol::Multi(pairs) = &kv_col
                                    && lt.read[2] > 0.0
                                {
                                    for &(tk, v) in pairs {
                                        if mv.path_nodes[mv.tier_path[tk]].contains(&ni) {
                                            row_buf.push((v.col, -(lt.read[2] * nk)));
                                        }
                                    }
                                }
                                if n_coef != 0.0 {
                                    row_buf.push((n_var.col, n_coef));
                                }
                                if row_buf.len() > 1 {
                                    pb.add_row(0.0.., row_buf.iter().copied());
                                }
                            }
                        }

                        cfg_entries.push((n_var, tw, te, kv_col));
                    }

                    pb.add_row(max_n..=max_n, n_sum_row);
                    encodings.push((tid, count, TypeEncoding::EngineAgg(cfg_entries)));
                    continue;
                }
            }

            // Direct per-layer encoding within this stage (used for `count == 1` or very large
            // path/tier counts).
            let mut layer_cols = Vec::with_capacity(count);
            let mut prev_u_p0: Option<Col> = None;
            let mut prev_eng_x: Option<[Option<Vec<Var>>; 3]> = None;
            let first_path = mv.tier_path[0];
            let p0 = (0..np).find(|&p| p != first_path);

            for copy_idx in 0..count {
                let mut x: [Option<Vec<Var>>; 3] = [None, None, None];
                for c in 0..3 {
                    if !active[c] {
                        continue;
                    }
                    let int = engine && c < 2;
                    let cols: Vec<Var> = (0..nt)
                        .map(|t| pb.add_col(0.0, 0.0..=self.hi[t][c], int))
                        .collect();
                    row_buf.clear();
                    for (t, &v) in cols.iter().enumerate() {
                        row_buf.push((v.col, 1.0));
                        if lt.stored[c] != 0.0 {
                            cap_rows[t].push((v.col, lt.stored[c] / self.tier_limits[t]));
                        }
                    }
                    pb.add_row(1.0..=1.0, row_buf.iter().copied());
                    x[c] = Some(cols);
                }
                let z = pb.add_col(1.0, lt.t_comp * US.., false);
                let u: Vec<Var> = (0..np).map(|_| pb.add_col(0.0, 0.0..=1.0, true)).collect();

                for pi in 0..np {
                    row_buf.clear();
                    row_buf.push((z.col, 1.0));
                    let lat_us = mv.path_latency[pi] * US;
                    if lat_us != 0.0 {
                        row_buf.push((u[pi].col, -lat_us));
                    }
                    for t in 0..nt {
                        if mv.tier_path[t] != pi {
                            continue;
                        }
                        for c in 0..3 {
                            let Some(xc) = &x[c] else { continue };
                            let coef = lt.read[c] * self.read_cost[t][c] * US;
                            if coef != 0.0 {
                                row_buf.push((xc[t].col, -coef));
                                pb.add_row(0.0.., [(u[pi].col, 1.0), (xc[t].col, -1.0)]);
                            }
                        }
                    }
                    pb.add_row(0.0.., row_buf.iter().copied());
                }
                for ni in 0..self.nn {
                    let nk = self.node_k[ni];
                    row_buf.clear();
                    row_buf.push((z.col, 1.0));
                    for t in 0..nt {
                        if mv.path_nodes[mv.tier_path[t]].contains(&ni) {
                            for c in 0..3 {
                                let Some(xc) = &x[c] else { continue };
                                let coef = lt.read[c] * nk;
                                if coef != 0.0 {
                                    row_buf.push((xc[t].col, -coef));
                                }
                            }
                        }
                    }
                    if row_buf.len() > 1 {
                        pb.add_row(0.0.., row_buf.iter().copied());
                    }
                }
                // Symmetry breaking between identical copies in the direct encoding.
                if copy_idx > 0 {
                    if engine {
                        if let Some([prev_w, prev_e, _]) = &prev_eng_x {
                            row_buf.clear();
                            for t in 1..nt {
                                let w = t as f64;
                                if let (Some(cur_w), Some(old_w)) = (&x[0], prev_w) {
                                    row_buf.push((cur_w[t].col, w * nt as f64));
                                    row_buf.push((old_w[t].col, -w * nt as f64));
                                }
                                if let (Some(cur_e), Some(old_e)) = (&x[1], prev_e) {
                                    row_buf.push((cur_e[t].col, w));
                                    row_buf.push((old_e[t].col, -w));
                                }
                            }
                            if !row_buf.is_empty() {
                                pb.add_row(0.0.., row_buf.iter().copied());
                            }
                        }
                    } else if let (Some(p0), Some(old_u)) = (p0, prev_u_p0) {
                        pb.add_row(0.0.., [(old_u, 1.0), (u[p0].col, -1.0)]);
                    }
                }
                if let Some(p0) = p0 {
                    prev_u_p0 = Some(u[p0].col);
                }
                if engine {
                    prev_eng_x = Some(x.clone());
                }
                layer_cols.push(x);
            }
            encodings.push((tid, count, TypeEncoding::Direct(layer_cols)));
        }

        // LM head (last stage) and embedding (first stage).
        let xh: Option<Vec<Var>> = if spec.has_head {
            let cols: Vec<Var> = (0..nt)
                .map(|t| pb.add_col(0.0, 0.0..=self.weight_hi[t], engine))
                .collect();
            let zh = pb.add_col(1.0, self.head_comp * US.., false);
            row_buf.clear();
            for (t, &v) in cols.iter().enumerate() {
                row_buf.push((v.col, 1.0));
                if self.head_bytes != 0.0 {
                    cap_rows[t].push((v.col, self.head_bytes / self.tier_limits[t]));
                }
            }
            pb.add_row(1.0..=1.0, row_buf.iter().copied());
            row_buf.clear();
            row_buf.push((zh.col, 1.0));
            for (t, &v) in cols.iter().enumerate() {
                let coef = self.head_bytes * self.read_cost[t][0] * US;
                if coef != 0.0 {
                    row_buf.push((v.col, -coef));
                }
            }
            pb.add_row(0.0.., row_buf.iter().copied());
            Some(cols)
        } else {
            None
        };

        let xe: Option<Vec<Var>> = if spec.has_emb {
            let cols: Vec<Var> = (0..nt)
                .map(|t| pb.add_col(0.0, 0.0..=self.weight_hi[t], engine))
                .collect();
            row_buf.clear();
            for (t, &v) in cols.iter().enumerate() {
                row_buf.push((v.col, 1.0));
                if self.emb_bytes != 0.0 {
                    cap_rows[t].push((v.col, self.emb_bytes / self.tier_limits[t]));
                }
            }
            pb.add_row(1.0..=1.0, row_buf.iter().copied());
            Some(cols)
        } else {
            None
        };

        for t in 0..nt {
            if !cap_rows[t].is_empty() {
                pb.add_row(..=CAP_RHS, cap_rows[t].iter().copied());
            }
        }

        let Some((xs, obj_us)) = solve_problem(pb.into_inner(), true)? else {
            return Ok(None);
        };

        let col_val = |v: Var| xs[v.idx];
        let decode_class = |cc: &ClassCol, denom: f64| -> Fractions {
            match cc {
                &ClassCol::Dummy(t) | &ClassCol::Singleton(t) => self.single_tier_frac(t),
                ClassCol::Multi(pairs) => {
                    let mut vals = vec![0.0_f64; nt];
                    for &(t, v) in pairs {
                        vals[t] = col_val(v) / denom;
                    }
                    self.frac_from_slice(&vals)
                }
            }
        };

        let mut by_type = Vec::with_capacity(encodings.len());
        for (tid, count, enc) in encodings {
            let mut groups: Vec<(usize, [Fractions; 3])> = Vec::new();
            match enc {
                TypeEncoding::EngineAgg(entries) => {
                    let mut assigned = 0usize;
                    for (n_var, tw, te, kv_col) in entries {
                        let n_raw = col_val(n_var);
                        let cnt = n_raw.round().max(0.0) as usize;
                        if cnt == 0 {
                            continue;
                        }
                        let denom = n_raw.max(1e-9);
                        let fracs = [
                            self.single_tier_frac(tw),
                            self.single_tier_frac(te),
                            decode_class(&kv_col, denom),
                        ];
                        groups.push((cnt, fracs));
                        assigned += cnt;
                    }
                    fix_group_counts(&mut groups, assigned, count);
                }
                TypeEncoding::Direct(layers) => {
                    let mut vals = vec![0.0_f64; nt];
                    for x in layers {
                        let mut get = |c: usize, fallback: usize| -> Fractions {
                            match &x[c] {
                                None => self.single_tier_frac(fallback),
                                Some(cols) => {
                                    for (t, &v) in cols.iter().enumerate() {
                                        vals[t] = col_val(v);
                                    }
                                    self.frac_from_slice(&vals)
                                }
                            }
                        };
                        let fracs = [get(0, fw), get(1, fw), get(2, fk)];
                        if let Some(last) = groups.last_mut()
                            && last.1 == fracs
                        {
                            last.0 += 1;
                        } else {
                            groups.push((1, fracs));
                        }
                    }
                }
            }
            by_type.push((tid, groups));
        }

        let head = xh.map(|cols| {
            let vals: Vec<f64> = cols.iter().map(|&v| col_val(v)).collect();
            self.frac_from_slice(&vals)
        });
        let emb = xe.map(|cols| {
            let vals: Vec<f64> = cols.iter().map(|&v| col_val(v)).collect();
            self.frac_from_slice(&vals)
        });

        Ok(Some(StageSolution {
            obj_us,
            by_type,
            head,
            emb,
        }))
    }
}

/// Adjust rounded integer group counts if solver integrality tolerance ever caused a +-1 drift.
fn fix_group_counts(groups: &mut [(usize, [Fractions; 3])], assigned: usize, target: usize) {
    if assigned == target || groups.is_empty() {
        return;
    }
    if assigned < target {
        groups[0].0 += target - assigned;
    } else {
        let mut excess = assigned - target;
        for g in groups.iter_mut() {
            let take = g.0.saturating_sub(1).min(excess);
            g.0 -= take;
            excess -= take;
            if excess == 0 {
                break;
            }
        }
    }
}

fn solve_problem(pb: RowProblem, mip: bool) -> Result<Option<(Vec<f64>, f64)>, CostError> {
    let mut model = pb.optimise(Sense::Minimise);
    model.make_quiet();
    if mip {
        model.set_option("mip_rel_gap", 1e-6);
        model.set_option("time_limit", 60.0);
    }
    let solved = model.solve();
    match solved.status() {
        HighsModelStatus::Optimal => Ok(Some((
            solved.get_solution().columns().to_vec(),
            solved.objective_value(),
        ))),
        HighsModelStatus::Infeasible => Ok(None),
        other => Err(CostError::Plan(format!(
            "placement solver failed: {other:?}"
        ))),
    }
}

impl CostModel<'_> {
    /// LP relaxation: a lower bound on the summed layer and head time of `plan`'s split over
    /// every placement; `None` if nothing fits even fractionally.
    ///
    /// # Errors
    /// If the plan is inconsistent or the solver fails.
    pub fn placement_relaxation(
        &self,
        plan: &Plan,
        state: &State,
        mode: Mode,
    ) -> Result<Option<f64>, CostError> {
        let padded = self.padded(state)?;
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(self.model.layers.len() as u32)?;
        let mut ctx = PlacementContext::new(self, plan, &padded, mode)?;
        ctx.relaxation_for_stages(&sizes)
    }

    /// Optimal per-layer placement for `plan`'s split; `None` if nothing fits.
    ///
    /// # Errors
    /// If the plan is inconsistent or the solver fails (never silently: a solver error is not
    /// "infeasible").
    pub fn place(
        &self,
        plan: &Plan,
        state: &State,
        mode: Mode,
    ) -> Result<Option<Placed>, CostError> {
        // Coefficients at the compiled (padded) shape; the placed plan is evaluated on `state`.
        let padded = self.padded(state)?;
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(self.model.layers.len() as u32)?;
        let mut ctx = PlacementContext::new(self, plan, &padded, mode)?;
        ctx.place_for_stages(plan, state, &sizes)
    }
}
