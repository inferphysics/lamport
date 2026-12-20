//! Placement MILP (`architecture.md` §4.3): tier fractions per layer for one split.
//!
//! Port of `python/lamport/reference/placement.py`; the parity test compares objectives. For a
//! fixed split and state, minimise `Σ_l z_l + z_head` subject to
//! `z_l ≥ t_comp_l`, `z_l ≥ Σ_{t on p} bytes_{l,t}/bw_t + lat_p·u_{l,p}` per path,
//! `z_l ≥ sharers·Σ_{t via n} bytes_{l,t}/bw_n` per shared node, and per-stage capacity, with
//! binary path-use indicators `u`. Exact for the cost model up to the MIP gap (1e-6).
//! Capacity rows are normalised to tier limits (byte-scaled rows next to microsecond rows break
//! the solver's numerics). Classes per layer are `[weights, expert, kv]`.
//!
//! In the continuous LP relaxation (`placement_relaxation`), stages share no capacity or rows and
//! identical layers within a stage are symmetric, so the LP decomposes into independent per-stage
//! LPs aggregated to one representative per distinct layer type, with identical stages cached.
//! Exact placement (`place`) keeps the full MILP formulation unchanged so solver tie-breaking on
//! degenerate optima matches `main` bit-for-bit, while reusing precomputed layer terms and
//! rejecting provably capacity-infeasible splits before constructing a solver problem.

use std::collections::{BTreeMap, HashMap};

use highs::{HighsModelStatus, RowProblem, Sense};

use super::inventory::Shard;
use super::step::StepLoad;
use super::{CostError, CostModel, Fractions, LayerTerms, Plan, State, StepResult};
use crate::machine::{TierKind, Use};

/// Seconds → microseconds, for conditioning.
const US: f64 = 1e6;

/// Capacity right-hand side used in the LP/MILP (matches the reference).
const CAP_RHS: f64 = 1.0 - 1e-6;

/// Slightly looser capacity pre-check threshold so rounding can never reject a feasible split.
const PRECHECK_CAP_RHS: f64 = 1.0 - 1e-7;

/// Threshold below which multiplication error-free transforms conservatively step by 1 ulp
/// to remain sound across subnormal products.
const SUBNORMAL_GUARD: f64 = 1e-290;

/// IEEE-754 directed-downward addition (`add_down(a, b) <= a + b` in exact real arithmetic).
#[inline]
pub(crate) fn add_down(a: f64, b: f64) -> f64 {
    let s = a + b;
    if !s.is_finite() {
        return s;
    }
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    if err < 0.0 { s.next_down() } else { s }
}

/// IEEE-754 directed-upward addition (`add_up(a, b) >= a + b` in exact real arithmetic).
#[inline]
pub(crate) fn add_up(a: f64, b: f64) -> f64 {
    let s = a + b;
    if !s.is_finite() {
        return s;
    }
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    if err > 0.0 { s.next_up() } else { s }
}

/// IEEE-754 directed-downward subtraction (`sub_down(a, b) <= a - b` in exact real arithmetic).
#[inline]
pub(crate) fn sub_down(a: f64, b: f64) -> f64 {
    add_down(a, -b)
}

/// IEEE-754 directed-downward multiplication (`mul_down(a, b) <= a * b` in exact real arithmetic).
#[inline]
pub(crate) fn mul_down(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let p = a * b;
    if !p.is_finite() {
        return p;
    }
    if p.abs() < SUBNORMAL_GUARD {
        return if p == 0.0 {
            if (a > 0.0) == (b > 0.0) {
                0.0
            } else {
                (-0.0_f64).next_down()
            }
        } else {
            p.next_down()
        };
    }
    let err = a.mul_add(b, -p);
    if err < 0.0 { p.next_down() } else { p }
}

/// IEEE-754 directed-upward multiplication (`mul_up(a, b) >= a * b` in exact real arithmetic).
#[inline]
pub(crate) fn mul_up(a: f64, b: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return 0.0;
    }
    let p = a * b;
    if !p.is_finite() {
        return p;
    }
    if p.abs() < SUBNORMAL_GUARD {
        return if p == 0.0 {
            if (a > 0.0) == (b > 0.0) {
                0.0_f64.next_up()
            } else {
                0.0
            }
        } else {
            p.next_up()
        };
    }
    let err = a.mul_add(b, -p);
    if err > 0.0 { p.next_up() } else { p }
}

/// IEEE-754 directed-downward division for `b > 0` (`div_down(a, b) <= a / b` in exact reals).
#[inline]
pub(crate) fn div_down(a: f64, b: f64) -> f64 {
    debug_assert!(b > 0.0);
    if a == 0.0 {
        return 0.0;
    }
    let mut q = a / b;
    if !q.is_finite() {
        return q;
    }
    while mul_up(q, b) > a {
        q = q.next_down();
    }
    q
}

/// Recorded LP matrix and bounds used to compute a Neumaier-Shcherbina (2004) certified
/// dual lower bound in directed-rounded IEEE-754 arithmetic.
struct LpRecord {
    col_cost: Vec<f64>,
    col_ub: Vec<f64>,
    /// Rows that contain each unbounded (`z_k` / `z_h`) column with coefficient `+1.0`.
    unbounded_rows: Vec<(usize, Vec<usize>)>,
    row_lo: Vec<f64>,
    row_hi: Vec<f64>,
    /// Per-row entries `(col_idx, a_lo, a_hi)` enclosing the exact aggregated coefficient.
    row_entries: Vec<Vec<(usize, f64, f64)>>,
}

impl LpRecord {
    fn new(col_cap: usize, row_cap: usize) -> Self {
        Self {
            col_cost: Vec::with_capacity(col_cap),
            col_ub: Vec::with_capacity(col_cap),
            unbounded_rows: Vec::new(),
            row_lo: Vec::with_capacity(row_cap),
            row_hi: Vec::with_capacity(row_cap),
            row_entries: Vec::with_capacity(row_cap),
        }
    }

    fn add_col(&mut self, cost: f64, ub: f64) -> usize {
        let idx = self.col_cost.len();
        self.col_cost.push(cost);
        self.col_ub.push(ub);
        if ub.is_infinite() {
            self.unbounded_rows.push((idx, Vec::new()));
        }
        idx
    }

    fn add_row(&mut self, lo: f64, hi: f64, entries: Vec<(usize, f64, f64)>) {
        let r_idx = self.row_lo.len();
        for &(col, a_lo, a_hi) in &entries {
            if self.col_ub[col].is_infinite() {
                debug_assert!(
                    (a_lo - 1.0).abs() == 0.0 && (a_hi - 1.0).abs() == 0.0,
                    "unbounded z columns only appear with exact +1.0 coefficient"
                );
                if let Some((_, rows)) = self.unbounded_rows.iter_mut().find(|(c, _)| *c == col) {
                    rows.push(r_idx);
                }
            }
        }
        self.row_lo.push(lo);
        self.row_hi.push(hi);
        self.row_entries.push(entries);
    }

    /// Compute a mathematically certified lower bound on `min c^T x` over every feasible
    /// primal `x` (including every feasible unaggregated LP or MILP solution) from HiGHS's
    /// row dual vector `dual_rows`, using directed IEEE-754 rounding.
    fn certify_dual_lower_bound(&self, dual_rows: &[f64]) -> f64 {
        let m = self.row_lo.len();
        let n = self.col_cost.len();
        if dual_rows.len() != m {
            return 0.0;
        }

        // Step 1: sanitize dual signs against row bound directions so every term y_i * (Ax)_i
        // has a finite lower bound.
        let mut y = Vec::with_capacity(m);
        for i in 0..m {
            let mut yi = dual_rows[i];
            if !yi.is_finite()
                || (yi > 0.0 && self.row_lo[i] == f64::NEG_INFINITY)
                || (yi < 0.0 && self.row_hi[i] == f64::INFINITY)
            {
                yi = 0.0;
            }
            y.push(yi);
        }

        // Step 2: guarantee dual feasibility (c_j - (A^T y)_j >= 0) for every unbounded column
        // (z_k, z_h). Each unbounded column appears only with +1.0 in >= rows (y_i >= 0) and
        // no row contains two unbounded columns, so scaling its incident rows down guarantees
        // exact dual feasibility in upward-rounded arithmetic.
        for (col, rows) in &self.unbounded_rows {
            let cj = self.col_cost[*col];
            loop {
                let mut s_up = 0.0;
                for &ri in rows {
                    if y[ri] < 0.0 {
                        y[ri] = 0.0;
                    }
                    s_up = add_up(s_up, y[ri]);
                }
                if s_up <= cj {
                    break;
                }
                let mut alpha = div_down(cj, s_up);
                if alpha >= 1.0 {
                    alpha = 1.0_f64.next_down();
                }
                if alpha <= 0.0 {
                    for &ri in rows {
                        y[ri] = 0.0;
                    }
                    break;
                }
                for &ri in rows {
                    y[ri] = mul_down(y[ri], alpha);
                }
            }
        }

        // Step 3: accumulate downward-rounded row RHS contribution sum_i y_i * rhs_i.
        let mut lb = 0.0_f64;
        for i in 0..m {
            let yi = y[i];
            if yi > 0.0 {
                lb = add_down(lb, mul_down(yi, self.row_lo[i]));
            } else if yi < 0.0 {
                lb = add_down(lb, mul_down(yi, self.row_hi[i]));
            }
        }

        // Step 4: compute rigorous upper bound on (A^T y)_j for every column j, then add
        // min_{0 <= x_j <= u_j} (c_j - (A^T y)_j) * x_j rounded downward.
        let mut aty_up = vec![0.0_f64; n];
        for (i, entries) in self.row_entries.iter().enumerate() {
            let yi = y[i];
            if yi == 0.0 {
                continue;
            }
            if yi > 0.0 {
                for &(j, _, a_hi) in entries {
                    aty_up[j] = add_up(aty_up[j], mul_up(a_hi, yi));
                }
            } else {
                for &(j, a_lo, _) in entries {
                    aty_up[j] = add_up(aty_up[j], mul_up(a_lo, yi));
                }
            }
        }
        for j in 0..n {
            let r_lo = sub_down(self.col_cost[j], aty_up[j]);
            if r_lo < 0.0 {
                let ub = self.col_ub[j];
                if !ub.is_finite() {
                    return 0.0;
                }
                if ub > 0.0 {
                    lb = add_down(lb, mul_down(r_lo, ub));
                }
            }
        }

        if lb.is_finite() && lb > 0.0 { lb } else { 0.0 }
    }
}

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

/// Canonical key for a pipeline stage's aggregated LP (per-type counts + boundary roles).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct StageLpKey {
    counts: Vec<usize>,
    has_emb: bool,
    has_head: bool,
}

/// Precomputed placement context for one `(plan_split, padded_state, mode)`, reused across
/// capacity bounds, LP relaxation, MILP placement, and `rebalance` rounds.
pub(crate) struct PlacementContext<'c, 'a> {
    cm: &'c CostModel<'a>,
    plan: Plan,
    mode: Mode,
    tiers: Vec<String>,
    tier_path: Vec<usize>,
    tier_limits: Vec<f64>,
    tier_read_cost: Vec<[f64; 3]>,
    tier_hi: Vec<[f64; 3]>,
    weight_hi: Vec<f64>,
    path_lat_us: Vec<f64>,
    node_k_us: Vec<f64>,
    node_tiers: Vec<Vec<usize>>,
    type_terms: Vec<LayerTerms>,
    head_bytes: f64,
    emb_bytes: f64,
    head_comp: f64,
    max_tokens: f64,
    tied_shared: bool,
    first_slow_path: Option<usize>,
    /// Speculative decoding: draft length and the drafter's per-pass terms, and whether it
    /// has its own head (`CostModel::drafter_terms`). Placed as one unit on the last stage.
    spec_k: f64,
    drafter: Option<(LayerTerms, bool)>,
}

impl<'c, 'a> PlacementContext<'c, 'a> {
    pub(crate) fn new(
        cm: &'c CostModel<'a>,
        plan: &Plan,
        padded_state: &State,
        mode: Mode,
    ) -> Result<Self, CostError> {
        let mv = &cm.mv;
        let nt = mv.num_tiers();
        let np = mv.num_paths();
        let engine = mode == Mode::Engine;
        let no_host_kv = engine && !mv.m.capabilities.decode_from_host;
        let weights_bound = mv.weights_bound();

        let tiers: Vec<String> = mv.tier_order().map(str::to_owned).collect();
        let tier_path: Vec<usize> = (0..nt).map(|t| mv.tier_path_idx(t)).collect();
        let tier_limits = cm.tier_limits_slice().to_vec();

        let mut tier_read_cost = Vec::with_capacity(nt);
        let mut tier_hi = Vec::with_capacity(nt);
        let mut weight_hi = Vec::with_capacity(nt);
        for t in 0..nt {
            let tr = &mv.m.device.tiers[t];
            let inv_bw = 1.0 / mv.tier_bw_idx(t);
            let w_rc = if weights_bound && t == 0 { 0.0 } else { inv_bw };
            tier_read_cost.push([w_rc, w_rc, inv_bw]);

            let w_ok = if tr.uses.contains(&Use::Weights) {
                1.0
            } else {
                0.0
            };
            let kv_ok = if !tr.uses.contains(&Use::Kv)
                || (no_host_kv
                    && matches!(
                        tr.kind,
                        TierKind::Host | TierKind::Nvme | TierKind::RemoteStore
                    )) {
                0.0
            } else {
                1.0
            };
            tier_hi.push([w_ok, w_ok, kv_ok]);
            weight_hi.push(w_ok);
        }

        let path_lat_us: Vec<f64> = (0..np).map(|p| mv.path_latency_idx(p) * US).collect();
        let node_k_us: Vec<f64> =
            mv.m.shared_nodes
                .iter()
                .map(|node| mv.node_sharers(node, plan.devices()) / node.bytes_per_s.get() * US)
                .collect();
        let node_tiers: Vec<Vec<usize>> =
            mv.m.shared_nodes
                .iter()
                .enumerate()
                .map(|(ni, _)| {
                    (0..nt)
                        .filter(|&t| mv.path_via_idx(tier_path[t]).contains(&ni))
                        .collect()
                })
                .collect();

        let load = StepLoad::new(padded_state, plan);
        let mut type_terms = Vec::with_capacity(cm.unique_layers().len());
        for &u in cm.unique_layers() {
            type_terms.push(cm.layer_terms_with_load(
                &cm.model.layers[u],
                plan,
                padded_state,
                &load,
            )?);
        }
        let (head_bytes, head_comp, max_tokens) = cm.head_terms_with_load(plan, &load);
        let emb_bytes = cm.embedding_bytes(plan);
        let tied_shared = cm.tied_shared(plan);
        let first_path = tier_path[0];
        let first_slow_path = (0..np).find(|&p| p != first_path);
        let drafter = cm.drafter_terms(plan, padded_state)?;

        Ok(Self {
            cm,
            plan: plan.clone(),
            mode,
            tiers,
            tier_path,
            tier_limits,
            tier_read_cost,
            tier_hi,
            weight_hi,
            path_lat_us,
            node_k_us,
            node_tiers,
            type_terms,
            head_bytes,
            emb_bytes,
            head_comp,
            max_tokens,
            tied_shared,
            first_slow_path,
            spec_k: f64::from(padded_state.spec_k),
            drafter,
        })
    }

    /// Fast necessary condition for stage capacity feasibility. Returns `false` only when no
    /// fractional placement can satisfy the stage's capacity rows (using the looser
    /// `PRECHECK_CAP_RHS` margin).
    fn stage_feasible_precheck(&self, types: &[usize], has_emb: bool, has_head: bool) -> bool {
        let mut w_bytes = 0.0;
        let mut kv_bytes = 0.0;
        for &tid in types {
            let lt = &self.type_terms[tid];
            w_bytes += lt.stored[0] + lt.stored[1];
            kv_bytes += lt.stored[2];
        }
        if has_head {
            w_bytes += self.head_bytes;
        }
        if has_emb && !self.tied_shared {
            w_bytes += self.emb_bytes;
        }
        let mut cap_w = 0.0;
        let mut cap_kv = 0.0;
        let mut cap_any = 0.0;
        for (t, &lim) in self.tier_limits.iter().enumerate() {
            let allow_w = self.tier_hi[t][0] > 0.0;
            let allow_kv = self.tier_hi[t][2] > 0.0;
            if allow_w {
                cap_w += lim;
            }
            if allow_kv {
                cap_kv += lim;
            }
            if allow_w || allow_kv {
                cap_any += lim;
            }
        }
        !(w_bytes > cap_w * PRECHECK_CAP_RHS
            || kv_bytes > cap_kv * PRECHECK_CAP_RHS
            || (w_bytes + kv_bytes) > cap_any * PRECHECK_CAP_RHS)
    }

    /// Analytical lower bound on the total stage compute+read time (seconds, plus `t_const`),
    /// proven `<= placement_relaxation` using directed downward rounding. Returns `None` if
    /// capacity pre-check proves infeasibility.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn capacity_lower_bound(&self, sizes: &[u32]) -> Option<f64> {
        let mv = &self.cm.mv;
        let np = mv.num_paths();
        let all_bw_up =
            mv.m.device
                .paths
                .iter()
                .fold(0.0_f64, |acc, p| add_up(acc, p.read_bytes_per_s.get()));
        let weights_bound = mv.weights_bound();
        let last = sizes.len() - 1;
        let layer_types = self.cm.layer_types();

        // Precompute per-path max effective tier bandwidth (capped by shared nodes on that path).
        let mut path_bw = Vec::with_capacity(np);
        for p in 0..np {
            let mut bw = 0.0_f64;
            for (t, &tp) in self.tier_path.iter().enumerate() {
                if tp == p {
                    bw = bw.max(mv.tier_bw_idx(t));
                }
            }
            for &ni in mv.path_via_idx(p) {
                let node = &mv.m.shared_nodes[ni];
                let nbw =
                    (node.bytes_per_s.get() / mv.node_sharers(node, self.plan.devices())).next_up();
                bw = bw.min(nbw);
            }
            path_bw.push(bw);
        }

        let mut bw_levels: Vec<f64> = path_bw.iter().copied().filter(|&b| b > 0.0).collect();
        bw_levels.sort_by(|a, b| b.total_cmp(a));
        bw_levels.dedup();

        let type_roof: Vec<f64> = self
            .type_terms
            .iter()
            .map(|lt| {
                let read = if weights_bound {
                    lt.read[2]
                } else {
                    add_down(lt.read[2], add_down(lt.read[0], lt.read[1]))
                };
                lt.t_comp.max(div_down(read, all_bw_up))
            })
            .collect();
        let head_roof = {
            let hr = if weights_bound {
                0.0
            } else {
                div_down(self.head_bytes, all_bw_up)
            };
            self.head_comp.max(hr)
        };

        let mut total_s = 0.0;
        let mut start = 0usize;
        let mut items: Vec<(f64, f64)> = Vec::new();
        for (s, &n) in sizes.iter().enumerate() {
            let slice = &layer_types[start..start + n as usize];
            start += n as usize;
            let has_emb = s == 0;
            let has_head = s == last;
            if !self.stage_feasible_precheck(slice, has_emb, has_head) {
                return None;
            }
            let mut stage_roof = if has_head { head_roof } else { 0.0 };
            let mut stage_const = 0.0;
            let mut w_stored = 0.0;
            let mut kv_stored = 0.0;
            for &tid in slice {
                stage_roof = add_down(stage_roof, type_roof[tid]);
                let lt = &self.type_terms[tid];
                stage_const = add_down(stage_const, lt.t_const);
                w_stored = add_down(w_stored, add_down(lt.stored[0], lt.stored[1]));
                kv_stored = add_down(kv_stored, lt.stored[2]);
            }
            if has_head {
                w_stored = add_down(w_stored, self.head_bytes);
            }
            if has_emb && !self.tied_shared {
                w_stored = add_down(w_stored, self.emb_bytes);
            }

            let mut stage_lb = stage_roof;
            if bw_levels.len() > 1 {
                items.clear();
                for &tid in slice {
                    let lt = &self.type_terms[tid];
                    for c in 0..3 {
                        if lt.stored[c] > 0.0 {
                            items.push((div_down(lt.read[c], lt.stored[c]), lt.stored[c]));
                        }
                    }
                }
                if has_head && self.head_bytes > 0.0 {
                    items.push((1.0, self.head_bytes));
                }
                if has_emb && !self.tied_shared && self.emb_bytes > 0.0 {
                    items.push((0.0, self.emb_bytes));
                }
                items.sort_by(|a, b| a.0.total_cmp(&b.0));

                for &thr in &bw_levels {
                    let mut fast_cap = 0.0;
                    let mut slow_bw_sum = 0.0;
                    for &bw in &path_bw {
                        if bw < thr {
                            slow_bw_sum = add_up(slow_bw_sum, bw);
                        }
                    }
                    if slow_bw_sum <= 0.0 {
                        continue;
                    }
                    for (t, &lim) in self.tier_limits.iter().enumerate() {
                        if path_bw[self.tier_path[t]] >= thr
                            && (self.tier_hi[t][0] > 0.0 || self.tier_hi[t][2] > 0.0)
                        {
                            fast_cap = add_up(fast_cap, mul_up(lim, PRECHECK_CAP_RHS));
                        }
                    }
                    let excess = sub_down(add_down(w_stored, kv_stored), fast_cap);
                    if excess <= 0.0 {
                        continue;
                    }
                    let mut rem = excess;
                    let mut forced_read = 0.0;
                    for &(ratio, bytes) in &items {
                        let take = rem.min(bytes);
                        forced_read = add_down(forced_read, mul_down(take, ratio));
                        rem = sub_down(rem, take);
                        if rem <= 0.0 {
                            break;
                        }
                    }
                    stage_lb = stage_lb.max(div_down(forced_read, slow_bw_sum));
                }
            }
            total_s = add_down(total_s, add_down(stage_lb, stage_const));
        }
        Some(total_s)
    }

    /// Solve the continuous LP relaxation of one stage by aggregating identical layer types,
    /// returning a Neumaier-Shcherbina (2004) certified dual lower bound in directed-downward
    /// IEEE-754 arithmetic (`<=` exact continuous LP optimum and `<=` any feasible unaggregated
    /// LP or MILP solution).
    #[allow(
        clippy::cast_precision_loss,
        clippy::needless_range_loop,
        clippy::too_many_lines
    )]
    fn solve_stage_lp(&self, key: &StageLpKey) -> Result<Option<f64>, CostError> {
        let mv = &self.cm.mv;
        let nt = self.tiers.len();
        let np = mv.num_paths();
        let mut pb = RowProblem::default();

        let active: Vec<(usize, f64)> = key
            .counts
            .iter()
            .enumerate()
            .filter_map(|(tid, &cnt)| (cnt > 0).then_some((tid, cnt as f64)))
            .collect();
        let nk = active.len();
        let est_cols = nk * (3 * nt + 1 + np) + 2 * nt + 1;
        let est_rows = nk * (4 + np + 3 * nt + self.node_k_us.len()) + nt + 4;
        let mut rec = LpRecord::new(est_cols, est_rows);

        let mut x = Vec::with_capacity(nk * 3 * nt);
        let mut x_idx = Vec::with_capacity(nk * 3 * nt);
        for _ in 0..nk {
            for c in 0..3 {
                for t in 0..nt {
                    let hi = self.tier_hi[t][c];
                    x.push(pb.add_column(0.0, 0.0..=hi));
                    x_idx.push(rec.add_col(0.0, hi));
                }
            }
        }
        let mut z = Vec::with_capacity(nk);
        let mut z_idx = Vec::with_capacity(nk);
        for &(_, cnt) in &active {
            z.push(pb.add_column(cnt, 0.0..));
            z_idx.push(rec.add_col(cnt, f64::INFINITY));
        }
        let mut u = Vec::with_capacity(nk * np);
        let mut u_idx = Vec::with_capacity(nk * np);
        for _ in 0..nk * np {
            u.push(pb.add_column(0.0, 0.0..=1.0));
            u_idx.push(rec.add_col(0.0, 1.0));
        }
        let mut xh = Vec::with_capacity(if key.has_head { nt } else { 0 });
        let mut xh_idx = Vec::with_capacity(if key.has_head { nt } else { 0 });
        if key.has_head {
            for t in 0..nt {
                let hi = self.weight_hi[t];
                xh.push(pb.add_column(0.0, 0.0..=hi));
                xh_idx.push(rec.add_col(0.0, hi));
            }
        }
        let zh = key.has_head.then(|| {
            let col = pb.add_column(1.0, 0.0..);
            let idx = rec.add_col(1.0, f64::INFINITY);
            (col, idx)
        });
        let mut xe = Vec::with_capacity(if key.has_emb { nt } else { 0 });
        let mut xe_idx = Vec::with_capacity(if key.has_emb { nt } else { 0 });
        if key.has_emb {
            for t in 0..nt {
                let hi = self.weight_hi[t];
                xe.push(pb.add_column(0.0, 0.0..=hi));
                xe_idx.push(rec.add_col(0.0, hi));
            }
        }
        let xi = |k: usize, c: usize, t: usize| x[(k * 3 + c) * nt + t];
        let xri = |k: usize, c: usize, t: usize| x_idx[(k * 3 + c) * nt + t];

        let mut row = Vec::with_capacity(3 * nt + 2);
        for (k, &(tid, _)) in active.iter().enumerate() {
            let lt = &self.type_terms[tid];
            for c in 0..3 {
                row.clear();
                let mut rec_row = Vec::with_capacity(nt);
                for t in 0..nt {
                    row.push((xi(k, c, t), 1.0));
                    rec_row.push((xri(k, c, t), 1.0, 1.0));
                }
                pb.add_row(1.0..=1.0, &row);
                rec.add_row(1.0, 1.0, rec_row);
            }
            let comp_rhs = lt.t_comp * US;
            pb.add_row(comp_rhs.., [(z[k], 1.0)]);
            rec.add_row(comp_rhs, f64::INFINITY, vec![(z_idx[k], 1.0, 1.0)]);
            for pi in 0..np {
                let lat = self.path_lat_us[pi];
                row.clear();
                row.push((z[k], 1.0));
                row.push((u[k * np + pi], -lat));
                let mut rec_row = Vec::with_capacity(3 * nt + 2);
                rec_row.push((z_idx[k], 1.0, 1.0));
                rec_row.push((u_idx[k * np + pi], -lat, -lat));
                for t in 0..nt {
                    if self.tier_path[t] != pi {
                        continue;
                    }
                    for c in 0..3 {
                        let coef = lt.read[c] * self.tier_read_cost[t][c] * US;
                        if coef != 0.0 {
                            row.push((xi(k, c, t), -coef));
                            rec_row.push((xri(k, c, t), -coef, -coef));
                            pb.add_row(0.0.., [(u[k * np + pi], 1.0), (xi(k, c, t), -1.0)]);
                            rec.add_row(
                                0.0,
                                f64::INFINITY,
                                vec![(u_idx[k * np + pi], 1.0, 1.0), (xri(k, c, t), -1.0, -1.0)],
                            );
                        }
                    }
                }
                pb.add_row(0.0.., &row);
                rec.add_row(0.0, f64::INFINITY, rec_row);
            }
            for (ni, &k_us) in self.node_k_us.iter().enumerate() {
                if self.node_tiers[ni].is_empty() {
                    continue;
                }
                row.clear();
                row.push((z[k], 1.0));
                let mut rec_row = Vec::with_capacity(3 * self.node_tiers[ni].len() + 1);
                rec_row.push((z_idx[k], 1.0, 1.0));
                for &t in &self.node_tiers[ni] {
                    for c in 0..3 {
                        let coef = -lt.read[c] * k_us;
                        row.push((xi(k, c, t), coef));
                        rec_row.push((xri(k, c, t), coef, coef));
                    }
                }
                pb.add_row(0.0.., &row);
                rec.add_row(0.0, f64::INFINITY, rec_row);
            }
        }
        if key.has_head {
            let (zh_col, zh_ridx) = zh.expect("has_head");
            row.clear();
            let mut rec_row = Vec::with_capacity(nt);
            for (t, &c) in xh.iter().enumerate() {
                row.push((c, 1.0));
                rec_row.push((xh_idx[t], 1.0, 1.0));
            }
            pb.add_row(1.0..=1.0, &row);
            rec.add_row(1.0, 1.0, rec_row);
            let head_comp_rhs = self.head_comp * US;
            pb.add_row(head_comp_rhs.., [(zh_col, 1.0)]);
            rec.add_row(head_comp_rhs, f64::INFINITY, vec![(zh_ridx, 1.0, 1.0)]);
            row.clear();
            row.push((zh_col, 1.0));
            let mut rec_row = Vec::with_capacity(nt + 1);
            rec_row.push((zh_ridx, 1.0, 1.0));
            for (t, &c) in xh.iter().enumerate() {
                let coef = -self.head_bytes * self.tier_read_cost[t][0] * US;
                row.push((c, coef));
                rec_row.push((xh_idx[t], coef, coef));
            }
            pb.add_row(0.0.., &row);
            rec.add_row(0.0, f64::INFINITY, rec_row);
        }
        if key.has_emb {
            row.clear();
            let mut rec_row = Vec::with_capacity(nt);
            for (t, &c) in xe.iter().enumerate() {
                row.push((c, 1.0));
                rec_row.push((xe_idx[t], 1.0, 1.0));
            }
            pb.add_row(1.0..=1.0, &row);
            rec.add_row(1.0, 1.0, rec_row);
        }
        for t in 0..nt {
            let limit = self.tier_limits[t];
            row.clear();
            let mut rec_row = Vec::with_capacity(nk * 3 + 2);
            for (k, &(tid, cnt)) in active.iter().enumerate() {
                let lt = &self.type_terms[tid];
                for c in 0..3 {
                    // Match `build_full_milp`'s per-layer coefficient `stored / limit`, and
                    // enclose `cnt * (stored / limit)` in `[a_lo, a_hi]` for exact dual certification.
                    let per_layer = lt.stored[c] / limit;
                    let v = cnt * per_layer;
                    if v != 0.0 {
                        row.push((xi(k, c, t), v));
                        rec_row.push((
                            xri(k, c, t),
                            mul_down(cnt, per_layer),
                            mul_up(cnt, per_layer),
                        ));
                    }
                }
            }
            if key.has_head {
                let h_coef = self.head_bytes / limit;
                row.push((xh[t], h_coef));
                rec_row.push((xh_idx[t], h_coef, h_coef));
            }
            if key.has_emb && !self.tied_shared {
                let e_coef = self.emb_bytes / limit;
                row.push((xe[t], e_coef));
                rec_row.push((xe_idx[t], e_coef, e_coef));
            }
            pb.add_row(..=CAP_RHS, &row);
            rec.add_row(f64::NEG_INFINITY, CAP_RHS, rec_row);
        }
        let Some((dual_rows, raw_obj)) = solve_lp_with_duals(pb)? else {
            return Ok(None);
        };
        let certified = rec.certify_dual_lower_bound(&dual_rows);
        // Never exceed either the certified dual bound or HiGHS's primal objective.
        Ok(Some(certified.min(raw_obj.max(0.0))))
    }

    /// Stage-decomposed continuous LP relaxation for `sizes`, returning per-stage lower-bound
    /// times (seconds, including each stage's `t_const`), rounded strictly downward.
    pub(crate) fn relaxation_stage_times(
        &self,
        sizes: &[u32],
    ) -> Result<Option<Vec<f64>>, CostError> {
        let layer_types = self.cm.layer_types();
        let n_types = self.type_terms.len();
        let last = sizes.len() - 1;
        let mut cache: HashMap<StageLpKey, Option<f64>> = HashMap::new();
        let mut stage_times = Vec::with_capacity(sizes.len());
        let mut start = 0usize;
        for (s, &n) in sizes.iter().enumerate() {
            let slice = &layer_types[start..start + n as usize];
            start += n as usize;
            let has_emb = s == 0;
            let has_head = s == last;
            if !self.stage_feasible_precheck(slice, has_emb, has_head) {
                return Ok(None);
            }
            let mut counts = vec![0usize; n_types];
            let mut stage_const = 0.0;
            for &tid in slice {
                counts[tid] += 1;
                stage_const = add_down(stage_const, self.type_terms[tid].t_const);
            }
            let key = StageLpKey {
                counts,
                has_emb,
                has_head,
            };
            let stage_obj = if let Some(&cached) = cache.get(&key) {
                cached
            } else {
                let res = self.solve_stage_lp(&key)?;
                cache.insert(key, res);
                res
            };
            let Some(obj) = stage_obj else {
                return Ok(None);
            };
            stage_times.push(add_down(div_down(obj, US), stage_const));
        }
        Ok(Some(stage_times))
    }

    /// Stage-decomposed continuous LP relaxation for `sizes` (summed across all stages, rounded
    /// strictly downward).
    pub(crate) fn relaxation_for_stages(&self, sizes: &[u32]) -> Result<Option<f64>, CostError> {
        Ok(self
            .relaxation_stage_times(sizes)?
            .map(|times| times.into_iter().fold(0.0, add_down)))
    }

    /// Build the exact full-model MILP (`RowProblem`) identical in layout and coefficients to
    /// the reference formulation so HiGHS produces identical solutions on degenerate optima.
    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        clippy::cast_precision_loss
    )]
    fn build_full_milp(&self, sizes: &[u32]) -> RowProblem {
        let mv = &self.cm.mv;
        let layer_types = self.cm.layer_types();
        let (nl, nt, np) = (layer_types.len(), self.tiers.len(), mv.num_paths());
        let engine = self.mode == Mode::Engine;
        let mut pb = RowProblem::default();

        let mut x = Vec::with_capacity(nl * 3 * nt);
        for _ in 0..nl {
            for c in 0..3 {
                let int = engine && c < 2;
                for t in 0..nt {
                    x.push(pb.add_column_with_integrality(0.0, 0.0..=self.tier_hi[t][c], int));
                }
            }
        }
        let z: Vec<_> = (0..nl).map(|_| pb.add_column(1.0, 0.0..)).collect();
        let u: Vec<_> = (0..nl * np)
            .map(|_| pb.add_column_with_integrality(0.0, 0.0..=1.0, true))
            .collect();
        let xh: Vec<_> = (0..nt)
            .map(|t| pb.add_column_with_integrality(0.0, 0.0..=self.weight_hi[t], engine))
            .collect();
        let zh = pb.add_column(1.0, 0.0..);
        let xe: Vec<_> = (0..nt)
            .map(|t| pb.add_column_with_integrality(0.0, 0.0..=self.weight_hi[t], engine))
            .collect();
        // The drafter (speculative decoding): one unit holding its weights and KV, so a tier
        // must take both.
        let xd: Vec<_> = if self.drafter.is_some() {
            (0..nt)
                .map(|t| {
                    let hi = self.weight_hi[t].min(self.tier_hi[t][2]);
                    pb.add_column_with_integrality(0.0, 0.0..=hi, engine)
                })
                .collect()
        } else {
            Vec::new()
        };
        let zd = self.drafter.as_ref().map(|_| pb.add_column(1.0, 0.0..));
        let xi = |l: usize, c: usize, t: usize| x[(l * 3 + c) * nt + t];

        let mut row = Vec::with_capacity(3 * nt + 2);
        for (l, &tid) in layer_types.iter().enumerate() {
            let lt = &self.type_terms[tid];
            for c in 0..3 {
                row.clear();
                for t in 0..nt {
                    row.push((xi(l, c, t), 1.0));
                }
                pb.add_row(1.0..=1.0, &row);
            }
            pb.add_row(lt.t_comp * US.., [(z[l], 1.0)]);
            for pi in 0..np {
                let lat = self.path_lat_us[pi];
                row.clear();
                row.push((z[l], 1.0));
                row.push((u[l * np + pi], -lat));
                for t in 0..nt {
                    if self.tier_path[t] != pi {
                        continue;
                    }
                    for c in 0..3 {
                        let coef = lt.read[c] * self.tier_read_cost[t][c] * US;
                        if coef != 0.0 {
                            row.push((xi(l, c, t), -coef));
                            pb.add_row(0.0.., [(u[l * np + pi], 1.0), (xi(l, c, t), -1.0)]);
                        }
                    }
                }
                pb.add_row(0.0.., &row);
            }
            for (ni, &k_us) in self.node_k_us.iter().enumerate() {
                if self.node_tiers[ni].is_empty() {
                    continue;
                }
                row.clear();
                row.push((z[l], 1.0));
                for &t in &self.node_tiers[ni] {
                    for c in 0..3 {
                        row.push((xi(l, c, t), -lt.read[c] * k_us));
                    }
                }
                pb.add_row(0.0.., &row);
            }
        }

        // Symmetry breaking between identical layers of one stage.
        let n_types = self.type_terms.len();
        let mut prev: Vec<Option<usize>> = vec![None; n_types];
        let mut start = 0usize;
        for &n in sizes {
            prev.fill(None);
            let end = start + n as usize;
            for (l, &tid) in layer_types.iter().enumerate().take(end).skip(start) {
                if let Some(m) = prev[tid] {
                    if engine {
                        row.clear();
                        for t in 1..nt {
                            let w = t as f64;
                            row.push((xi(l, 0, t), w * nt as f64));
                            row.push((xi(l, 1, t), w));
                            row.push((xi(m, 0, t), -w * nt as f64));
                            row.push((xi(m, 1, t), -w));
                        }
                        pb.add_row(0.0.., &row);
                    } else if let Some(p0) = self.first_slow_path {
                        pb.add_row(0.0.., [(u[m * np + p0], 1.0), (u[l * np + p0], -1.0)]);
                    }
                }
                prev[tid] = Some(l);
            }
            start = end;
        }

        // LM head and embedding rows.
        row.clear();
        for &c in &xh {
            row.push((c, 1.0));
        }
        pb.add_row(1.0..=1.0, &row);
        row.clear();
        for &c in &xe {
            row.push((c, 1.0));
        }
        pb.add_row(1.0..=1.0, &row);
        pb.add_row(self.head_comp * US.., [(zh, 1.0)]);
        row.clear();
        row.push((zh, 1.0));
        for (t, &c) in xh.iter().enumerate() {
            row.push((c, -self.head_bytes * self.tier_read_cost[t][0] * US));
        }
        pb.add_row(0.0.., &row);

        // Drafter rows: `k` sequential passes, each at least its compute and at least its reads
        // over each path and shared node. Summing the layers before taking the maximum makes
        // this a lower bound on the evaluated draft time (`step` costs each layer exactly).
        if let (Some((dt, own_head)), Some(zd)) = (&self.drafter, zd) {
            let k = self.spec_k;
            row.clear();
            for &c in &xd {
                row.push((c, 1.0));
            }
            pb.add_row(1.0..=1.0, &row);
            let head_comp = if *own_head { 0.0 } else { self.head_comp };
            pb.add_row(k * (dt.t_comp + head_comp) * US.., [(zd, 1.0)]);
            for pi in 0..np {
                row.clear();
                row.push((zd, 1.0));
                for t in 0..nt {
                    if self.tier_path[t] != pi {
                        continue;
                    }
                    let per: f64 = (0..3).map(|c| dt.read[c] * self.tier_read_cost[t][c]).sum();
                    row.push((xd[t], -k * per * US));
                    if !own_head {
                        row.push((xh[t], -k * self.head_bytes * self.tier_read_cost[t][0] * US));
                    }
                }
                pb.add_row(0.0.., &row);
            }
            for (ni, &k_us) in self.node_k_us.iter().enumerate() {
                if self.node_tiers[ni].is_empty() {
                    continue;
                }
                row.clear();
                row.push((zd, 1.0));
                for &t in &self.node_tiers[ni] {
                    row.push((xd[t], -k * dt.read.iter().sum::<f64>() * k_us));
                }
                pb.add_row(0.0.., &row);
            }
        }

        // Capacity per stage and tier.
        let last = sizes.len() - 1;
        let mut stage_start = 0usize;
        for (s, &n) in sizes.iter().enumerate() {
            let stage_end = stage_start + n as usize;
            for t in 0..nt {
                let limit = self.tier_limits[t];
                row.clear();
                for (l, &tid) in layer_types
                    .iter()
                    .enumerate()
                    .take(stage_end)
                    .skip(stage_start)
                {
                    let lt = &self.type_terms[tid];
                    for c in 0..3 {
                        row.push((xi(l, c, t), lt.stored[c] / limit));
                    }
                }
                if s == last {
                    row.push((xh[t], self.head_bytes / limit));
                }
                if s == 0 && !self.tied_shared {
                    row.push((xe[t], self.emb_bytes / limit));
                }
                if s == last
                    && let Some((dt, _)) = &self.drafter
                {
                    row.push((xd[t], dt.stored.iter().sum::<f64>() / limit));
                }
                pb.add_row(..=CAP_RHS, &row);
            }
            stage_start = stage_end;
        }
        pb
    }

    fn constant(&self) -> Result<f64, CostError> {
        let mut c: f64 = self
            .cm
            .layer_types()
            .iter()
            .map(|&tid| self.type_terms[tid].t_const)
            .sum();
        if self.plan.pp > 1 {
            let (alpha, beta) = self.cm.mv.level_for(2 * self.plan.tp * self.plan.dp)?;
            #[allow(clippy::cast_precision_loss)]
            let h = self.cm.model.hidden as f64;
            c += f64::from(self.plan.pp)
                * (alpha + self.max_tokens * h * self.plan.act_format.bits() / 8.0 / beta);
            // Each extra stage's engine step overhead (decision 0013): placement-independent.
            c += f64::from(self.plan.pp - 1)
                * self.cm.stage_overhead(&self.plan, self.mode == Mode::Hal);
        }
        if let Some((dt, _)) = &self.drafter {
            c += self.spec_k * dt.t_const;
        }
        Ok(c)
    }

    /// Place `plan_override` (same split as `self.plan`, possibly different `stage_layers`)
    /// evaluating the resulting plan on `eval_state`.
    pub(crate) fn place_for_stages(
        &self,
        plan_override: &Plan,
        eval_state: &State,
    ) -> Result<Option<Placed>, CostError> {
        let nl = self.cm.model.layers.len();
        let nt = self.tiers.len();
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan_override.stages(nl as u32)?;
        let layer_types = self.cm.layer_types();
        let last = sizes.len() - 1;

        let mut start = 0usize;
        for (s, &n) in sizes.iter().enumerate() {
            let slice = &layer_types[start..start + n as usize];
            start += n as usize;
            if !self.stage_feasible_precheck(slice, s == 0, s == last) {
                return Ok(None);
            }
        }

        let pb = self.build_full_milp(&sizes);
        let Some((xs, fun)) = solve_problem(pb, true)? else {
            return Ok(None);
        };
        let frac = |vals: &[f64]| -> Fractions {
            let v: Vec<f64> = vals
                .iter()
                .map(|x| if *x < 1e-6 { 0.0 } else { *x })
                .collect();
            let s: f64 = v.iter().sum();
            self.tiers
                .iter()
                .zip(&v)
                .filter(|(_, x)| **x > 0.0)
                .map(|(t, x)| (t.clone(), x / s))
                .collect()
        };
        let mut layer_placement = BTreeMap::new();
        for (l, layer) in self.cm.model.layers.iter().enumerate() {
            let get = |c: usize| frac(&xs[(l * 3 + c) * nt..(l * 3 + c + 1) * nt]);
            let (w, e, kv) = (get(0), get(1), get(2));
            let mut classes: BTreeMap<String, Fractions> = BTreeMap::new();
            for t in &layer.tensors {
                if t.shard != Shard::Expert {
                    classes.insert(super::step::class_name(t.class).to_owned(), w.clone());
                }
            }
            classes.insert("expert".into(), e);
            classes.insert("kv".into(), kv);
            layer_placement.insert(layer.index.to_string(), classes);
        }
        let base = nl * 3 * nt + nl + nl * self.cm.mv.num_paths();
        let mut placement = plan_override.placement.clone();
        placement.insert("lm_head".into(), frac(&xs[base..base + nt]));
        placement.insert(
            "embedding".into(),
            frac(&xs[(base + nt + 1)..=(base + 2 * nt)]),
        );
        if self.drafter.is_some() {
            let d0 = base + 2 * nt + 1;
            placement.insert("draft".into(), frac(&xs[d0..d0 + nt]));
        }
        let placed = Plan {
            layer_placement,
            placement,
            default_placement: Some([(self.tiers[0].clone(), 1.0)].into_iter().collect()),
            expert_tiers: None,
            ..plan_override.clone()
        };
        let step = self.cm.step(&placed, eval_state, self.mode == Mode::Hal)?;
        let objective_s = fun / US + self.constant()?;
        Ok(Some(Placed {
            plan: placed,
            step,
            objective_s,
        }))
    }
}

fn solve_lp_with_duals(pb: RowProblem) -> Result<Option<(Vec<f64>, f64)>, CostError> {
    let mut model = pb.optimise(Sense::Minimise);
    model.make_quiet();
    let solved = model.solve();
    match solved.status() {
        HighsModelStatus::Optimal => Ok(Some((
            solved.get_solution().dual_rows().to_vec(),
            solved.objective_value(),
        ))),
        HighsModelStatus::Infeasible => Ok(None),
        other => Err(CostError::Plan(format!(
            "placement solver failed: {other:?}"
        ))),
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
        let ctx = PlacementContext::new(self, plan, &padded, mode)?;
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
        let ctx = PlacementContext::new(self, plan, &padded, mode)?;
        ctx.place_for_stages(plan, state)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::cost::Calib;
    use crate::cost::inventory::Inventory;
    use crate::machine::{Machine, NumFormat};
    use crate::model::ModelSpec;

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf()
    }

    /// Reference unaggregated continuous LP relaxation (mirrors `main`'s formulation).
    #[allow(clippy::too_many_lines, clippy::needless_range_loop)]
    fn unaggregated_lp_relaxation(
        cm: &CostModel<'_>,
        plan: &Plan,
        state: &State,
        mode: Mode,
    ) -> Option<f64> {
        let padded = cm.padded(state).expect("padded state");
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(cm.model.layers.len() as u32).expect("stages");
        let ctx = PlacementContext::new(cm, plan, &padded, mode).expect("ctx");
        let layer_types = cm.layer_types();
        let (nl, nt, np) = (layer_types.len(), ctx.tiers.len(), cm.mv.num_paths());
        let mut pb = RowProblem::default();
        let mut x = Vec::with_capacity(nl * 3 * nt);
        for _ in 0..nl {
            for c in 0..3 {
                for t in 0..nt {
                    x.push(pb.add_column(0.0, 0.0..=ctx.tier_hi[t][c]));
                }
            }
        }
        let z: Vec<_> = (0..nl).map(|_| pb.add_column(1.0, 0.0..)).collect();
        let u: Vec<_> = (0..nl * np)
            .map(|_| pb.add_column(0.0, 0.0..=1.0))
            .collect();
        let xh: Vec<_> = (0..nt)
            .map(|t| pb.add_column(0.0, 0.0..=ctx.weight_hi[t]))
            .collect();
        let zh = pb.add_column(1.0, 0.0..);
        let xe: Vec<_> = (0..nt)
            .map(|t| pb.add_column(0.0, 0.0..=ctx.weight_hi[t]))
            .collect();
        let xi = |l: usize, c: usize, t: usize| x[(l * 3 + c) * nt + t];
        let mut row = Vec::with_capacity(3 * nt + 2);
        for (l, &tid) in layer_types.iter().enumerate() {
            let lt = &ctx.type_terms[tid];
            for c in 0..3 {
                row.clear();
                for t in 0..nt {
                    row.push((xi(l, c, t), 1.0));
                }
                pb.add_row(1.0..=1.0, &row);
            }
            pb.add_row(lt.t_comp * US.., [(z[l], 1.0)]);
            for pi in 0..np {
                let lat = ctx.path_lat_us[pi];
                row.clear();
                row.push((z[l], 1.0));
                row.push((u[l * np + pi], -lat));
                for t in 0..nt {
                    if ctx.tier_path[t] != pi {
                        continue;
                    }
                    for c in 0..3 {
                        let coef = lt.read[c] * ctx.tier_read_cost[t][c] * US;
                        if coef != 0.0 {
                            row.push((xi(l, c, t), -coef));
                            pb.add_row(0.0.., [(u[l * np + pi], 1.0), (xi(l, c, t), -1.0)]);
                        }
                    }
                }
                pb.add_row(0.0.., &row);
            }
            for (ni, &k_us) in ctx.node_k_us.iter().enumerate() {
                if ctx.node_tiers[ni].is_empty() {
                    continue;
                }
                row.clear();
                row.push((z[l], 1.0));
                for &t in &ctx.node_tiers[ni] {
                    for c in 0..3 {
                        row.push((xi(l, c, t), -lt.read[c] * k_us));
                    }
                }
                pb.add_row(0.0.., &row);
            }
        }
        row.clear();
        for &c in &xh {
            row.push((c, 1.0));
        }
        pb.add_row(1.0..=1.0, &row);
        row.clear();
        for &c in &xe {
            row.push((c, 1.0));
        }
        pb.add_row(1.0..=1.0, &row);
        pb.add_row(ctx.head_comp * US.., [(zh, 1.0)]);
        row.clear();
        row.push((zh, 1.0));
        for (t, &c) in xh.iter().enumerate() {
            row.push((c, -ctx.head_bytes * ctx.tier_read_cost[t][0] * US));
        }
        pb.add_row(0.0.., &row);
        let last = sizes.len() - 1;
        let mut stage_start = 0usize;
        for (s, &n) in sizes.iter().enumerate() {
            let stage_end = stage_start + n as usize;
            for t in 0..nt {
                let limit = ctx.tier_limits[t];
                row.clear();
                for (l, &tid) in layer_types
                    .iter()
                    .enumerate()
                    .take(stage_end)
                    .skip(stage_start)
                {
                    let lt = &ctx.type_terms[tid];
                    for c in 0..3 {
                        row.push((xi(l, c, t), lt.stored[c] / limit));
                    }
                }
                if s == last {
                    row.push((xh[t], ctx.head_bytes / limit));
                }
                if s == 0 && !ctx.tied_shared {
                    row.push((xe[t], ctx.emb_bytes / limit));
                }
                pb.add_row(..=CAP_RHS, &row);
            }
            stage_start = stage_end;
        }
        let (_, obj) = solve_problem(pb, false).expect("unagg lp")?;
        let t_const: f64 = layer_types
            .iter()
            .map(|&tid| ctx.type_terms[tid].t_const)
            .sum();
        Some(obj / US + t_const)
    }

    #[test]
    fn directed_rounding_encloses_exact_operations() {
        let pairs = [
            (1.0_f64, 1e-16_f64),
            (1.0_f64, -1e-16_f64),
            (1.0 / 3.0, 1.0 / 7.0),
            (-1.0 / 3.0, 1.0 / 7.0),
            (1e12, 1e-4),
            (1e-300, 1e-20),
            (-1e-300, 1e-20),
        ];
        for (a, b) in pairs {
            assert!(add_down(a, b) <= a + b);
            assert!(add_up(a, b) >= a + b);
            assert!(mul_down(a, b) <= a * b);
            assert!(mul_up(a, b) >= a * b);
            assert!(sub_down(a, b) <= a - b);
        }
        for (a, b) in [(1.0_f64, 3.0_f64), (10.0, 7.0), (-1.0, 3.0), (1e-5, 1e6)] {
            let q = div_down(a, b);
            assert!(mul_up(q, b) <= a, "div_down({a}, {b}) = {q}");
        }
    }

    #[test]
    fn certified_aggregated_lp_never_exceeds_unaggregated_or_milp() {
        let root = repo_root();
        let cases = [
            ("gemma-3-1b", "corsair-2card-bridged", 4, 1, 4, 16, 4096),
            ("gemma-3-1b", "h100-host", 1, 1, 1, 32, 4096),
            ("qwen3.5-4b", "h100x8-nvlink", 2, 1, 4, 32, 4096),
            ("qwen3.5-4b", "h100-host", 1, 1, 1, 64, 8192),
            ("llama-3.1-8b", "h100x8-nvlink", 4, 1, 2, 64, 8192),
            ("llama-3.1-8b", "corsair-1card", 4, 1, 2, 16, 4096),
        ];
        for (model_name, machine_name, tp, dp, pp, conc, ctx_len) in cases {
            let spec = ModelSpec::from_hf_config_path(
                root.join("models").join(model_name).join("config.json"),
            )
            .expect("model");
            let model = Inventory::from_spec(&spec);
            let m = Machine::load(root.join("machines").join(format!("{machine_name}.yaml")))
                .expect("machine")
                .machine;
            let cm = CostModel::new(&model, &m, Calib::default());
            let mut plan = Plan {
                tp,
                pp,
                dp,
                ..Plan::default()
            };
            if machine_name.starts_with("corsair") {
                plan.weight_format = NumFormat::Mxint8;
                plan.compute_format = Some(NumFormat::Mxint8);
            }
            let state = State {
                contexts: vec![f64::from(ctx_len); conc],
                ..State::default()
            };
            for mode in [Mode::Hal, Mode::Engine] {
                let agg = cm
                    .placement_relaxation(&plan, &state, mode)
                    .expect("agg lp");
                let unagg = unaggregated_lp_relaxation(&cm, &plan, &state, mode);
                assert_eq!(agg.is_some(), unagg.is_some());
                if let (Some(a), Some(u)) = (agg, unagg) {
                    // Certified dual lower bound must never exceed unaggregated LP optimum
                    // beyond solver primal feasibility tolerance and must stay tight.
                    assert!(
                        a <= u,
                        "{model_name}@{machine_name} {mode:?}: agg {a:.17e} > unagg {u:.17e}"
                    );
                    assert!(
                        a >= u * (1.0 - 1e-6),
                        "{model_name}@{machine_name} {mode:?}: agg {a:.17e} too loose vs {u:.17e}"
                    );
                }
                let lp_tpot = cm.lp_bound(&plan, &state, mode).expect("lp_bound");
                if let Some(placed) = cm.place(&plan, &state, mode).expect("place")
                    && placed.step.feasible
                {
                    let lb = lp_tpot.expect("feasible split has lp_bound");
                    assert!(
                        lb <= placed.step.tpot,
                        "{model_name}@{machine_name} {mode:?}: lp_bound {lb:.17e} > tpot {:.17e}",
                        placed.step.tpot
                    );
                }
            }
        }
    }
}
