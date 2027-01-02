//! Placement MILP (`architecture.md` §4.3): tier fractions per layer for one split.
//!
//! Port of `python/lamport/reference/placement.py`; the parity test compares objectives. For a
//! fixed split and state, minimise `Σ_l z_l + z_head` subject to
//! `z_l ≥ t_comp_l`, `z_l ≥ Σ_{t on p} bytes_{l,t}/bw_t + lat_p·u_{l,p}` per path,
//! `z_l ≥ sharers·Σ_{t via n} bytes_{l,t}/bw_n` per shared node, and per-stage capacity, with
//! binary path-use indicators `u`. The integer solve uses a zero MIP gap (decision 0017).
//! Capacity rows are normalised to tier limits (byte-scaled rows next to microsecond rows break
//! the solver's numerics). Classes per layer are `[weights, expert, kv]`.
//!
//! Stages share no capacity rows or decision variables, so both the continuous LP relaxation
//! (`placement_relaxation`) and exact placement (`place`) decompose into independent per-stage
//! problems with identical stages cached within a single search/placement call. In `Mode::Hal`,
//! identical layers assigned the same binary path-usage mask `u ∈ {0, 1}^np` share a convex
//! feasible set, so averaging continuous tier fractions per `(layer_type, mask)` reduces `N·np`
//! binaries to `≤ 2^np` integer subset counts with identical optimal value. When the latency and
//! count constraints permit, LPs suffice to determine the same time and canonical counts.
//! Otherwise use the full lexicographic solve (decision 0017). `Mode::Engine` groups identical
//! layers the same way to fix their whole-layer tiers, then solves the per-stage MILP with
//! those fixed and its symmetric copies removed (`engine_counts`, #365).

mod cache;
pub use cache::clear_stage_cache;
pub(super) use cache::uniform_reads;

use std::collections::{BTreeMap, HashMap};
use std::ops::{Bound, RangeBounds};
use std::sync::Arc;

use highs::{HighsModelStatus, HighsSolutionStatus, RowProblem, Sense};

use super::activation::OuterNorms;
use super::inventory::Shard;
use super::step::{StepLoad, UniformEmaxCache, UniformMemo};
use super::{CostError, CostModel, Fractions, LayerTerms, Plan, State, StepResult};
use crate::machine::{TierKind, Use};

/// Seconds → microseconds, for conditioning.
const US: f64 = 1e6;

/// Capacity right-hand side used in the LP/MILP (matches the reference).
const CAP_RHS: f64 = 1.0 - 1e-6;

/// Slightly looser capacity pre-check threshold so rounding can never reject a feasible split.
const PRECHECK_CAP_RHS: f64 = 1.0 - 1e-7;

/// Canonical objective (decision 0017): microseconds charged per rank of tier (0 = fastest), so
/// classes that are never read settle on the fastest tier that allows them.
const CANON_RANK_US: f64 = 1e-3;
/// Canonical objective: relative premium per layer of distance from the stage's last layer, so
/// among otherwise equal choices the later layer spills first.
const CANON_POS: f64 = 1e-7;
/// Near-tied grouped choices solved per layer before the stage keeps the per-layer MILP.
const MAX_NEAR_TIES: usize = 7;
/// Relative difference in canonical cost below which two fixed choices count as tied.
const TIE_US: f64 = 1e-12;
/// Relative and absolute slack (microseconds) on the time optimum in the MILP that chooses the
/// canonical integer columns: solver feasibility noise only.
const CANON_REL_SLACK: f64 = 1e-9;
const CANON_ABS_SLACK_US: f64 = 1e-6;
/// Exact recomputation of the canonical vertex: a column within this of a bound (relative to
/// the bound, at least absolute) is at that bound; fractions this small are dropped anyway.
const SNAP: f64 = 1e-6;
/// A row whose activity is within this (relative to the row's magnitude) of a bound is tight.
const TIGHT: f64 = 1e-6;
/// An eliminated equation whose largest coefficient fell below this share of its original
/// largest depends on earlier ones and is skipped.
const RANK: f64 = 1e-9;
/// A dual value or reduced cost (microseconds per unit) above this binds its row or column at
/// every time-optimal solution (complementary slackness).
const DUAL_TOL: f64 = 1e-6;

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

/// Column, solver coefficient and the endpoints enclosing its exact value.
type LpEntry = (usize, f64, f64, f64);

/// Recorded LP matrix and bounds used to compute a Neumaier-Shcherbina (2004) certified
/// dual lower bound in directed-rounded IEEE-754 arithmetic.
struct LpRecord {
    col_cost: Vec<f64>,
    col_ub: Vec<f64>,
    /// Rows that contain each unbounded (`z_k` / `z_h`) column with coefficient `+1.0`.
    unbounded_rows: Vec<(usize, Vec<usize>)>,
    row_lo: Vec<f64>,
    row_hi: Vec<f64>,
    row_entries: Vec<Vec<LpEntry>>,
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

    fn add_row(&mut self, lo: f64, hi: f64, entries: Vec<LpEntry>) {
        let r_idx = self.row_lo.len();
        for &(col, _, a_lo, a_hi) in &entries {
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

    // Build the solver input from the same rows used to identify and certify
    // this relaxation. A hit needs neither a second matrix nor a solver.
    fn problem(&self) -> RowProblem {
        let mut pb = RowProblem::default();
        let cols: Vec<_> = self
            .col_cost
            .iter()
            .zip(&self.col_ub)
            .map(|(&cost, &hi)| pb.add_column(cost, 0.0..=hi))
            .collect();
        for (i, entries) in self.row_entries.iter().enumerate() {
            pb.add_row(
                self.row_lo[i]..=self.row_hi[i],
                entries.iter().map(|&(j, a, _, _)| (cols[j], a)),
            );
        }
        pb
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
                for &(j, _, _, a_hi) in entries {
                    aty_up[j] = add_up(aty_up[j], mul_up(a_hi, yi));
                }
            } else {
                for &(j, _, a_lo, _) in entries {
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
    /// Largest relative MIP gap of the stage placements: 0 when every stage is proven optimal,
    /// else the placement may be up to this fraction slower than the best (#416).
    pub mip_gap: f64,
}

// Keep only one row per run while trying pipeline boundaries. A trial cannot
// escape into the public API, TTFT or engine code before expanding its runs.
pub(super) struct Trial {
    placed: Placed,
    representatives: Vec<u32>,
}

impl From<Placed> for Trial {
    fn from(placed: Placed) -> Self {
        Self {
            placed,
            representatives: Vec::new(),
        }
    }
}

impl Trial {
    pub(super) fn step(&self) -> &StepResult {
        &self.placed.step
    }

    pub(super) fn sizes(&self, layers: u32) -> Result<Vec<u32>, CostError> {
        self.placed.plan.stages(layers)
    }

    pub(super) fn finish(mut self) -> Placed {
        let rows = &mut self.placed.plan.layer_placement;
        let mut source = String::new();
        for (i, &rep) in self.representatives.iter().enumerate() {
            if i == rep as usize {
                source = rep.to_string();
            } else {
                let copy = rows[&source].clone();
                rows.insert(i.to_string(), copy);
            }
        }
        self.placed
    }
}

/// Canonical key for a pipeline stage's aggregated LP (per-type counts + boundary roles).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct StageLpKey {
    counts: Vec<usize>,
    has_emb: bool,
    has_head: bool,
}

/// Canonical key for a pipeline stage's exact MILP (layer-type sequence + boundary roles).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StageMilpKey {
    types: Vec<usize>,
    has_emb: bool,
    has_head: bool,
}

/// Solved per-stage placement fractions and objective (microseconds).
#[derive(Clone, Debug)]
pub(crate) struct StageSolution {
    /// Per-layer `(weights, expert, kv)` tier fractions, length = stage layer count.
    layers: Vec<Arc<[Fractions; 3]>>,
    /// LM head tier fractions (present when `has_head`).
    head: Option<Fractions>,
    /// Embedding tier fractions (present when `has_emb`).
    emb: Option<Fractions>,
    /// Speculative drafter tier fractions (present when `has_head && self.drafter.is_some()`).
    draft: Option<Fractions>,
    /// Stage solver objective in microseconds (sum of `z_l`, plus `z_head` and `z_draft` if
    /// `has_head`).
    obj_us: f64,
    /// Relative gap of the stage's time MILP: 0 when proven optimal (#416).
    gap: f64,
}

/// Outcome of the subset-aggregated `Mode::Hal` per-stage solver.
/// Whole-layer choices fixed in the per-layer Engine MILP (#365): per layer of the stage, its
/// weights and expert tiers; and the head, embedding and drafter tiers when present.
struct EngineFix {
    layers: Vec<(usize, usize)>,
    head: Option<usize>,
    emb: Option<usize>,
    draft: Option<usize>,
    /// The grouped time MILP's relative gap (#416).
    gap: f64,
}

/// Outcome of the grouped Engine model.
enum EngineCounts {
    /// The grouped time optimum's integer choice, with any other whose canonical cost is close
    /// enough that the per-layer position premium could prefer it (best first).
    Fixed(Vec<EngineFix>),
    Infeasible,
    /// More than five paths: solve the per-layer MILP directly.
    Fallback,
}

enum AggregatedSolve {
    /// Solved (either feasible `Some(sol)` or proven infeasible `None`).
    Solved(Option<StageSolution>),
    /// Problem does not qualify for subset aggregation (e.g., > 5 latency paths); fall back to
    /// the standard per-stage MILP.
    Fallback,
}

/// Active latency paths and valid path-usage masks for one layer type in `Mode::Hal`.
struct TypeMaskInfo {
    tid: usize,
    cnt: usize,
    active_classes: Vec<usize>,
    dummy_fracs: [Option<Fractions>; 3],
    lat_paths: Vec<usize>,
    masks: Vec<u32>,
}

/// Column indices belonging to one `(layer_type, path_mask)` subset in the aggregated MILP.
struct MaskCols {
    mask: u32,
    m_idx: usize,
    z_idx: usize,
    /// Per active class index -> list of `(tier_idx, col_idx)`.
    x_cols: Vec<Vec<(usize, usize)>>,
}

pub(crate) type StageMilpCache = HashMap<StageMilpKey, Option<StageSolution>>;

/// Precomputed placement context for one `(plan_split, padded_state, mode)`, reused across
/// capacity bounds, LP relaxation, MILP placement, and `rebalance` rounds.
pub(crate) struct PlacementContext<'c, 'a> {
    emax_cache: Option<&'c UniformEmaxCache>,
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
    layer_types: &'c [usize],
    type_terms: Vec<LayerTerms>,
    pub(super) norms: OuterNorms,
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
        Self::new_with_cache(cm, plan, padded_state, mode, None)
    }

    pub(crate) fn new_with_cache(
        cm: &'c CostModel<'a>,
        plan: &Plan,
        padded_state: &State,
        mode: Mode,
        emax_cache: Option<&'c UniformEmaxCache>,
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
        let groups = cm.layer_groups(padded_state);
        let mut type_terms = Vec::with_capacity(groups.unique.len());
        for &u in &groups.unique {
            type_terms.push(cm.layer_terms_with_load_cached(
                &cm.model.layers[u],
                plan,
                padded_state,
                &load,
                emax_cache.map(UniformMemo::Reuse),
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
            emax_cache,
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
            layer_types: &groups.ids,
            type_terms,
            norms: cm.outer_norms(plan, padded_state, &load),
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
    /// capacity pre-check proves infeasibility. The second return value is
    /// a cache hit, used only to decide whether to start helper threads.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn capacity_lower_bound(&self, sizes: &[u32]) -> Option<(f64, bool)> {
        let mv = &self.cm.mv;
        let np = mv.num_paths();
        let all_bw_up =
            mv.m.device
                .paths
                .iter()
                .fold(0.0_f64, |acc, p| add_up(acc, p.read_bytes_per_s.get()));
        let weights_bound = mv.weights_bound();
        let last = sizes.len() - 1;
        let layer_types = self.layer_types;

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

        let cache_key = if cache::enabled() {
            self.capacity_key(sizes, &path_bw, all_bw_up, weights_bound)
        } else {
            None
        };
        if let Some(v) = cache_key.as_deref().and_then(cache::known) {
            return Some((v, true));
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
            let mut stage_const = self.norms.stage(has_emb, has_head);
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
        if let Some(k) = cache_key {
            cache::remember(k, total_s);
        }
        Some((total_s, false))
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
        for _ in 0..nk {
            for c in 0..3 {
                for t in 0..nt {
                    x.push(rec.add_col(0.0, self.tier_hi[t][c]));
                }
            }
        }
        let z: Vec<_> = active
            .iter()
            .map(|&(_, cnt)| rec.add_col(cnt, f64::INFINITY))
            .collect();
        let u: Vec<_> = (0..nk * np).map(|_| rec.add_col(0.0, 1.0)).collect();
        let mut xh = Vec::with_capacity(if key.has_head { nt } else { 0 });
        if key.has_head {
            for &hi in &self.weight_hi {
                xh.push(rec.add_col(0.0, hi));
            }
        }
        let zh = key.has_head.then(|| rec.add_col(1.0, f64::INFINITY));
        let mut xe = Vec::with_capacity(if key.has_emb { nt } else { 0 });
        if key.has_emb {
            for &hi in &self.weight_hi {
                xe.push(rec.add_col(0.0, hi));
            }
        }
        let xi = |k: usize, c: usize, t: usize| x[(k * 3 + c) * nt + t];
        let entry = |col: usize, v: f64| (col, v, v, v);

        for (k, &(tid, _)) in active.iter().enumerate() {
            let lt = &self.type_terms[tid];
            for c in 0..3 {
                let rec_row = (0..nt).map(|t| entry(xi(k, c, t), 1.0)).collect();
                rec.add_row(1.0, 1.0, rec_row);
            }
            let comp_rhs = lt.t_comp * US;
            rec.add_row(comp_rhs, f64::INFINITY, vec![entry(z[k], 1.0)]);
            for pi in 0..np {
                let lat = self.path_lat_us[pi];
                let mut rec_row = Vec::with_capacity(3 * nt + 2);
                rec_row.push(entry(z[k], 1.0));
                rec_row.push(entry(u[k * np + pi], -lat));
                for t in 0..nt {
                    if self.tier_path[t] != pi {
                        continue;
                    }
                    for c in 0..3 {
                        let coef = lt.read[c] * self.tier_read_cost[t][c] * US;
                        if coef != 0.0 {
                            rec_row.push(entry(xi(k, c, t), -coef));
                            rec.add_row(
                                0.0,
                                f64::INFINITY,
                                vec![entry(u[k * np + pi], 1.0), entry(xi(k, c, t), -1.0)],
                            );
                        }
                    }
                }
                rec.add_row(0.0, f64::INFINITY, rec_row);
            }
            for (ni, &k_us) in self.node_k_us.iter().enumerate() {
                if self.node_tiers[ni].is_empty() {
                    continue;
                }
                let mut rec_row = Vec::with_capacity(3 * self.node_tiers[ni].len() + 1);
                rec_row.push(entry(z[k], 1.0));
                for &t in &self.node_tiers[ni] {
                    for c in 0..3 {
                        let coef = -lt.read[c] * k_us;
                        rec_row.push(entry(xi(k, c, t), coef));
                    }
                }
                rec.add_row(0.0, f64::INFINITY, rec_row);
            }
        }
        if key.has_head {
            let zh_col = zh.expect("has_head");
            let rec_row = xh.iter().map(|&j| entry(j, 1.0)).collect();
            rec.add_row(1.0, 1.0, rec_row);
            let head_comp_rhs = self.head_comp * US;
            rec.add_row(head_comp_rhs, f64::INFINITY, vec![entry(zh_col, 1.0)]);
            let mut rec_row = Vec::with_capacity(nt + 1);
            rec_row.push(entry(zh_col, 1.0));
            for (t, &c) in xh.iter().enumerate() {
                let coef = -self.head_bytes * self.tier_read_cost[t][0] * US;
                rec_row.push(entry(c, coef));
            }
            rec.add_row(0.0, f64::INFINITY, rec_row);
        }
        if key.has_emb {
            let rec_row = xe.iter().map(|&j| entry(j, 1.0)).collect();
            rec.add_row(1.0, 1.0, rec_row);
        }
        for t in 0..nt {
            let limit = self.tier_limits[t];
            let mut rec_row = Vec::with_capacity(nk * 3 + 2);
            for (k, &(tid, cnt)) in active.iter().enumerate() {
                let lt = &self.type_terms[tid];
                for c in 0..3 {
                    // Match `build_full_milp`'s per-layer coefficient `stored / limit`, and
                    // enclose `cnt * (stored / limit)` in `[a_lo, a_hi]` for exact dual certification.
                    let per_layer = lt.stored[c] / limit;
                    let v = cnt * per_layer;
                    if v != 0.0 {
                        rec_row.push((
                            xi(k, c, t),
                            v,
                            mul_down(cnt, per_layer),
                            mul_up(cnt, per_layer),
                        ));
                    }
                }
            }
            if key.has_head {
                let h_coef = self.head_bytes / limit;
                rec_row.push(entry(xh[t], h_coef));
            }
            if key.has_emb && !self.tied_shared {
                let e_coef = self.emb_bytes / limit;
                rec_row.push(entry(xe[t], e_coef));
            }
            rec.add_row(f64::NEG_INFINITY, CAP_RHS, rec_row);
        }
        cache::bound(&rec)
    }

    /// Stage-decomposed continuous LP relaxation for `sizes`, returning per-stage lower-bound
    /// times (seconds, including each stage's `t_const`), rounded strictly downward.
    pub(crate) fn relaxation_stage_times(
        &self,
        sizes: &[u32],
    ) -> Result<Option<Vec<f64>>, CostError> {
        let layer_types = self.layer_types;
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
            let mut stage_const = self.norms.stage(has_emb, has_head);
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
        let key = if cache::enabled() {
            self.continuous_key(sizes)
        } else {
            None
        };
        if let Some(v) = key.as_deref().and_then(cache::known) {
            return Ok(Some(v));
        }
        let result = self
            .relaxation_stage_times(sizes)?
            .map(|times| times.into_iter().fold(0.0, add_down));
        if let (Some(k), Some(v)) = (key, result) {
            cache::remember(k, v);
        }
        Ok(result)
    }

    /// Canonical weight of putting a class reading `read_bytes` per step on tier `t`, for a layer
    /// `from_end` layers before the stage's last: its read time, then the tier's rank, with a
    /// tiny premium on earlier layers so that later ones spill first.
    #[allow(clippy::cast_precision_loss)]
    fn canonical_weight(&self, read_bytes: f64, c: usize, t: usize, from_end: usize) -> f64 {
        (read_bytes * self.tier_read_cost[t][c] * US + CANON_RANK_US * t as f64)
            * (1.0 + CANON_POS * from_end as f64)
    }

    fn to_fractions(&self, vals: &[f64]) -> Fractions {
        let mut s = 0.0;
        let mut clean = [0.0; 16];
        let nt = vals.len();
        if nt <= clean.len() {
            for (i, &x) in vals.iter().enumerate() {
                let v = if x < 1e-6 { 0.0 } else { x };
                clean[i] = v;
                s += v;
            }
            self.tiers
                .iter()
                .zip(&clean[..nt])
                .filter(|(_, x)| **x > 0.0)
                .map(|(t, x)| (t.clone(), x / s))
                .collect()
        } else {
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
        }
    }

    fn first_valid_tier_fraction(&self, class: usize) -> Option<Fractions> {
        let t = (0..self.tiers.len()).find(|&t| self.tier_hi[t][class] > 0.0)?;
        Some([(self.tiers[t].clone(), 1.0)].into_iter().collect())
    }

    fn largest_weight_tier_fraction(&self) -> Option<Fractions> {
        let t = (0..self.tiers.len())
            .filter(|&t| self.weight_hi[t] > 0.0)
            .max_by(|&a, &b| self.tier_limits[a].total_cmp(&self.tier_limits[b]))?;
        Some([(self.tiers[t].clone(), 1.0)].into_iter().collect())
    }

    /// Chooses the `embedding` tier fractions when `tied_shared` is true (`pp == 1` with tied
    /// weights): shares `lm_head`'s fractions whenever `emb_bytes` (which includes any vision
    /// encoder) fits within stage tier limits, otherwise falls back to the largest weight tier.
    fn tied_emb_fraction(
        &self,
        slice: &[usize],
        layers: &[Arc<[Fractions; 3]>],
        head: Option<&Fractions>,
    ) -> Option<Fractions> {
        let Some(hf) = head else {
            return self.largest_weight_tier_fraction();
        };
        if self.emb_bytes <= self.head_bytes + 1.0 {
            return Some(hf.clone());
        }
        let mut used = vec![0.0; self.tiers.len()];
        for (&tid, lf) in slice.iter().zip(layers) {
            let lt = &self.type_terms[tid];
            for c in 0..3 {
                for (name, &f) in &lf[c] {
                    if let Some(t) = self.tiers.iter().position(|n| n == name) {
                        used[t] += lt.stored[c] * f;
                    }
                }
            }
        }
        for (name, &f) in hf {
            if let Some(t) = self.tiers.iter().position(|n| n == name) {
                used[t] += self.emb_bytes * f;
            }
        }
        if used
            .iter()
            .zip(&self.tier_limits)
            .all(|(&u, &lim)| u <= lim * (1.0 + 1e-6))
        {
            Some(hf.clone())
        } else {
            self.largest_weight_tier_fraction()
        }
    }

    /// A type's full mask comes last. Adding an unused path only adds z >= latency * m:
    /// no nonzero read coefficient on it was allowed in the smaller mask. Compute and
    /// mean read time over all paths each lower-bound z per layer. If either covers
    /// every latency, sum the groups into the full mask: all class sums, capacities,
    /// shared nodes and time survive the sum. Conversely the full counts are integral.
    #[allow(clippy::cast_precision_loss)]
    fn mask_time_floor(&self, info: &TypeMaskInfo) -> Option<f64> {
        let lt = &self.type_terms[info.tid];
        let mut read = 0.0;
        for &c in &info.active_classes {
            let cost = self
                .tier_read_cost
                .iter()
                .map(|tier| lt.read[c] * tier[c] * US)
                .fold(f64::INFINITY, f64::min);
            read = add_down(read, cost);
        }
        let floor = (lt.t_comp * US).max(div_down(read, self.path_lat_us.len() as f64));
        (floor.is_finite() && info.lat_paths.iter().all(|&p| floor >= self.path_lat_us[p]))
            .then_some(floor)
    }

    /// Exact subset-aggregated per-stage MILP for `Mode::Hal`.
    ///
    /// Within one stage, identical layers assigned the same binary path-usage mask `u ∈ {0,1}^np`
    /// face an identical convex feasible set, so averaging their continuous tier fractions preserves
    /// optimality and feasibility exactly. Replacing `N * np` binary indicators with `<= 2^np`
    /// integer subset counts `m_{k,mask}` yields the exact same optimal objective and reconstructs
    /// a provably optimal per-layer placement.
    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn solve_stage_milp_hal_aggregated(
        &self,
        slice: &[usize],
        has_emb: bool,
        has_head: bool,
    ) -> Result<AggregatedSolve, CostError> {
        let mv = &self.cm.mv;
        let (nt, np) = (self.tiers.len(), mv.num_paths());
        let n_types = self.type_terms.len();
        let mut counts = vec![0usize; n_types];
        for &tid in slice {
            counts[tid] += 1;
        }
        let active_types: Vec<(usize, usize)> = counts
            .iter()
            .enumerate()
            .filter_map(|(tid, &cnt)| (cnt > 0).then_some((tid, cnt)))
            .collect();

        let mut type_infos = Vec::with_capacity(active_types.len());
        for &(tid, cnt) in &active_types {
            let lt = &self.type_terms[tid];
            let mut active_classes = Vec::with_capacity(3);
            let mut dummy_fracs: [Option<Fractions>; 3] = [None, None, None];
            for c in 0..3 {
                if lt.stored[c] == 0.0 && lt.read[c] == 0.0 {
                    let Some(f) = self.first_valid_tier_fraction(c) else {
                        return Ok(AggregatedSolve::Solved(None));
                    };
                    dummy_fracs[c] = Some(f);
                } else {
                    active_classes.push(c);
                }
            }
            let mut lat_paths = Vec::with_capacity(np);
            for pi in 0..np {
                if self.path_lat_us[pi] <= 0.0 {
                    continue;
                }
                let has_read = (0..nt).any(|t| {
                    self.tier_path[t] == pi
                        && active_classes.iter().any(|&c| {
                            self.tier_hi[t][c] > 0.0
                                && lt.read[c] * self.tier_read_cost[t][c] * US != 0.0
                        })
                });
                if has_read {
                    lat_paths.push(pi);
                }
            }
            if lat_paths.len() > 5 {
                // Fall back to standard stage MILP when path count exceeds 5 (> 32 subsets).
                return Ok(AggregatedSolve::Fallback);
            }
            let n_masks = 1u32 << lat_paths.len();
            let mut masks = Vec::with_capacity(n_masks as usize);
            for mask in 0..n_masks {
                let valid = active_classes.iter().all(|&c| {
                    (0..nt).any(|t| {
                        if self.tier_hi[t][c] <= 0.0 {
                            return false;
                        }
                        let coef = lt.read[c] * self.tier_read_cost[t][c] * US;
                        if coef == 0.0 {
                            return true;
                        }
                        match lat_paths.iter().position(|&p| p == self.tier_path[t]) {
                            Some(bit) => (mask & (1u32 << bit)) != 0,
                            None => true,
                        }
                    })
                });
                if valid {
                    masks.push(mask);
                }
            }
            if masks.is_empty() {
                return Ok(AggregatedSolve::Solved(None));
            }
            type_infos.push(TypeMaskInfo {
                tid,
                cnt,
                active_classes,
                dummy_fracs,
                lat_paths,
                masks,
            });
        }

        let need_xe_vars = has_emb && !self.tied_shared;
        let has_draft = has_head && self.drafter.is_some();
        let build_pb = || -> (Milp, Vec<Vec<MaskCols>>, usize, usize, usize, usize) {
            let mut pb = Milp::default();
            let mut col_count = 0usize;
            let mut all_mask_cols: Vec<Vec<MaskCols>> = Vec::with_capacity(type_infos.len());
            let mut cap_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nt];
            let mut row = Vec::with_capacity(3 * nt + 4);

            for info in &type_infos {
                let lt = &self.type_terms[info.tid];
                let cnt_f = info.cnt as f64;
                let mut mcols_for_type = Vec::with_capacity(info.masks.len());
                let mut sum_m_row = Vec::with_capacity(info.masks.len());

                for (mask_pos, &mask) in info.masks.iter().enumerate() {
                    // Groups with more paths (later in mask order) take spills first, so the
                    // split between groups is canonical too.
                    let from_end = info.masks.len() - 1 - mask_pos;
                    let m_col = pb.add_column_with_integrality(0.0, 0.0..=cnt_f, true);
                    // Canonical charge per latency path a layer uses: among equally fast
                    // choices, fewer layers use extra paths.
                    pb.set_canon(m_col, CANON_RANK_US * f64::from(mask.count_ones()));
                    let m_idx = col_count;
                    col_count += 1;
                    sum_m_row.push((m_col, 1.0));

                    let z_col = pb.add_column(1.0, 0.0..);
                    let z_idx = col_count;
                    col_count += 1;

                    let mut x_cols_meta = Vec::with_capacity(info.active_classes.len());
                    let mut x_cols_live = Vec::with_capacity(info.active_classes.len());
                    for &c in &info.active_classes {
                        let mut class_meta = Vec::with_capacity(nt);
                        let mut class_live = Vec::with_capacity(nt);
                        row.clear();
                        row.push((m_col, -1.0));
                        for t in 0..nt {
                            if self.tier_hi[t][c] <= 0.0 {
                                continue;
                            }
                            let coef = lt.read[c] * self.tier_read_cost[t][c] * US;
                            if coef != 0.0
                                && let Some(bit) =
                                    info.lat_paths.iter().position(|&p| p == self.tier_path[t])
                                && (mask & (1u32 << bit)) == 0
                            {
                                continue;
                            }
                            let col = pb.add_column(0.0, 0.0..=(cnt_f * self.tier_hi[t][c]));
                            pb.set_canon(col, self.canonical_weight(lt.read[c], c, t, from_end));
                            let idx = col_count;
                            col_count += 1;
                            class_meta.push((t, idx));
                            class_live.push((t, col));
                            row.push((col, 1.0));
                            let cap_coef = lt.stored[c] / self.tier_limits[t];
                            if cap_coef != 0.0 {
                                cap_rows[t].push((col, cap_coef));
                            }
                        }
                        pb.add_row(0.0..=0.0, &row);
                        x_cols_meta.push(class_meta);
                        x_cols_live.push(class_live);
                    }

                    // Compute roofline: Z - (t_comp * US) * m >= 0.
                    pb.add_row(0.0.., [(z_col, 1.0), (m_col, -(lt.t_comp * US))]);

                    // Path read + latency rows.
                    for pi in 0..np {
                        let lat_on = info
                            .lat_paths
                            .iter()
                            .position(|&p| p == pi)
                            .is_some_and(|bit| (mask & (1u32 << bit)) != 0);
                        row.clear();
                        row.push((z_col, 1.0));
                        let mut has_term = false;
                        if lat_on {
                            row.push((m_col, -self.path_lat_us[pi]));
                            has_term = true;
                        }
                        for (ci, &c) in info.active_classes.iter().enumerate() {
                            for &(t, col) in &x_cols_live[ci] {
                                if self.tier_path[t] != pi {
                                    continue;
                                }
                                let coef = lt.read[c] * self.tier_read_cost[t][c] * US;
                                if coef != 0.0 {
                                    row.push((col, -coef));
                                    has_term = true;
                                }
                            }
                        }
                        if has_term {
                            pb.add_row(0.0.., &row);
                        }
                    }

                    // Shared-node bandwidth rows.
                    for (ni, &k_us) in self.node_k_us.iter().enumerate() {
                        if self.node_tiers[ni].is_empty() {
                            continue;
                        }
                        row.clear();
                        row.push((z_col, 1.0));
                        let mut has_term = false;
                        for (ci, &c) in info.active_classes.iter().enumerate() {
                            let r = lt.read[c];
                            if r == 0.0 {
                                continue;
                            }
                            for &(t, col) in &x_cols_live[ci] {
                                if self.node_tiers[ni].contains(&t) {
                                    row.push((col, -r * k_us));
                                    has_term = true;
                                }
                            }
                        }
                        if has_term {
                            pb.add_row(0.0.., &row);
                        }
                    }

                    mcols_for_type.push(MaskCols {
                        mask,
                        m_idx,
                        z_idx,
                        x_cols: x_cols_meta,
                    });
                }
                pb.add_row(cnt_f..=cnt_f, &sum_m_row);
                all_mask_cols.push(mcols_for_type);
            }

            // LM head columns & rows (last stage only).
            let mut xh_base = 0usize;
            let mut xh_cols = Vec::new();
            if has_head {
                xh_base = col_count;
                xh_cols = Vec::with_capacity(nt);
                for t in 0..nt {
                    let c = pb.add_column(0.0, 0.0..=self.weight_hi[t]);
                    pb.set_canon(c, self.canonical_weight(self.head_bytes, 0, t, 0));
                    xh_cols.push(c);
                    cap_rows[t].push((c, self.head_bytes / self.tier_limits[t]));
                    col_count += 1;
                }
                let zh = pb.add_column(1.0, 0.0..);
                col_count += 1;
                row.clear();
                for &c in &xh_cols {
                    row.push((c, 1.0));
                }
                pb.add_row(1.0..=1.0, &row);
                pb.add_row(self.head_comp * US.., [(zh, 1.0)]);
                row.clear();
                row.push((zh, 1.0));
                for (t, &c) in xh_cols.iter().enumerate() {
                    row.push((c, -self.head_bytes * self.tier_read_cost[t][0] * US));
                }
                pb.add_row(0.0.., &row);
            }

            // Embedding columns & rows (first stage when untied; when tied, embedding shares
            // lm_head's tier or the largest weight tier when a vision encoder is attached).
            let mut xe_base = 0usize;
            if need_xe_vars {
                xe_base = col_count;
                let mut xe_cols = Vec::with_capacity(nt);
                for t in 0..nt {
                    let c = pb.add_column(0.0, 0.0..=self.weight_hi[t]);
                    pb.set_canon(c, self.canonical_weight(0.0, 0, t, 0));
                    xe_cols.push(c);
                    cap_rows[t].push((c, self.emb_bytes / self.tier_limits[t]));
                    col_count += 1;
                }
                row.clear();
                for &c in &xe_cols {
                    row.push((c, 1.0));
                }
                pb.add_row(1.0..=1.0, &row);
            }

            // Speculative drafter columns & rows (last stage only).
            let mut xd_base = 0usize;
            let mut zd_idx = 0usize;
            if has_draft && let Some((dt, own_head)) = &self.drafter {
                xd_base = col_count;
                let mut xd_cols = Vec::with_capacity(nt);
                let stored_sum: f64 = dt.stored.iter().sum();
                for t in 0..nt {
                    let hi = self.weight_hi[t].min(self.tier_hi[t][2]);
                    let c = pb.add_column(0.0, 0.0..=hi);
                    pb.set_canon(c, self.canonical_weight(dt.read.iter().sum(), 0, t, 0));
                    xd_cols.push(c);
                    cap_rows[t].push((c, stored_sum / self.tier_limits[t]));
                    col_count += 1;
                }
                zd_idx = col_count;
                let zd = pb.add_column(1.0, 0.0..);
                let k = self.spec_k;
                row.clear();
                for &c in &xd_cols {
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
                        row.push((xd_cols[t], -k * per * US));
                        if !own_head {
                            row.push((
                                xh_cols[t],
                                -k * self.head_bytes * self.tier_read_cost[t][0] * US,
                            ));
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
                        row.push((xd_cols[t], -k * dt.read.iter().sum::<f64>() * k_us));
                    }
                    pb.add_row(0.0.., &row);
                }
            }

            // Stage capacity rows.
            for cap_row in &cap_rows {
                pb.add_row(..=CAP_RHS, cap_row);
            }
            (pb, all_mask_cols, xh_base, xe_base, xd_base, zd_idx)
        };

        let Some(projection) = self.columns(&type_infos, has_head, need_xe_vars, || {
            let (milp, masks, head, embedding, draft, _) = build_pb();
            let floors = type_infos
                .iter()
                .map(|t| self.mask_time_floor(t))
                .collect::<Option<Vec<_>>>();
            let Some(point) =
                cache::point(&milp, floors.as_deref().map(|v| (masks.as_slice(), v)))?
            else {
                return Ok(None);
            };
            Ok(Some(cache::Columns {
                masks,
                head,
                embedding,
                draft,
                point,
            }))
        })?
        else {
            return Ok(AggregatedSolve::Solved(None));
        };
        let (xh_base, xe_base, xd_base) = (projection.head, projection.embedding, projection.draft);
        let (ref xs, obj_us, gap) = projection.point;
        let all_mask_cols = &projection.masks;

        // Reconstruct per-type layer lists in canonical order (decision 0017): groups that use
        // `first_slow_path` go to the type's latest layers, and within each, slower groups later.
        let mut per_type_layers = vec![Vec::new(); n_types];
        {
            let mut buf = vec![0.0; nt];
            for (ti, info) in type_infos.iter().enumerate() {
                let mut groups: Vec<(bool, f64, usize, [Fractions; 3])> = Vec::new();
                let mut total_assigned = 0usize;
                for mc in &all_mask_cols[ti] {
                    let m_val = xs[mc.m_idx];
                    let m_int = m_val.round();
                    if (m_val - m_int).abs() > 1e-4 || m_int < -1e-4 {
                        return Ok(AggregatedSolve::Fallback);
                    }
                    let count = m_int as usize;
                    if count == 0 {
                        continue;
                    }
                    total_assigned += count;
                    let inv_m = 1.0 / (count as f64);
                    let mut layer_fracs: [Fractions; 3] =
                        [BTreeMap::new(), BTreeMap::new(), BTreeMap::new()];
                    for c in 0..3 {
                        if let Some(f) = &info.dummy_fracs[c] {
                            layer_fracs[c] = f.clone();
                        }
                    }
                    for (ci, &c) in info.active_classes.iter().enumerate() {
                        buf.fill(0.0);
                        for &(t, idx) in &mc.x_cols[ci] {
                            buf[t] = xs[idx] * inv_m;
                        }
                        layer_fracs[c] = self.to_fractions(&buf);
                    }
                    let uses_slow = self.first_slow_path.is_some_and(|p0| {
                        info.lat_paths
                            .iter()
                            .position(|&p| p == p0)
                            .is_some_and(|bit| (mc.mask & (1u32 << bit)) != 0)
                    });
                    let z_per = xs[mc.z_idx] * inv_m;
                    groups.push((uses_slow, z_per, count, layer_fracs));
                }
                if total_assigned != info.cnt {
                    return Ok(AggregatedSolve::Fallback);
                }
                groups.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
                let out = &mut per_type_layers[info.tid];
                out.reserve(info.cnt);
                // Consume with pop below, so push in reverse canonical order.
                for (_, _, count, fracs) in groups.into_iter().rev() {
                    // All layers assigned to this mask share one immutable set of maps.
                    out.extend(std::iter::repeat_n(Arc::new(fracs), count));
                }
            }
        }

        let layers: Vec<_> = slice
            .iter()
            .map(|&tid| per_type_layers[tid].pop().expect("mask counts checked"))
            .collect();

        let head = has_head.then(|| self.to_fractions(&xs[xh_base..xh_base + nt]));
        let emb = if need_xe_vars {
            Some(self.to_fractions(&xs[xe_base..xe_base + nt]))
        } else if has_emb {
            self.tied_emb_fraction(slice, &layers, head.as_ref())
        } else {
            None
        };
        let draft = has_draft.then(|| self.to_fractions(&xs[xd_base..xd_base + nt]));

        Ok(AggregatedSolve::Solved(Some(StageSolution {
            layers,
            head,
            emb,
            draft,
            obj_us,
            gap,
        })))
    }

    /// Finish the engine symmetry break (decision 0017). Within one type and pair of
    /// integer tiers, exchanging whole layer assignments preserves every row and time.
    /// The positional premium can be too small to decide the MILP, so put the cheaper
    /// assignments first explicitly. Weight and expert terms cancel within a group.
    fn engine_order(&self, types: &[usize], xs: &[f64], u: &[usize]) -> Vec<usize> {
        let nt = self.tiers.len();
        let class = |l: usize, c: usize| &xs[(l * 3 + c) * nt..(l * 3 + c + 1) * nt];
        let mut groups: BTreeMap<_, Vec<_>> = BTreeMap::new();
        let mut cost = Vec::with_capacity(types.len());
        let np = self.cm.mv.num_paths();
        for (l, &tid) in types.iter().enumerate() {
            let tier = |c| class(l, c).iter().position(|&v| v > 0.5);
            groups.entry((tid, tier(0), tier(1))).or_default().push(l);
            let read = self.type_terms[tid].read[2];
            let kv = class(l, 2)
                .iter()
                .enumerate()
                .map(|(t, f)| f * self.canonical_weight(read, 2, t, 0))
                .sum::<f64>();
            let paths = u[l * np..(l + 1) * np].iter().map(|&j| xs[j]).sum::<f64>();
            cost.push(kv + CANON_RANK_US * paths);
        }

        let mut order: Vec<_> = (0..types.len()).collect();
        for slots in groups.values() {
            let mut sources = slots.clone();
            sources.sort_by(|&a, &b| {
                cost[a].total_cmp(&cost[b]).then_with(|| {
                    class(a, 2)
                        .partial_cmp(class(b, 2))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
            });
            for (&slot, src) in slots.iter().zip(sources) {
                order[slot] = src;
            }
        }
        order
    }

    /// Standard per-stage exact MILP (used for `Mode::Engine` and as fallback for `Mode::Hal`
    /// when a machine has more than 5 latency paths).
    fn solve_stage_milp_standard(
        &self,
        slice: &[usize],
        has_emb: bool,
        has_head: bool,
        fix: Option<&EngineFix>,
    ) -> Result<Option<StageSolution>, CostError> {
        Ok(self
            .solve_stage_canon(slice, has_emb, has_head, fix)?
            .map(|(sol, _)| sol))
    }

    /// The per-layer stage MILP, with its canonical cost (premium included).
    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        clippy::cast_precision_loss
    )]
    fn solve_stage_canon(
        &self,
        slice: &[usize],
        has_emb: bool,
        has_head: bool,
        fix: Option<&EngineFix>,
    ) -> Result<Option<(StageSolution, f64)>, CostError> {
        let mv = &self.cm.mv;
        let (nl, nt, np) = (slice.len(), self.tiers.len(), mv.num_paths());
        let engine = self.mode == Mode::Engine;
        let mut pb = Milp::default();

        let mut x = Vec::with_capacity(nl * 3 * nt);
        for _ in 0..nl {
            for c in 0..3 {
                let int = engine && c < 2;
                for t in 0..nt {
                    x.push(pb.add_column_with_integrality(0.0, 0.0..=self.tier_hi[t][c], int));
                }
            }
        }
        // Canonical weights (decision 0017): later layers of the stage spill first.
        for (l, &tid) in slice.iter().enumerate() {
            let read = self.type_terms[tid].read;
            for c in 0..3 {
                for t in 0..nt {
                    let w = self.canonical_weight(read[c], c, t, nl - 1 - l);
                    pb.set_canon(x[(l * 3 + c) * nt + t], w);
                }
            }
        }
        let z: Vec<_> = (0..nl).map(|_| pb.add_column(1.0, 0.0..)).collect();
        let u: Vec<_> = (0..nl * np)
            .map(|_| pb.add_column_with_integrality(0.0, 0.0..=1.0, true))
            .collect();
        // Canonical charge per path a layer uses, as in the aggregated model; later layers are
        // cheaper, so they take the extra paths first.
        #[allow(clippy::cast_precision_loss)]
        for (l, cols) in u.chunks(np).enumerate() {
            for &col in cols {
                pb.set_canon(col, CANON_RANK_US * (1.0 + CANON_POS * (nl - 1 - l) as f64));
            }
        }
        let mut col_count = nl * 3 * nt + nl + nl * np;

        let xh_base = col_count;
        let xh: Vec<_> = if has_head {
            col_count += nt;
            (0..nt)
                .map(|t| {
                    let col = pb.add_column_with_integrality(0.0, 0.0..=self.weight_hi[t], engine);
                    pb.set_canon(col, self.canonical_weight(self.head_bytes, 0, t, 0));
                    col
                })
                .collect()
        } else {
            Vec::new()
        };
        let zh = has_head.then(|| {
            col_count += 1;
            pb.add_column(1.0, 0.0..)
        });
        let need_xe_vars = has_emb && !self.tied_shared;
        let xe_base = col_count;
        let xe: Vec<_> = if need_xe_vars {
            col_count += nt;
            (0..nt)
                .map(|t| {
                    let col = pb.add_column_with_integrality(0.0, 0.0..=self.weight_hi[t], engine);
                    pb.set_canon(col, self.canonical_weight(0.0, 0, t, nl));
                    col
                })
                .collect()
        } else {
            Vec::new()
        };
        let has_draft = has_head && self.drafter.is_some();
        let xd_base = col_count;
        let xd: Vec<_> = if has_draft {
            (0..nt)
                .map(|t| {
                    let hi = self.weight_hi[t].min(self.tier_hi[t][2]);
                    let col = pb.add_column_with_integrality(0.0, 0.0..=hi, engine);
                    let read = self
                        .drafter
                        .as_ref()
                        .map_or(0.0, |(dt, _)| dt.read.iter().sum());
                    pb.set_canon(col, self.canonical_weight(read, 0, t, nl + 1));
                    col
                })
                .collect()
        } else {
            Vec::new()
        };
        let zd = has_draft.then(|| pb.add_column(1.0, 0.0..));
        let xi = |l: usize, c: usize, t: usize| x[(l * 3 + c) * nt + t];

        let mut row = Vec::with_capacity(3 * nt + 2);
        for (l, &tid) in slice.iter().enumerate() {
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

        // Symmetry breaking between identical layers in this stage.
        let n_types = self.type_terms.len();
        let mut prev: Vec<Option<usize>> = vec![None; n_types];
        for (l, &tid) in slice.iter().enumerate() {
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
                    // The later layer uses the slow path first, as the canonical weights prefer.
                    pb.add_row(0.0.., [(u[l * np + p0], 1.0), (u[m * np + p0], -1.0)]);
                }
            }
            prev[tid] = Some(l);
        }

        if let Some(zh_col) = zh {
            row.clear();
            for &c in &xh {
                row.push((c, 1.0));
            }
            pb.add_row(1.0..=1.0, &row);
            pb.add_row(self.head_comp * US.., [(zh_col, 1.0)]);
            row.clear();
            row.push((zh_col, 1.0));
            for (t, &c) in xh.iter().enumerate() {
                row.push((c, -self.head_bytes * self.tier_read_cost[t][0] * US));
            }
            pb.add_row(0.0.., &row);
        }
        if need_xe_vars {
            row.clear();
            for &c in &xe {
                row.push((c, 1.0));
            }
            pb.add_row(1.0..=1.0, &row);
        }
        if let (Some((dt, own_head)), Some(zd_col)) = (&self.drafter, zd) {
            let k = self.spec_k;
            row.clear();
            for &c in &xd {
                row.push((c, 1.0));
            }
            pb.add_row(1.0..=1.0, &row);
            let head_comp = if *own_head { 0.0 } else { self.head_comp };
            pb.add_row(k * (dt.t_comp + head_comp) * US.., [(zd_col, 1.0)]);
            for pi in 0..np {
                row.clear();
                row.push((zd_col, 1.0));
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
                row.push((zd_col, 1.0));
                for &t in &self.node_tiers[ni] {
                    row.push((xd[t], -k * dt.read.iter().sum::<f64>() * k_us));
                }
                pb.add_row(0.0.., &row);
            }
        }

        for t in 0..nt {
            let limit = self.tier_limits[t];
            row.clear();
            for (l, &tid) in slice.iter().enumerate() {
                let lt = &self.type_terms[tid];
                for c in 0..3 {
                    row.push((xi(l, c, t), lt.stored[c] / limit));
                }
            }
            if has_head {
                row.push((xh[t], self.head_bytes / limit));
            }
            if need_xe_vars {
                row.push((xe[t], self.emb_bytes / limit));
            }
            if has_draft && let Some((dt, _)) = &self.drafter {
                row.push((xd[t], dt.stored.iter().sum::<f64>() / limit));
            }
            pb.add_row(..=CAP_RHS, &row);
        }

        if let Some(f) = fix {
            for (l, &(tw, te)) in f.layers.iter().enumerate() {
                for t in 0..nt {
                    pb.fix_column(xi(l, 0, t), f64::from(u8::from(t == tw)));
                    pb.fix_column(xi(l, 1, t), f64::from(u8::from(t == te)));
                }
            }
            // Layers of one type with the same fixed tiers are interchangeable: any permutation
            // of their paths and KV shares keeps every time and capacity row. The position
            // premium (1 + CANON_POS * from_end) is larger for earlier layers, so the canonical
            // optimum lists them in nondecreasing base canonical cost (rearrangement). These rows
            // keep that optimum and drop its symmetric copies.
            let cost_row = |l: usize, sign: f64, row: &mut Vec<(usize, f64)>| {
                let read = self.type_terms[slice[l]].read[2];
                for t in 0..nt {
                    row.push((xi(l, 2, t), sign * self.canonical_weight(read, 2, t, 0)));
                }
                for pi in 0..np {
                    row.push((u[l * np + pi], sign * CANON_RANK_US));
                }
            };
            let mut last: Vec<Option<(usize, usize, usize)>> = vec![None; self.type_terms.len()];
            for (l, &(tw, te)) in f.layers.iter().enumerate() {
                let tid = slice[l];
                if let Some((m, mw, me)) = last[tid]
                    && (mw, me) == (tw, te)
                {
                    row.clear();
                    cost_row(l, 1.0, &mut row);
                    cost_row(m, -1.0, &mut row);
                    pb.add_symmetry_row(0.0.., &row);
                }
                last[tid] = Some((l, tw, te));
            }
            for (cols, tier) in [(&xh, f.head), (&xe, f.emb), (&xd, f.draft)] {
                if let Some(tier) = tier {
                    for (t, &col) in cols.iter().enumerate() {
                        pb.fix_column(col, f64::from(u8::from(t == tier)));
                    }
                }
            }
        }
        let Some((xs, obj_us, gap)) = cache::point(&pb, None)? else {
            return Ok(None);
        };
        let canon: f64 = pb.canon.iter().zip(&xs).map(|(c, v)| c * v).sum();
        let gap = fix.map_or(gap, |f| gap.max(f.gap));
        let order = if engine {
            self.engine_order(slice, &xs, &u)
        } else {
            (0..nl).collect()
        };
        let mut layers = Vec::with_capacity(nl);
        for l in order {
            let get = |c: usize| self.to_fractions(&xs[(l * 3 + c) * nt..(l * 3 + c + 1) * nt]);
            layers.push(Arc::new([get(0), get(1), get(2)]));
        }
        let head = has_head.then(|| self.to_fractions(&xs[xh_base..xh_base + nt]));
        let emb = if need_xe_vars {
            Some(self.to_fractions(&xs[xe_base..xe_base + nt]))
        } else if has_emb {
            self.tied_emb_fraction(slice, &layers, head.as_ref())
        } else {
            None
        };
        let draft = has_draft.then(|| self.to_fractions(&xs[xd_base..xd_base + nt]));
        Ok(Some((
            StageSolution {
                layers,
                head,
                emb,
                draft,
                obj_us,
                gap,
            },
            canon,
        )))
    }

    fn solve_stage_milp(
        &self,
        slice: &[usize],
        has_emb: bool,
        has_head: bool,
    ) -> Result<Option<StageSolution>, CostError> {
        if self.mode == Mode::Hal
            && let AggregatedSolve::Solved(res) =
                self.solve_stage_milp_hal_aggregated(slice, has_emb, has_head)?
        {
            return Ok(res);
        }
        if self.mode == Mode::Engine && !engine_counts_off() {
            return match self.engine_counts(slice, has_emb, has_head)? {
                EngineCounts::Fixed(fixes) => {
                    self.solve_engine_fixes(slice, has_emb, has_head, &fixes)
                }
                EngineCounts::Infeasible => Ok(None),
                EngineCounts::Fallback => {
                    self.solve_stage_milp_standard(slice, has_emb, has_head, None)
                }
            };
        }
        self.solve_stage_milp_standard(slice, has_emb, has_head, None)
    }

    /// Engine mode with identical layers grouped (#365). The per-layer MILP has one binary per
    /// layer, class and tier, so identical layers make it highly symmetric. Here a layer type
    /// gets one integer count per whole-layer choice `(weights tier, expert tier, paths)`, with
    /// its KV cache shares summed over the group. The time rows are convex in the shares, so
    /// spreading a group's KV evenly is as fast as any split, and the grouped time optimum is
    /// the per-layer one. The canonical pass picks among equal times by the same weights,
    /// without the per-layer position premium. The chosen groups are then laid out in the order
    /// the per-layer symmetry rows enforce (weights and expert tier, then fewer paths first),
    /// and the per-layer MILP, with every integer fixed, gives the exact canonical vertex.
    #[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
    fn engine_counts(
        &self,
        slice: &[usize],
        has_emb: bool,
        has_head: bool,
    ) -> Result<EngineCounts, CostError> {
        let (nt, np) = (self.tiers.len(), self.cm.mv.num_paths());
        if np > 5 {
            return Ok(EngineCounts::Fallback);
        }
        let n_types = self.type_terms.len();
        let mut counts = vec![0usize; n_types];
        for &tid in slice {
            counts[tid] += 1;
        }
        // With several layer types, the per-layer position premium can break a tie between
        // types (which type's layers get the fast tier) that counts per type cannot see, so
        // the grouped choice could differ from the per-layer canonical one.
        if counts.iter().filter(|&&c| c > 0).count() > 1 {
            return Ok(EngineCounts::Fallback);
        }
        // A class neither stored nor read sits on the first tier that allows it: only the
        // canonical rank prices it, so the per-layer MILP picks that tier too.
        let choices = |tid: usize, c: usize| -> Vec<usize> {
            let lt = &self.type_terms[tid];
            let ok = (0..nt).filter(move |&t| self.tier_hi[t][c] > 0.0);
            if lt.stored[c] == 0.0 && lt.read[c] == 0.0 {
                ok.take(1).collect()
            } else {
                ok.collect()
            }
        };
        let coef = |tid: usize, c: usize, t: usize| {
            self.type_terms[tid].read[c] * self.tier_read_cost[t][c] * US
        };
        let mut pb = Milp::default();
        let mut cap: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nt];
        // (type, weights tier, expert tier, count column)
        let mut groups: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut row = Vec::with_capacity(3 * nt + 4);
        for (tid, &cnt) in counts.iter().enumerate() {
            if cnt == 0 {
                continue;
            }
            let lt = &self.type_terms[tid];
            let cnt_f = cnt as f64;
            let kv_tiers = choices(tid, 2);
            let mut sum = Vec::new();
            for &tw in &choices(tid, 0) {
                for &te in &choices(tid, 1) {
                    let mut forced = 0u32;
                    for (c, t) in [(0, tw), (1, te)] {
                        if coef(tid, c, t) != 0.0 {
                            forced |= 1 << self.tier_path[t];
                        }
                    }
                    for mask in 0..(1u32 << np) {
                        if mask & forced != forced {
                            continue;
                        }
                        let kv: Vec<usize> = kv_tiers
                            .iter()
                            .copied()
                            .filter(|&t| {
                                coef(tid, 2, t) == 0.0 || mask >> self.tier_path[t] & 1 == 1
                            })
                            .collect();
                        if kv.is_empty() {
                            continue;
                        }
                        let m = pb.add_column_with_integrality(0.0, 0.0..=cnt_f, true);
                        pb.set_canon(
                            m,
                            self.canonical_weight(lt.read[0], 0, tw, 0)
                                + self.canonical_weight(lt.read[1], 1, te, 0)
                                + CANON_RANK_US * f64::from(mask.count_ones()),
                        );
                        sum.push((m, 1.0));
                        let z = pb.add_column(1.0, 0.0..);
                        let kv_cols: Vec<(usize, usize)> = kv
                            .iter()
                            .map(|&t| {
                                let col = pb.add_column(0.0, 0.0..=cnt_f);
                                pb.set_canon(col, self.canonical_weight(lt.read[2], 2, t, 0));
                                (t, col)
                            })
                            .collect();
                        groups.push((tid, tw, te, m));
                        row.clear();
                        row.push((m, -1.0));
                        row.extend(kv_cols.iter().map(|&(_, col)| (col, 1.0)));
                        pb.add_row(0.0..=0.0, &row);
                        pb.add_row(0.0.., [(z, 1.0), (m, -(lt.t_comp * US))]);
                        for pi in 0..np {
                            row.clear();
                            row.push((z, 1.0));
                            let mut on_m = 0.0;
                            if mask >> pi & 1 == 1 {
                                on_m += self.path_lat_us[pi];
                            }
                            for (c, t) in [(0, tw), (1, te)] {
                                if self.tier_path[t] == pi {
                                    on_m += coef(tid, c, t);
                                }
                            }
                            if on_m != 0.0 {
                                row.push((m, -on_m));
                            }
                            for &(t, col) in &kv_cols {
                                if self.tier_path[t] == pi && coef(tid, 2, t) != 0.0 {
                                    row.push((col, -coef(tid, 2, t)));
                                }
                            }
                            if row.len() > 1 {
                                pb.add_row(0.0.., &row);
                            }
                        }
                        for (ni, &k_us) in self.node_k_us.iter().enumerate() {
                            let tiers = &self.node_tiers[ni];
                            if tiers.is_empty() {
                                continue;
                            }
                            row.clear();
                            row.push((z, 1.0));
                            let on_m: f64 = [(0, tw), (1, te)]
                                .iter()
                                .filter(|(_, t)| tiers.contains(t))
                                .map(|&(c, _)| lt.read[c] * k_us)
                                .sum();
                            if on_m != 0.0 {
                                row.push((m, -on_m));
                            }
                            for &(t, col) in &kv_cols {
                                if tiers.contains(&t) && lt.read[2] != 0.0 {
                                    row.push((col, -lt.read[2] * k_us));
                                }
                            }
                            if row.len() > 1 {
                                pb.add_row(0.0.., &row);
                            }
                        }
                        // One entry per column and row: weights and experts may share a tier.
                        for t in [tw, te] {
                            let stored: f64 = [(0, tw), (1, te)]
                                .iter()
                                .filter(|&&(_, tc)| tc == t)
                                .map(|&(c, _)| lt.stored[c])
                                .sum();
                            if stored != 0.0 && !cap[t].iter().any(|&(col, _)| col == m) {
                                cap[t].push((m, stored / self.tier_limits[t]));
                            }
                        }
                        for &(t, col) in &kv_cols {
                            if lt.stored[2] != 0.0 {
                                cap[t].push((col, lt.stored[2] / self.tier_limits[t]));
                            }
                        }
                    }
                }
            }
            if sum.is_empty() {
                return Ok(EngineCounts::Infeasible);
            }
            pb.add_row(cnt_f..=cnt_f, &sum);
        }
        let single = |pb: &mut Milp, hi: &dyn Fn(usize) -> f64, canon: &dyn Fn(usize) -> f64| {
            (0..nt)
                .map(|t| {
                    let col = pb.add_column_with_integrality(0.0, 0.0..=hi(t), true);
                    pb.set_canon(col, canon(t));
                    col
                })
                .collect::<Vec<_>>()
        };
        let xh = if has_head {
            single(&mut pb, &|t| self.weight_hi[t], &|t| {
                self.canonical_weight(self.head_bytes, 0, t, 0)
            })
        } else {
            Vec::new()
        };
        let need_xe = has_emb && !self.tied_shared;
        let xe = if need_xe {
            single(&mut pb, &|t| self.weight_hi[t], &|t| {
                self.canonical_weight(0.0, 0, t, 0)
            })
        } else {
            Vec::new()
        };
        let has_draft = has_head && self.drafter.is_some();
        let xd = if has_draft {
            let read = self
                .drafter
                .as_ref()
                .map_or(0.0, |(dt, _)| dt.read.iter().sum());
            single(
                &mut pb,
                &|t| self.weight_hi[t].min(self.tier_hi[t][2]),
                &|t| self.canonical_weight(read, 0, t, 0),
            )
        } else {
            Vec::new()
        };
        if has_head {
            let zh = pb.add_column(1.0, 0.0..);
            pb.add_row(1.0..=1.0, xh.iter().map(|&c| (c, 1.0)).collect::<Vec<_>>());
            pb.add_row(self.head_comp * US.., [(zh, 1.0)]);
            row.clear();
            row.push((zh, 1.0));
            for (t, &c) in xh.iter().enumerate() {
                row.push((c, -self.head_bytes * self.tier_read_cost[t][0] * US));
            }
            pb.add_row(0.0.., &row);
        }
        if need_xe {
            pb.add_row(1.0..=1.0, xe.iter().map(|&c| (c, 1.0)).collect::<Vec<_>>());
        }
        if let Some((dt, own_head)) = self.drafter.as_ref().filter(|_| has_draft) {
            let zd = pb.add_column(1.0, 0.0..);
            let k = self.spec_k;
            pb.add_row(1.0..=1.0, xd.iter().map(|&c| (c, 1.0)).collect::<Vec<_>>());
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
        for (t, cap_row) in cap.iter_mut().enumerate() {
            let limit = self.tier_limits[t];
            if has_head {
                cap_row.push((xh[t], self.head_bytes / limit));
            }
            if need_xe {
                cap_row.push((xe[t], self.emb_bytes / limit));
            }
            if has_draft && let Some((dt, _)) = &self.drafter {
                cap_row.push((xd[t], dt.stored.iter().sum::<f64>() / limit));
            }
            pb.add_row(..=CAP_RHS, &*cap_row);
        }

        let Some((xs, time_us, gap)) = cache::point(&pb, None)? else {
            return Ok(EngineCounts::Infeasible);
        };
        let Some(found) =
            Self::near_ties(&pb, &xs, time_us, &groups, [&xh, &xe, &xd], slice.len())?
        else {
            return Ok(EngineCounts::Fallback);
        };
        let mut fixes = Vec::with_capacity(found.len() + 1);
        for (x, g) in std::iter::once((xs, gap)).chain(found) {
            let tier_of = |cols: &[usize]| cols.iter().position(|&c| x[c] > 0.5);
            // Lay the groups out per type in the order the per-layer symmetry rows enforce:
            // nondecreasing `nt * weights tier + expert tier`.
            let mut per_type: Vec<BTreeMap<usize, usize>> = vec![BTreeMap::new(); n_types];
            for &(tid, tw, te, m) in &groups {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let n = x[m].round() as usize;
                *per_type[tid].entry(tw * nt + te).or_default() += n;
            }
            let mut queues: Vec<std::vec::IntoIter<(usize, usize)>> = per_type
                .into_iter()
                .map(|g| {
                    g.into_iter()
                        .flat_map(|(key, n)| std::iter::repeat_n((key / nt, key % nt), n))
                        .collect::<Vec<_>>()
                        .into_iter()
                })
                .collect();
            let mut layers = Vec::with_capacity(slice.len());
            for &tid in slice {
                let Some(choice) = queues[tid].next() else {
                    return Err(CostError::Solver(
                        "engine counts: counts do not cover the stage".into(),
                    ));
                };
                layers.push(choice);
            }
            fixes.push(EngineFix {
                layers,
                head: if has_head { tier_of(&xh) } else { None },
                emb: if need_xe { tier_of(&xe) } else { None },
                draft: if has_draft { tier_of(&xd) } else { None },
                gap: g,
            });
        }
        Ok(EngineCounts::Fixed(fixes))
    }

    /// Solve the per-layer MILP with each candidate choice fixed and keep the lowest canonical
    /// cost, premium included: the per-layer optimum is one of them ([`Self::near_ties`]). Two
    /// candidates at the same cost, or one the fixed solve cannot place (a capacity row met
    /// only within the solver's tolerance), leave the choice to the per-layer MILP.
    fn solve_engine_fixes(
        &self,
        slice: &[usize],
        has_emb: bool,
        has_head: bool,
        fixes: &[EngineFix],
    ) -> Result<Option<StageSolution>, CostError> {
        let reference = || self.solve_stage_milp_standard(slice, has_emb, has_head, None);
        let mut best: Option<(f64, StageSolution)> = None;
        let mut tied = false;
        for f in fixes {
            let (sol, canon) = match self.solve_stage_canon(slice, has_emb, has_head, Some(f)) {
                Ok(Some(found)) => found,
                Ok(None) | Err(CostError::Solver(_)) => return reference(),
                Err(e) => return Err(e),
            };
            match &best {
                Some((b, _)) if canon > *b + TIE_US * b.abs().max(1.0) => {}
                Some((b, _)) if canon >= *b - TIE_US * b.abs().max(1.0) => tied = true,
                _ => {
                    tied = false;
                    best = Some((canon, sol));
                }
            }
        }
        if tied {
            return reference();
        }
        Ok(best.map(|(_, sol)| sol))
    }

    /// Other time-optimal integer choices of the grouped model whose canonical cost comes close
    /// enough to the best that the per-layer position premium could prefer them (#479). The
    /// grouped objective is the per-layer one without the premium `CANON_POS · from_end`, which
    /// adds at most `CANON_POS · (layers + 1)` of any placement's cost, so a choice beyond that
    /// margin never wins per layer. Each is found by a grouped MILP with time held at the
    /// optimum, canonical cost within the margin and every earlier choice excluded, cheapest
    /// first. `None` past [`MAX_NEAR_TIES`]: the caller solves the per-layer MILP.
    ///
    /// A choice differs in some weights/expert tier count or in the head, embedding or
    /// drafter tier. The stage has one layer type and a fixed layer count, so a different
    /// count vector raises some count: one binary per count excludes a choice.
    #[allow(clippy::cast_precision_loss, clippy::type_complexity)]
    fn near_ties(
        pb: &Milp,
        xs: &[f64],
        time_us: f64,
        groups: &[(usize, usize, usize, usize)],
        singles: [&[usize]; 3],
        layers: usize,
    ) -> Result<Option<Vec<(Vec<f64>, f64)>>, CostError> {
        let best: f64 = pb.canon.iter().zip(xs).map(|(c, v)| c * v).sum();
        let mut rb = pb.clone();
        let time_cols: Vec<_> = (0..pb.time.len())
            .filter(|&j| pb.time[j] != 0.0)
            .map(|j| (j, pb.time[j]))
            .collect();
        rb.add_row(
            ..=time_us * (1.0 + CANON_REL_SLACK) + CANON_ABS_SLACK_US,
            time_cols,
        );
        let margin =
            best.abs() * (CANON_POS * (layers + 1) as f64 + CANON_REL_SLACK) + CANON_ABS_SLACK_US;
        let canon_cols: Vec<_> = (0..pb.canon.len())
            .filter(|&j| pb.canon[j] != 0.0)
            .map(|j| (j, pb.canon[j]))
            .collect();
        rb.add_row(..=best + margin, canon_cols);
        let mut keys: BTreeMap<(usize, usize, usize), Vec<usize>> = BTreeMap::new();
        for &(tid, tw, te, m) in groups {
            keys.entry((tid, tw, te)).or_default().push(m);
        }
        let mut found: Vec<(Vec<f64>, f64)> = Vec::new();
        let exclude = |rb: &mut Milp, x: &[f64]| -> bool {
            let mut differ = Vec::new();
            for cols in keys.values() {
                let now: f64 = cols.iter().map(|&m| x[m].round()).sum();
                let hi: f64 = cols
                    .iter()
                    .map(|&m| pb.hi[m])
                    .sum::<f64>()
                    .min(layers as f64);
                if now >= hi {
                    continue;
                }
                // up = 1 forces this count above its value.
                let up = rb.add_column_with_integrality(0.0, 0.0..=1.0, true);
                let mut row: Vec<(usize, f64)> = cols.iter().map(|&m| (m, 1.0)).collect();
                row.push((up, -(now + 1.0)));
                rb.add_row(0.0.., row);
                differ.push((up, 1.0));
            }
            for cols in singles {
                for &c in cols {
                    if x[c] < 0.5 {
                        differ.push((c, 1.0));
                    }
                }
            }
            if differ.is_empty() {
                return false;
            }
            rb.add_row(1.0.., differ);
            true
        };
        if !exclude(&mut rb, xs) {
            return Ok(Some(found));
        }
        loop {
            let Some(sol) = solve_mip(&rb, true, None)? else {
                return Ok(Some(found));
            };
            if found.len() == MAX_NEAR_TIES {
                return Ok(None);
            }
            let x: Vec<f64> = sol.x[..pb.time.len()].to_vec();
            let more = exclude(&mut rb, &x);
            found.push((x, sol.gap));
            if !more {
                return Ok(Some(found));
            }
        }
    }

    fn constant(&self) -> Result<f64, CostError> {
        let mut c: f64 = self
            .layer_types
            .iter()
            .map(|&tid| self.type_terms[tid].t_const)
            .sum();
        c += self.norms.stage(true, true);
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
        let mut stage_cache = StageMilpCache::new();
        self.place_for_stages_cached(plan_override, eval_state, &mut stage_cache)
    }

    // Only for an empty cache, before the first placement of a split.
    // Preflight all stages in order. The caller still owns the first
    // solve and any errors. A failed helper leaves a cache miss, so the
    // ordinary placement loop will encounter it in its original order.
    pub(crate) fn prime_stages(
        &self,
        sizes: &[u32],
        cache: &mut StageMilpCache,
        slots: usize,
    ) -> Result<(), CostError> {
        if slots == 0 || sizes.len() < 2 || !cache.is_empty() {
            return Ok(());
        }
        let types = self.layer_types;
        let mut start = 0;
        let mut keys = Vec::new();
        for (i, &count) in sizes.iter().enumerate() {
            let layers = &types[start..start + count as usize];
            start += count as usize;
            let (has_emb, has_head) = (i == 0, i + 1 == sizes.len());
            if !self.stage_feasible_precheck(layers, has_emb, has_head) {
                return Ok(());
            }
            if keys.len() <= slots {
                let key = StageMilpKey {
                    types: layers.to_vec(),
                    has_emb,
                    has_head,
                };
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
        let solve = |k: &StageMilpKey| self.solve_stage_milp(&k.types, k.has_emb, k.has_head);
        std::thread::scope(|scope| {
            let mut jobs = Vec::new();
            for key in &keys[1..] {
                let Ok(job) = std::thread::Builder::new().spawn_scoped(scope, move || solve(key))
                else {
                    break;
                };
                jobs.push((key, job));
            }
            let first = solve(&keys[0]);
            for (key, job) in jobs {
                if let Ok(Ok(Some(sol))) = job.join() {
                    cache.insert(key.clone(), Some(sol));
                }
            }
            cache.insert(keys[0].clone(), first?);
            Ok(())
        })
    }

    /// Place `plan_override`, reusing solved per-stage MILP results in `stage_cache` across
    /// identical stages and rebalance rounds.
    pub(crate) fn place_for_stages_cached(
        &self,
        plan_override: &Plan,
        eval_state: &State,
        stage_cache: &mut StageMilpCache,
    ) -> Result<Option<Placed>, CostError> {
        Ok(self
            .trial_for_stages(plan_override, eval_state, stage_cache)?
            .map(Trial::finish))
    }

    // Multiple tensors (Q, K, V, norms) may share one class. Clone its
    // fractions only once when building a row.
    fn layer_row(
        layer: &super::inventory::Layer,
        fracs: &[Fractions; 3],
    ) -> BTreeMap<String, Fractions> {
        let mut classes: BTreeMap<String, Fractions> = BTreeMap::new();
        for t in &layer.tensors {
            if t.shard != Shard::Expert {
                let name = super::step::class_name(t.class);
                if !classes.contains_key(name) {
                    classes.insert(name.to_owned(), fracs[0].clone());
                }
            }
        }
        classes.insert("expert".into(), fracs[1].clone());
        classes.insert("kv".into(), fracs[2].clone());
        classes
    }

    fn solve_stages(
        &self,
        sizes: &[u32],
        stage_cache: &mut StageMilpCache,
    ) -> Result<Option<Vec<StageMilpKey>>, CostError> {
        let layer_types = self.layer_types;
        let last = sizes.len() - 1;

        let mut start = 0usize;
        for (s, &n) in sizes.iter().enumerate() {
            let slice = &layer_types[start..start + n as usize];
            start += n as usize;
            if !self.stage_feasible_precheck(slice, s == 0, s == last) {
                return Ok(None);
            }
        }

        // Stages share no variables or capacity rows: solve each unique stage once and cache.
        let mut stage_keys: Vec<StageMilpKey> = Vec::with_capacity(sizes.len());
        start = 0;
        for (s, &n) in sizes.iter().enumerate() {
            let slice = &layer_types[start..start + n as usize];
            start += n as usize;
            let key = StageMilpKey {
                types: slice.to_vec(),
                has_emb: s == 0,
                has_head: s == last,
            };
            if !stage_cache.contains_key(&key) {
                let sol = self.solve_stage_milp(slice, key.has_emb, key.has_head)?;
                if sol.is_none() {
                    stage_cache.insert(key, None);
                    return Ok(None);
                }
                stage_cache.insert(key.clone(), sol);
            } else if stage_cache[&key].is_none() {
                return Ok(None);
            }
            stage_keys.push(key);
        }
        Ok(Some(stage_keys))
    }

    pub(super) fn trial_for_stages(
        &self,
        plan_override: &Plan,
        eval_state: &State,
        stage_cache: &mut StageMilpCache,
    ) -> Result<Option<Trial>, CostError> {
        let nl = self.cm.model.layers.len();
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan_override.stages(nl as u32)?;
        let Some(stage_keys) = self.solve_stages(&sizes, stage_cache)? else {
            return Ok(None);
        };

        let mut fun = 0.0;
        let mut mip_gap: f64 = 0.0;
        let mut layer_placement = BTreeMap::new();
        let mut placement = plan_override.placement.clone();
        let mut layer_idx = 0usize;
        // For hand-built inventories with unusual layer numbering, preserve
        // the original map insertion and lookup semantics.
        let dense = self
            .cm
            .model
            .layers
            .iter()
            .enumerate()
            .all(|(i, l)| l.index as usize == i);
        let mut representatives = Vec::with_capacity(nl);
        let mut last = None;
        let mut rep = 0;
        for key in &stage_keys {
            let sol = stage_cache[key].as_ref().expect("stage solved");
            fun += sol.obj_us;
            mip_gap = mip_gap.max(sol.gap);
            for fracs in &sol.layers {
                let layer = &self.cm.model.layers[layer_idx];
                if dense {
                    // Each shared row comes from a single mask of a single layer
                    // type. All of its tensors and fractions are identical.
                    if last.is_some_and(|prev| Arc::ptr_eq(prev, fracs)) {
                        representatives.push(rep);
                        layer_idx += 1;
                        continue;
                    }
                    last = Some(fracs);
                    rep = layer.index;
                    representatives.push(rep);
                }
                layer_placement.insert(layer.index.to_string(), Self::layer_row(layer, fracs));
                layer_idx += 1;
            }
            if let Some(head) = &sol.head {
                placement.insert("lm_head".into(), head.clone());
            }
            if let Some(emb) = &sol.emb {
                placement.insert("embedding".into(), emb.clone());
            }
            if let Some(draft) = &sol.draft {
                placement.insert("draft".into(), draft.clone());
            }
        }
        let placed = Plan {
            layer_placement,
            placement,
            default_placement: Some([(self.tiers[0].clone(), 1.0)].into_iter().collect()),
            expert_tiers: None,
            ..plan_override.clone()
        };
        let step = self.cm.step_with_representatives(
            &placed,
            eval_state,
            self.mode == Mode::Hal,
            self.emax_cache,
            &representatives,
        )?;
        let objective_s = fun / US + self.constant()?;
        Ok(Some(Trial {
            placed: Placed {
                plan: placed,
                step,
                objective_s,
                mip_gap,
            },
            representatives,
        }))
    }
}

/// A per-stage placement problem in solver-neutral form, with a time objective and a canonical
/// one. Its methods mirror `RowProblem`'s, so the stage builders read the same; the canonical
/// pass ([`solve_canonical`]) fixes columns, binds rows and swaps objectives, then recomputes the
/// final vertex from these exact coefficients ([`exact_vertex`]).
#[derive(Clone, Default)]
pub(crate) struct Milp {
    pub(crate) time: Vec<f64>,
    pub(crate) canon: Vec<f64>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    int: Vec<bool>,
    rows: Vec<MilpRow>,
}

#[derive(Clone)]
struct MilpRow {
    lo: f64,
    hi: f64,
    coefs: Vec<(usize, f64)>,
    /// Breaks symmetry between interchangeable layers for the integer solves only: dropped once
    /// the integers are fixed, so the time-optimal face and the canonical vertex are those of
    /// the problem without it (a tight symmetry row can carry a dual and narrow the face).
    symmetry: bool,
}

fn bounds<R: RangeBounds<f64>>(r: &R) -> (f64, f64) {
    let lo = match r.start_bound() {
        Bound::Included(&v) | Bound::Excluded(&v) => v,
        Bound::Unbounded => f64::NEG_INFINITY,
    };
    let hi = match r.end_bound() {
        Bound::Included(&v) | Bound::Excluded(&v) => v,
        Bound::Unbounded => f64::INFINITY,
    };
    (lo, hi)
}

impl MilpRow {
    fn activity(&self, x: &[f64]) -> (f64, f64) {
        let (mut act, mut mag) = (0.0, 0.0);
        for &(j, a) in &self.coefs {
            act += a * x[j];
            mag += (a * x[j]).abs();
        }
        (act, mag)
    }

    /// The bound this row is held at by `x`, if it is tight there.
    #[allow(clippy::float_cmp)] // equal bounds are copied, not computed
    fn tight_bound(&self, x: &[f64]) -> Option<f64> {
        if self.lo == self.hi {
            return Some(self.lo);
        }
        let (act, mag) = self.activity(x);
        let tol = TIGHT * (1.0 + mag);
        if self.lo.is_finite() && (act - self.lo).abs() <= tol {
            Some(self.lo)
        } else if self.hi.is_finite() && (act - self.hi).abs() <= tol {
            Some(self.hi)
        } else {
            None
        }
    }
}

impl Milp {
    pub(crate) fn add_column<R: RangeBounds<f64>>(&mut self, time: f64, range: R) -> usize {
        self.add_column_with_integrality(time, range, false)
    }

    pub(crate) fn add_column_with_integrality<R: RangeBounds<f64>>(
        &mut self,
        time: f64,
        range: R,
        int: bool,
    ) -> usize {
        let (lo, hi) = bounds(&range);
        self.time.push(time);
        self.canon.push(0.0);
        self.lo.push(lo);
        self.hi.push(hi);
        self.int.push(int);
        self.time.len() - 1
    }

    pub(crate) fn set_canon(&mut self, col: usize, weight: f64) {
        self.canon[col] = weight;
    }

    pub(crate) fn add_row<R: RangeBounds<f64>, C: AsRef<[(usize, f64)]>>(
        &mut self,
        range: R,
        coefs: C,
    ) {
        let (lo, hi) = bounds(&range);
        let coefs = coefs.as_ref().to_vec();
        self.rows.push(MilpRow {
            lo,
            hi,
            coefs,
            symmetry: false,
        });
    }

    /// A row of `add_row`'s kind that only breaks symmetry: see [`MilpRow::symmetry`].
    fn add_symmetry_row<R: RangeBounds<f64>, C: AsRef<[(usize, f64)]>>(
        &mut self,
        range: R,
        coefs: C,
    ) {
        self.add_row(range, coefs);
        if let Some(row) = self.rows.last_mut() {
            row.symmetry = true;
        }
    }

    fn problem(&self, canonical: bool) -> RowProblem {
        let mut pb = RowProblem::default();
        let cost = if canonical { &self.canon } else { &self.time };
        let cols: Vec<_> = (0..cost.len())
            .map(|j| pb.add_column_with_integrality(cost[j], self.lo[j]..=self.hi[j], self.int[j]))
            .collect();
        for r in &self.rows {
            let row: Vec<_> = r.coefs.iter().map(|&(j, a)| (cols[j], a)).collect();
            pb.add_row(r.lo..=r.hi, &row);
        }
        pb
    }

    /// Fix column `j` at `v`.
    pub(crate) fn fix_column(&mut self, j: usize, v: f64) {
        (self.lo[j], self.hi[j], self.int[j]) = (v, v, false);
    }

    /// The LP shortcut used before starting the integer solver. Keep it
    /// identical when a mask split suggests a different integer assignment.
    fn counts_integral(&self, x: &[f64]) -> bool {
        self.int
            .iter()
            .zip(x)
            .all(|(&i, &v)| !i || (v - v.round()).abs() <= 1e-9)
    }

    /// The LP relaxation: every column continuous.
    pub(crate) fn relax(&mut self) {
        self.int.fill(false);
    }

    /// Fix every integer column at its value in `x` (rounded), leaving an LP.
    fn fix_integers(&mut self, x: &[f64]) {
        for j in 0..self.int.len() {
            if self.int[j] {
                let v = x[j].round();
                (self.lo[j], self.hi[j], self.int[j]) = (v, v, false);
            }
        }
    }

    /// Constrain the canonical integer choice to the time optimum (decision 0017).
    fn holding_time(&self, first: &Solved) -> (Self, f64) {
        let mut held = self.clone();
        // Held at the larger of the solver's optimum and its value with the integer columns
        // rounded: a solution within the solver's tolerance of integral can report slightly
        // less than any integral one reaches.
        let rounded: f64 = (0..self.time.len())
            .map(|j| {
                self.time[j]
                    * if self.int[j] {
                        first.x[j].round()
                    } else {
                        first.x[j]
                    }
            })
            .sum();
        let bound = first.fun.max(rounded) * (1.0 + CANON_REL_SLACK) + CANON_ABS_SLACK_US;
        let time_cols: Vec<_> = (0..self.time.len())
            .filter(|&j| self.time[j] != 0.0)
            .map(|j| (j, self.time[j]))
            .collect();
        held.add_row(..=bound, time_cols);
        (held, bound)
    }

    /// The face of time-optimal solutions of this LP, from an optimal solution and its duals:
    /// by complementary slackness every optimum holds each row with a nonzero dual, and each
    /// column with a nonzero reduced cost, at the bound `sol` holds it at. Any optimal dual
    /// gives the same face, built from the problem's own coefficients and bounds only.
    #[allow(clippy::float_cmp)] // equal bounds are copied, not computed
    fn optimal_face(&self, sol: &Solved) -> Milp {
        let mut face = self.clone();
        for (r, &y) in face.rows.iter_mut().zip(&sol.row_dual) {
            if y.abs() > DUAL_TOL && r.lo != r.hi {
                let (act, _) = r.activity(&sol.x);
                let b = nearer_bound(act, r.lo, r.hi);
                (r.lo, r.hi) = (b, b);
            }
        }
        for j in 0..face.lo.len() {
            if sol.col_dual[j].abs() > DUAL_TOL && face.lo[j] != face.hi[j] {
                let b = nearer_bound(sol.x[j], face.lo[j], face.hi[j]);
                (face.lo[j], face.hi[j]) = (b, b);
            }
        }
        face
    }
}

fn nearer_bound(v: f64, lo: f64, hi: f64) -> f64 {
    if !hi.is_finite() || (lo.is_finite() && (v - lo).abs() <= (hi - v).abs()) {
        lo
    } else {
        hi
    }
}

/// The vertex of `m` that the solver's `v` approximates, recomputed from `m`'s exact
/// coefficients so that it doesn't depend on the solver path (decision 0017). Columns within
/// `SNAP` of a bound are set to it; the rest are solved from the rows tight at `v`, in row order,
/// by Gaussian elimination with a fixed pivot rule, skipping rows dependent on earlier ones.
/// `None` if those rows don't determine the free columns or the result breaks a row or bound.
#[allow(clippy::float_cmp)] // equal bounds are copied, not computed
fn exact_vertex(m: &Milp, v: &[f64]) -> Option<Vec<f64>> {
    let n = v.len();
    let mut x = v.to_vec();
    let mut unknown = vec![usize::MAX; n];
    let mut cols = Vec::new();
    for j in 0..n {
        let (lo, hi) = (m.lo[j], m.hi[j]);
        if lo == hi || (x[j] - lo).abs() <= SNAP * lo.abs().max(1.0) {
            x[j] = lo;
        } else if hi.is_finite() && (x[j] - hi).abs() <= SNAP * hi.abs().max(1.0) {
            x[j] = hi;
        } else {
            unknown[j] = cols.len();
            cols.push(j);
        }
    }
    let k = cols.len();
    // Pivot rows: (coefficients over the unknowns, right-hand side, pivot column).
    let mut piv: Vec<(Vec<f64>, f64, usize)> = Vec::with_capacity(k);
    for r in &m.rows {
        if piv.len() == k {
            break;
        }
        let Some(b) = r.tight_bound(v) else {
            continue;
        };
        let mut a = vec![0.0; k];
        let mut rhs = b;
        for &(j, c) in &r.coefs {
            if unknown[j] == usize::MAX {
                rhs -= c * x[j];
            } else {
                a[unknown[j]] += c;
            }
        }
        let amax = a.iter().fold(0.0_f64, |m, y| m.max(y.abs()));
        if amax == 0.0 {
            continue;
        }
        for (p, pb, pc) in &piv {
            let f = a[*pc] / p[*pc];
            if f != 0.0 {
                for i in 0..k {
                    a[i] -= f * p[i];
                }
                rhs -= f * pb;
                a[*pc] = 0.0;
            }
        }
        let (mut pc, mut best) = (0, 0.0);
        for (i, ai) in a.iter().enumerate() {
            if ai.abs() > best {
                (pc, best) = (i, ai.abs());
            }
        }
        if best > RANK * amax {
            piv.push((a, rhs, pc));
        }
    }
    if piv.len() < k {
        return None;
    }
    let mut y = vec![0.0; k];
    for (p, b, pc) in piv.iter().rev() {
        let mut acc = *b;
        for (i, pi) in p.iter().enumerate() {
            if i != *pc {
                acc -= pi * y[i];
            }
        }
        y[*pc] = acc / p[*pc];
    }
    let finite = |b: f64| if b.is_finite() { b.abs() } else { 0.0 };
    for (i, &j) in cols.iter().enumerate() {
        let tol = 10.0 * SNAP * finite(m.lo[j]).max(finite(m.hi[j])).max(1.0);
        if y[i] < m.lo[j] - tol || y[i] > m.hi[j] + tol {
            return None;
        }
        x[j] = y[i].clamp(m.lo[j], m.hi[j]);
    }
    for r in &m.rows {
        let (act, mag) = r.activity(&x);
        let tol = 10.0 * TIGHT * (1.0 + mag);
        if act < r.lo - tol || act > r.hi + tol {
            return None;
        }
    }
    Some(x)
}

/// A solver result: primal values, objective, row duals and column reduced costs.
pub(crate) struct Solved {
    pub(crate) x: Vec<f64>,
    pub(crate) fun: f64,
    row_dual: Vec<f64>,
    col_dual: Vec<f64>,
    /// Relative MIP gap: 0 when proven optimal, else the gap at the node limit (#416).
    pub(crate) gap: f64,
}

/// Branch-and-bound nodes a placement MIP may use (#396): a work limit, so the answer doesn't
/// depend on how busy the machine is, as a wall-clock limit's did. Across the test suite's
/// 18,314 placement MIPs, the largest that proved optimality took 14,989 nodes.
const MIP_MAX_NODES: i32 = 20_000;
/// Relative gap below which a MIP stopped by `MIP_MAX_NODES` counts as proven (#396): the
/// suite's 12 MIPs that never closed a zero gap were within 2.8e-7 of their bound from the
/// root node, solver noise. Placement keeps any feasible incumbent at the limit and reports a
/// larger gap in the plan (#416); the deployment-graph solve still refuses one.
pub(crate) const NODE_LIMIT_GAP: f64 = 1e-6;

/// The error for a solve that ended without an answer (a limit, or a status other than optimal
/// or infeasible): a solver error, which the search never reads as an infeasible plan (#396).
fn solver_failed(status: HighsModelStatus) -> CostError {
    CostError::Solver(format!("placement solver failed: {status:?}"))
}

/// Solver settings tried in turn when HiGHS fails numerically (#384): its default path, then
/// presolve off, then the primal simplex, then the interior-point solver with crossover. The
/// outer graph solve has near-parallel columns (configurations whose rates differ in the seventh
/// digit), and the dual simplex can hit a singular basis on them and stop with an error. Every
/// caller makes its answer independent of the solver path (no MIP gap; canonical vertices
/// recomputed exactly), so a retry changes nothing but whether there is an answer.
const SOLVER_PATHS: [&[(&str, SolverOption)]; 4] = [
    &[],
    &[("presolve", SolverOption::Str("off"))],
    &[("simplex_strategy", SolverOption::Int(4))],
    &[("solver", SolverOption::Str("ipm"))],
];

#[derive(Clone, Copy)]
enum SolverOption {
    Str(&'static str),
    Int(i32),
}

/// Run `pb` on each of [`SOLVER_PATHS`] until one ends in a status other than a solver error;
/// `configure` sets the caller's options on each attempt. Never panics: a problem every path
/// fails on is an error.
fn run_highs(
    pb: &RowProblem,
    configure: impl Fn(&mut highs::Model),
) -> Result<highs::SolvedModel, CostError> {
    let mut last = String::new();
    for path in SOLVER_PATHS {
        let mut model = pb.clone().optimise(Sense::Minimise);
        model.make_quiet();
        model.set_option("threads", 1);
        configure(&mut model);
        for &(k, v) in path {
            match v {
                SolverOption::Str(x) => model.set_option(k, x),
                SolverOption::Int(x) => model.set_option(k, x),
            }
        }
        match model.try_solve() {
            Ok(solved)
                if !matches!(
                    solved.status(),
                    HighsModelStatus::NotSet
                        | HighsModelStatus::SolveError
                        | HighsModelStatus::PresolveError
                        | HighsModelStatus::PostsolveError
                        | HighsModelStatus::Unknown
                ) =>
            {
                return Ok(solved);
            }
            Ok(solved) => last = format!("{:?}", solved.status()),
            Err(e) => last = format!("{e:?}"),
        }
    }
    Err(CostError::Solver(format!(
        "placement solver failed on every solver path (last: {last})"
    )))
}

/// Solve to optimality (no MIP gap), optionally starting from a known feasible `start`.
fn solve_exact(
    pb: &RowProblem,
    mip: bool,
    start: Option<&[f64]>,
) -> Result<Option<Solved>, CostError> {
    let solved = run_highs(pb, |model| {
        if mip {
            // No gap: a gap would let the solver path choose among near-optimal integer choices.
            model.set_option("mip_rel_gap", 0.0);
            model.set_option("mip_abs_gap", 0.0);
            // A work limit, not a wall-clock one: a time limit made the answer depend on how
            // busy the machine was (#396). Reaching it is a solver error, never "infeasible".
            model.set_option("mip_max_nodes", MIP_MAX_NODES);
        }
        if let Some(x) = start {
            // Only a hint: a rejected start leaves the search as it was.
            let _ = model.try_set_solution(Some(x), None, None, None);
        }
        #[cfg(test)]
        TEST_SOLVER_PATH.with(|p| {
            let (presolve_off, seed) = p.get();
            if presolve_off {
                model.set_option("presolve", "off");
            }
            model.set_option("random_seed", seed);
        });
    })?;
    // At the node limit a feasible incumbent is kept with its gap; with one thread and a fixed
    // seed it is the same incumbent every run (#396, #416). Without one, it's a solver error.
    let at_node_limit = mip
        && solved.status() == HighsModelStatus::ReachedSolutionLimit
        && solved.primal_solution_status() == HighsSolutionStatus::Feasible;
    match solved.status() {
        HighsModelStatus::Optimal => Ok(Some(solved_values(&solved, 0.0))),
        _ if at_node_limit => {
            let gap = solved.mip_gap();
            Ok(Some(solved_values(
                &solved,
                if gap <= NODE_LIMIT_GAP { 0.0 } else { gap },
            )))
        }
        HighsModelStatus::Infeasible => Ok(None),
        other => Err(solver_failed(other)),
    }
}

fn solved_values(solved: &highs::SolvedModel, gap: f64) -> Solved {
    let sol = solved.get_solution();
    Solved {
        x: sol.columns().to_vec(),
        fun: solved.objective_value(),
        row_dual: sol.dual_rows().to_vec(),
        col_dual: sol.dual_columns().to_vec(),
        gap,
    }
}

/// The MILP's optimum. Its LP relaxation is solved first: when that is already integral, it is
/// the MILP's optimum and the branch and bound is skipped.
pub(crate) fn solve_mip(
    m: &Milp,
    canonical: bool,
    start: Option<&[f64]>,
) -> Result<Option<Solved>, CostError> {
    if !m.int.iter().any(|&i| i) {
        return solve_exact(&m.problem(canonical), false, None);
    }
    let mut relaxed = m.clone();
    relaxed.int.fill(false);
    let Some(lp) = solve_exact(&relaxed.problem(canonical), false, None)? else {
        return Ok(None);
    };
    if m.counts_integral(&lp.x) {
        return Ok(Some(lp));
    }
    solve_exact(&m.problem(canonical), true, start)
}

/// Lexicographic placement of one stage (decision 0017): the time optimum, then the canonical
/// optimum among time-optimal solutions, recomputed exactly. Returns the columns and their time
/// objective (microseconds), both independent of the solver path.
///
/// 1. The time MILP gives the optimal time.
/// 2. If the problem has integer columns, the canonical MILP with time held at that optimum
///    (started from the first solution) chooses them.
/// 3. With them fixed, the time LP's duals give the face of time-optimal solutions exactly
///    ([`Milp::optimal_face`]), the canonical LP picks its vertex, and [`exact_vertex`]
///    recomputes that vertex from the problem's coefficients.
///
/// Also returns the time MILP's relative gap: 0 when proven optimal, else its gap at the node
/// limit (#416). A canonical MILP stopped at the limit is kept whatever its gap: the time is
/// already held at its optimum, so it only chooses among time-optimal placements.
pub(crate) fn solve_canonical(
    m: &Milp,
    start: Option<&[f64]>,
) -> Result<Option<(Vec<f64>, f64, f64)>, CostError> {
    // Not "infeasible": the first stage found a placement, so a later stage losing it is the
    // solver's failure (#396).
    let fail = |what: &str| CostError::Solver(format!("canonical placement: {what}"));
    let Some(first) = solve_mip(m, false, start)? else {
        return Ok(None);
    };
    let mut fixed = m.clone();
    if m.int.iter().any(|&i| i) {
        let (held, _) = m.holding_time(&first);
        let canon_sol = solve_mip(&held, true, Some(&first.x))?
            .ok_or_else(|| fail("no placement at the time optimum"))?;
        let ints = canon_sol.x;
        fixed.fix_integers(&ints);
        fixed.rows.retain(|r| !r.symmetry);
    }
    let timed = solve_exact(&fixed.problem(false), false, None)?
        .ok_or_else(|| fail("the integer choice has no placement"))?;
    Ok(canonical_vertex(&fixed, &timed, None)?.map(|(xs, fun)| (xs, fun, first.gap)))
}

fn canonical_vertex(
    fixed: &Milp,
    timed: &Solved,
    time_and_rival: Option<(f64, f64)>,
) -> Result<Option<(Vec<f64>, f64)>, CostError> {
    let face = fixed.optimal_face(timed);
    let canon = solve_exact(&face.problem(true), false, None)?.ok_or_else(|| {
        CostError::Solver("canonical placement: no placement on the time-optimal face".into())
    })?;
    let rebuilt = exact_vertex(&face, &canon.x);
    if let Some((limit, lower)) = time_and_rival {
        let Some(ref xs) = rebuilt else {
            return Ok(None);
        };
        if !beats_other_masks(fixed, &canon.x, limit, lower)
            || !beats_other_masks(fixed, xs, limit, lower)
        {
            return Ok(None);
        }
    }
    #[cfg(test)]
    if rebuilt.is_none() {
        INEXACT.with(|c| c.set(c.get() + 1));
    }
    let xs = rebuilt.unwrap_or(canon.x);
    let fun = fixed.time.iter().zip(&xs).map(|(c, v)| c * v).sum();
    Ok(Some((xs, fun)))
}

impl MaskCols {
    /// Full-mask columns receiving no share from `other` in a merge.
    fn missing_from(&self, other: &Self) -> impl Iterator<Item = usize> {
        self.x_cols
            .iter()
            .zip(&other.x_cols)
            .flat_map(|(all, used)| {
                all.iter().filter_map(move |&(t, j)| {
                    (!used.iter().any(|&(tier, _)| tier == t)).then_some(j)
                })
            })
    }
}

/// Reuse the full-mask time LP's multipliers to rule out alternatives.
/// A failed proof says nothing: the ordinary LPs remain the fallback.
struct MaskTimeBound<'a> {
    fixed: &'a Milp,
    dual: &'a [f64],
    limit: f64,
}

impl MaskTimeBound<'_> {
    fn misses_time(&self, upper: &[f64], dual: &[f64], extra: f64) -> bool {
        let lower = objective_lower_bound(self.fixed, &self.fixed.time, upper, dual, self.limit);
        let margin = mul_up(TIGHT, add_up(1.0, self.limit));
        let bound = add_down(lower, extra);
        bound.is_finite() && bound > add_up(self.limit, margin)
    }

    /// Merge all groups as in `mask_time_floor`. A full-mask row with no
    /// surviving traffic gets at least (floor - startup) slack per layer in
    /// that smaller mask. Weight it by the row's positive dual. Slack adds
    /// across groups, so the smallest premium covers even a fractional
    /// mixture with total omitted count >= 1.
    fn excludes_omitted(
        &self,
        groups: &[Vec<MaskCols>],
        floors: &[f64],
        pair: Option<(usize, usize)>,
    ) -> bool {
        let mut least = f64::INFINITY;
        let mut absent = vec![false; self.fixed.time.len()];
        for (group, &floor) in groups.iter().zip(floors) {
            let Some((full, rest)) = group.split_last() else {
                return false;
            };
            for mask in rest {
                if pair.is_some_and(|(j, _)| j == mask.m_idx) {
                    continue;
                }
                // A shared node can still carry traffic via another path.
                absent.fill(false);
                for j in full.missing_from(mask) {
                    absent[j] = true;
                }
                let mut premium: f64 = 0.0;
                'rows: for (row, &y) in self.fixed.rows.iter().zip(self.dual) {
                    if y <= 0.0 || row.lo != 0.0 || !row.coefs.starts_with(&[(full.z_idx, 1.0)]) {
                        continue;
                    }
                    let mut slack = floor;
                    for &(j, a) in &row.coefs[1..] {
                        if j == full.m_idx {
                            slack = add_down(slack, a);
                        } else if !absent[j] && a != 0.0 {
                            continue 'rows;
                        }
                    }
                    premium = premium.max(mul_down(y, slack));
                }
                if !premium.is_finite() || premium <= 0.0 {
                    return false;
                }
                least = least.min(premium);
            }
        }
        self.misses_time(&self.fixed.hi, self.dual, least)
    }

    /// Only two masks remain. With at most k full layers, any class/tier
    /// share unavailable in the other mask is at most k after merging.
    /// Dropping prices on the affected capacities lets the tighter column
    /// bounds contribute instead. Any multipliers give a valid lower bound.
    fn excludes_lower_half(&self, group: &[MaskCols], other: usize, k: f64) -> bool {
        let Some(full) = group.last() else {
            return false;
        };
        let Some(partial) = group.iter().find(|g| g.m_idx == other) else {
            return false;
        };
        let mut upper = self.fixed.hi.clone();
        for j in full.missing_from(partial) {
            upper[j] = upper[j].min(k);
        }
        let mut dual = self.dual.to_vec();
        for (row, y) in self.fixed.rows.iter().zip(&mut dual) {
            if row.lo == f64::NEG_INFINITY
                && row.coefs.iter().any(|&(j, _)| upper[j] < self.fixed.hi[j])
            {
                *y = 0.0;
            }
        }
        self.misses_time(&upper, &dual, 0.0)
    }
}

/// Solve the aggregated problem after proving the first objective can use full masks.
/// A failed auxiliary solve or an inconclusive bound leaves the original MILP intact.
fn solve_mask_counts(
    m: &Milp,
    groups: &[Vec<MaskCols>],
    floors: &[f64],
) -> Result<Option<(Vec<f64>, f64)>, CostError> {
    assert_eq!(groups.len(), floors.len());
    // Full masks need not minimise the secondary objective. Try keeping just those
    // counts, plus (for one type with at least three paths) the mask omitting its
    // first path. Which masks to try is only a heuristic: the bounds below must exclude
    // every competing integer assignment, including ties, before we use the result.
    let pair = match groups {
        [group] => group
            .last()
            .filter(|full| full.mask.count_ones() >= 3)
            .and_then(|full| {
                group
                    .iter()
                    .find(|mc| mc.mask == full.mask - 1)
                    .map(|other| (other.m_idx, full.m_idx))
            }),
        _ => None,
    };
    let mut fixed = m.clone();
    let mut outside = Vec::new();
    for group in groups {
        let Some((full, rest)) = group.split_last() else {
            return Ok(None);
        };
        fixed.fix_column(full.m_idx, m.hi[full.m_idx]);
        for mc in rest {
            fixed.fix_column(mc.m_idx, 0.0);
            if pair.is_none_or(|(j, _)| j != mc.m_idx) {
                outside.push((mc.m_idx, 1.0));
            }
        }
    }
    let Some(mut timed) = solve_exact(&fixed.problem(false), false, None)? else {
        return Ok(None);
    };
    let (mut held, limit) = m.holding_time(&timed);
    held.relax();
    // If any omitted mask is used, at least one layer lies outside our shortlist.
    // Relaxing the integer counts covers every such competitor in one LP.
    let mut lower = f64::INFINITY;
    let time_bound = MaskTimeBound {
        fixed: &fixed,
        dual: &timed.row_dual,
        limit,
    };
    if !outside.is_empty() && !time_bound.excludes_omitted(groups, floors, pair) {
        let mut rival = held.clone();
        rival.add_row(1.0.., &outside);
        if let Some(sol) = solve_exact(&rival.problem(true), false, None)? {
            if pair.is_none() {
                return Ok(None);
            }
            lower = canonical_lower_bound(&rival, &sol, limit);
        }
    }
    if let Some((a, b)) = pair {
        // Check the original relaxation before removing any masks. If
        // solve_mip would round this solution, do not choose other counts
        // even when they give a smaller cost with counts fixed.
        let Some(lp) = solve_exact(&held.problem(true), false, None)? else {
            return Ok(None);
        };
        for &(j, _) in &outside {
            held.fix_column(j, 0.0);
        }
        // The split point is only a hint. If the time bound already rules
        // out the lower half, try the upper half directly. An interior
        // optimum or a failed probe still takes the original two-LP path.
        let cut = |v: f64| v.floor().clamp(0.0, m.hi[b] - 1.0);
        let k = cut(lp.x[b]);
        let probe = if time_bound.excludes_lower_half(&groups[0], a, k) {
            split_count(&held, a, b, limit, k, true).ok().flatten()
        } else {
            None
        };
        let (count, other) = if let Some(proven) = probe {
            proven
        } else {
            let split = if outside.iter().any(|&(j, _)| lp.x[j] > 0.0) {
                let Some(restricted) = solve_exact(&held.problem(true), false, None)? else {
                    return Ok(None);
                };
                restricted.x[b]
            } else {
                lp.x[b]
            };
            let Some(result) = split_count(&held, a, b, limit, cut(split), false)? else {
                return Ok(None);
            };
            result
        };
        lower = lower.min(other);
        if count < m.hi[b] {
            fixed.fix_column(a, m.hi[b] - count);
            fixed.fix_column(b, count);
            let Some(time) = solve_exact(&fixed.problem(false), false, None)? else {
                return Ok(None);
            };
            timed = time;
        }
        if m.counts_integral(&lp.x)
            && m.int
                .iter()
                .enumerate()
                .any(|(j, &int)| int && (lp.x[j].round() - fixed.lo[j]).abs() >= 1.0)
        {
            return Ok(None);
        }
    }
    if !timed.fun.is_finite() || timed.fun > limit {
        return Ok(None);
    }
    canonical_vertex(&fixed, &timed, Some((limit, lower)))
}

/// A mask choice must fit the time window and beat the lower bound on *every* other
/// integer choice. Check both solutions: snapping a share to a bound can remove a
/// small, expensive fraction and manufacture a win that the LP did not have.
fn beats_other_masks(m: &Milp, x: &[f64], limit: f64, lower: f64) -> bool {
    if x.iter().enumerate().any(|(j, &v)| {
        let slack = 64.0 * f64::EPSILON * (1.0 + v.abs());
        !v.is_finite() || v < m.lo[j] - slack || v > m.hi[j] + slack
    }) || m.rows.iter().any(|r| {
        let (act, mag) = r.activity(x);
        // The time rows are in microseconds. Shares and capacity rows
        // are dimensionless: there a small missing fraction can be costly.
        let slack = if r.coefs.iter().any(|&(j, _)| m.time[j] != 0.0) {
            (CANON_REL_SLACK * (1.0 + mag)).min(CANON_ABS_SLACK_US)
        } else {
            64.0 * f64::EPSILON * (1.0 + mag)
        };
        !act.is_finite() || !mag.is_finite() || act < r.lo - slack || act > r.hi + slack
    }) {
        return false;
    }
    let upper = |cost: &[f64]| {
        cost.iter()
            .zip(x)
            .fold(0.0, |sum, (&c, &v)| add_up(sum, mul_up(c, v.max(0.0))))
    };
    let score = upper(&m.canon);
    limit.is_finite()
        && upper(&m.time) <= limit
        && score.is_finite()
        && add_up(
            add_up(score, CANON_ABS_SLACK_US),
            mul_up(score.abs(), CANON_REL_SLACK),
        ) < lower
}

fn canonical_lower_bound(m: &Milp, s: &Solved, limit: f64) -> f64 {
    objective_lower_bound(m, &m.canon, &m.hi, &s.row_dual, limit)
}

/// Bound a linear objective on a held-time relaxation. For any multipliers y,
/// c*x = y*(A*x) + (c - A' y)*x. Bound the first term by the row bounds and the
/// second by the column bounds. All columns are nonnegative. Only unit-cost time
/// columns lack upper bounds, and each of those is at most the held time.
/// This also works when we tighten a bound *after* the LP returned y.
#[allow(clippy::float_cmp)]
fn objective_lower_bound(
    m: &Milp,
    cost: &[f64],
    upper: &[f64],
    row_dual: &[f64],
    limit: f64,
) -> f64 {
    let mut rc = cost.to_vec();
    let mut value = 0.0;
    for (row, &y) in m.rows.iter().zip(row_dual) {
        if y == 0.0 {
            continue;
        }
        let bound = if y > 0.0 { row.lo } else { row.hi };
        if !bound.is_finite() || !y.is_finite() {
            return f64::NEG_INFINITY;
        }
        value = add_down(value, mul_down(y, bound));
        for &(j, c) in &row.coefs {
            rc[j] = sub_down(rc[j], mul_up(c, y));
        }
    }
    for (j, &r) in rc.iter().enumerate() {
        if !r.is_finite() {
            return f64::NEG_INFINITY;
        }
        let bound = if r >= 0.0 {
            m.lo[j]
        } else if upper[j].is_finite() {
            upper[j]
        } else if m.time[j] == 1.0 {
            limit
        } else {
            return f64::NEG_INFINITY;
        };
        value = add_down(value, mul_down(r, bound));
    }
    if value.is_finite() {
        value
    } else {
        f64::NEG_INFINITY
    }
}

/// Two counts remain, summing to n. Split at the given LP value. The two
/// half-LPs cover all integer counts. Nominate a boundary count, then bound
/// every other integer, including those in the same half as the nominee.
#[allow(clippy::float_cmp)] // layer counts are integers
fn split_count(
    m: &Milp,
    a: usize,
    b: usize,
    limit: f64,
    k: f64,
    skip_left: bool,
) -> Result<Option<(f64, f64)>, CostError> {
    let n = m.hi[b];
    let mut halves = Vec::new();
    for (lo, hi) in [(0.0, k), (k + 1.0, n)] {
        if skip_left && lo == 0.0 {
            continue;
        }
        let mut side = m.clone();
        (side.lo[b], side.hi[b]) = (lo, hi);
        if let Some(sol) = solve_exact(&side.problem(true), false, None)? {
            halves.push((side, sol));
        }
    }
    halves.sort_by(|x, y| y.1.fun.total_cmp(&x.1.fun));
    let Some((mut side, sol)) = halves.pop() else {
        return Ok(None);
    };
    let count = sol.x[b].round();
    if !sol.x[a].is_finite()
        || !count.is_finite()
        || (sol.x[b] - count).abs() > 1e-9
        || (sol.x[a] - (n - count)).abs() > 1e-9
    {
        return Ok(None);
    }
    if count == side.lo[b] {
        side.lo[b] += 1.0;
    } else if count == side.hi[b] {
        side.hi[b] -= 1.0;
    } else {
        return Ok(None);
    }
    let mut lower = if side.lo[b] > side.hi[b] {
        f64::INFINITY
    } else {
        canonical_lower_bound(&side, &sol, limit)
    };
    if let Some((rest, r)) = halves.pop() {
        lower = lower.min(canonical_lower_bound(&rest, &r, limit));
    }
    Ok(Some((count, lower)))
}

#[cfg(test)]
thread_local! {
    /// Solver path for tests: (presolve off, random seed). A placement must not depend on it.
    pub(crate) static TEST_SOLVER_PATH: std::cell::Cell<(bool, i32)> = const { std::cell::Cell::new((false, 0)) };
    /// Canonical placements whose vertex couldn't be recomputed exactly (fell back to the
    /// solver's values).
    static INEXACT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Solve Engine stages with the per-layer MILP alone, to compare with the grouped model.
    pub(crate) static NO_ENGINE_COUNTS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The grouped Engine model is on unless `LAMPORT_ENGINE_COUNTS=0`, or a test turns it off.
fn engine_counts_off() -> bool {
    #[cfg(test)]
    if NO_ENGINE_COUNTS.with(std::cell::Cell::get) {
        return true;
    }
    std::env::var_os("LAMPORT_ENGINE_COUNTS").is_some_and(|v| v == "0")
}

fn solve_lp_with_duals(pb: &RowProblem) -> Result<Option<(Vec<f64>, f64)>, CostError> {
    let solved = run_highs(pb, |_| {})?;
    match solved.status() {
        HighsModelStatus::Optimal => Ok(Some((
            solved.get_solution().dual_rows().to_vec(),
            solved.objective_value(),
        ))),
        HighsModelStatus::Infeasible => Ok(None),
        other => Err(solver_failed(other)),
    }
}

#[cfg(test)]
fn solve_problem(pb: RowProblem, mip: bool) -> Result<Option<(Vec<f64>, f64)>, CostError> {
    let mut model = pb.optimise(Sense::Minimise);
    model.make_quiet();
    model.set_option("threads", 1);
    if mip {
        model.set_option("mip_rel_gap", 1e-6);
        model.set_option("mip_max_nodes", MIP_MAX_NODES);
    }
    let solved = model.solve();
    match solved.status() {
        HighsModelStatus::Optimal => Ok(Some((
            solved.get_solution().columns().to_vec(),
            solved.objective_value(),
        ))),
        HighsModelStatus::Infeasible => Ok(None),
        other => Err(solver_failed(other)),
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

    #[test]
    fn losing_the_time_optimum_is_a_solver_error() {
        let mut m = Milp::default();
        let x = m.add_column(1.0, 0.0..=1.0);
        m.add_row(0.25.., [(x, 1.0)]);
        let mut timed = solve_exact(&m.problem(false), false, None)
            .unwrap()
            .unwrap();
        // Simulate a bad reduced cost. Taking the nearer bound would force x = 0,
        // contradicting a feasible time solve. Search must not skip this split.
        timed.col_dual[x] = 1.0;
        assert!(matches!(
            canonical_vertex(&m, &timed, None),
            Err(CostError::Solver(_))
        ));
    }

    #[test]
    fn a_missing_path_can_leave_a_shared_node_busy() {
        // One layer, two tiers. A full mask can split its traffic, the
        // other can only use the slow tier. Test the certificate against
        // an actual LP with at least one layer outside the full mask.
        for shared in [false, true] {
            let mut m = Milp::default();
            let mut group = Vec::new();
            for mask in [2, 3] {
                let n = m.add_column_with_integrality(0.0, 0.0..=1.0, true);
                let z = m.add_column(1.0, 0.0..);
                let slow = m.add_column(0.0, 0.0..=1.0);
                let mut cols = vec![(1, slow)];
                let mut sum = vec![(n, -1.0), (slow, 1.0)];
                let mut read = vec![(z, 1.0), (n, -0.25), (slow, -2.0)];
                if mask == 3 {
                    let fast = m.add_column(0.0, 0.0..=1.0);
                    cols.push((0, fast));
                    sum.push((fast, 1.0));
                    if shared {
                        read.push((fast, -2.0));
                    } else {
                        m.add_row(0.0.., [(z, 1.0), (n, -0.25), (fast, -2.0)]);
                    }
                }
                m.add_row(0.0.., read);
                m.add_row(0.0.., [(z, 1.0), (n, -1.0)]);
                m.add_row(0.0..=0.0, sum);
                group.push(MaskCols {
                    mask,
                    m_idx: n,
                    z_idx: z,
                    x_cols: vec![cols],
                });
            }
            let (a, b) = (group[0].m_idx, group[1].m_idx);
            m.add_row(1.0..=1.0, [(a, 1.0), (b, 1.0)]);
            let mut full = m.clone();
            full.fix_column(a, 0.0);
            full.fix_column(b, 1.0);
            let time = solve_exact(&full.problem(false), false, None)
                .unwrap()
                .unwrap();
            let (mut rival, limit) = m.holding_time(&time);
            rival.relax();
            rival.add_row(1.0.., [(a, 1.0)]);
            let impossible = solve_exact(&rival.problem(true), false, None)
                .unwrap()
                .is_none();
            assert_eq!(impossible, !shared);
            let proof = MaskTimeBound {
                fixed: &full,
                dual: &time.row_dual,
                limit,
            };
            assert_eq!(proof.excludes_omitted(&[group], &[1.0], None), impossible);
        }
    }

    #[test]
    fn full_count_bound_requires_a_strict_capacity_shortfall() {
        // Merged problem: the first tier is three times as fast, but only
        // half a layer fits. Omitting it entirely costs 3 instead of 2.
        let mut m = Milp::default();
        let fast = m.add_column(0.0, 0.0..=1.0);
        let slow = m.add_column(0.0, 0.0..=1.0);
        let z = m.add_column(1.0, 0.0..);
        let a = m.add_column(0.0, 0.0..=0.0);
        let b = m.add_column(0.0, 1.0..=1.0);
        m.add_row(0.0..=0.0, [(fast, 1.0), (slow, 1.0), (b, -1.0)]);
        m.add_row(0.0.., [(z, 1.0), (fast, -1.0), (slow, -3.0)]);
        m.add_row(..=0.5, [(fast, 1.0)]);
        let group = [
            MaskCols {
                mask: 2,
                m_idx: a,
                z_idx: z,
                x_cols: vec![vec![(1, slow)]],
            },
            MaskCols {
                mask: 3,
                m_idx: b,
                z_idx: z,
                x_cols: vec![vec![(0, fast), (1, slow)]],
            },
        ];
        let timed = solve_exact(&m.problem(false), false, None)
            .unwrap()
            .unwrap();
        let mut proof = MaskTimeBound {
            fixed: &m,
            dual: &timed.row_dual,
            limit: 2.0,
        };
        assert!(proof.excludes_lower_half(&group, a, 0.0));
        assert!(!proof.excludes_lower_half(&group, a, 1.0));
        proof.limit = 3.0;
        assert!(!proof.excludes_lower_half(&group, a, 0.0));
    }

    #[test]
    fn rounding_a_small_column_must_not_hide_a_better_mask() {
        // Putting all four layers on mask 6 costs 2e-6 of an expensive share.
        // Snapping y to 4 removes that charge. Moving one layer to 3 is cheaper.
        let mut m = Milp::default();
        let r = m.add_column_with_integrality(0.0, 0.0..=4.0, true);
        let a = m.add_column_with_integrality(0.0, 0.0..=4.0, true);
        let b = m.add_column_with_integrality(0.0, 0.0..=4.0, true);
        let x = m.add_column(0.0, 0.0..=4.0);
        let y = m.add_column(0.0, 0.0..=4.0);
        let z = m.add_column(1.0, 0.0..);
        m.add_row(4.0..=4.0, [(r, 1.0), (a, 1.0), (b, 1.0)]);
        m.add_row(1.0.., [(z, 1.0)]);
        m.add_row(0.0..=0.0, [(x, 1.0), (y, 1.0), (a, -1.0)]);
        m.add_row(..=3.999_998, [(y, 1.0)]);
        m.set_canon(r, 0.00225);
        m.set_canon(a, 0.002);
        m.set_canon(b, 0.01);
        m.set_canon(x, 1000.0);
        let group = |mask, m_idx| MaskCols {
            mask,
            m_idx,
            z_idx: z,
            x_cols: vec![],
        };
        let groups = [vec![group(3, r), group(6, a), group(7, b)]];
        let (reference, _, _) = solve_canonical(&m, None).unwrap().unwrap();
        assert_eq!(reference[r].to_bits(), 1.0_f64.to_bits());
        assert!(solve_mask_counts(&m, &groups, &[0.0]).unwrap().is_none());
    }

    #[test]
    fn mask_counts_check_both_sides_and_decline_ties() {
        // Two counts a+b=4. All counts have the same time, but the secondary
        // cost is |b-target|. There are no other masks to put in the rival LP.
        for (target, expected) in [
            (1.25, Some(1.0)),
            (1.75, Some(2.0)),
            (1.5, None),
            (1.5 + 1e-8, None),
        ] {
            let mut m = Milp::default();
            let a = m.add_column_with_integrality(0.0, 0.0..=4.0, true);
            let b = m.add_column_with_integrality(0.0, 0.0..=4.0, true);
            let z = m.add_column(1.0, 0.0..);
            let x = m.add_column(0.0, 0.0..=4.0);
            m.add_row(4.0..=4.0, [(a, 1.0), (b, 1.0)]);
            m.add_row(4.0.., [(z, 1.0)]);
            m.add_row(target.., [(x, 1.0), (b, 1.0)]);
            m.add_row(-target.., [(x, 1.0), (b, -1.0)]);
            m.set_canon(x, 1.0);
            let group = |mask, m_idx| MaskCols {
                mask,
                m_idx,
                z_idx: z,
                x_cols: vec![],
            };
            let groups = [vec![group(6, a), group(7, b)]];
            let fast = solve_mask_counts(&m, &groups, &[0.0]).unwrap();
            assert_eq!(fast.as_ref().map(|(v, _)| v[b]), expected);
            if let Some((v, t)) = fast {
                let (reference, time, _) = solve_canonical(&m, None).unwrap().unwrap();
                assert_eq!(v, reference);
                assert_eq!(t.to_bits(), time.to_bits());
            }
        }
    }

    #[test]
    fn near_integer_relaxation_keeps_the_existing_rounding_rule() {
        // The relaxation prefers b = 2e-6 / 4096. solve_mip accepts and
        // rounds that to zero, even though b = 1 beats b = 0 at fixed counts.
        let mut m = Milp::default();
        let a = m.add_column_with_integrality(0.0, 0.0..=4.0, true);
        let b = m.add_column_with_integrality(0.0, 0.0..=4.0, true);
        let z = m.add_column(1.0, 0.0..);
        let x = m.add_column(0.0, 0.0..=4.0);
        m.add_row(4.0..=4.0, [(a, 1.0), (b, 1.0)]);
        m.add_row(4.0.., [(z, 1.0)]);
        m.add_row(2e-6.., [(x, 1.0), (b, 4096.0)]);
        m.set_canon(x, 1000.0);
        m.set_canon(b, 0.001);
        let group = |mask, m_idx| MaskCols {
            mask,
            m_idx,
            z_idx: z,
            x_cols: vec![],
        };
        let groups = [vec![group(6, a), group(7, b)]];
        let (reference, _, _) = solve_canonical(&m, None).unwrap().unwrap();
        assert_eq!(reference[b].to_bits(), 0.0_f64.to_bits());
        assert!(solve_mask_counts(&m, &groups, &[0.0]).unwrap().is_none());
    }

    #[test]
    fn snapping_must_not_spend_capacity_slack_to_beat_a_rival() {
        // A difference smaller than the solver's row tolerance can still
        // matter when the last fraction pays a high canonical price.
        let mut m = Milp::default();
        let eps = 2.0_f64.powi(-30);
        let x = m.add_column(0.0, 0.0..=4.0);
        let y = m.add_column(0.0, 0.0..=4.0);
        m.add_row(4.0..=4.0, [(x, 1.0), (y, 1.0)]);
        m.add_row(..=4.0 - eps, [(y, 1.0)]);
        m.set_canon(x, 2048.0);
        let rival = 1536.0 * eps;
        for shares in [[0.0, 4.0 - eps], [0.0, 4.0], [eps, 4.0 - eps]] {
            assert!(!beats_other_masks(&m, &shares, 4.0, rival));
        }
        assert!(beats_other_masks(&m, &[eps, 4.0 - eps], 4.0, 1.0));
    }

    #[test]
    fn a_time_optimal_full_mask_need_not_be_canonical() {
        let mut m = Milp::default();
        let a = m.add_column_with_integrality(0.0, 0.0..=2.0, true);
        let b = m.add_column_with_integrality(0.0, 0.0..=2.0, true);
        let z = m.add_column(1.0, 0.0..);
        let group = |mask, m_idx| MaskCols {
            mask,
            m_idx,
            z_idx: z,
            x_cols: vec![],
        };
        let groups = [vec![group(1, a), group(3, b)]];
        m.add_row(2.0..=2.0, [(a, 1.0), (b, 1.0)]);
        m.add_row(2.0.., [(z, 1.0)]);
        m.set_canon(b, 1.0);
        assert!(solve_mask_counts(&m, &groups, &[0.0]).unwrap().is_none());
        // Now a single layer on the smaller mask costs a unit of time.
        m.add_row(2.0.., [(z, 1.0), (a, -1.0)]);
        let (v, t) = solve_mask_counts(&m, &groups, &[0.0]).unwrap().unwrap();
        let (reference, time, _) = solve_canonical(&m, None).unwrap().unwrap();
        assert_eq!(v, reference);
        assert_eq!(t.to_bits(), time.to_bits());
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
        let layer_types = ctx.layer_types;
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

    /// Reference monolithic unaggregated MILP (mirrors `origin/main`'s `build_full_milp`).
    #[allow(
        clippy::too_many_lines,
        clippy::needless_range_loop,
        clippy::cast_precision_loss
    )]
    fn monolithic_milp_objective(
        cm: &CostModel<'_>,
        plan: &Plan,
        state: &State,
        mode: Mode,
    ) -> Option<f64> {
        let padded = cm.padded(state).expect("padded state");
        #[allow(clippy::cast_possible_truncation)]
        let sizes = plan.stages(cm.model.layers.len() as u32).expect("stages");
        let ctx = PlacementContext::new(cm, plan, &padded, mode).expect("ctx");
        let layer_types = ctx.layer_types;
        let (nl, nt, np) = (layer_types.len(), ctx.tiers.len(), cm.mv.num_paths());
        let engine = mode == Mode::Engine;
        let mut pb = RowProblem::default();
        let mut x = Vec::with_capacity(nl * 3 * nt);
        for _ in 0..nl {
            for c in 0..3 {
                let int = engine && c < 2;
                for t in 0..nt {
                    x.push(pb.add_column_with_integrality(0.0, 0.0..=ctx.tier_hi[t][c], int));
                }
            }
        }
        let z: Vec<_> = (0..nl).map(|_| pb.add_column(1.0, 0.0..)).collect();
        let u: Vec<_> = (0..nl * np)
            .map(|_| pb.add_column_with_integrality(0.0, 0.0..=1.0, true))
            .collect();
        let xh: Vec<_> = (0..nt)
            .map(|t| pb.add_column_with_integrality(0.0, 0.0..=ctx.weight_hi[t], engine))
            .collect();
        let zh = pb.add_column(1.0, 0.0..);
        let xe: Vec<_> = (0..nt)
            .map(|t| pb.add_column_with_integrality(0.0, 0.0..=ctx.weight_hi[t], engine))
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
        let n_types = ctx.type_terms.len();
        let mut prev: Vec<Option<usize>> = vec![None; n_types];
        let mut start = 0usize;
        for &n in &sizes {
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
                    } else if let Some(p0) = ctx.first_slow_path {
                        pb.add_row(0.0.., [(u[m * np + p0], 1.0), (u[l * np + p0], -1.0)]);
                    }
                }
                prev[tid] = Some(l);
            }
            start = end;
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
        let (_, obj) = solve_problem(pb, true).expect("monolithic milp")?;
        Some(obj / US + ctx.constant().expect("constant"))
    }

    #[test]
    fn stage_decomposed_placement_matches_monolithic_milp() {
        let root = repo_root();
        let cases = [
            // Multi-type tied dense model on multi-tier bridged hardware
            (
                "gemma-3-1b",
                "corsair-2card-bridged",
                4,
                1,
                4,
                false,
                16,
                4096,
            ),
            // Hybrid attention+linear dense model with spill pressure
            ("qwen3.5-4b", "h100-host", 1, 1, 1, false, 64, 8192),
            // Untied dense model on multi-stage NVLink
            ("llama-3.1-8b", "h100x8-nvlink", 4, 1, 2, false, 64, 8192),
            // 3-tier dataflow machine (SRAM/HBM/DDR with non-zero latencies on all 3 paths,
            // exercising union-mask rounding in Mode::Hal)
            ("llama-3.1-8b", "sn40l-16", 4, 1, 4, false, 32, 4096),
            // MoE model with expert parallelism across multi-stage NVLink
            ("qwen3-30b-a3b", "h100x8-nvlink", 2, 2, 2, true, 32, 4096),
            // GH200 coherent HBM+C2C parallel-read tie-breaking
            ("llama-3.1-8b", "gh200", 1, 1, 1, false, 4, 4096),
            // Tied-embedding multi-tier machine (pp=1 where embedding shares lm_head storage)
            ("gemma-2-27b", "corsair-1card", 8, 1, 1, false, 16, 2048),
        ];
        for (model_name, machine_name, tp, dp, pp, ep, conc, ctx_len) in cases {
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
                expert_parallel: ep,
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
                let got = cm.place(&plan, &state, mode).expect("place");
                let want = monolithic_milp_objective(&cm, &plan, &state, mode);
                assert_eq!(
                    got.is_some(),
                    want.is_some(),
                    "{model_name}@{machine_name} {mode:?}: feasibility mismatch"
                );
                if let (Some(g), Some(w)) = (got, want) {
                    assert!(
                        g.step.feasible,
                        "{model_name}@{machine_name} {mode:?}: placed plan infeasible"
                    );
                    let rel = (g.objective_s - w).abs() / w.max(1e-12);
                    assert!(
                        rel <= 1e-6,
                        "{model_name}@{machine_name} {mode:?}: obj {:.12e} vs monolithic {:.12e} (rel={rel:.3e})",
                        g.objective_s,
                        w
                    );
                }
            }
        }

        // High-latency slow path where union-mask rounding has a genuine latency gap (> 1e-7),
        // exercising the exact aggregated MIP fallback against the monolithic MILP.
        let mut m = Machine::load(root.join("machines/h100-host.yaml"))
            .expect("h100-host")
            .machine;
        // Amplify host path latency so paying it on extra layers is strictly suboptimal.
        m.device.paths[1].latency_ns = crate::units::Nanos(500_000.0);
        // Shrink HBM so llama-3.1-8b spills ~25% of its layers to host.
        m.device.tiers[0].capacity_bytes = crate::units::Bytes(12e9);
        let spec = ModelSpec::from_hf_config_path(root.join("models/llama-3.1-8b/config.json"))
            .expect("llama-3.1-8b");
        let model = Inventory::from_spec(&spec);
        let cm = CostModel::new(&model, &m, Calib::default());
        let plan = Plan {
            tp: 1,
            dp: 1,
            pp: 1,
            ..Plan::default()
        };
        let state = State {
            contexts: vec![1024.0; 4],
            ..State::default()
        };
        let got = cm
            .place(&plan, &state, Mode::Hal)
            .expect("place")
            .expect("feasible");
        let want = monolithic_milp_objective(&cm, &plan, &state, Mode::Hal).expect("mono feasible");
        assert!(got.step.feasible);
        let rel = (got.objective_s - want).abs() / want.max(1e-12);
        assert!(
            rel <= 1e-6,
            "high-latency fallback: obj {:.12e} vs monolithic {:.12e} (rel={rel:.3e})",
            got.objective_s,
            want
        );
    }

    /// Place with the given solver path: (presolve off, random seed).
    fn place_on_path(
        cm: &CostModel<'_>,
        plan: &Plan,
        state: &State,
        mode: Mode,
        path: (bool, i32),
    ) -> Option<Placed> {
        TEST_SOLVER_PATH.with(|p| p.set(path));
        let placed = cm.place(plan, state, mode).expect("place");
        TEST_SOLVER_PATH.with(|p| p.set((false, 0)));
        placed
    }

    /// The two searches reported on #479 after #496: a stage at its capacity limit, where the
    /// grouped choice is feasible only within the solver's tolerance (Qwen3-32B on one Corsair
    /// card), and a tie between weights and KV cache on the fast tier that only the position
    /// premium breaks (Llama 3.2 3B).
    #[test]
    fn engine_counts_match_the_per_layer_milp_on_the_479_searches() {
        use crate::cost::search::{DEFAULT_TIE_BAND, SplitSpace, Stages, TtftLimit};
        for (model_name, machine_name, weight_format, prompt_tokens, target_s) in [
            ("qwen3-32b", "corsair-1card", NumFormat::Mxint4, 128, 0.005),
            ("llama-3.2-3b", "fractile-like", NumFormat::Bf16, 8192, 4.0),
        ] {
            let (model, m) = load_case(model_name, machine_name);
            let cm = CostModel::new(&model, &m, Calib::default());
            let plan = Plan {
                weight_format,
                kv_format: NumFormat::Bf16,
                ..Plan::default()
            };
            let state = State {
                contexts: vec![4096.0; 8],
                ..State::default()
            };
            let space = SplitSpace {
                groups: vec![1, 2, 4],
                stages: Stages::Rebalanced,
                ..SplitSpace::new(m.device_count)
            };
            let limit = TtftLimit {
                prompt_tokens,
                images: 0.0,
                target_s,
            };
            let search = |off: bool| {
                NO_ENGINE_COUNTS.with(|c| c.set(off));
                let r = cm.search_within(
                    &plan,
                    &state,
                    &space,
                    Mode::Engine,
                    true,
                    DEFAULT_TIE_BAND,
                    Some(limit),
                );
                NO_ENGINE_COUNTS.with(|c| c.set(false));
                r.map(|r| {
                    r.best
                        .map(|b| (b.plan.layer_placement, b.step.tpot.to_bits()))
                })
            };
            let (with, without) = (search(false), search(true));
            assert_eq!(
                format!("{with:?}"),
                format!("{without:?}"),
                "{model_name}@{machine_name}"
            );
        }
    }

    /// Cases where capacity binds, so the time optimum has many placements (#157).
    fn spilling_cases() -> Vec<(&'static str, &'static str, u32, u32, usize, u32)> {
        vec![
            ("llama-3.1-8b", "corsair-1card", 4, 2, 16, 4096),
            ("llama-3.1-8b", "sn40l-16", 16, 1, 1, 4132),
            ("gemma-3-1b", "corsair-2card-bridged", 4, 4, 16, 4096),
            ("qwen3.5-4b", "corsair-1card", 2, 2, 8, 8192),
            ("llama-3.1-8b", "rtx4060-1", 1, 1, 8, 4096),
            ("qwen3-30b-a3b", "rtx4090x4", 2, 2, 32, 8192),
            ("gemma-3-4b", "rtx4060-1", 1, 1, 16, 8192),
        ]
    }

    fn load_case(model_name: &str, machine_name: &str) -> (Inventory, Machine) {
        let root = repo_root();
        let spec = ModelSpec::from_hf_config_path(
            root.join("models").join(model_name).join("config.json"),
        )
        .expect("model");
        let m = Machine::load(root.join("machines").join(format!("{machine_name}.yaml")))
            .expect("machine")
            .machine;
        (Inventory::from_spec(&spec), m)
    }

    #[test]
    fn early_keys_distinguish_order_boundaries_and_float_bits() {
        let (model, machine) = load_case("llama-3.1-8b", "h100x8-nvlink");
        let cm = CostModel::new(&model, &machine, Calib::default());
        let state = State {
            contexts: vec![2048.0; 8],
            ..State::default()
        };
        let mut ctx = PlacementContext::new(&cm, &Plan::default(), &state, Mode::Hal).unwrap();
        let mut info = [TypeMaskInfo {
            tid: 0,
            cnt: 16,
            active_classes: vec![0, 2],
            dummy_fracs: [None, None, None],
            lat_paths: vec![0, 1],
            masks: vec![1, 2, 3],
        }];
        let mask = ctx.mask_key(&info, true, false).unwrap();
        assert_ne!(mask, ctx.mask_key(&info, false, true).unwrap());
        info[0].masks.swap(0, 1);
        assert_ne!(mask, ctx.mask_key(&info, true, false).unwrap());
        info[0].masks.swap(0, 1);
        let bw = [3.0, 1.0];
        let cap = ctx.capacity_key(&[16, 16], &bw, 4.0, false).unwrap();
        assert_ne!(cap, ctx.capacity_key(&[15, 17], &bw, 4.0, false).unwrap());
        assert_ne!(cap, ctx.capacity_key(&[16, 16], &bw, 4.0, true).unwrap());
        let cont = ctx.continuous_key(&[16, 16]).unwrap();
        assert_ne!(cont, cap);
        assert_ne!(cont, ctx.continuous_key(&[15, 17]).unwrap());
        let prev = ctx.path_lat_us[0];
        ctx.path_lat_us[0] = prev.next_up();
        assert_ne!(cont, ctx.continuous_key(&[16, 16]).unwrap());
        ctx.path_lat_us[0] = prev;
        let constant = ctx.type_terms[0].t_const;
        ctx.type_terms[0].t_const = constant.next_up();
        assert_ne!(cont, ctx.continuous_key(&[16, 16]).unwrap());
        ctx.type_terms[0].t_const = constant;
        assert_eq!(cap, ctx.capacity_key(&[16, 16], &bw, 4.0, false).unwrap());
        ctx.tier_limits[0] = ctx.tier_limits[0].next_down();
        assert_ne!(mask, ctx.mask_key(&info, true, false).unwrap());
        assert_ne!(cap, ctx.capacity_key(&[16, 16], &bw, 4.0, false).unwrap());
    }

    #[test]
    fn repeated_rows_expand_before_the_plan_leaves_placement() {
        let (mut model, machine) = load_case("llama-3.1-8b", "h100x8-nvlink");
        let plan = Plan {
            tp: 2,
            pp: 4,
            stage_layers: Some(vec![6, 10, 10, 6]),
            ..Plan::default()
        };
        let state = State {
            contexts: vec![2048.0; 8],
            ..State::default()
        };
        // Offset numbering takes the ordinary per-layer path. Both must
        // publish the same rows and score every layer in the same order.
        let mut rows = Vec::new();
        for offset in [0, 100] {
            for l in &mut model.layers {
                l.index += offset;
            }
            let cm = CostModel::new(&model, &machine, Calib::default());
            let ctx = PlacementContext::new(&cm, &plan, &state, Mode::Hal).unwrap();
            let trial = ctx
                .trial_for_stages(&plan, &state, &mut StageMilpCache::new())
                .unwrap()
                .unwrap();
            assert_eq!(trial.placed.plan.layer_placement.len() < 32, offset == 0);
            let result = trial.finish();
            assert_eq!(result.plan.layer_placement.len(), model.layers.len());
            assert_eq!(result.step, cm.step(&result.plan, &state, true).unwrap());
            rows.push(
                model
                    .layers
                    .iter()
                    .map(|l| result.plan.layer_placement[&l.index.to_string()].clone())
                    .collect::<Vec<_>>(),
            );
        }
        assert_eq!(rows[0], rows[1]);
    }

    #[test]
    fn stage_helpers_preserve_boundaries_and_repeated_stage_costs() {
        let (model, m) = load_case("llama-3.1-8b", "h100x8-nvlink");
        let cm = CostModel::new(&model, &m, Calib::default());
        let plan = Plan {
            tp: 2,
            pp: 4,
            ..Plan::default()
        };
        let state = State {
            contexts: vec![2048.0; 8],
            ..State::default()
        };
        let ctx =
            PlacementContext::new(&cm, &plan, &cm.padded(&state).unwrap(), Mode::Hal).unwrap();
        let serial = ctx.place_for_stages(&plan, &state).unwrap().unwrap();
        let sizes = plan.stages(32).unwrap();
        for (slots, primed) in [(0, 0), (1, 2), (2, 3), (3, 3)] {
            let mut cache = StageMilpCache::new();
            for round in 0..2 {
                ctx.prime_stages(&sizes, &mut cache, slots).unwrap();
                assert_eq!(cache.len(), if round == 0 { primed } else { 3 });
                let got = ctx
                    .place_for_stages_cached(&plan, &state, &mut cache)
                    .unwrap()
                    .unwrap();
                assert_eq!(cache.len(), 3); // embedding, common middle stages, head
                assert_eq!(serial.plan.placement, got.plan.placement);
                assert_eq!(serial.plan.layer_placement, got.plan.layer_placement);
                assert_eq!(serial.objective_s.to_bits(), got.objective_s.to_bits());
                assert_eq!(serial.step.tpot.to_bits(), got.step.tpot.to_bits());
            }
        }
    }

    #[test]
    fn placement_does_not_depend_on_solver_path() {
        let paths = [(false, 0), (true, 0), (false, 7), (true, 12345)];
        let mut checked = 0;
        for (model_name, machine_name, tp, pp, conc, ctx_len) in spilling_cases() {
            let (model, m) = load_case(model_name, machine_name);
            let cm = CostModel::new(&model, &m, Calib::default());
            let mut plan = Plan {
                tp,
                pp,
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
                let at = format!("{model_name}@{machine_name} tp{tp} pp{pp} {mode:?}");
                let first = place_on_path(&cm, &plan, &state, mode, paths[0]);
                for &path in &paths[1..] {
                    let other = place_on_path(&cm, &plan, &state, mode, path);
                    match (&first, &other) {
                        (None, None) => {}
                        (Some(a), Some(b)) => {
                            assert_eq!(
                                a.plan.layer_placement, b.plan.layer_placement,
                                "{at}: layer placement differs on solver path {path:?}"
                            );
                            assert_eq!(
                                a.plan.placement, b.plan.placement,
                                "{at}: head/embedding placement differs on solver path {path:?}"
                            );
                            assert!(
                                a.step.tpot.to_bits() == b.step.tpot.to_bits(),
                                "{at}: TPOT {} vs {} on solver path {path:?}",
                                a.step.tpot,
                                b.step.tpot
                            );
                            assert!(
                                a.objective_s.to_bits() == b.objective_s.to_bits(),
                                "{at}: objective {} vs {} on solver path {path:?}",
                                a.objective_s,
                                b.objective_s
                            );
                        }
                        _ => panic!("{at}: feasibility differs on solver path {path:?}"),
                    }
                }
                checked += usize::from(first.is_some());
            }
        }
        assert!(
            checked >= 6,
            "too few feasible cases ({checked}) to test anything"
        );
        assert_eq!(
            INEXACT.with(std::cell::Cell::get),
            0,
            "a canonical vertex fell back to the solver's values"
        );
    }

    /// Grouping identical layers in Engine mode (#365) changes no placement: the per-layer
    /// MILP alone gives the same plan, step time and objective, bit for bit.
    #[test]
    fn engine_counts_match_the_per_layer_milp() {
        let mut compared = 0;
        let mut differ = Vec::new();
        // Spilling cases, plus two where an earlier version picked another equal-time placement:
        // a tight symmetry row narrowed the time-optimal face (SN40L), and a tie between layer
        // types that only the position premium breaks (Gemma 3, sliding and global layers).
        let mut cases = spilling_cases();
        cases.push(("llama-3.1-8b", "sn40l-8", 8, 1, 16, 8192));
        cases.push(("gemma-3-4b", "corsair-4card", 8, 1, 4, 8192));
        for (model_name, machine_name, tp, pp, conc, ctx_len) in cases {
            let (model, m) = load_case(model_name, machine_name);
            let cm = CostModel::new(&model, &m, Calib::default());
            let mut plan = Plan {
                tp,
                pp,
                ..Plan::default()
            };
            if machine_name.starts_with("corsair") {
                plan.weight_format = NumFormat::Mxint8;
                plan.compute_format = Some(NumFormat::Mxint8);
            }
            for conc in [1, conc, 4 * conc] {
                let state = State {
                    contexts: vec![f64::from(ctx_len); conc],
                    ..State::default()
                };
                let at = format!("{model_name}@{machine_name} tp{tp} pp{pp} conc{conc}");
                let with = place_on_path(&cm, &plan, &state, Mode::Engine, (false, 1));
                NO_ENGINE_COUNTS.with(|c| c.set(true));
                let without = place_on_path(&cm, &plan, &state, Mode::Engine, (false, 1));
                NO_ENGINE_COUNTS.with(|c| c.set(false));
                match (&with, &without) {
                    (None, None) => {}
                    (Some(a), Some(b)) => {
                        compared += 1;
                        if a.plan.layer_placement != b.plan.layer_placement
                            || a.plan.placement != b.plan.placement
                            || a.step.tpot.to_bits() != b.step.tpot.to_bits()
                            || a.objective_s.to_bits() != b.objective_s.to_bits()
                        {
                            differ.push(format!(
                                "{at}: objective {} vs {}, tpot {} vs {}",
                                a.objective_s, b.objective_s, a.step.tpot, b.step.tpot
                            ));
                        }
                    }
                    _ => differ.push(format!("{at}: feasibility differs")),
                }
            }
        }
        assert!(differ.is_empty(), "{}", differ.join("\n"));
        assert!(compared >= 10, "too few feasible cases ({compared})");
    }

    /// A solve that stops without an answer is a solver error, which the search propagates,
    /// never `CostError::Plan`, which it reads as an infeasible split and skips (#396).
    #[test]
    fn limits_and_solver_errors_are_never_infeasible() {
        for st in [
            HighsModelStatus::ReachedTimeLimit,
            HighsModelStatus::ReachedIterationLimit,
            HighsModelStatus::ReachedSolutionLimit,
            HighsModelStatus::SolveError,
            HighsModelStatus::Unknown,
            HighsModelStatus::UnboundedOrInfeasible,
        ] {
            assert!(matches!(solver_failed(st), CostError::Solver(_)), "{st:?}");
        }
    }
}
