//! The outer solve of a heterogeneous deployment (decision 0018, step 6): how many machines of
//! each pool each unit gets, which configurations run on them, and where the traffic between
//! units flows, under pool, unit and link constraints.
//!
//! Each unit's configurations come from the exact per-unit search (one plan per instance size,
//! with its rate per instance). The model is exact over the configurations it is given, and
//! lexicographic like placement (decision 0017), so the same inputs give the same answer on
//! every solver path:
//!
//! - the highest rate (or, with a target rate, the lowest cost);
//! - then the fewest devices on the machines used;
//! - then the lowest cost (with a target rate: already chosen);
//! - then pool, unit and configuration order.
//!
//! Machines aren't shared between configurations. A machine runs as many instances of one
//! configuration as fit; an instance larger than a machine takes whole machines. So on a pool,
//! only the configuration with the best rate per machine among those that fit on one machine
//! matters, plus the larger ones that no mix beats; the rest are dropped before the solve.
//!
//! Traffic between units on the same pool is free unless a link from that pool to itself is
//! given; traffic between different pools needs a link between them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::cost::CostError;
use crate::cost::placement::{Milp, solve_canonical, solve_mip};

/// Machines of one kind.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pool {
    /// How many machines the deployment may use.
    pub machines: u32,
    /// Devices on one machine.
    pub devices_per_machine: u32,
    /// One machine's cost, if priced.
    #[serde(default)]
    pub machine_cost: Option<f64>,
}

/// One way to run one instance of a unit on one pool.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// The unit it runs.
    pub unit: usize,
    /// The pool it runs on.
    pub pool: usize,
    /// Devices one instance uses.
    pub devices: u32,
    /// Requests per second one instance serves.
    pub rate: f64,
}

/// Units `from` and `to` exchange `bytes_per_request` for every request.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Edge {
    /// The sending unit.
    pub from: usize,
    /// The receiving unit.
    pub to: usize,
    /// Bytes sent per request.
    pub bytes_per_request: f64,
}

/// A directed link from one pool to another (or to itself), with its capacity. Several edges
/// may share it.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    /// The sending pool.
    pub from_pool: usize,
    /// The receiving pool.
    pub to_pool: usize,
    /// Bytes per second it carries.
    pub capacity_bytes_per_s: f64,
}

/// What the outer solve optimises first.
#[derive(Clone, Copy, Debug)]
pub enum Goal {
    /// The highest rate the pools can serve.
    MaxRate,
    /// The cheapest way to serve this rate (requests per second).
    MinCost(f64),
}

/// Pools, units, their configurations, the edges between units and the links between pools.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Graph {
    /// Machine pools.
    pub pools: Vec<Pool>,
    /// How many units; each serves every request.
    pub units: usize,
    /// Every unit's configurations on every pool that may hold it.
    pub configs: Vec<Config>,
    /// Traffic between units.
    #[serde(default)]
    pub edges: Vec<Edge>,
    /// Links between pools.
    #[serde(default)]
    pub links: Vec<Link>,
}

/// Instances (and the machines they take) of one configuration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Chosen {
    /// Index into [`Graph::configs`].
    pub config: usize,
    /// Instances running.
    pub instances: u32,
    /// Machines they take.
    pub machines: u32,
}

/// Requests per second of an edge between two pools.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Flow {
    /// Index into [`Graph::edges`].
    pub edge: usize,
    /// The sending unit's pool.
    pub from_pool: usize,
    /// The receiving unit's pool.
    pub to_pool: usize,
    /// Requests per second between them.
    pub requests_per_s: f64,
}

/// The outer solve's answer.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Solution {
    /// The rate served.
    pub requests_per_s: f64,
    /// Devices on the machines used.
    pub devices: u64,
    /// Cost of the machines used (priced pools only).
    pub cost: f64,
    /// Instances per configuration, in configuration order.
    pub chosen: Vec<Chosen>,
    /// Traffic per edge and pool pair.
    pub flows: Vec<Flow>,
    /// `None` when the solve was exact over every pool. Otherwise the pools solved exactly
    /// ([`EXACT_POOLS`]); the rest kept their LP relaxation's counts, rounded down.
    pub pools_limited_to: Option<Vec<usize>>,
}

/// Graphs with at most this many pools are solved exactly. In larger ones only the pools their
/// LP relaxation uses most are solved exactly; the others keep the relaxation's machine counts,
/// rounded down (decision 0018's fallback). The exact solve over every pool took 8-77 s at 10
/// pools on synthetic graphs, against a 10 s budget.
pub const EXACT_POOLS: usize = 5;

/// Tolerance when holding an earlier stage's optimum: relative and absolute. The absolute part
/// sits above the solver's feasibility tolerance, as in placement (decision 0017).
const HOLD_REL: f64 = 1e-9;
const HOLD_ABS: f64 = 1e-6;

/// How a kept configuration enters the model.
struct Kept {
    config: usize,
    /// Instances per machine (fits on one machine), or 0.
    per_machine: u32,
    /// Machines per instance (larger than one machine), or 0.
    machines_each: u32,
    /// Its integer column: machines (per-machine kind) or instances (larger kind).
    col: usize,
}

/// (edge, from pool, to pool, column).
type FlowCol = (usize, usize, usize, usize);
/// (column, coefficient) terms of a row or objective.
type Terms = Vec<(usize, f64)>;

struct Columns {
    rate: usize,
    kept: Vec<Kept>,
    /// Per (unit, pool) holding any configuration: its served rate.
    served: Vec<((usize, usize), usize)>,
    flow: Vec<FlowCol>,
}

/// `n` primes, for tie-break weights whose integer combinations don't coincide.
fn primes(n: usize) -> Vec<u64> {
    let mut ps: Vec<u64> = Vec::with_capacity(n);
    let mut c = 2u64;
    while ps.len() < n {
        if ps
            .iter()
            .take_while(|&&p| p * p <= c)
            .all(|&p| !c.is_multiple_of(p))
        {
            ps.push(c);
        }
        c += 1;
    }
    ps
}

impl Graph {
    fn check(&self) -> Result<(), CostError> {
        let bad = |m: String| Err(CostError::Plan(format!("deployment graph: {m}")));
        for (i, p) in self.pools.iter().enumerate() {
            if p.devices_per_machine == 0 {
                return bad(format!("pool {i} has no devices per machine"));
            }
            if p.machine_cost.is_some_and(|c| !(c.is_finite() && c >= 0.0)) {
                return bad(format!("pool {i}'s machine cost must be finite and >= 0"));
            }
        }
        for (i, c) in self.configs.iter().enumerate() {
            if c.unit >= self.units || c.pool >= self.pools.len() {
                return bad(format!(
                    "configuration {i} names a unit or pool that doesn't exist"
                ));
            }
            if c.devices == 0 || !(c.rate.is_finite() && c.rate > 0.0) {
                return bad(format!(
                    "configuration {i} needs devices and a positive rate"
                ));
            }
        }
        for (i, e) in self.edges.iter().enumerate() {
            if e.from >= self.units || e.to >= self.units || e.from == e.to {
                return bad(format!("edge {i} must join two different units"));
            }
            if !(e.bytes_per_request.is_finite() && e.bytes_per_request >= 0.0) {
                return bad(format!(
                    "edge {i}'s bytes per request must be finite and >= 0"
                ));
            }
        }
        for (i, l) in self.links.iter().enumerate() {
            if l.from_pool >= self.pools.len() || l.to_pool >= self.pools.len() {
                return bad(format!("link {i} names a pool that doesn't exist"));
            }
            if !(l.capacity_bytes_per_s.is_finite() && l.capacity_bytes_per_s >= 0.0) {
                return bad(format!("link {i}'s capacity must be finite and >= 0"));
            }
        }
        Ok(())
    }

    /// Per (unit, pool), the configurations that matter, in configuration order: the first with
    /// the best rate per machine among those that fit on one machine, and each larger one that
    /// no other larger one (no more machines, no less rate) or whole machines of the best
    /// smaller one beats. Dropping the rest keeps every optimum: machines aren't shared, so a
    /// dropped configuration's machines can always run a kept one instead, at no less rate.
    fn kept(&self) -> Vec<(usize, u32, u32)> {
        let mut out = Vec::new();
        for p in 0..self.pools.len() {
            let per = self.pools[p].devices_per_machine;
            for u in 0..self.units {
                let ks: Vec<_> = (0..self.configs.len())
                    .filter(|&k| self.configs[k].unit == u && self.configs[k].pool == p)
                    .collect();
                let per_machine_rate = |k: usize| {
                    let c = &self.configs[k];
                    f64::from(per / c.devices) * c.rate
                };
                let mut best: Option<usize> = None;
                for &k in &ks {
                    if self.configs[k].devices <= per
                        && best.is_none_or(|b| per_machine_rate(k) > per_machine_rate(b))
                    {
                        best = Some(k);
                    }
                }
                let rho = best.map_or(0.0, per_machine_rate);
                let each = |k: usize| self.configs[k].devices.div_ceil(per);
                let mut chosen: Vec<(usize, u32, u32)> = Vec::new();
                for &k in &ks {
                    let c = &self.configs[k];
                    if c.devices <= per {
                        if Some(k) == best {
                            chosen.push((k, per / c.devices, 0));
                        }
                        continue;
                    }
                    let m = each(k);
                    let beaten_small = rho * f64::from(m) >= c.rate;
                    let beaten_large = ks.iter().any(|&j| {
                        let o = &self.configs[j];
                        j != k
                            && o.devices > per
                            && each(j) <= m
                            && o.rate >= c.rate
                            && (each(j) < m || o.rate > c.rate || j < k)
                    });
                    if !beaten_small && !beaten_large {
                        chosen.push((k, 0, m));
                    }
                }
                chosen.sort_unstable();
                out.extend(chosen);
            }
        }
        out
    }

    /// The model with no objective yet, and its columns.
    fn model(&self, goal: Goal) -> (Milp, Columns) {
        let mut m = Milp::default();
        let rate = match goal {
            Goal::MaxRate => m.add_column(0.0, 0.0..),
            Goal::MinCost(r) => m.add_column(0.0, r..=r),
        };
        let kept: Vec<Kept> = self
            .kept()
            .into_iter()
            .map(|(config, per_machine, machines_each)| {
                let cap = f64::from(self.pools[self.configs[config].pool].machines);
                let hi = if per_machine > 0 {
                    cap
                } else {
                    (cap / f64::from(machines_each)).floor()
                };
                let col = m.add_column_with_integrality(0.0, 0.0..=hi, true);
                Kept {
                    config,
                    per_machine,
                    machines_each,
                    col,
                }
            })
            .collect();
        // Each pool's machines.
        for (p, pool) in self.pools.iter().enumerate() {
            let row: Vec<_> = (kept.iter())
                .filter(|k| self.configs[k.config].pool == p)
                .map(|k| (k.col, Self::machines_per_unit(k)))
                .collect();
            if !row.is_empty() {
                m.add_row(..=f64::from(pool.machines), row);
            }
        }
        // Each unit serves the whole rate, split over the pools that hold it.
        let mut served = Vec::new();
        for u in 0..self.units {
            let mut split = vec![(rate, -1.0)];
            for p in 0..self.pools.len() {
                let ks: Vec<_> = (kept.iter())
                    .filter(|k| {
                        self.configs[k.config].unit == u && self.configs[k.config].pool == p
                    })
                    .collect();
                if ks.is_empty() {
                    continue;
                }
                let y = m.add_column(0.0, 0.0..);
                let mut cap = vec![(y, 1.0)];
                cap.extend(ks.iter().map(|k| (k.col, -self.rate_per_unit(k))));
                m.add_row(..=0.0, cap);
                split.push((y, 1.0));
                served.push(((u, p), y));
            }
            m.add_row(0.0..=0.0, split);
        }
        let flow = self.add_traffic(&mut m, &served);
        (
            m,
            Columns {
                rate,
                kept,
                served,
                flow,
            },
        )
    }

    /// Each edge's traffic between the pools of its two units, over links: a column per
    /// (edge, from pool, to pool) that can carry it.
    fn add_traffic(&self, m: &mut Milp, served: &[((usize, usize), usize)]) -> Vec<FlowCol> {
        let served_at = |u: usize| -> Vec<(usize, usize)> {
            (served.iter())
                .filter(|((v, _), _)| *v == u)
                .map(|((_, p), y)| (*p, *y))
                .collect()
        };
        let mut flow = Vec::new();
        let mut on_link: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.links.len()];
        for (e, edge) in self.edges.iter().enumerate() {
            let (from, to) = (served_at(edge.from), served_at(edge.to));
            let mut out: Vec<Vec<(usize, f64)>> = vec![Vec::new(); from.len()];
            let mut inn: Vec<Vec<(usize, f64)>> = vec![Vec::new(); to.len()];
            for (i, &(a, _)) in from.iter().enumerate() {
                for (j, &(b, _)) in to.iter().enumerate() {
                    let links: Vec<_> = (0..self.links.len())
                        .filter(|&l| self.links[l].from_pool == a && self.links[l].to_pool == b)
                        .collect();
                    if a != b && links.is_empty() {
                        continue;
                    }
                    let f = m.add_column(0.0, 0.0..);
                    out[i].push((f, 1.0));
                    inn[j].push((f, 1.0));
                    for l in links {
                        on_link[l].push((f, edge.bytes_per_request));
                    }
                    flow.push((e, a, b, f));
                }
            }
            for (side, cols) in [(&from, out), (&to, inn)] {
                for (&(_, y), mut row) in side.iter().zip(cols) {
                    row.push((y, -1.0));
                    m.add_row(0.0..=0.0, row);
                }
            }
        }
        // In units of the link's capacity, so the row is scaled like the others.
        for (l, row) in on_link.into_iter().enumerate() {
            let cap = self.links[l].capacity_bytes_per_s;
            if row.is_empty() {
                continue;
            }
            if cap > 0.0 {
                m.add_row(
                    ..=1.0,
                    row.into_iter()
                        .map(|(f, b)| (f, b / cap))
                        .collect::<Vec<_>>(),
                );
            } else {
                m.add_row(..=0.0, row);
            }
        }
        flow
    }

    /// Machines per unit of a kept configuration's column.
    fn machines_per_unit(k: &Kept) -> f64 {
        if k.per_machine > 0 {
            1.0
        } else {
            f64::from(k.machines_each)
        }
    }

    /// Rate per unit of a kept configuration's column.
    fn rate_per_unit(&self, k: &Kept) -> f64 {
        let r = self.configs[k.config].rate;
        if k.per_machine > 0 {
            f64::from(k.per_machine) * r
        } else {
            r
        }
    }

    /// Per column: (devices on the machines it takes, their cost).
    fn spend(&self, c: &Columns) -> (Terms, Terms) {
        let mut devices = Vec::new();
        let mut cost = Vec::new();
        for k in &c.kept {
            let pool = &self.pools[self.configs[k.config].pool];
            let machines = Self::machines_per_unit(k);
            devices.push((k.col, machines * f64::from(pool.devices_per_machine)));
            cost.push((k.col, machines * pool.machine_cost.unwrap_or(0.0)));
        }
        (devices, cost)
    }

    /// Tie-break weights (decision 0017): integer columns prefer earlier pools, units and
    /// configurations; continuous ones are spread so the final vertex is unique. Square roots of
    /// distinct primes keep integer combinations from tying.
    #[allow(clippy::cast_precision_loss)] // small counts and primes
    fn canonical(&self, m: &mut Milp, c: &Columns, rate: f64) {
        let ints = c.kept.len();
        let ps = primes(ints + c.served.len() + c.flow.len());
        let frac = |i: usize| {
            let r = (ps[i] as f64).sqrt();
            r - r.floor()
        };
        let mut order: Vec<usize> = (0..ints).collect();
        order.sort_by_key(|&i| {
            let k = &self.configs[c.kept[i].config];
            (k.pool, k.unit, c.kept[i].config)
        });
        for (rank, &i) in order.iter().enumerate() {
            let w = 1e4 * (1.0 + 0.1 * rank as f64 / ints as f64 + 0.01 * frac(rank));
            m.set_canon(c.kept[i].col, w);
        }
        // Continuous columns only order vertices among equal integer choices. Each weight is in
        // units of the rate, so their whole contribution (at most 2e-3 per column) stays below
        // the integer weights' gaps (about 1e3 / integer columns), while each weight stays
        // above the LP's optimality tolerance for rates up to about 1e4 requests per second.
        let scale = 1e-3 / rate.max(1.0);
        m.set_canon(c.rate, -scale);
        let cont = c
            .served
            .iter()
            .map(|(_, y)| *y)
            .chain(c.flow.iter().map(|f| f.3));
        for (i, col) in cont.enumerate() {
            m.set_canon(col, scale * (1.0 + frac(ints + i)));
        }
    }

    /// The value of `terms` (over integer columns) at `x` rounded: a solution within the
    /// solver's tolerance of integral can report slightly less than any integral one reaches.
    fn rounded(terms: &[(usize, f64)], x: &[f64]) -> f64 {
        terms.iter().map(|&(j, a)| a * x[j].round()).sum()
    }

    /// Set the stage objective; the others are zero.
    fn objective(m: &mut Milp, terms: &[(usize, f64)]) {
        m.time.fill(0.0);
        for &(j, a) in terms {
            m.time[j] += a;
        }
    }

    /// The lexicographic optimum for `goal`, or `None` if no deployment serves it.
    ///
    /// # Errors
    ///
    /// Invalid inputs, or a solver failure.
    pub fn solve(&self, goal: Goal) -> Result<Option<Solution>, CostError> {
        self.solve_limited(goal, EXACT_POOLS)
    }

    /// [`Graph::solve`] with the most pools solved exactly given.
    ///
    /// # Errors
    ///
    /// Invalid inputs, or a solver failure.
    pub fn solve_limited(
        &self,
        goal: Goal,
        exact_pools: usize,
    ) -> Result<Option<Solution>, CostError> {
        self.check()?;
        if let Goal::MinCost(r) = goal
            && !(r.is_finite() && r > 0.0)
        {
            return Err(CostError::Plan(
                "deployment graph: target rate must be > 0".into(),
            ));
        }
        if self.pools.len() <= exact_pools {
            return self.solve_exact(goal, &BTreeMap::new());
        }
        let Some((pools, lp)) = self.relaxed(goal, exact_pools)? else {
            return Ok(None);
        };
        let fixed = self.round_within_pools(&lp, &pools);
        Ok(self.solve_exact(goal, &fixed)?.map(|mut s| {
            s.pools_limited_to = Some(pools);
            s
        }))
    }

    /// Counts for the pools outside `exact`, from the relaxation's `lp` values: each rounded
    /// down, then the pool's spare machines go to the counts with the largest fractional parts
    /// (ties in configuration order), up to their rounded-up value. Never overfills a pool.
    fn round_within_pools(&self, lp: &[(usize, f64)], exact: &[usize]) -> BTreeMap<usize, f64> {
        let mut out = BTreeMap::new();
        for p in (0..self.pools.len()).filter(|p| !exact.contains(p)) {
            let kept = self.kept();
            let each = |k: usize| -> f64 {
                let &(_, per, m) = kept.iter().find(|(c, _, _)| *c == k).expect("kept");
                if per > 0 { 1.0 } else { f64::from(m) }
            };
            let here: Vec<(usize, f64)> = (lp.iter())
                .filter(|(k, _)| self.configs[*k].pool == p)
                .copied()
                .collect();
            let mut spare = f64::from(self.pools[p].machines);
            for &(k, v) in &here {
                let f = (v + 1e-9).floor().max(0.0);
                spare -= f * each(k);
                out.insert(k, f);
            }
            let mut frac: Vec<(usize, f64)> = (here.iter())
                .map(|&(k, v)| (k, v - out[&k]))
                .filter(|&(_, f)| f > 1e-9)
                .collect();
            frac.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            for (k, _) in frac {
                if each(k) <= spare + 1e-9 {
                    spare -= each(k);
                    *out.get_mut(&k).expect("inserted") += 1.0;
                }
            }
        }
        out
    }

    /// The `n` pools the LP relaxation uses most (by devices), in pool order, and the
    /// relaxation's value per kept configuration. The relaxation is solved like placement
    /// (decision 0017): its objective, then a canonical vertex recomputed exactly, so neither
    /// depends on the solver path. `None` if even the relaxation can't serve the goal.
    #[allow(clippy::type_complexity)]
    fn relaxed(
        &self,
        goal: Goal,
        n: usize,
    ) -> Result<Option<(Vec<usize>, Vec<(usize, f64)>)>, CostError> {
        let (mut m, cols) = self.model(goal);
        m.relax();
        let (devices, cost) = self.spend(&cols);
        let rate = match goal {
            Goal::MaxRate => {
                Self::objective(&mut m, &[(cols.rate, -1.0)]);
                1.0
            }
            Goal::MinCost(r) => {
                Self::objective(&mut m, &cost);
                r
            }
        };
        self.canonical(&mut m, &cols, rate);
        let Some((x, _)) = solve_canonical(&m, None)? else {
            return Ok(None);
        };
        let mut used = vec![0.0_f64; self.pools.len()];
        for (&(col, d), k) in devices.iter().zip(&cols.kept) {
            used[self.configs[k.config].pool] += d * x[col];
        }
        let mut ps: Vec<usize> = (0..self.pools.len()).filter(|&p| used[p] > 0.0).collect();
        if ps.is_empty() {
            return Ok(None);
        }
        ps.sort_by(|&a, &b| used[b].total_cmp(&used[a]).then(a.cmp(&b)));
        ps.truncate(n);
        ps.sort_unstable();
        let lp = cols.kept.iter().map(|k| (k.config, x[k.col])).collect();
        Ok(Some((ps, lp)))
    }

    /// The lexicographic optimum, with the `fixed` configurations' columns (machines, or
    /// instances for those larger than a machine) held at the values given.
    fn solve_exact(
        &self,
        goal: Goal,
        fixed: &BTreeMap<usize, f64>,
    ) -> Result<Option<Solution>, CostError> {
        let (mut m, cols) = self.model(goal);
        for k in &cols.kept {
            if let Some(&v) = fixed.get(&k.config) {
                m.fix_column(k.col, v);
            }
        }
        let (devices, cost) = self.spend(&cols);
        let (rate, start);
        let lost = || CostError::Plan("deployment graph: lost an earlier stage's optimum".into());
        match goal {
            Goal::MaxRate => {
                Self::objective(&mut m, &[(cols.rate, -1.0)]);
                let Some(best) = solve_mip(&m, false, None)? else {
                    return Ok(None);
                };
                let r = -best.fun;
                rate = r;
                if r <= 0.0 {
                    return Ok(None);
                }
                m.add_row(r - HOLD_REL * r - HOLD_ABS.., [(cols.rate, 1.0)]);
                Self::objective(&mut m, &devices);
                let d = solve_mip(&m, false, Some(&best.x))?.ok_or_else(lost)?;
                m.add_row(..=Self::rounded(&devices, &d.x) + 0.5, devices);
                Self::objective(&mut m, &cost);
                start = Some(d.x);
            }
            Goal::MinCost(r) => {
                rate = r;
                Self::objective(&mut m, &cost);
                let Some(best) = solve_mip(&m, false, None)? else {
                    return Ok(None);
                };
                let c = Self::rounded(&cost, &best.x).max(best.fun);
                m.add_row(..=c + HOLD_REL * c.abs() + HOLD_ABS, cost);
                Self::objective(&mut m, &devices);
                start = Some(best.x);
            }
        }
        self.canonical(&mut m, &cols, rate);
        let Some((x, _)) = solve_canonical(&m, start.as_deref())? else {
            return Err(lost());
        };
        Ok(Some(self.read(&cols, &x)))
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // rounded counts >= 0
    fn read(&self, c: &Columns, x: &[f64]) -> Solution {
        let mut chosen = Vec::new();
        let (mut devices, mut cost) = (0u64, 0.0);
        for k in &c.kept {
            let v = x[k.col].round().max(0.0) as u32;
            if v == 0 {
                continue;
            }
            let (instances, machines) = if k.per_machine > 0 {
                (v * k.per_machine, v)
            } else {
                (v, v * k.machines_each)
            };
            let pool = &self.pools[self.configs[k.config].pool];
            devices += u64::from(machines) * u64::from(pool.devices_per_machine);
            cost += f64::from(machines) * pool.machine_cost.unwrap_or(0.0);
            chosen.push(Chosen {
                config: k.config,
                instances,
                machines,
            });
        }
        chosen.sort_by_key(|ch| ch.config);
        let flows = (c.flow.iter())
            .filter(|f| x[f.3] > 0.0)
            .map(|&(edge, from_pool, to_pool, f)| Flow {
                edge,
                from_pool,
                to_pool,
                requests_per_s: x[f],
            })
            .collect();
        Solution {
            pools_limited_to: None,
            requests_per_s: x[c.rate],
            devices,
            cost,
            chosen,
            flows,
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)] // synthetic test data
mod tests {
    use super::*;
    use crate::cost::placement::TEST_SOLVER_PATH;
    use std::time::Instant;

    /// A small deterministic generator (no external crate): 64-bit LCG.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn pick(&mut self, n: usize) -> usize {
            ((self.next() * n as f64) as usize).min(n - 1)
        }
    }

    /// A synthetic graph: `units` in a chain (prefill -> decode -> ...), `pools` machine kinds
    /// that differ in speed, size and price, `configs` instance sizes per (unit, pool), and
    /// shared links between some pool pairs.
    fn synthetic(seed: u64, pools: usize, units: usize, configs: usize, links: usize) -> Graph {
        let mut g = Lcg(seed);
        let pools_v: Vec<_> = (0..pools)
            .map(|_| Pool {
                machines: 4 + g.pick(29) as u32,
                devices_per_machine: [4, 8, 8, 16][g.pick(4)],
                machine_cost: Some((50.0 + 400.0 * g.next()).round()),
            })
            .collect();
        let mut cfgs = Vec::new();
        for p in 0..pools {
            for u in 0..units {
                let speed = 0.2 + 2.0 * g.next(); // this pool's fitness for this unit
                for _ in 0..configs {
                    let devices = 1 + g.pick(32) as u32;
                    let scale = f64::from(devices).powf(0.6 + 0.35 * g.next());
                    let rate = (speed * scale * (0.5 + g.next()) * 1000.0).round() / 1000.0;
                    cfgs.push(Config {
                        unit: u,
                        pool: p,
                        devices,
                        rate: rate.max(0.001),
                    });
                }
            }
        }
        let edges = (1..units)
            .map(|u| Edge {
                from: u - 1,
                to: u,
                bytes_per_request: 1e6 * (1.0 + 50.0 * g.next()),
            })
            .collect();
        let mut ls = Vec::new();
        for _ in 0..links {
            let (a, b) = (g.pick(pools), g.pick(pools));
            ls.push(Link {
                from_pool: a,
                to_pool: b,
                capacity_bytes_per_s: 1e9 * (1.0 + 99.0 * g.next()),
            });
        }
        Graph {
            pools: pools_v,
            units,
            configs: cfgs,
            edges,
            links: ls,
        }
    }

    fn on_path(g: &Graph, goal: Goal, path: (bool, i32)) -> Option<Solution> {
        TEST_SOLVER_PATH.with(|p| p.set(path));
        let s = g.solve(goal).unwrap();
        TEST_SOLVER_PATH.with(|p| p.set((false, 0)));
        s
    }

    #[test]
    fn two_pools_prefill_decode() {
        // Prefill is fast on pool 0, decode on pool 1; one link between them.
        let g = Graph {
            pools: vec![
                Pool {
                    machines: 2,
                    devices_per_machine: 8,
                    machine_cost: Some(100.0),
                },
                Pool {
                    machines: 2,
                    devices_per_machine: 8,
                    machine_cost: Some(60.0),
                },
            ],
            units: 2,
            configs: vec![
                Config {
                    unit: 0,
                    pool: 0,
                    devices: 8,
                    rate: 10.0,
                },
                Config {
                    unit: 0,
                    pool: 1,
                    devices: 8,
                    rate: 2.0,
                },
                Config {
                    unit: 1,
                    pool: 0,
                    devices: 8,
                    rate: 3.0,
                },
                Config {
                    unit: 1,
                    pool: 1,
                    devices: 8,
                    rate: 6.0,
                },
            ],
            edges: vec![Edge {
                from: 0,
                to: 1,
                bytes_per_request: 1e6,
            }],
            links: vec![Link {
                from_pool: 0,
                to_pool: 1,
                capacity_bytes_per_s: 1e9,
            }],
        };
        let s = g.solve(Goal::MaxRate).unwrap().unwrap();
        // Prefill on both pool-0 machines (20/s) feeds decode on both pool-1 machines (12/s).
        assert!((s.requests_per_s - 12.0).abs() < 1e-9, "{s:?}");
        let c = g.solve(Goal::MinCost(6.0)).unwrap().unwrap();
        // Cheapest for 6/s: one pool-0 prefill machine and one pool-1 decode machine.
        assert!((c.cost - 160.0).abs() < 1e-9, "{c:?}");
        // A tight link caps the rate: 4/s cross from pool 0's one machine, and pool 1 runs
        // prefill (2/s) on one machine and decode (6/s) on the other.
        let mut tight = g.clone();
        tight.links[0].capacity_bytes_per_s = 4e6;
        tight.pools[0].machines = 1;
        let t = tight.solve(Goal::MaxRate).unwrap().unwrap();
        assert!((t.requests_per_s - 6.0).abs() < 1e-9, "{t:?}");
    }

    /// Same answer on every solver path, within `budget_s` seconds each; prints the times.
    fn gate(g: &Graph, goals: &[Goal], budget_s: f64, label: &str) {
        let paths = [(false, 0), (true, 0), (false, 7), (true, 3)];
        for &goal in goals {
            let mut first = None;
            for (i, &p) in paths.iter().enumerate() {
                let t = Instant::now();
                let s = on_path(g, goal, p);
                let took = t.elapsed().as_secs_f64();
                eprintln!(
                    "{label} {goal:?} path {p:?}: {took:.2} s, {:?}",
                    s.as_ref().map(|s| (
                        s.requests_per_s,
                        s.devices,
                        s.cost,
                        s.pools_limited_to.clone()
                    ))
                );
                assert!(
                    took < budget_s,
                    "{label} {goal:?} path {p:?} took {took:.1} s"
                );
                if i == 0 {
                    first = Some(s);
                } else if Some(&s) != first.as_ref() {
                    let (a, b) = (first.clone().flatten().unwrap(), s.unwrap());
                    for (x, y) in a.chosen.iter().zip(&b.chosen) {
                        if x != y {
                            eprintln!("DIFF {x:?} vs {y:?}");
                        }
                    }
                    for (x, y) in a.flows.iter().zip(&b.flows) {
                        if x != y {
                            eprintln!("DIFF {x:?} vs {y:?}");
                        }
                    }
                    let canon = |sol: &Solution| -> f64 {
                        let (mut m, cols) = g.model(goal);
                        g.canonical(&mut m, &cols, sol.requests_per_s);
                        sol.chosen
                            .iter()
                            .map(|ch| {
                                let k = cols.kept.iter().find(|k| k.config == ch.config).unwrap();
                                let v = if k.per_machine > 0 {
                                    ch.machines
                                } else {
                                    ch.instances
                                };
                                m.canon[k.col] * f64::from(v)
                            })
                            .sum()
                    };
                    eprintln!("DIFF canon {} vs {}", canon(&a), canon(&b));
                    eprintln!(
                        "DIFF rate {:e} vs {:e}; lens {} {} / {} {}",
                        a.requests_per_s,
                        b.requests_per_s,
                        a.chosen.len(),
                        b.chosen.len(),
                        a.flows.len(),
                        b.flows.len()
                    );
                    panic!("{label} {goal:?} path {p:?} differs");
                }
            }
        }
    }

    /// The highest rate over every pool, for setting targets in the gate.
    fn exact_max(g: &Graph) -> f64 {
        g.solve_limited(Goal::MaxRate, usize::MAX)
            .unwrap()
            .unwrap()
            .requests_per_s
    }

    /// Decision 0018's scaling gate, as amended: 10 pools, 5 units and 50 configurations per
    /// (unit, pool) take under 10 s, with the same answer on every solver path. Above
    /// [`EXACT_POOLS`] that is the fallback's answer.
    #[test]
    #[ignore = "slow (minutes): cargo test --release -- --ignored scaling_gate"]
    fn scaling_gate() {
        for seed in 1..=3 {
            let g = synthetic(seed, 10, 5, 50, 12);
            let max = exact_max(&g);
            let goals = [Goal::MaxRate, Goal::MinCost(20.0), Goal::MinCost(0.5 * max)];
            gate(
                &g,
                &goals,
                10.0,
                &format!("10 pools seed {seed} (exact max {max:.3})"),
            );
        }
    }

    /// Small fleets are solved exactly, also near capacity.
    #[test]
    #[ignore = "slow (minutes): cargo test --release -- --ignored small_fleet_exact"]
    fn small_fleet_exact() {
        for seed in 1..=3 {
            let g = synthetic(seed, 5, 5, 50, 6);
            let max = exact_max(&g);
            let goals = [
                Goal::MaxRate,
                Goal::MinCost(0.5 * max),
                Goal::MinCost(0.9 * max),
            ];
            gate(
                &g,
                &goals,
                10.0,
                &format!("5 pools seed {seed} (exact max {max:.3})"),
            );
        }
    }
}
