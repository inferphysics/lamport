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
//! given; traffic between different pools needs a link between them. A configuration may pin
//! its traffic to one configuration of the receiving unit, or run several units in one instance
//! (colocated), serving whole requests with no traffic leaving it.

use std::collections::{BTreeMap, BTreeSet};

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
    /// Edges whose traffic from this configuration must go to one configuration of the
    /// receiving unit: its rate was worked out for that receiver (for example a prefill whose
    /// hand-off depends on the decode instance's size). Other edges go to any configuration.
    #[serde(default)]
    pub to: Vec<Target>,
    /// Other units each instance also runs, at the same rate: it serves whole requests through
    /// all of them (colocated prefill and decode, say), and the traffic between them stays inside
    /// it. Every edge touching one of its units must join two of them.
    #[serde(default)]
    pub colocated: Vec<usize>,
    /// The highest share of a link's capacity at which this configuration's rate holds (its
    /// rate counts the link's queueing at that load, #319): when it runs, every link its pinned
    /// traffic crosses carries at most this share. `None`: any load up to the capacity.
    #[serde(default)]
    pub link_load: Option<f64>,
}

/// An edge's traffic from a configuration, sent only to configuration `config`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    /// Index into [`Graph::edges`]; the configuration's unit sends on it.
    pub edge: usize,
    /// Index into [`Graph::configs`]; a configuration of the edge's receiving unit.
    pub config: usize,
    /// Bytes per request of this traffic, in place of the edge's (a hand-off's size can depend
    /// on the sender: its KV format, say).
    #[serde(default)]
    pub bytes_per_request: Option<f64>,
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
    /// Bytes per second each device on either end adds, when the link is the machines' own
    /// links (a NIC per device) rather than a fixed fabric: its traffic also fits this rate
    /// times the devices of the machines in use at each end.
    #[serde(default)]
    pub lane_bytes_per_s: Option<f64>,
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
    /// ([`Limits::pools`]); the rest kept their LP relaxation's counts, rounded down.
    pub pools_limited_to: Option<Vec<usize>>,
    /// `None` when the solve was exact over every configuration that traffic is pinned to.
    /// Otherwise the targets it kept ([`Limits::targets`]); the others, and the configurations
    /// pinned to them, were left unused.
    pub targets_limited_to: Option<Vec<usize>>,
}

/// How much of a large graph is solved exactly.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Pools solved exactly ([`EXACT_POOLS`] by default).
    pub pools: usize,
    /// Configurations that traffic is pinned to, solved exactly ([`EXACT_TARGETS`]).
    pub targets: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            pools: EXACT_POOLS,
            targets: EXACT_TARGETS,
        }
    }
}

/// Graphs with at most this many pools are solved exactly. In larger ones only the pools their
/// LP relaxation uses most are solved exactly; the others keep the relaxation's machine counts,
/// rounded down (decision 0018's fallback). The exact solve over every pool took 8-77 s at 10
/// pools on synthetic graphs, against a 10 s budget.
pub const EXACT_POOLS: usize = 5;

/// Graphs pinning traffic to at most this many configurations are solved exactly over them.
/// In larger ones only the targets their LP relaxation serves most are kept. Pins multiply the
/// near-equal choices: every prefill machine can serve any decode configuration.
pub const EXACT_TARGETS: usize = 6;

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
    /// Configurations with a rate of their own (they pin traffic, or traffic is pinned to
    /// them): (configuration, served rate column).
    own: Vec<(usize, usize)>,
    /// Per (unit, pool) with such configurations: the rest of its served rate.
    rest: Vec<usize>,
    /// Configurations running colocated units: (configuration, served rate column).
    whole: Vec<(usize, usize)>,
    flow: Vec<FlowCol>,
    /// Pinned traffic: (edge, from pool, to pool, the sender's rate column).
    pinned: Vec<FlowCol>,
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

/// The deployment-graph solve answers exactly or not at all: a MILP stopped at the node limit
/// short of a proof (relative gap above `NODE_LIMIT_GAP`) is a solver error (#396, #416).
fn proven(gap: f64) -> Result<(), CostError> {
    if gap > 0.0 {
        return Err(CostError::Solver(format!(
            "deployment graph: MILP not proven optimal at the node limit (gap {gap:.2e})"
        )));
    }
    Ok(())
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
            for (j, t) in c.to.iter().enumerate() {
                let ok = self.edges.get(t.edge).is_some_and(|e| {
                    e.from == c.unit && self.configs.get(t.config).is_some_and(|r| r.unit == e.to)
                });
                if !ok {
                    return bad(format!(
                        "configuration {i}'s target {j} must be an edge its unit sends on and a \
                         configuration of the receiving unit"
                    ));
                }
                if c.to[..j].iter().any(|o| o.edge == t.edge) {
                    return bad(format!("configuration {i} pins edge {} twice", t.edge));
                }
                if t.bytes_per_request
                    .is_some_and(|b| !(b.is_finite() && b >= 0.0))
                {
                    return bad(format!(
                        "configuration {i}'s target {j} bytes per request must be finite and >= 0"
                    ));
                }
            }
            self.check_colocated(i)?;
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
            if l.lane_bytes_per_s
                .is_some_and(|x| !(x.is_finite() && x > 0.0))
            {
                return bad(format!("link {i}'s rate per device must be finite and > 0"));
            }
        }
        self.check_link_loads()
    }

    /// A configuration's colocated units: real, other than its own, each once, every edge
    /// touching them inside the instance, and no pins either way.
    fn check_link_loads(&self) -> Result<(), CostError> {
        for (i, c) in self.configs.iter().enumerate() {
            if let Some(u) = c.link_load {
                if !(u.is_finite() && u > 0.0 && u <= 1.0) {
                    return Err(CostError::Plan(format!(
                        "deployment graph: configuration {i}'s link load must be in (0, 1]"
                    )));
                }
                if c.to.is_empty() {
                    return Err(CostError::Plan(format!(
                        "deployment graph: configuration {i} has a link load but pins no traffic"
                    )));
                }
            }
        }
        Ok(())
    }

    fn check_colocated(&self, i: usize) -> Result<(), CostError> {
        let c = &self.configs[i];
        if c.colocated.is_empty() {
            return Ok(());
        }
        let bad = |m: String| Err(CostError::Plan(format!("deployment graph: {m}")));
        for (j, &u) in c.colocated.iter().enumerate() {
            if u >= self.units || u == c.unit || c.colocated[..j].contains(&u) {
                return bad(format!(
                    "configuration {i}'s colocated units must be other units, each once"
                ));
            }
        }
        let runs = |u: usize| u == c.unit || c.colocated.contains(&u);
        if let Some(e) =
            (0..self.edges.len()).find(|&e| runs(self.edges[e].from) != runs(self.edges[e].to))
        {
            return bad(format!(
                "configuration {i} runs one end of edge {e} but not the other"
            ));
        }
        if !c.to.is_empty() || self.targeted().contains(&i) {
            return bad(format!(
                "configuration {i} runs colocated units; it can't pin traffic or be pinned to"
            ));
        }
        Ok(())
    }

    /// Configurations some other configuration pins traffic to.
    fn targeted(&self) -> BTreeSet<usize> {
        (self.configs.iter())
            .flat_map(|c| c.to.iter().map(|t| t.config))
            .collect()
    }

    /// Per (unit, pool), the configurations that matter, in configuration order. Among those
    /// pinning the same traffic (`to`): the first with the best rate per machine among those
    /// that fit on one machine, and each larger one that no other larger one (no more machines,
    /// no less rate) or whole machines of the best smaller one beats. Dropping the rest keeps
    /// every optimum: machines aren't shared, so a dropped configuration's machines can always
    /// run a kept one instead, at no less rate and with the same traffic. Configurations that
    /// traffic is pinned to are always kept.
    fn kept(&self) -> Vec<(usize, u32, u32)> {
        let targeted = self.targeted();
        let mut out = Vec::new();
        for p in 0..self.pools.len() {
            let per = self.pools[p].devices_per_machine;
            let each = |k: usize| self.configs[k].devices.div_ceil(per);
            let shape = |k: usize| {
                if self.configs[k].devices <= per {
                    (k, per / self.configs[k].devices, 0)
                } else {
                    (k, 0, each(k))
                }
            };
            for u in 0..self.units {
                let mut groups: Vec<Vec<usize>> = Vec::new();
                for k in (0..self.configs.len())
                    .filter(|&k| self.configs[k].unit == u && self.configs[k].pool == p)
                {
                    let (a, b) = (&self.configs[k], |g: &Vec<usize>| &self.configs[g[0]]);
                    match groups.iter_mut().find(|g| {
                        b(g).to == a.to
                            && b(g).colocated == a.colocated
                            && b(g).link_load == a.link_load
                    }) {
                        Some(g) => g.push(k),
                        None => groups.push(vec![k]),
                    }
                }
                let mut chosen: Vec<(usize, u32, u32)> = Vec::new();
                for ks in &groups {
                    self.undominated(ks, per, &mut chosen);
                }
                for ks in &groups {
                    for &k in ks {
                        if targeted.contains(&k) && !chosen.iter().any(|c| c.0 == k) {
                            chosen.push(shape(k));
                        }
                    }
                }
                chosen.sort_unstable();
                out.extend(chosen);
            }
        }
        out
    }

    /// [`Graph::kept`]'s rule within one group `ks` of a pool with `per` devices per machine.
    fn undominated(&self, ks: &[usize], per: u32, chosen: &mut Vec<(usize, u32, u32)>) {
        let per_machine_rate = |k: usize| {
            let c = &self.configs[k];
            f64::from(per / c.devices) * c.rate
        };
        let mut best: Option<usize> = None;
        for &k in ks {
            if self.configs[k].devices <= per
                && best.is_none_or(|b| per_machine_rate(k) > per_machine_rate(b))
            {
                best = Some(k);
            }
        }
        let rho = best.map_or(0.0, per_machine_rate);
        let each = |k: usize| self.configs[k].devices.div_ceil(per);
        for &k in ks {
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
        // Each unit serves the whole rate, split over the pools that hold it. A configuration
        // that pins traffic, or that traffic is pinned to, has a rate of its own within its
        // pool's; the others share one capacity row.
        let targeted = self.targeted();
        let has_own =
            |k: &Kept| !self.configs[k.config].to.is_empty() || targeted.contains(&k.config);
        let together = |k: &Kept| !self.configs[k.config].colocated.is_empty();
        let whole = self.add_whole(&mut m, &kept);
        let (mut served, mut own, mut rest) = (Vec::new(), Vec::new(), Vec::new());
        for u in 0..self.units {
            let mut split = vec![(rate, -1.0)];
            for &(k, z) in &whole {
                if self.configs[k].unit == u || self.configs[k].colocated.contains(&u) {
                    split.push((z, 1.0));
                }
            }
            for p in 0..self.pools.len() {
                let ks: Vec<_> = (kept.iter())
                    .filter(|k| {
                        let c = &self.configs[k.config];
                        c.unit == u && c.pool == p && !together(k)
                    })
                    .collect();
                if ks.is_empty() {
                    continue;
                }
                let y = m.add_column(0.0, 0.0..);
                let (mine, shared): (Vec<&&Kept>, Vec<&&Kept>) =
                    ks.iter().partition(|k| has_own(k));
                if mine.is_empty() {
                    let mut cap = vec![(y, 1.0)];
                    cap.extend(ks.iter().map(|k| (k.col, -self.rate_per_unit(k))));
                    m.add_row(..=0.0, cap);
                } else {
                    let mut sum = vec![(y, -1.0)];
                    for k in mine {
                        let z = m.add_column(0.0, 0.0..);
                        m.add_row(..=0.0, [(z, 1.0), (k.col, -self.rate_per_unit(k))]);
                        sum.push((z, 1.0));
                        own.push((k.config, z));
                    }
                    if !shared.is_empty() {
                        let r = m.add_column(0.0, 0.0..);
                        let mut cap = vec![(r, 1.0)];
                        cap.extend(shared.iter().map(|k| (k.col, -self.rate_per_unit(k))));
                        m.add_row(..=0.0, cap);
                        sum.push((r, 1.0));
                        rest.push(r);
                    }
                    m.add_row(0.0..=0.0, sum);
                }
                split.push((y, 1.0));
                served.push(((u, p), y));
            }
            m.add_row(0.0..=0.0, split);
        }
        let (flow, pinned) = self.add_traffic(&mut m, &kept, &served, &own);
        (
            m,
            Columns {
                rate,
                kept,
                served,
                own,
                rest,
                whole,
                flow,
                pinned,
            },
        )
    }

    /// Instances running several units serve whole requests: a served rate column per such
    /// configuration, which counts for each of its units; no traffic leaves them.
    fn add_whole(&self, m: &mut Milp, kept: &[Kept]) -> Vec<(usize, usize)> {
        let mut whole = Vec::new();
        for k in kept {
            if !self.configs[k.config].colocated.is_empty() {
                let z = m.add_column(0.0, 0.0..);
                m.add_row(..=0.0, [(z, 1.0), (k.col, -self.rate_per_unit(k))]);
                whole.push((k.config, z));
            }
        }
        whole
    }

    /// Each edge's traffic between the pools of its two units, over links: a column per
    /// (edge, from pool, to pool) that can carry it. Traffic a configuration pins goes to its
    /// target at the configuration's own rate (`own`), over the link between their pools, and
    /// the target serves at least all that is pinned to it. Returns the free and the pinned
    /// traffic columns.
    fn add_traffic(
        &self,
        m: &mut Milp,
        kept: &[Kept],
        served: &[((usize, usize), usize)],
        own: &[(usize, usize)],
    ) -> (Vec<FlowCol>, Vec<FlowCol>) {
        let served_at = |u: usize| -> Vec<(usize, usize)> {
            (served.iter())
                .filter(|((v, _), _)| *v == u)
                .map(|((_, p), y)| (*p, *y))
                .collect()
        };
        let own_col = |k: usize| own.iter().find(|o| o.0 == k).map(|o| o.1);
        let links_between = |a: usize, b: usize| -> Vec<usize> {
            (0..self.links.len())
                .filter(|&l| self.links[l].from_pool == a && self.links[l].to_pool == b)
                .collect()
        };
        let (mut flow, mut pinned) = (Vec::new(), Vec::new());
        let mut on_link: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.links.len()];
        // Per link: configurations whose pinned traffic crosses it at a stated load.
        let mut loaded: Vec<Vec<(usize, f64)>> = vec![Vec::new(); self.links.len()];
        for (e, edge) in self.edges.iter().enumerate() {
            let (from, to) = (served_at(edge.from), served_at(edge.to));
            let mut out: Vec<Vec<(usize, f64)>> = vec![Vec::new(); from.len()];
            let mut inn: Vec<Vec<(usize, f64)>> = vec![Vec::new(); to.len()];
            for (i, &(a, _)) in from.iter().enumerate() {
                for (j, &(b, _)) in to.iter().enumerate() {
                    let links = links_between(a, b);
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
            // Pinned traffic, per target in configuration order.
            let mut to_target: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
            for (k, c) in self.configs.iter().enumerate() {
                let (Some(t), Some(z)) = (c.to.iter().find(|t| t.edge == e), own_col(k)) else {
                    continue;
                };
                let (a, b) = (c.pool, self.configs[t.config].pool);
                let links = links_between(a, b);
                if a != b && links.is_empty() {
                    m.add_row(..=0.0, [(z, 1.0)]); // nothing joins them
                }
                let bytes = t.bytes_per_request.unwrap_or(edge.bytes_per_request);
                for l in links {
                    on_link[l].push((z, bytes));
                    if let Some(u) = c.link_load {
                        loaded[l].push((k, u));
                    }
                }
                let i = from.iter().position(|&(p, _)| p == a).expect("served");
                let j = to.iter().position(|&(p, _)| p == b).expect("served");
                out[i].push((z, 1.0));
                inn[j].push((z, 1.0));
                to_target.entry(t.config).or_default().push((z, 1.0));
                pinned.push((e, a, b, z));
            }
            for (t, mut row) in to_target {
                row.push((own_col(t).expect("targets have their own rate"), -1.0));
                m.add_row(..=0.0, row);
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
            if let Some(lane) = self.links[l].lane_bytes_per_s {
                self.add_lanes(m, kept, l, lane, &row);
            }
            if cap > 0.0 {
                let scaled: Vec<(usize, f64)> = row.iter().map(|&(f, b)| (f, b / cap)).collect();
                self.add_link_loads(m, kept, &loaded[l], &scaled);
                m.add_row(..=1.0, scaled);
            } else {
                m.add_row(..=0.0, row);
            }
        }
        (flow, pinned)
    }

    /// Link loads (#319): for each load `u` below 1 that configurations crossing the link state,
    /// a binary that those configurations need to run (their machine or instance columns are
    /// held at 0 without it) and that holds the link's traffic (`scaled`, in units of its
    /// capacity) to at most `u`.
    fn add_link_loads(
        &self,
        m: &mut Milp,
        kept: &[Kept],
        loaded: &[(usize, f64)],
        scaled: &[(usize, f64)],
    ) {
        let mut levels: Vec<f64> = loaded
            .iter()
            .map(|&(_, u)| u)
            .filter(|&u| u < 1.0)
            .collect();
        levels.sort_by(f64::total_cmp);
        levels.dedup();
        for u in levels {
            let y = m.add_column_with_integrality(0.0, 0.0..=1.0, true);
            for &(k, v) in loaded {
                if v.to_bits() != u.to_bits() {
                    continue;
                }
                if let Some(kk) = kept.iter().find(|kk| kk.config == k) {
                    let hi = f64::from(self.pools[self.configs[k].pool].machines);
                    m.add_row(..=0.0, [(kk.col, 1.0), (y, -hi)]);
                }
            }
            let mut r = scaled.to_vec();
            r.push((y, 1.0 - u));
            m.add_row(..=1.0, r);
        }
    }

    /// A link of the machines' own lanes: its traffic (`row`) fits `lane` bytes/s per device
    /// of the machines whose traffic can use it, a row per end in units of one machine's
    /// lanes. Sending: configurations on the link's first pool whose unit sends on an edge,
    /// pinned to the other pool or not pinned. Receiving: those on its second pool whose unit
    /// receives, that a configuration on the first pool pins to or that aren't pinned to.
    /// Instances running colocated units send nothing.
    fn add_lanes(&self, m: &mut Milp, kept: &[Kept], l: usize, lane: f64, row: &[(usize, f64)]) {
        let (a, b) = (self.links[l].from_pool, self.links[l].to_pool);
        let targeted = self.targeted();
        let sends = |c: &Config| {
            c.pool == a
                && c.colocated.is_empty()
                && self.edges.iter().any(|e| e.from == c.unit)
                && (c.to.is_empty() || c.to.iter().any(|t| self.configs[t.config].pool == b))
        };
        let receives = |k: usize| {
            let c = &self.configs[k];
            c.pool == b
                && c.colocated.is_empty()
                && self.edges.iter().any(|e| e.to == c.unit)
                && (!targeted.contains(&k)
                    || (self.configs.iter())
                        .any(|s| s.pool == a && s.to.iter().any(|t| t.config == k)))
        };
        for (p, uses) in [
            (
                a,
                &(|k: usize| sends(&self.configs[k])) as &dyn Fn(usize) -> bool,
            ),
            (b, &receives),
        ] {
            let per = lane * f64::from(self.pools[p].devices_per_machine);
            let mut r: Vec<(usize, f64)> = row.iter().map(|&(f, x)| (f, x / per)).collect();
            r.extend(
                (kept.iter())
                    .filter(|k| uses(k.config))
                    .map(|k| (k.col, -Self::machines_per_unit(k))),
            );
            m.add_row(..=0.0, r);
        }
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
        let ps = primes(
            ints + c.served.len() + c.flow.len() + c.own.len() + c.rest.len() + c.whole.len(),
        );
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
            .chain(c.flow.iter().map(|f| f.3))
            .chain(c.own.iter().map(|o| o.1))
            .chain(c.rest.iter().copied())
            .chain(c.whole.iter().map(|w| w.1));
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
        self.solve_limited(goal, Limits::default())
    }

    /// [`Graph::solve`] with the most pools and pinned targets solved exactly given.
    ///
    /// # Errors
    ///
    /// Invalid inputs, or a solver failure.
    pub fn solve_limited(&self, goal: Goal, limits: Limits) -> Result<Option<Solution>, CostError> {
        self.check()?;
        if let Goal::MinCost(r) = goal
            && !(r.is_finite() && r > 0.0)
        {
            return Err(CostError::Plan(
                "deployment graph: target rate must be > 0".into(),
            ));
        }
        let targeted = self.targeted();
        let (by_pool, by_target) = (
            self.pools.len() > limits.pools,
            targeted.len() > limits.targets,
        );
        if !by_pool && !by_target {
            return self.solve_exact(goal, &BTreeMap::new());
        }
        let Some((pools, lp, own)) = self.relaxed(goal, limits.pools)? else {
            return Ok(None);
        };
        let mut fixed = if by_pool {
            self.round_within_pools(&lp, &pools)
        } else {
            BTreeMap::new()
        };
        let targets = by_target.then(|| {
            let keep = Self::keep_targets(&own, &targeted, limits.targets);
            for (k, _) in &lp {
                let c = &self.configs[*k];
                let dropped = |t: usize| targeted.contains(&t) && !keep.contains(&t);
                if dropped(*k) || c.to.iter().any(|t| dropped(t.config)) {
                    fixed.insert(*k, 0.0);
                }
            }
            keep
        });
        Ok(self.solve_exact(goal, &fixed)?.map(|mut s| {
            s.pools_limited_to = by_pool.then_some(pools);
            s.targets_limited_to = targets;
            s
        }))
    }

    /// The `n` targets of pins a limited solve keeps, in configuration order: those the LP
    /// relaxation serves most (`own`), then the rest in configuration order. Ranking the rest
    /// by the cheapest pair through them did no better on the synthetic gate and was slower.
    fn keep_targets(own: &[(usize, f64)], targeted: &BTreeSet<usize>, n: usize) -> Vec<usize> {
        let served = |t: usize| own.iter().find(|o| o.0 == t).map_or(0.0, |o| o.1);
        let mut ts: Vec<(usize, f64)> = targeted.iter().map(|&t| (t, served(t))).collect();
        ts.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut keep: Vec<usize> = ts.iter().take(n).map(|t| t.0).collect();
        keep.sort_unstable();
        keep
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

    /// The `n` pools the LP relaxation uses most (by devices), in pool order, the
    /// relaxation's value per kept configuration, and its served rate per configuration that
    /// has one of its own (pinning traffic, or a target of pins). The relaxation is solved like placement
    /// (decision 0017): its objective, then a canonical vertex recomputed exactly, so neither
    /// depends on the solver path. `None` if even the relaxation can't serve the goal.
    #[allow(clippy::type_complexity)]
    fn relaxed(
        &self,
        goal: Goal,
        n: usize,
    ) -> Result<Option<(Vec<usize>, Vec<(usize, f64)>, Vec<(usize, f64)>)>, CostError> {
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
        let Some((x, _, gap)) = solve_canonical(&m, None)? else {
            return Ok(None);
        };
        proven(gap)?;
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
        let own = cols.own.iter().map(|&(k, z)| (k, x[z])).collect();
        Ok(Some((ps, lp, own)))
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
        let lost = || CostError::Solver("deployment graph: lost an earlier stage's optimum".into());
        match goal {
            Goal::MaxRate => {
                Self::objective(&mut m, &[(cols.rate, -1.0)]);
                let Some(best) = solve_mip(&m, false, None)? else {
                    return Ok(None);
                };
                proven(best.gap)?;
                let r = -best.fun;
                rate = r;
                if r <= 0.0 {
                    return Ok(None);
                }
                m.add_row(r - HOLD_REL * r - HOLD_ABS.., [(cols.rate, 1.0)]);
                Self::objective(&mut m, &devices);
                let d = solve_mip(&m, false, Some(&best.x))?.ok_or_else(lost)?;
                proven(d.gap)?;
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
                proven(best.gap)?;
                let c = Self::rounded(&cost, &best.x).max(best.fun);
                m.add_row(..=c + HOLD_REL * c.abs() + HOLD_ABS, cost);
                Self::objective(&mut m, &devices);
                start = Some(best.x);
            }
        }
        self.canonical(&mut m, &cols, rate);
        let Some((x, _, gap)) = solve_canonical(&m, start.as_deref())? else {
            return Err(lost());
        };
        proven(gap)?;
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
        let mut by_pair: BTreeMap<(usize, usize, usize), f64> = BTreeMap::new();
        for &(e, a, b, f) in c.flow.iter().chain(&c.pinned) {
            if x[f] > 0.0 {
                *by_pair.entry((e, a, b)).or_default() += x[f];
            }
        }
        let flows = (by_pair.into_iter())
            .map(|((edge, from_pool, to_pool), requests_per_s)| Flow {
                edge,
                from_pool,
                to_pool,
                requests_per_s,
            })
            .collect();
        Solution {
            pools_limited_to: None,
            targets_limited_to: None,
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
                        to: vec![],
                        colocated: vec![],
                        link_load: None,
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
                lane_bytes_per_s: None,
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

    /// A synthetic prefill/decode graph with every hand-off pinned: decode instances of sizes
    /// 1-16 on every pool, and prefill instances of each size on every pool pinned to every
    /// decode configuration, at a rate that falls with the hand-off's width (`min(p, d)`) and
    /// more when the KV crosses pools. About 70% of ordered pool pairs have a link.
    fn pinned_synthetic(seed: u64, pools: usize) -> Graph {
        let mut g = Lcg(seed);
        let pools_v: Vec<_> = (0..pools)
            .map(|_| Pool {
                machines: 4 + g.pick(29) as u32,
                devices_per_machine: [4, 8, 8, 16][g.pick(4)],
                machine_cost: Some((50.0 + 400.0 * g.next()).round()),
            })
            .collect();
        let sizes = |p: usize| -> Vec<u32> {
            let most = 2 * pools_v[p].devices_per_machine;
            [1, 2, 4, 8, 16]
                .into_iter()
                .filter(|&s| s <= most)
                .collect()
        };
        let mut cfgs = Vec::new();
        let mut decode = Vec::new();
        for p in 0..pools {
            let speed = 0.2 + 2.0 * g.next();
            for d in sizes(p) {
                let rate = speed * f64::from(d).powf(0.8) * (0.7 + 0.6 * g.next());
                decode.push(cfgs.len());
                cfgs.push(Config {
                    unit: 1,
                    pool: p,
                    devices: d,
                    rate: (rate * 1000.0).round() / 1000.0,
                    to: vec![],
                    colocated: vec![],
                    link_load: None,
                });
            }
        }
        let mut ls = Vec::new();
        for a in 0..pools {
            for b in (0..pools).filter(|&b| b != a) {
                if g.next() < 0.7 {
                    ls.push(Link {
                        from_pool: a,
                        to_pool: b,
                        capacity_bytes_per_s: 1e9 * (1.0 + 99.0 * g.next()),
                        lane_bytes_per_s: None,
                    });
                }
            }
        }
        for p in 0..pools {
            let speed = 0.5 + 4.0 * g.next();
            let cost: Vec<f64> = (0..pools).map(|_| 0.2 + 0.8 * g.next()).collect();
            for s in sizes(p) {
                let base = speed * f64::from(s).powf(0.7);
                for &t in &decode {
                    let (q, d) = (cfgs[t].pool, cfgs[t].devices);
                    let h = if q == p { 0.1 } else { cost[q] };
                    let rate = base / (1.0 + h / f64::from(s.min(d)));
                    cfgs.push(Config {
                        unit: 0,
                        pool: p,
                        devices: s,
                        rate: (rate * 1000.0).round() / 1000.0,
                        to: vec![Target {
                            edge: 0,
                            config: t,
                            bytes_per_request: None,
                        }],
                        colocated: vec![],
                        link_load: None,
                    });
                }
            }
        }
        Graph {
            pools: pools_v,
            units: 2,
            configs: cfgs,
            edges: vec![Edge {
                from: 0,
                to: 1,
                bytes_per_request: 1e6 * (1.0 + 50.0 * g.next()),
            }],
            links: ls,
        }
    }

    #[test]
    #[ignore = "gate measurement; run with --ignored --nocapture"]
    fn pinned_gate() {
        for (pools, seeds) in [(5, 1..=3), (10, 1..=3)] {
            for seed in seeds {
                let g = pinned_synthetic(seed, pools);
                let max = on_path(&g, Goal::MaxRate, (false, 0)).map_or(0.0, |s| s.requests_per_s);
                let goals = [
                    Goal::MaxRate,
                    Goal::MinCost(0.5 * max),
                    Goal::MinCost(0.9 * max),
                ];
                let label = format!(
                    "pinned {pools} pools seed {seed} ({} configs, max {max:.3})",
                    g.configs.len()
                );
                gate(&g, &goals, 10.0, &label);
                if pools <= EXACT_POOLS && std::env::var_os("GRAPH_GATE_EXACT").is_some() {
                    let all = Limits {
                        pools: usize::MAX,
                        targets: usize::MAX,
                    };
                    for goal in goals {
                        let t = Instant::now();
                        let e = g.solve_limited(goal, all).unwrap();
                        let took = t.elapsed().as_secs_f64();
                        let l = g.solve(goal).unwrap();
                        eprintln!(
                            "{label} {goal:?} exact {took:.1} s: {:?} vs limited {:?}",
                            e.map(|s| (s.requests_per_s, s.cost)),
                            l.map(|s| (s.requests_per_s, s.cost, s.targets_limited_to)),
                        );
                    }
                }
            }
        }
    }

    fn on_path(g: &Graph, goal: Goal, path: (bool, i32)) -> Option<Solution> {
        TEST_SOLVER_PATH.with(|p| p.set(path));
        let s = g.solve(goal).unwrap();
        TEST_SOLVER_PATH.with(|p| p.set((false, 0)));
        s
    }

    #[test]
    fn pinned_traffic_goes_to_its_target() {
        // Prefill on pool 0 is rated for the decode size it hands off to: 10/s into 8-device
        // decode instances, 4/s into 4-device ones. Decode on pool 1: 3/s per 8-device instance,
        // 5/s per 4-device one. Unpinned, the best of each side would claim min(10, 10) = 10.
        let cfg = |unit, pool, devices, rate, to: Vec<Target>| Config {
            unit,
            pool,
            devices,
            rate,
            to,
            colocated: vec![],
            link_load: None,
        };
        let pin = |config| {
            vec![Target {
                edge: 0,
                config,
                bytes_per_request: None,
            }]
        };
        let pool = Pool {
            machines: 1,
            devices_per_machine: 8,
            machine_cost: None,
        };
        let g = Graph {
            pools: vec![pool.clone(), pool],
            units: 2,
            configs: vec![
                cfg(0, 0, 8, 10.0, pin(2)),
                cfg(0, 0, 8, 4.0, pin(3)),
                cfg(1, 1, 8, 3.0, vec![]),
                cfg(1, 1, 4, 5.0, vec![]),
            ],
            edges: vec![Edge {
                from: 0,
                to: 1,
                bytes_per_request: 1.0,
            }],
            links: vec![Link {
                from_pool: 0,
                to_pool: 1,
                capacity_bytes_per_s: 1e9,
                lane_bytes_per_s: None,
            }],
        };
        let mut free = g.clone();
        for c in &mut free.configs {
            c.to.clear();
        }
        let f = free.solve(Goal::MaxRate).unwrap().unwrap();
        assert!((f.requests_per_s - 10.0).abs() < 1e-9, "{f:?}");
        // Pinned: (8 -> 8) gives min(10, 3) = 3 and (8 -> 4) gives min(4, 10) = 4.
        for (presolve, seed) in [(false, 0), (true, 0), (false, 7), (true, 3)] {
            TEST_SOLVER_PATH.with(|p| p.set((presolve, seed)));
            let s = g.solve(Goal::MaxRate).unwrap().unwrap();
            TEST_SOLVER_PATH.with(|p| p.set((false, 0)));
            assert!((s.requests_per_s - 4.0).abs() < 1e-9, "{s:?}");
            let picked: Vec<usize> = s.chosen.iter().map(|c| c.config).collect();
            assert_eq!(picked, vec![1, 3], "{s:?}");
            assert_eq!(s.flows.len(), 1);
            assert!((s.flows[0].requests_per_s - 4.0).abs() < 1e-9);
        }
        // A pin on a link too slow for it is held to what the link carries.
        let mut slow = g.clone();
        slow.links[0].capacity_bytes_per_s = 3.5;
        let s = slow.solve(Goal::MaxRate).unwrap().unwrap();
        assert!((s.requests_per_s - 3.5).abs() < 1e-9, "{s:?}");
        // A pin's own bytes per request replace the edge's on the link. Half as many for the
        // (8 -> 4) pair lift its cap to 7/s, so its prefill's 4/s binds; twice as many lower it
        // to 1.75/s, and the (8 -> 8) pair's 3/s is better.
        for (bytes, want) in [(0.5, 4.0), (2.0, 3.0)] {
            let mut own = slow.clone();
            own.configs[1].to[0].bytes_per_request = Some(bytes);
            let s = own.solve(Goal::MaxRate).unwrap().unwrap();
            assert!((s.requests_per_s - want).abs() < 1e-9, "{bytes}: {s:?}");
        }
        let mut negative = slow.clone();
        negative.configs[1].to[0].bytes_per_request = Some(-1.0);
        assert!(negative.solve(Goal::MaxRate).is_err());
        // Pins must name an edge the unit sends on and a configuration of the receiver.
        let mut bad = g.clone();
        bad.configs[0].to = pin(1);
        assert!(bad.solve(Goal::MaxRate).is_err());
        let mut twice = g;
        twice.configs[0].to.push(Target {
            edge: 0,
            config: 3,
            bytes_per_request: None,
        });
        assert!(twice.solve(Goal::MaxRate).is_err());
    }

    #[test]
    fn colocated_instances_join_a_mix() {
        // Pool 0 runs whole requests (prefill and decode in one instance, 5/s per machine) or
        // decode alone (6/s); pool 1 prefill (10/s); pool 2 decode (4/s). Links from pool 1 to
        // the other two.
        let cfg = |unit, pool, rate, colocated: Vec<usize>| Config {
            unit,
            pool,
            devices: 8,
            rate,
            to: vec![],
            colocated,
            link_load: None,
        };
        let pool = |machines, cost| Pool {
            machines,
            devices_per_machine: 8,
            machine_cost: Some(cost),
        };
        let link = |to_pool| Link {
            from_pool: 1,
            to_pool,
            capacity_bytes_per_s: 1e9,
            lane_bytes_per_s: None,
        };
        let g = Graph {
            pools: vec![pool(1, 50.0), pool(1, 100.0), pool(1, 100.0)],
            units: 2,
            configs: vec![
                cfg(0, 0, 5.0, vec![1]),
                cfg(1, 0, 6.0, vec![]),
                cfg(0, 1, 10.0, vec![]),
                cfg(1, 2, 4.0, vec![]),
            ],
            edges: vec![Edge {
                from: 0,
                to: 1,
                bytes_per_request: 1.0,
            }],
            links: vec![link(0), link(2)],
        };
        for path in [(false, 0), (true, 0), (false, 7), (true, 3)] {
            // One pool-0 machine: whole requests give 5 + min(10, 4) = 9; decoding gives
            // min(10, 6 + 4) = 10, prefill feeding decode on pools 0 and 2.
            let s = on_path(&g, Goal::MaxRate, path).unwrap();
            assert!((s.requests_per_s - 10.0).abs() < 1e-9, "{s:?}");
            let picked: Vec<usize> = s.chosen.iter().map(|c| c.config).collect();
            assert_eq!(picked, vec![1, 2, 3], "{s:?}");
            // With a second pool-0 machine, one runs whole requests and one decodes: 5 + 10.
            let mut two = g.clone();
            two.pools[0].machines = 2;
            let s = on_path(&two, Goal::MaxRate, path).unwrap();
            assert!((s.requests_per_s - 15.0).abs() < 1e-9, "{s:?}");
            let picked: Vec<(usize, u32)> =
                s.chosen.iter().map(|c| (c.config, c.machines)).collect();
            assert_eq!(picked, vec![(0, 1), (1, 1), (2, 1), (3, 1)], "{s:?}");
            let whole: f64 = (s.flows.iter())
                .filter(|f| f.to_pool == 0)
                .map(|f| f.requests_per_s)
                .sum();
            assert!(
                (whole - 6.0).abs() < 1e-9,
                "only the decode machine's traffic: {s:?}"
            );
            // At 5/s the colocated machine alone is cheapest; at 9/s the pair joins it.
            let c = on_path(&g, Goal::MinCost(5.0), path).unwrap();
            assert!((c.cost - 50.0).abs() < 1e-9, "{c:?}");
            assert_eq!(c.chosen[0].config, 0);
            assert!(c.flows.is_empty(), "{c:?}");
            let c = on_path(&g, Goal::MinCost(9.0), path).unwrap();
            assert!((c.cost - 250.0).abs() < 1e-9, "{c:?}");
        }
        // Without the colocated configuration, pool 0 can only decode: 10/s, and 5/s costs 150.
        let mut apart = g.clone();
        apart.configs[0].colocated.clear();
        apart.configs[0].unit = 1;
        let c = apart.solve(Goal::MinCost(5.0)).unwrap().unwrap();
        assert!((c.cost - 150.0).abs() < 1e-9, "{c:?}");
        // Refused: its own unit, a unit that doesn't exist, twice, pins either way, and an edge
        // with one end inside the instance.
        for bad in [vec![0], vec![2], vec![1, 1]] {
            let mut b = g.clone();
            b.configs[0].colocated = bad;
            assert!(b.solve(Goal::MaxRate).is_err());
        }
        let mut pins = g.clone();
        pins.configs[0].to = vec![Target {
            edge: 0,
            config: 1,
            bytes_per_request: None,
        }];
        assert!(pins.solve(Goal::MaxRate).is_err());
        let mut pinned_to = g.clone();
        pinned_to.configs[0].unit = 1;
        pinned_to.configs[0].colocated = vec![0];
        pinned_to.configs[2].to = vec![Target {
            edge: 0,
            config: 0,
            bytes_per_request: None,
        }];
        assert!(pinned_to.solve(Goal::MaxRate).is_err());
        let mut chain = g;
        chain.units = 3;
        chain.edges.push(Edge {
            from: 1,
            to: 2,
            bytes_per_request: 1.0,
        });
        let err = chain.solve(Goal::MaxRate).unwrap_err().to_string();
        assert!(err.contains("one end of edge 1"), "{err}");
    }

    #[test]
    fn lanes_grow_with_the_machines_in_use() {
        // Prefill on pool 0 and decode on pool 1, 10/s per 8-device machine each, 1 B per
        // request over the machines' own lanes at 0.5 B/s per device: 4/s per machine in use
        // at each end.
        let pool = |cost| Pool {
            machines: 4,
            devices_per_machine: 8,
            machine_cost: Some(cost),
        };
        let cfg = |unit, pool| Config {
            unit,
            pool,
            devices: 8,
            rate: 10.0,
            to: vec![],
            colocated: vec![],
            link_load: None,
        };
        let g = Graph {
            pools: vec![pool(100.0), pool(60.0)],
            units: 2,
            configs: vec![cfg(0, 0), cfg(1, 1)],
            edges: vec![Edge {
                from: 0,
                to: 1,
                bytes_per_request: 1.0,
            }],
            links: vec![Link {
                from_pool: 0,
                to_pool: 1,
                capacity_bytes_per_s: 1e9,
                lane_bytes_per_s: Some(0.5),
            }],
        };
        for path in [(false, 0), (true, 0), (false, 7), (true, 3)] {
            // Four machines a side: the lanes carry 16/s of the pools' 40.
            let s = on_path(&g, Goal::MaxRate, path).unwrap();
            assert!((s.requests_per_s - 16.0).abs() < 1e-9, "{s:?}");
            // 12/s needs two machines a side for the pools but three for the lanes.
            let c = on_path(&g, Goal::MinCost(12.0), path).unwrap();
            assert!((c.cost - 3.0 * 160.0).abs() < 1e-9, "{c:?}");
        }
        // A pool-0 machine serving whole requests (0.1/s) sends no KV, so it adds no lanes:
        // three prefill machines and it would give 12.1/s, not 16.1.
        let mut whole = g.clone();
        whole.configs.push(Config {
            rate: 0.1,
            colocated: vec![1],
            link_load: None,
            ..cfg(0, 0)
        });
        let s = whole.solve(Goal::MaxRate).unwrap().unwrap();
        assert!((s.requests_per_s - 16.0).abs() < 1e-9, "{s:?}");
        // Without lanes, two a side serve it.
        let mut fixed = g.clone();
        fixed.links[0].lane_bytes_per_s = None;
        let c = fixed.solve(Goal::MinCost(12.0)).unwrap().unwrap();
        assert!((c.cost - 2.0 * 160.0).abs() < 1e-9, "{c:?}");
        let mut bad = g;
        bad.links[0].lane_bytes_per_s = Some(0.0);
        assert!(bad.solve(Goal::MaxRate).is_err());
    }

    #[test]
    fn a_link_load_holds_the_link_below_it() {
        // One prefill machine (pool 0) feeds one decode machine (pool 1) over a 10-request/s
        // link. Prefill rated at 9/s holds only if the link runs at most half full; rated at
        // 4/s, at any load. The loaded configuration can carry only 5/s, so the unloaded one
        // wins; without the load it would carry 9/s.
        let cfg = |unit, pool, rate, to: Vec<Target>, link_load| Config {
            unit,
            pool,
            devices: 8,
            rate,
            to,
            colocated: vec![],
            link_load,
        };
        let pin = || {
            vec![Target {
                edge: 0,
                config: 0,
                bytes_per_request: None,
            }]
        };
        let g = Graph {
            pools: vec![
                Pool {
                    machines: 1,
                    devices_per_machine: 8,
                    machine_cost: None,
                },
                Pool {
                    machines: 1,
                    devices_per_machine: 8,
                    machine_cost: None,
                },
            ],
            units: 2,
            configs: vec![
                cfg(1, 1, 20.0, vec![], None),
                cfg(0, 0, 9.0, pin(), Some(0.5)),
                cfg(0, 0, 4.0, pin(), None),
            ],
            edges: vec![Edge {
                from: 0,
                to: 1,
                bytes_per_request: 1.0,
            }],
            links: vec![Link {
                from_pool: 0,
                to_pool: 1,
                capacity_bytes_per_s: 10.0,
                lane_bytes_per_s: None,
            }],
        };
        let s = g.solve(Goal::MaxRate).unwrap().unwrap();
        assert!((s.requests_per_s - 5.0).abs() < 1e-9, "{s:?}");
        assert!(s.chosen.iter().any(|c| c.config == 1), "{s:?}");
        let mut slow = g.clone();
        slow.configs[2].rate = 6.0;
        let s = slow.solve(Goal::MaxRate).unwrap().unwrap();
        assert!((s.requests_per_s - 6.0).abs() < 1e-9, "{s:?}");
        assert!(s.chosen.iter().any(|c| c.config == 2), "{s:?}");
        let mut free = g.clone();
        free.configs[1].link_load = None;
        let s = free.solve(Goal::MaxRate).unwrap().unwrap();
        assert!((s.requests_per_s - 9.0).abs() < 1e-9, "{s:?}");
        let mut bad = g.clone();
        bad.configs[1].link_load = Some(0.0);
        assert!(bad.solve(Goal::MaxRate).is_err());
        bad.configs[1].link_load = Some(0.5);
        bad.configs[1].to.clear();
        assert!(bad.solve(Goal::MaxRate).is_err());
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
                    to: vec![],
                    colocated: vec![],
                    link_load: None,
                },
                Config {
                    unit: 0,
                    pool: 1,
                    devices: 8,
                    rate: 2.0,
                    to: vec![],
                    colocated: vec![],
                    link_load: None,
                },
                Config {
                    unit: 1,
                    pool: 0,
                    devices: 8,
                    rate: 3.0,
                    to: vec![],
                    colocated: vec![],
                    link_load: None,
                },
                Config {
                    unit: 1,
                    pool: 1,
                    devices: 8,
                    rate: 6.0,
                    to: vec![],
                    colocated: vec![],
                    link_load: None,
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
                lane_bytes_per_s: None,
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
        g.solve_limited(
            Goal::MaxRate,
            Limits {
                pools: usize::MAX,
                targets: usize::MAX,
            },
        )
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
