//! Read-only accessors over a machine for the cost model.

use std::collections::HashMap;

use crate::machine::{AccessPath, CostKind, DeviceSet, Machine, NumFormat, SharedNode, Tier};

use super::CostError;

/// Indexed view of a machine. Construction is O(paths + tiers + nodes).
#[derive(Debug)]
pub struct MachineView<'m> {
    /// The machine.
    pub m: &'m Machine,
    paths: HashMap<&'m str, &'m AccessPath>,
    tiers: HashMap<&'m str, &'m Tier>,
    nodes: HashMap<&'m str, &'m SharedNode>,
}

impl<'m> MachineView<'m> {
    /// Index a machine.
    pub fn new(m: &'m Machine) -> Self {
        Self {
            m,
            paths: m.device.paths.iter().map(|p| (p.id.as_str(), p)).collect(),
            tiers: m
                .device
                .tiers
                .iter()
                .map(|t| (t.name.as_str(), t))
                .collect(),
            nodes: m.shared_nodes.iter().map(|n| (n.id.as_str(), n)).collect(),
        }
    }

    /// Tier names, fastest first.
    pub fn tier_order(&self) -> impl Iterator<Item = &'m str> {
        self.m.device.tiers.iter().map(|t| t.name.as_str())
    }

    /// The first (fastest) tier.
    pub fn first_tier(&self) -> &'m str {
        self.m.device.tiers[0].name.as_str()
    }

    /// A tier by name.
    ///
    /// # Errors
    /// If no tier has that name.
    pub fn tier(&self, name: &str) -> Result<&'m Tier, CostError> {
        self.tiers
            .get(name)
            .copied()
            .ok_or_else(|| CostError::Plan(format!("unknown tier {name:?}")))
    }

    /// A path by id (validated machines always resolve).
    pub fn path(&self, id: &str) -> &'m AccessPath {
        self.paths[id]
    }

    /// A shared node by id.
    pub fn node(&self, id: &str) -> &'m SharedNode {
        self.nodes[id]
    }

    /// Effective read bandwidth of a tier.
    pub fn tier_bw(&self, tier: &Tier) -> f64 {
        let bw = self.path(&tier.path).read_bytes_per_s.get();
        tier.read_bytes_per_s.map_or(bw, |cap| bw.min(cap.get()))
    }

    /// Devices of one tensor-parallel group of `tp` that store into the same copy of a pooled
    /// tier (`Tier::pool`); 1 for a tier of the device's own. Groups fill units innermost first
    /// ([`Self::level_for`]), so a group and a unit of `u` devices share `gcd(tp, u)` devices
    /// whatever their alignment: `u` when the group spans whole units, `tp` when it fits in
    /// one. Only TP peers count (DP ranks hold different requests). O(levels).
    pub fn pool_sharers(&self, tier: &Tier, tp: u32) -> u32 {
        let Some(p) = &tier.pool else {
            return 1;
        };
        let u = self
            .m
            .devices_per(&p.per)
            .and_then(|u| u32::try_from(u).ok())
            .unwrap_or(1);
        gcd(tp.max(1), u.max(1))
    }

    /// Latency of a path in seconds.
    pub fn path_latency_s(&self, id: &str) -> f64 {
        self.path(id).latency_ns.get() * 1e-9
    }

    /// Peak FLOPS for a format: the listed value, else its unscaled compute format, else BF16,
    /// else the smallest listed peak.
    pub fn peak(&self, fmt: NumFormat) -> f64 {
        let peaks = &self.m.device.compute.peak_flops_per_s;
        peaks
            .get(&fmt)
            .or_else(|| peaks.get(&fmt.unscaled()))
            .or_else(|| peaks.get(&NumFormat::Bf16))
            .map_or_else(
                || {
                    peaks
                        .values()
                        .map(|v| v.get())
                        .fold(f64::INFINITY, f64::min)
                },
                |v| v.get(),
            )
    }

    /// True for in-memory-compute machines whose resident weights have no read cost.
    pub fn weights_bound(&self) -> bool {
        self.m.cost_kind == CostKind::InMemoryCompute && self.m.device.weights_bound_to_compute
    }

    /// `(α seconds, β bytes/s)` for a group of `n` consecutive devices, innermost first. On a
    /// mesh level the group uses its `k - 1` direct links to the other `k` units it spans.
    ///
    /// # Errors
    /// If the group is larger than the machine.
    pub fn level_for(&self, n: u32) -> Result<(f64, f64), CostError> {
        if n <= 1 {
            return Ok((0.0, f64::INFINITY));
        }
        let (mut cum, mut alpha, mut beta) = (1u64, 0.0_f64, f64::INFINITY);
        for lvl in &self.m.topology {
            if lvl.devices > 1 {
                alpha = alpha.max(lvl.hop_ns.get() * 1e-9);
                let mut b = lvl.bytes_per_s.get();
                if let Some(link) = lvl.link_bytes_per_s {
                    let k = u64::from(n).div_ceil(cum).min(u64::from(lvl.devices));
                    #[allow(clippy::cast_precision_loss)]
                    let peers = (k - 1) as f64;
                    b = b.min(peers * link.get());
                }
                beta = beta.min(b);
            }
            cum *= u64::from(lvl.devices);
            if cum >= u64::from(n) {
                return Ok((alpha, beta));
            }
        }
        Err(CostError::Plan(format!(
            "group of {n} devices exceeds the machine ({cum})"
        )))
    }

    /// Devices of the plan that share a node. A per-unit node (`devices: {per: card}`) is shared
    /// by the devices of one unit; plans fill units innermost first, as [`Self::level_for`]
    /// assumes, so a plan of `n` devices puts `min(n, devices per unit)` on each copy. O(levels).
    pub fn node_sharers(&self, node: &SharedNode, plan_devices: u32) -> f64 {
        match &node.devices {
            DeviceSet::All(_) => f64::from(plan_devices),
            DeviceSet::List(d) => {
                #[allow(clippy::cast_possible_truncation)]
                let n = d.len() as u32;
                f64::from(n.min(plan_devices))
            }
            DeviceSet::Per(p) => {
                let per = self.m.devices_per(&p.per).unwrap_or(1);
                #[allow(clippy::cast_precision_loss)]
                let per = per as f64;
                per.min(f64::from(plan_devices))
            }
        }
    }

    /// Where a group of `n` consecutive devices first crosses a `link_per_unit` level: the
    /// devices of one unit below it `g`, the units the group spans `k = ceil(n / g)`, and the
    /// `(α, β)` across those units, with β the link of one unit (`cost-model.md` §6). `None` if
    /// the group crosses no such level; costs are then exactly the flat ones. O(levels).
    ///
    /// # Errors
    /// If the group is larger than the machine.
    pub fn unit_split(&self, n: u32) -> Result<Option<UnitSplit>, CostError> {
        if n <= 1 {
            return Ok(None);
        }
        let mut cum = 1u64;
        for (i, lvl) in self.m.topology.iter().enumerate() {
            if lvl.link_per_unit && cum < u64::from(n) && cum > 1 {
                let g = u32::try_from(cum).unwrap_or(u32::MAX);
                let k = n.div_ceil(g);
                let (mut ucum, mut alpha, mut beta) = (1u64, 0.0_f64, f64::INFINITY);
                for up in &self.m.topology[i..] {
                    if up.devices > 1 {
                        alpha = alpha.max(up.hop_ns.get() * 1e-9);
                        beta = beta.min(up.bytes_per_s.get());
                    }
                    ucum *= u64::from(up.devices);
                    if ucum >= u64::from(k) {
                        return Ok(Some(UnitSplit { g, k, alpha, beta }));
                    }
                }
                break;
            }
            cum *= u64::from(lvl.devices);
            if cum >= u64::from(n) {
                return Ok(None);
            }
        }
        Err(CostError::Plan(format!(
            "group of {n} devices exceeds the machine"
        )))
    }
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// A group split at a `link_per_unit` level ([`MachineView::unit_split`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UnitSplit {
    /// Devices of one unit below the level (the inner group).
    pub g: u32,
    /// Units the group spans.
    pub k: u32,
    /// Hop latency across units, seconds.
    pub alpha: f64,
    /// Bandwidth of one unit's link, bytes/s per direction.
    pub beta: f64,
}
