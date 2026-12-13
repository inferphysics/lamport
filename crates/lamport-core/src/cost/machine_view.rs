//! Read-only accessors over a machine for the cost model.

use std::collections::HashMap;

use crate::machine::{AccessPath, CostKind, DeviceSet, Machine, NumFormat, SharedNode, Tier};

use super::CostError;

/// Indexed view of a machine. Construction is O(paths + tiers + nodes).
#[derive(Debug)]
pub struct MachineView<'m> {
    /// The machine.
    pub m: &'m Machine,
    paths: HashMap<&'m str, usize>,
    tiers: HashMap<&'m str, usize>,
    nodes: HashMap<&'m str, usize>,
    /// Path index of each tier (in `m.device.tiers` order).
    pub(crate) tier_path: Vec<usize>,
    /// Effective read bandwidth (bytes/s) of each tier.
    pub(crate) tier_bw_vec: Vec<f64>,
    /// Latency (seconds) of each access path.
    pub(crate) path_latency: Vec<f64>,
    /// Shared node indices traversed by each access path.
    pub(crate) path_nodes: Vec<Vec<usize>>,
    /// Sum of read bandwidths over all paths (bytes/s).
    pub(crate) all_paths_bw: f64,
    /// True for in-memory-compute machines whose resident weights have no read cost.
    weights_bound: bool,
}

impl<'m> MachineView<'m> {
    /// Index a machine.
    pub fn new(m: &'m Machine) -> Self {
        let paths: HashMap<&'m str, usize> = m
            .device
            .paths
            .iter()
            .enumerate()
            .map(|(i, p)| (p.id.as_str(), i))
            .collect();
        let tiers: HashMap<&'m str, usize> = m
            .device
            .tiers
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.as_str(), i))
            .collect();
        let nodes: HashMap<&'m str, usize> = m
            .shared_nodes
            .iter()
            .enumerate()
            .map(|(i, n)| (n.id.as_str(), i))
            .collect();
        let mut tier_path = Vec::with_capacity(m.device.tiers.len());
        let mut tier_bw_vec = Vec::with_capacity(m.device.tiers.len());
        for t in &m.device.tiers {
            let pi = paths[t.path.as_str()];
            tier_path.push(pi);
            let p_bw = m.device.paths[pi].read_bytes_per_s.get();
            tier_bw_vec.push(t.read_bytes_per_s.map_or(p_bw, |cap| p_bw.min(cap.get())));
        }
        let path_latency = m
            .device
            .paths
            .iter()
            .map(|p| p.latency_ns.get() * 1e-9)
            .collect();
        let path_nodes = m
            .device
            .paths
            .iter()
            .map(|p| p.via.iter().map(|id| nodes[id.as_str()]).collect())
            .collect();
        let all_paths_bw = m
            .device
            .paths
            .iter()
            .map(|p| p.read_bytes_per_s.get())
            .sum();
        let weights_bound =
            m.cost_kind == CostKind::InMemoryCompute && m.device.weights_bound_to_compute;
        Self {
            m,
            paths,
            tiers,
            nodes,
            tier_path,
            tier_bw_vec,
            path_latency,
            path_nodes,
            all_paths_bw,
            weights_bound,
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

    /// Index of a tier by name. Linear scan for small tier counts avoids hashing.
    ///
    /// # Errors
    /// If no tier has that name.
    pub(crate) fn tier_index(&self, name: &str) -> Result<usize, CostError> {
        let tiers = &self.m.device.tiers;
        if tiers.len() <= 8 {
            for (i, t) in tiers.iter().enumerate() {
                if t.name == name {
                    return Ok(i);
                }
            }
            return Err(CostError::Plan(format!("unknown tier {name:?}")));
        }
        self.tiers
            .get(name)
            .copied()
            .ok_or_else(|| CostError::Plan(format!("unknown tier {name:?}")))
    }

    /// A tier by name.
    ///
    /// # Errors
    /// If no tier has that name.
    pub fn tier(&self, name: &str) -> Result<&'m Tier, CostError> {
        let i = self.tier_index(name)?;
        Ok(&self.m.device.tiers[i])
    }

    /// A path by id (validated machines always resolve).
    pub fn path(&self, id: &str) -> &'m AccessPath {
        let paths = &self.m.device.paths;
        if paths.len() <= 8
            && let Some(p) = paths.iter().find(|p| p.id == id)
        {
            return p;
        }
        &paths[self.paths[id]]
    }

    /// A shared node by id.
    pub fn node(&self, id: &str) -> &'m SharedNode {
        let nodes = &self.m.shared_nodes;
        if nodes.len() <= 8
            && let Some(n) = nodes.iter().find(|n| n.id == id)
        {
            return n;
        }
        &nodes[self.nodes[id]]
    }

    /// Effective read bandwidth of a tier.
    pub fn tier_bw(&self, tier: &Tier) -> f64 {
        let bw = self.path(&tier.path).read_bytes_per_s.get();
        tier.read_bytes_per_s.map_or(bw, |cap| bw.min(cap.get()))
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
        self.weights_bound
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

    /// Devices of the plan that share a node.
    pub fn node_sharers(&self, node: &SharedNode, plan_devices: u32) -> f64 {
        match &node.devices {
            DeviceSet::All(_) => f64::from(plan_devices),
            DeviceSet::List(d) => {
                #[allow(clippy::cast_possible_truncation)]
                let n = d.len() as u32;
                f64::from(n.min(plan_devices))
            }
        }
    }
}
