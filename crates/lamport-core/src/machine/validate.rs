//! Semantic checks on a parsed machine (`machine-file.md` §3).
//!
//! All checks run and every problem is reported, not just the first. Complexity is
//! O(P·T + S·D) for P paths, T tiers, S shared nodes and D listed devices, which is trivial.

use std::collections::HashSet;
use std::fmt;

use serde::Serialize;

use super::{DeviceSet, Machine, Power};
use crate::provenance::{Confidence, Source};

/// Relative tolerance of the vendor-totals check.
pub const TOTALS_TOLERANCE: f64 = 0.01;

/// Severity of a finding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// The machine can still be used, but something looks wrong.
    Warning,
    /// The machine must not be used.
    Error,
}

/// One finding.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Issue {
    /// Severity.
    pub severity: Severity,
    /// Location in the file, e.g. `device.tiers[1].path`.
    pub at: String,
    /// What is wrong.
    pub message: String,
}

impl fmt::Display for Issue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sev = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };
        write!(f, "{sev}: {}: {}", self.at, self.message)
    }
}

/// Result of validating a machine.
#[derive(Clone, Debug, Serialize)]
pub struct Report {
    /// Findings, errors first.
    pub issues: Vec<Issue>,
    /// Weakest confidence over all sourced figures (machine-level source applies to figures
    /// without their own); `None` if nothing is sourced.
    pub weakest_confidence: Option<Confidence>,
    /// Number of figure groups with no source at any level.
    pub unsourced: usize,
}

impl Report {
    /// True if there are no errors (warnings allowed).
    pub fn ok(&self) -> bool {
        !self.issues.iter().any(|i| i.severity == Severity::Error)
    }
}

struct Checker {
    issues: Vec<Issue>,
}

impl Checker {
    fn error(&mut self, at: impl Into<String>, message: impl Into<String>) {
        self.issues.push(Issue {
            severity: Severity::Error,
            at: at.into(),
            message: message.into(),
        });
    }
    /// Check that `k` devices × `per_device` reproduces the vendor `total` within tolerance.
    fn totals(&mut self, k: f64, at: String, total: f64, per_device: f64) {
        let implied = per_device * k;
        let diff = rel_diff(total, implied);
        if diff > TOTALS_TOLERANCE {
            self.error(
                at,
                format!(
                    "vendor total {total:.4e} but {k} devices × {per_device:.4e} = {implied:.4e} (off by {:.1}%)",
                    100.0 * diff
                ),
            );
        }
    }
    fn warn(&mut self, at: impl Into<String>, message: impl Into<String>) {
        self.issues.push(Issue {
            severity: Severity::Warning,
            at: at.into(),
            message: message.into(),
        });
    }
}

fn rel_diff(a: f64, b: f64) -> f64 {
    let scale = a.abs().max(b.abs());
    if scale <= 0.0 {
        0.0
    } else {
        (a - b).abs() / scale
    }
}

/// Power figures are finite, not negative, and a device draws no more idle than busy.
fn validate_power(p: &Power, c: &mut Checker) {
    for (at, w) in [
        ("power.device_idle_w", p.device_idle_w),
        ("power.host_w", p.host_w),
    ] {
        if !(w.is_finite() && w >= 0.0) {
            c.error(at, "must be a finite number of watts >= 0");
        }
    }
    if !(p.device_max_w.is_finite() && p.device_max_w > 0.0) {
        c.error("power.device_max_w", "must be a finite number of watts > 0");
    } else if p.device_idle_w > p.device_max_w {
        c.error("power.device_idle_w", "must not exceed power.device_max_w");
    }
}

/// Validate a machine.
#[allow(clippy::too_many_lines)]
pub fn validate(m: &Machine) -> Report {
    let mut c = Checker { issues: Vec::new() };
    let d = &m.device;

    // Topology and size.
    if m.topology.is_empty() {
        c.error("topology", "at least one level is required");
    }
    for (i, l) in m.topology.iter().enumerate() {
        if l.devices == 0 {
            c.error(format!("topology[{i}].devices"), "must be >= 1");
        }
        if l.bytes_per_s.get() <= 0.0 && l.devices > 1 {
            c.error(
                format!("topology[{i}].bytes_per_s"),
                "must be > 0 for a level with more than one unit",
            );
        }
        if l.link_bytes_per_s.is_some_and(|b| b.get() <= 0.0) {
            c.error(format!("topology[{i}].link_bytes_per_s"), "must be > 0");
        }
    }
    let levels: Vec<&str> = m.topology.iter().map(|l| l.level.as_str()).collect();
    if levels.iter().collect::<HashSet<_>>().len() != levels.len() {
        c.error("topology", "level names must be unique");
    }
    let n = m.topology_devices();
    if n != u64::from(m.device_count) {
        c.error(
            "device_count",
            format!(
                "{} but the topology level counts multiply to {n}",
                m.device_count
            ),
        );
    }

    // Paths and shared nodes.
    let mut path_ids = HashSet::new();
    for (i, p) in d.paths.iter().enumerate() {
        if !path_ids.insert(p.id.as_str()) {
            c.error(
                format!("device.paths[{i}].id"),
                format!("duplicate path id {:?}", p.id),
            );
        }
        if p.read_bytes_per_s.get() <= 0.0 {
            c.error(format!("device.paths[{i}].read_bytes_per_s"), "must be > 0");
        }
    }
    let mut node_ids = HashSet::new();
    for (i, s) in m.shared_nodes.iter().enumerate() {
        if !node_ids.insert(s.id.as_str()) {
            c.error(
                format!("shared_nodes[{i}].id"),
                format!("duplicate shared node id {:?}", s.id),
            );
        }
        if s.bytes_per_s.get() <= 0.0 {
            c.error(format!("shared_nodes[{i}].bytes_per_s"), "must be > 0");
        }
        if let DeviceSet::List(devs) = &s.devices {
            if devs.is_empty() {
                c.error(format!("shared_nodes[{i}].devices"), "must not be empty");
            }
            for &dev in devs {
                if dev >= m.device_count {
                    c.error(
                        format!("shared_nodes[{i}].devices"),
                        format!(
                            "device {dev} is out of range (device_count {})",
                            m.device_count
                        ),
                    );
                }
            }
        }
    }
    let via_lists = d
        .paths
        .iter()
        .enumerate()
        .map(|(i, p)| (format!("device.paths[{i}].via"), &p.via))
        .chain(
            m.shared_stores
                .iter()
                .enumerate()
                .map(|(i, s)| (format!("shared_stores[{i}].via"), &s.via)),
        );
    for (at, via) in via_lists {
        for v in via {
            if !node_ids.contains(v.as_str()) {
                c.error(at.clone(), format!("{v:?} is not a defined shared node"));
            }
        }
    }

    // Tiers.
    if d.tiers.is_empty() {
        c.error("device.tiers", "at least one tier is required");
    }
    let mut tier_names = HashSet::new();
    let mut prev_bw: Option<(String, f64)> = None;
    for (i, t) in d.tiers.iter().enumerate() {
        let at = format!("device.tiers[{i}]");
        if !tier_names.insert(t.name.as_str()) {
            c.error(
                format!("{at}.name"),
                format!("duplicate tier name {:?}", t.name),
            );
        }
        if t.capacity_bytes.get() <= 0.0 {
            c.error(format!("{at}.capacity_bytes"), "must be > 0");
        }
        if t.uses.is_empty() {
            c.error(format!("{at}.uses"), "must not be empty");
        }
        if t.uses.contains(&super::Use::Kv) && t.kv_formats.is_empty() {
            c.warn(
                format!("{at}.kv_formats"),
                "tier holds KV but lists no KV formats",
            );
        }
        match m.tier_read_bw(t) {
            None => c.error(
                format!("{at}.path"),
                format!("{:?} is not a defined path", t.path),
            ),
            Some(bw) => {
                if let Some((prev, pbw)) = &prev_bw
                    && bw > *pbw * (1.0 + 1e-12)
                {
                    c.error(
                            at.clone(),
                            format!(
                                "tiers must be ordered fastest first: {:?} ({bw:.3e} B/s) is faster than {prev:?} ({pbw:.3e} B/s)",
                                t.name
                            ),
                        );
                }
                prev_bw = Some((t.name.clone(), bw));
            }
        }
    }

    // Compute.
    if d.compute.peak_flops_per_s.is_empty() {
        c.error(
            "device.compute.peak_flops_per_s",
            "at least one number format is required",
        );
    }
    for (fmt, f) in &d.compute.peak_flops_per_s {
        if f.get() <= 0.0 {
            c.error(
                format!("device.compute.peak_flops_per_s.{fmt:?}"),
                "must be > 0",
            );
        }
    }
    let e = d.compute.efficiency;
    for (name, v) in [
        ("decode", e.decode),
        ("prefill", e.prefill),
        ("attention", e.attention),
    ] {
        if !(v > 0.0 && v <= 1.0) {
            c.error(
                format!("device.compute.efficiency.{name}"),
                format!("{v} is not in (0, 1]"),
            );
        }
    }

    // Cost kind consistency.
    match m.cost_kind {
        super::CostKind::InMemoryCompute if !d.weights_bound_to_compute => c.error(
            "device.weights_bound_to_compute",
            "cost_kind in_memory_compute requires weights_bound_to_compute: true",
        ),
        super::CostKind::Dataflow if d.reconfig_ns.is_none() => c.warn(
            "device.reconfig_ns",
            "cost_kind dataflow without reconfig_ns: model switches will be costed as free",
        ),
        _ => {}
    }
    if let Some(mm) = &d.multi_model {
        for (field, name) in [("hot_tier", &mm.hot_tier), ("store_tier", &mm.store_tier)] {
            if !tier_names.contains(name.as_str()) {
                c.error(
                    format!("device.multi_model.{field}"),
                    format!("{name:?} is not a tier of the device"),
                );
            }
        }
        if mm.hot_tier == mm.store_tier {
            c.error(
                "device.multi_model",
                "hot_tier and store_tier must be different tiers",
            );
        }
        if mm.source.trim().is_empty() {
            c.error("device.multi_model.source", "a source is required");
        }
    }
    if m.capabilities.hal_level > 2 {
        c.error("capabilities.hal_level", "must be 0, 1 or 2");
    }
    if let Some(buckets) = &m.capabilities.shape_buckets {
        if buckets.is_empty() {
            c.error(
                "capabilities.shape_buckets",
                "use null for no buckets, not an empty list",
            );
        }
        if buckets.iter().any(|b| b.batch == 0 || b.seq == 0) {
            c.error("capabilities.shape_buckets", "batch and seq must be >= 1");
        }
    }

    // Vendor totals.
    if let Some(vt) = &m.vendor_totals {
        match m.devices_per(&vt.per) {
            None => c.error(
                "vendor_totals.per",
                format!(
                    "{:?} is not `device`, `machine` or a topology level",
                    vt.per
                ),
            ),
            Some(k) => {
                #[allow(clippy::cast_precision_loss)]
                let k = k as f64;
                for (name, tt) in &vt.tiers {
                    let at = format!("vendor_totals.tiers.{name}");
                    let Some(t) = d.tiers.iter().find(|t| &t.name == name) else {
                        c.error(at, format!("{name:?} is not a tier of the device"));
                        continue;
                    };
                    if let Some(cap) = tt.capacity_bytes {
                        c.totals(
                            k,
                            format!("{at}.capacity_bytes"),
                            cap.get(),
                            t.capacity_bytes.get(),
                        );
                    }
                    if let (Some(bw), Some(dev_bw)) = (tt.read_bytes_per_s, m.tier_read_bw(t)) {
                        c.totals(k, format!("{at}.read_bytes_per_s"), bw.get(), dev_bw);
                    }
                }
                for (fmt, total) in &vt.peak_flops_per_s {
                    let at = format!("vendor_totals.peak_flops_per_s.{fmt:?}");
                    match d.compute.peak_flops_per_s.get(fmt) {
                        None => c.error(at, "format missing from device.compute.peak_flops_per_s"),
                        Some(dev) => c.totals(k, at, total.get(), dev.get()),
                    }
                }
            }
        }
    }

    // Provenance.
    let default = m.source.as_ref();
    let mut sources: Vec<Option<&Source>> = Vec::new();
    sources.extend(d.paths.iter().map(|p| p.source.as_ref()));
    sources.extend(d.tiers.iter().map(|t| t.source.as_ref()));
    sources.push(d.compute.source.as_ref());
    sources.extend(m.topology.iter().map(|l| l.source.as_ref()));
    sources.extend(m.shared_nodes.iter().map(|s| s.source.as_ref()));
    sources.extend(m.shared_stores.iter().map(|s| s.source.as_ref()));
    let resolved: Vec<Option<&Source>> = sources.into_iter().map(|s| s.or(default)).collect();
    let unsourced = resolved.iter().filter(|s| s.is_none()).count();
    let weakest_confidence = resolved.iter().flatten().map(|s| s.confidence).min();
    if unsourced > 0 {
        c.warn(
            "source",
            format!("{unsourced} figure group(s) have no source"),
        );
    }

    if let Some(p) = &m.power {
        validate_power(p, &mut c);
    }

    c.issues.sort_by_key(|i| std::cmp::Reverse(i.severity));
    Report {
        issues: c.issues,
        weakest_confidence,
        unsourced,
    }
}
