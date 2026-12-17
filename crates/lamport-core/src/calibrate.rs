//! Vendor calibration kit (`machine-file.md` §5, §4).
//!
//! A vendor runs the measurements in [`Measurements`] on their own hardware, privately, and
//! [`fit`] turns them into a [`Calibration`] (`<name>.calib.yaml`): path bandwidths, compute
//! efficiencies, per-layer overhead, host time per step and α/β per topology level, each with a
//! 95% confidence interval and the hash of the data it came from. [`apply`] overlays a
//! calibration on a machine (base machine → calibration → user overrides). Nothing is uploaded.
//!
//! Fits are ordinary least squares (closed form, O(n) per parameter).

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::machine::Machine;

/// One bandwidth measurement: bytes read from a tier in some seconds (alone, one device).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BandwidthRun {
    /// Tier name in the machine file.
    pub tier: String,
    /// Bytes read.
    pub bytes: f64,
    /// Seconds taken.
    pub seconds: f64,
}

/// One transformer layer timed at some shape (compute-bound points fit efficiency).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LayerRun {
    /// `decode`, `prefill` or `attention`.
    pub kind: String,
    /// FLOPs executed (from the model at that shape).
    pub flops: f64,
    /// Peak FLOPS of the format used.
    pub peak_flops_per_s: f64,
    /// Seconds taken.
    pub seconds: f64,
}

/// A full decode step at some batch size, and the device time the model predicts for it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StepRun {
    /// Requests in the batch.
    pub batch: u32,
    /// Measured step time, seconds.
    pub seconds: f64,
    /// Device time predicted by `lamport` for the same step (without host time), seconds.
    pub predicted_device_seconds: f64,
}

/// One collective at a topology level and message size.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CollectiveRun {
    /// Topology level name.
    pub level: String,
    /// Message bytes per device.
    pub bytes: f64,
    /// Seconds for one point-to-point transfer of that size.
    pub seconds: f64,
}

/// The kit's result file.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Measurements {
    /// Machine file name the measurements are for.
    pub machine: String,
    /// Engine and driver versions, free text.
    #[serde(default)]
    pub environment: String,
    /// Tier bandwidth runs.
    #[serde(default)]
    pub bandwidth: Vec<BandwidthRun>,
    /// Layer timing grid.
    #[serde(default)]
    pub layers: Vec<LayerRun>,
    /// Decode steps at several batch sizes.
    #[serde(default)]
    pub steps: Vec<StepRun>,
    /// Collective sweeps.
    #[serde(default)]
    pub collectives: Vec<CollectiveRun>,
}

/// A fitted value with its 95% confidence interval and the number of points behind it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Fitted {
    /// Estimate.
    pub value: f64,
    /// Lower end of the 95% interval.
    pub lo: f64,
    /// Upper end of the 95% interval.
    pub hi: f64,
    /// Data points.
    pub n: usize,
}

/// The calibration file (`<name>.calib.yaml`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Calibration {
    /// Always `calib-v1`.
    pub schema: String,
    /// Machine file name.
    pub machine: String,
    /// SHA-256 of the measurements (canonical JSON).
    pub data_sha256: String,
    /// Engine and driver versions.
    pub environment: String,
    /// Read bandwidth per tier, bytes/s.
    pub tier_read_bytes_per_s: BTreeMap<String, Fitted>,
    /// Compute efficiency per kind.
    pub efficiency: BTreeMap<String, Fitted>,
    /// Per-layer overhead, seconds.
    pub overhead_layer_s: Option<Fitted>,
    /// Host time per step: intercept and per-request slope, seconds.
    pub c0_s: Option<Fitted>,
    /// See `c0_s`.
    pub c1_s: Option<Fitted>,
    /// Latency per topology level, seconds.
    pub alpha_s: BTreeMap<String, Fitted>,
    /// Bandwidth per topology level, bytes/s.
    pub beta_bytes_per_s: BTreeMap<String, Fitted>,
}

/// Errors from fitting.
#[derive(Debug, thiserror::Error)]
pub enum CalibError {
    /// The data can't support the fit.
    #[error("{0}")]
    Data(String),
}

/// Student t quantile at 97.5% for `df` degrees of freedom (exact table to 30, normal beyond).
fn t975(df: usize) -> f64 {
    const T: [f64; 30] = [
        12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
        2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
        2.052, 2.048, 2.045, 2.042,
    ];
    if df == 0 {
        f64::INFINITY
    } else if df <= 30 {
        T[df - 1]
    } else {
        1.960
    }
}

/// Mean with a 95% interval.
#[allow(clippy::cast_precision_loss)]
fn mean_ci(x: &[f64]) -> Fitted {
    let n = x.len();
    let m = x.iter().sum::<f64>() / n as f64;
    if n < 2 {
        return Fitted {
            value: m,
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            n,
        };
    }
    let var = x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1) as f64;
    let half = t975(n - 1) * (var / n as f64).sqrt();
    Fitted {
        value: m,
        lo: m - half,
        hi: m + half,
        n,
    }
}

/// OLS `y = a + b·x`; returns `(a, b)` with 95% intervals. Needs ≥ 2 distinct x.
#[allow(clippy::cast_precision_loss)]
fn ols(x: &[f64], y: &[f64]) -> Result<(Fitted, Fitted), CalibError> {
    let n = x.len();
    let (mx, my) = (
        x.iter().sum::<f64>() / n as f64,
        y.iter().sum::<f64>() / n as f64,
    );
    let sxx: f64 = x.iter().map(|v| (v - mx).powi(2)).sum();
    if n < 2 || sxx <= 0.0 {
        return Err(CalibError::Data(
            "need at least two distinct x values".into(),
        ));
    }
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let b = sxy / sxx;
    let a = my - b * mx;
    let (se_a, se_b, df) = if n > 2 {
        let rss: f64 = x
            .iter()
            .zip(y)
            .map(|(xi, yi)| (yi - a - b * xi).powi(2))
            .sum();
        let s2 = rss / (n - 2) as f64;
        (
            (s2 * (1.0 / n as f64 + mx * mx / sxx)).sqrt(),
            (s2 / sxx).sqrt(),
            n - 2,
        )
    } else {
        (f64::INFINITY, f64::INFINITY, 0)
    };
    let t = t975(df);
    Ok((
        Fitted {
            value: a,
            lo: a - t * se_a,
            hi: a + t * se_a,
            n,
        },
        Fitted {
            value: b,
            lo: b - t * se_b,
            hi: b + t * se_b,
            n,
        },
    ))
}

/// Fit a calibration from measurements.
///
/// - Tier bandwidth: mean of `bytes / seconds` per tier.
/// - Efficiency per kind and per-layer overhead: `seconds = overhead + flops / (peak · eff)`,
///   i.e. OLS of seconds on `flops / peak`; `eff = 1 / slope`, interval by inverting the slope's.
/// - Host time: OLS of `seconds − predicted_device_seconds` on batch → `c0`, `c1`.
/// - α/β per level: OLS of seconds on bytes → `α` = intercept, `β = 1 / slope`.
///
/// # Errors
/// If a group of runs can't support its fit (e.g. one message size only).
pub fn fit(m: &Measurements) -> Result<Calibration, CalibError> {
    let data = serde_json::to_vec(m).map_err(|e| CalibError::Data(e.to_string()))?;
    let mut tier_bw: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for r in &m.bandwidth {
        tier_bw
            .entry(r.tier.clone())
            .or_default()
            .push(r.bytes / r.seconds);
    }
    let mut efficiency = BTreeMap::new();
    let mut overheads = Vec::new();
    let mut kinds: BTreeMap<String, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for r in &m.layers {
        let e = kinds.entry(r.kind.clone()).or_default();
        e.0.push(r.flops / r.peak_flops_per_s);
        e.1.push(r.seconds);
    }
    for (kind, (x, y)) in &kinds {
        let (a, b) = ols(x, y).map_err(|e| CalibError::Data(format!("layers/{kind}: {e}")))?;
        let inv = |v: f64| if v > 0.0 { 1.0 / v } else { f64::INFINITY };
        efficiency.insert(
            kind.clone(),
            Fitted {
                value: inv(b.value),
                lo: inv(b.hi),
                hi: inv(b.lo),
                n: b.n,
            },
        );
        overheads.push(a);
    }
    let overhead_layer_s = (!overheads.is_empty()).then(|| {
        let v: Vec<f64> = overheads.iter().map(|f| f.value).collect();
        mean_ci(&v)
    });
    let (mut c0_s, mut c1_s) = (None, None);
    if !m.steps.is_empty() {
        let x: Vec<f64> = m.steps.iter().map(|s| f64::from(s.batch)).collect();
        let y: Vec<f64> = m
            .steps
            .iter()
            .map(|s| s.seconds - s.predicted_device_seconds)
            .collect();
        let (a, b) = ols(&x, &y).map_err(|e| CalibError::Data(format!("steps: {e}")))?;
        c0_s = Some(a);
        c1_s = Some(b);
    }
    let mut levels: BTreeMap<String, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for r in &m.collectives {
        let e = levels.entry(r.level.clone()).or_default();
        e.0.push(r.bytes);
        e.1.push(r.seconds);
    }
    let (mut alpha_s, mut beta) = (BTreeMap::new(), BTreeMap::new());
    for (level, (x, y)) in &levels {
        let (a, b) =
            ols(x, y).map_err(|e| CalibError::Data(format!("collectives/{level}: {e}")))?;
        let inv = |v: f64| if v > 0.0 { 1.0 / v } else { f64::INFINITY };
        alpha_s.insert(level.clone(), a);
        beta.insert(
            level.clone(),
            Fitted {
                value: inv(b.value),
                lo: inv(b.hi),
                hi: inv(b.lo),
                n: b.n,
            },
        );
    }
    Ok(Calibration {
        schema: "calib-v1".into(),
        machine: m.machine.clone(),
        data_sha256: hex::encode(Sha256::digest(&data)),
        environment: m.environment.clone(),
        tier_read_bytes_per_s: tier_bw
            .iter()
            .map(|(k, v)| (k.clone(), mean_ci(v)))
            .collect(),
        efficiency,
        overhead_layer_s,
        c0_s,
        c1_s,
        alpha_s,
        beta_bytes_per_s: beta,
    })
}

/// Parse a measurements file (YAML or JSON), with the same strict, bounded parser as machine
/// files: unknown fields, duplicate keys, anchors and custom tags rejected.
///
/// # Errors
/// On a syntax or schema error.
pub fn parse_measurements(text: &str) -> Result<Measurements, CalibError> {
    if text.len() > 64 << 20 {
        return Err(CalibError::Data(
            "measurements file larger than 64 MiB".into(),
        ));
    }
    let mut budget = serde_saphyr::Budget::default();
    budget.max_depth = 16;
    budget.max_aliases = 0;
    budget.max_anchors = 0;
    budget.max_documents = 1;
    let mut options = serde_saphyr::Options::default();
    options.budget = Some(budget);
    options.reject_unsupported_tags = true;
    options.non_finite_float_policy = serde_saphyr::options::NonFiniteFloatPolicy::Reject;
    serde_saphyr::from_str_with_options(text, options).map_err(|e| CalibError::Data(e.to_string()))
}

/// The calibration as YAML (`<name>.calib.yaml`).
///
/// # Errors
/// If serialisation fails.
pub fn to_yaml(c: &Calibration) -> Result<String, CalibError> {
    serde_saphyr::to_string(c).map_err(|e| CalibError::Data(e.to_string()))
}

/// A measurement template for a machine: the runs to perform, with the machine's tiers, kinds
/// and topology levels filled in and zero placeholders (`lamport calibrate kit`).
pub fn kit_template(machine: &Machine) -> String {
    use std::fmt::Write as _;
    let name = &machine.name;
    let mut out = String::new();
    let mut line = |s: &str| {
        out.push_str(s);
        out.push('\n');
    };
    line(&format!(
        "# Lamport vendor calibration kit for {name} (machine-file.md section 5)."
    ));
    line("# Run each measurement on your own hardware and fill in the numbers. This file stays");
    line(&format!(
        "# private; `lamport calibrate fit` turns it into {name}.calib.yaml. Nothing is uploaded."
    ));
    line(&format!("machine: {name}"));
    line("environment: \"engine and driver versions\"");
    line("# Read bandwidth per tier, one device, alone: several sizes per tier.");
    line("bandwidth:");
    for t in &machine.device.tiers {
        line(&format!("  - {{tier: {}, bytes: 0, seconds: 0}}", t.name));
    }
    line("# One transformer layer per kind at a grid of batch x context; flops from the model.");
    line("layers:");
    for kind in ["decode", "prefill", "attention"] {
        line(&format!(
            "  - {{kind: {kind}, flops: 0, peak_flops_per_s: 0, seconds: 0}}"
        ));
    }
    line("# Full decode steps at 3-5 batch sizes, with lamport's predicted device time.");
    line("steps:");
    line("  - {batch: 1, seconds: 0, predicted_device_seconds: 0}");
    line("# Point-to-point transfers per topology level at 5 message sizes.");
    line("collectives:");
    for l in machine.topology.iter().filter(|l| l.devices > 1) {
        let mut s = String::new();
        let _ = write!(s, "  - {{level: {}, bytes: 0, seconds: 0}}", l.level);
        line(&s);
    }
    out
}

/// Overlay a calibration on a machine: tier read bandwidth caps, efficiencies and per-level
/// α/β. Returns the calibrated machine and the cost-model calibration (overhead, host time).
///
/// # Errors
/// If the calibration names a tier, kind or level the machine doesn't have.
pub fn apply(
    machine: &Machine,
    c: &Calibration,
) -> Result<(Machine, crate::cost::Calib), CalibError> {
    let mut m = machine.clone();
    for (tier, f) in &c.tier_read_bytes_per_s {
        let t = machine
            .device
            .tiers
            .iter()
            .find(|t| &t.name == tier)
            .ok_or_else(|| CalibError::Data(format!("unknown tier {tier:?}")))?;
        // A per-unit shared node behind only this tier's path (the HBM of a card whose PEs are
        // the devices) is the same memory, so it scales with the fitted bandwidth too.
        if let Some(nominal) = machine.tier_read_bw(t)
            && nominal > 0.0
        {
            let ratio = f.value / nominal;
            for id in exclusive_nodes(machine, &t.path) {
                if let Some(n) = m.shared_nodes.iter_mut().find(|n| n.id == id) {
                    n.bytes_per_s = crate::units::BytesPerS(n.bytes_per_s.get() * ratio);
                }
            }
        }
        if let Some(t) = m.device.tiers.iter_mut().find(|t| &t.name == tier) {
            t.read_bytes_per_s = Some(crate::units::BytesPerS(f.value));
        }
    }
    for (kind, f) in &c.efficiency {
        let e = &mut m.device.compute.efficiency;
        let slot = match kind.as_str() {
            "decode" => &mut e.decode,
            "prefill" => &mut e.prefill,
            "attention" => &mut e.attention,
            other => return Err(CalibError::Data(format!("unknown kind {other:?}"))),
        };
        *slot = f.value.clamp(1e-6, 1.0);
    }
    for (level, a) in &c.alpha_s {
        let l = m
            .topology
            .iter_mut()
            .find(|l| &l.level == level)
            .ok_or_else(|| CalibError::Data(format!("unknown level {level:?}")))?;
        l.hop_ns = crate::units::Nanos(a.value.max(0.0) * 1e9);
        if let Some(b) = c.beta_bytes_per_s.get(level) {
            l.bytes_per_s = crate::units::BytesPerS(b.value);
        }
    }
    let mut calib = crate::cost::Calib::default();
    if let Some(o) = c.overhead_layer_s {
        calib.overhead_layer_s = o.value.max(0.0);
    }
    if let (Some(a), Some(b)) = (c.c0_s, c.c1_s) {
        calib.c0_s = a.value.max(0.0);
        calib.c1_s = b.value.max(0.0);
    }
    Ok((m, calib))
}

/// Per-unit shared nodes (`devices: {per: ...}`) on `path`'s `via` that no other path or store
/// reaches through: memory of one unit shared by its devices, the same memory as the tier.
/// Other nodes (a host DRAM behind PCIe) are separate resources and are left alone.
fn exclusive_nodes<'m>(m: &'m Machine, path: &str) -> Vec<&'m str> {
    let Some(p) = m.device.paths.iter().find(|p| p.id == path) else {
        return Vec::new();
    };
    let per_unit = |id: &str| {
        m.shared_nodes
            .iter()
            .any(|n| n.id == id && matches!(n.devices, crate::machine::DeviceSet::Per(_)))
    };
    let elsewhere = |id: &str| {
        m.device
            .paths
            .iter()
            .any(|q| q.id != path && q.via.iter().any(|v| v == id))
            || m.shared_stores
                .iter()
                .any(|s| s.via.iter().any(|v| v == id))
    };
    p.via
        .iter()
        .map(String::as_str)
        .filter(|id| per_unit(id) && !elsewhere(id))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic measurements from known parameters with ±1% deterministic noise.
    fn synthetic() -> Measurements {
        let noise = |i: u32| 1.0 + 0.01 * (f64::from((i * 7919) % 21) - 10.0) / 10.0;
        let mut m = Measurements {
            machine: "test".into(),
            ..Measurements::default()
        };
        for i in 0..8 {
            let bytes = 1e9 * f64::from(i + 1);
            m.bandwidth.push(BandwidthRun {
                tier: "hbm".into(),
                bytes,
                seconds: bytes / 3e12 * noise(i),
            });
        }
        for i in 0..10 {
            let flops = 1e12 * f64::from(i + 1);
            let t = 5e-6 + flops / (1e15 * 0.7);
            m.layers.push(LayerRun {
                kind: "decode".into(),
                flops,
                peak_flops_per_s: 1e15,
                seconds: t * noise(i),
            });
        }
        for (i, b) in (0u32..).zip([1u32, 2, 4, 8, 16, 32]) {
            let host = 4e-4 + 6e-6 * f64::from(b);
            m.steps.push(StepRun {
                batch: b,
                seconds: (0.01 + host) * 1.0 + host * (noise(i) - 1.0),
                predicted_device_seconds: 0.01,
            });
        }
        for (i, bytes) in (0u32..).zip([1e3, 1e5, 1e6, 1e7, 1e8]) {
            m.collectives.push(CollectiveRun {
                level: "node".into(),
                bytes,
                seconds: (2e-6 + bytes / 4.5e11) * noise(i),
            });
        }
        m
    }

    #[test]
    fn recovers_known_parameters() {
        let c = fit(&synthetic()).unwrap();
        let rel = |a: f64, b: f64| (a - b).abs() / b;
        assert!(rel(c.tier_read_bytes_per_s["hbm"].value, 3e12) < 0.01);
        let eff = c.efficiency["decode"];
        // The noise is a fixed pattern (not random), so only the estimate is checked here;
        // exact recovery is checked on noise-free data below.
        assert!(
            rel(eff.value, 0.7) < 0.02 && eff.lo <= eff.value && eff.value <= eff.hi,
            "{eff:?}"
        );
        assert!(rel(c.c1_s.unwrap().value, 6e-6) < 0.05);
        assert!(rel(c.beta_bytes_per_s["node"].value, 4.5e11) < 0.02);
        assert_eq!(c.data_sha256.len(), 64);
    }

    #[test]
    fn exact_on_noise_free_data() {
        let mut m = Measurements {
            machine: "x".into(),
            ..Measurements::default()
        };
        for i in 1..=5 {
            let flops = 1e12 * f64::from(i);
            m.layers.push(LayerRun {
                kind: "prefill".into(),
                flops,
                peak_flops_per_s: 1e15,
                seconds: 3e-6 + flops / (1e15 * 0.8),
            });
            let bytes = 1e6 * f64::from(i);
            m.collectives.push(CollectiveRun {
                level: "card".into(),
                bytes,
                seconds: 1e-6 + bytes / 1e11,
            });
        }
        let c = fit(&m).unwrap();
        assert!((c.efficiency["prefill"].value - 0.8).abs() < 1e-9);
        assert!((c.overhead_layer_s.unwrap().value - 3e-6).abs() < 1e-15);
        assert!((c.alpha_s["card"].value - 1e-6).abs() < 1e-15);
        assert!((c.beta_bytes_per_s["card"].value / 1e11 - 1.0).abs() < 1e-9);
        let ci = c.efficiency["prefill"];
        assert!(
            (ci.hi - ci.lo) < 1e-9,
            "zero residuals give a zero-width interval: {ci:?}"
        );
    }

    #[test]
    fn kit_template_parses_and_yaml_round_trips() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../machines/corsair-2card-bridged.yaml");
        let machine = Machine::load(path).unwrap().machine;
        let kit = kit_template(&machine);
        let m = parse_measurements(&kit).unwrap();
        assert_eq!(m.bandwidth.len(), 2);
        assert_eq!(m.collectives.len(), 3, "package, card and bridge levels");
        let c = fit(&synthetic()).unwrap();
        let yaml = to_yaml(&c).unwrap();
        let back: Calibration = serde_saphyr::from_str(&yaml).unwrap();
        assert_eq!(back.schema, "calib-v1");
        assert!(
            parse_measurements(
                "machine: x
unknown: 1
"
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_unsupported_fits() {
        let mut m = Measurements {
            machine: "x".into(),
            ..Measurements::default()
        };
        m.collectives.push(CollectiveRun {
            level: "node".into(),
            bytes: 1e6,
            seconds: 1e-5,
        });
        assert!(fit(&m).is_err());
    }
}
