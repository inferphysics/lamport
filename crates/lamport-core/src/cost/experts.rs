//! Routed-expert placement over EP devices: contiguous blocks (vLLM's default `linear`), or
//! EPLB-style balancing with redundant replicas of the hottest experts. Matches the reference
//! `balanced_experts` and `device_expert_moments` step for step.

use super::CostError;
use super::stats::touched_probability;

/// `(expert, share of its load)` on each EP device.
pub type DeviceExperts = Vec<Vec<(usize, f64)>>;

/// Contiguous blocks: the first `experts % ep` devices get one more expert.
pub fn contiguous(experts: usize, ep: usize) -> DeviceExperts {
    let (base, rem) = (experts / ep, experts % ep);
    let mut out = Vec::with_capacity(ep);
    let mut start = 0;
    for d in 0..ep {
        let n = base + usize::from(d < rem);
        out.push((start..start + n).map(|e| (e, 1.0)).collect());
        start += n;
    }
    out
}

/// EPLB-style placement (reference `balanced_experts`):
/// 1. `redundant` times, one more replica for the expert with the highest load per replica
///    `p_e / r_e` (ties: lowest index), at most `ep` replicas per expert;
/// 2. replicas in decreasing load order (ties: lowest expert index) to the least-loaded device
///    (ties: lowest index) with a free slot and no replica of that expert; `(E + R) / ep` slots
///    per device. O(R·E + (E+R)·ep·slots).
///
/// # Errors
/// If `E + R` doesn't divide by `ep`, or the replicas can't be placed on distinct devices.
#[allow(clippy::cast_precision_loss)]
pub fn balanced(p: &[f64], ep: usize, redundant: usize) -> Result<DeviceExperts, CostError> {
    let e = p.len();
    if !(e + redundant).is_multiple_of(ep) {
        return Err(CostError::Plan(format!(
            "experts + redundant_experts ({e} + {redundant}) must divide by EP {ep}"
        )));
    }
    let mut reps = vec![1usize; e];
    for _ in 0..redundant {
        let mut best: Option<usize> = None;
        for i in 0..e {
            if reps[i] < ep && best.is_none_or(|b| p[i] / reps[i] as f64 > p[b] / reps[b] as f64) {
                best = Some(i);
            }
        }
        let Some(b) = best else {
            return Err(CostError::Plan(
                "more redundant experts than EP devices can hold".into(),
            ));
        };
        reps[b] += 1;
    }
    let mut items: Vec<(f64, usize)> = (0..e)
        .flat_map(|i| std::iter::repeat_n((p[i] / reps[i] as f64, i), reps[i]))
        .collect();
    items.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let slots = (e + redundant) / ep;
    let mut load = vec![0.0; ep];
    let mut held: DeviceExperts = vec![Vec::with_capacity(slots); ep];
    for (share_load, i) in items {
        let mut best: Option<usize> = None;
        for d in 0..ep {
            let free = held[d].len() < slots && held[d].iter().all(|&(j, _)| j != i);
            if free && best.is_none_or(|b| load[d] < load[b]) {
                best = Some(d);
            }
        }
        let Some(d) = best else {
            return Err(CostError::Plan(
                "cannot place expert replicas on distinct devices".into(),
            ));
        };
        held[d].push((i, 1.0 / reps[i] as f64));
        load[d] += share_load;
    }
    Ok(held)
}

/// Mean and variance of expert bytes read per device: a replica with share `s` of expert `e`
/// is touched with probability `1 − (1 − s·p_e)^(ρ·T)`. `mask` keeps only some experts.
pub fn device_moments(
    groups: &DeviceExperts,
    p: &[f64],
    tokens: f64,
    rho: f64,
    per_expert: f64,
    mask: Option<&dyn Fn(usize) -> bool>,
) -> (Vec<f64>, Vec<f64>) {
    let mut mu = Vec::with_capacity(groups.len());
    let mut var = Vec::with_capacity(groups.len());
    for g in groups {
        let (mut m, mut v) = (0.0, 0.0);
        for &(e, s) in g {
            if mask.is_some_and(|f| !f(e)) {
                continue;
            }
            let t = touched_probability(p[e] * s, tokens, rho);
            m += t;
            v += t * (1.0 - t);
        }
        mu.push(m * per_expert);
        var.push(v * per_expert * per_expert);
    }
    (mu, var)
}

/// Expert load (sum of popularity shares) on the busiest device.
pub fn busiest(groups: &DeviceExperts, p: &[f64]) -> f64 {
    groups
        .iter()
        .map(|g| g.iter().map(|&(e, s)| p[e] * s).sum::<f64>())
        .fold(f64::NEG_INFINITY, f64::max)
}

/// Expert load on the busiest device for contiguous placement without allocating `DeviceExperts`.
pub(crate) fn busiest_contiguous(p: &[f64], ep: usize) -> f64 {
    let experts = p.len();
    let (base, rem) = (experts / ep, experts % ep);
    let mut best = f64::NEG_INFINITY;
    let mut start = 0;
    for d in 0..ep {
        let n = base + usize::from(d < rem);
        let sum: f64 = p[start..start + n].iter().sum();
        best = best.max(sum);
        start += n;
    }
    best
}

/// Expected slowest-device expert read bytes for contiguous placement (`redundant_experts == 0`,
/// no per-expert tier mask) without allocating `DeviceExperts`.
pub(crate) fn contiguous_expected_max(
    p: &[f64],
    ep: usize,
    tokens: f64,
    rho: f64,
    per_expert: f64,
) -> f64 {
    let experts = p.len();
    let (base, rem) = (experts / ep, experts % ep);
    let mut mu = Vec::with_capacity(ep);
    let mut var = Vec::with_capacity(ep);
    let mut start = 0;
    let per2 = per_expert * per_expert;
    for d in 0..ep {
        let n = base + usize::from(d < rem);
        let (mut m, mut v) = (0.0, 0.0);
        for &pe in &p[start..start + n] {
            let t = touched_probability(pe, tokens, rho);
            m += t;
            v += t * (1.0 - t);
        }
        mu.push(m * per_expert);
        var.push(v * per2);
        start += n;
    }
    super::stats::expected_max_normal(&mu, &var)
}

/// Expected slowest-device expert read bytes for uniform popularity and contiguous placement
/// (`expert_popularity == None`, `redundant_experts == 0`, no per-expert tier mask). O(1) setup!
#[allow(clippy::cast_precision_loss)]
pub(crate) fn uniform_contiguous_expected_max(
    experts: usize,
    top_k: u32,
    ep: usize,
    tokens: f64,
    rho: f64,
    per_expert: f64,
) -> f64 {
    let p_e = f64::from(top_k) / experts as f64;
    let t = touched_probability(p_e, tokens, rho);
    let one_m = t * (1.0 - t);
    let per2 = per_expert * per_expert;
    let (base, rem) = (experts / ep, experts % ep);
    let mut buckets = [(0.0, 0.0, 0usize); 2];
    let mut len = 0;
    if rem > 0 {
        let n = (base + 1) as f64;
        buckets[len] = (n * t * per_expert, n * one_m * per2, rem);
        len += 1;
    }
    if ep > rem {
        let n = base as f64;
        buckets[len] = (n * t * per_expert, n * one_m * per2, ep - rem);
        len += 1;
    }
    super::stats::expected_max_normal_grouped(&buckets[..len])
}
