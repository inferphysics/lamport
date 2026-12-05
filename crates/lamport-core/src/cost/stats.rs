//! Probability helpers for MoE expert reads (`cost-model.md` §2).

/// Standard normal CDF, Φ(x) = ½·erfc(−x/√2), to full double precision.
pub fn ndtr(x: f64) -> f64 {
    0.5 * libm::erfc(-x * std::f64::consts::FRAC_1_SQRT_2)
}

/// P(expert touched in one step) = 1 − (1 − p)^(ρ·T). O(1).
pub fn touched_probability(p: f64, tokens: f64, rho: f64) -> f64 {
    1.0 - (1.0 - p.clamp(0.0, 1.0)).powf(rho * tokens)
}

/// Grid points of the expected-maximum integral (matches the reference).
const GRID: usize = 4097;

/// E[max_d X_d] for independent X_d ~ N(μ_d, σ²_d), truncated at 0 (times are ≥ 0).
///
/// The integral of 1 − Π_d Φ((x − μ_d)/σ_d) over x ∈ [0, max(μ + 8σ)] by the trapezoid rule
/// on 4097 points, exactly as the reference. O(D·G).
pub fn expected_max_normal(mu: &[f64], var: &[f64]) -> f64 {
    if mu.is_empty() {
        return 0.0;
    }
    let sd: Vec<f64> = var.iter().map(|v| v.max(0.0).sqrt()).collect();
    if sd.iter().all(|s| *s == 0.0) {
        return mu
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
            .max(0.0);
    }
    let hi = mu
        .iter()
        .zip(&sd)
        .map(|(m, s)| m + 8.0 * s)
        .fold(f64::NEG_INFINITY, f64::max);
    if hi <= 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let step = hi / (GRID - 1) as f64;
    let f = |x: f64| {
        let mut prod = 1.0;
        for (m, s) in mu.iter().zip(&sd) {
            prod *= if *s > 0.0 {
                ndtr((x - m) / s)
            } else if x >= *m {
                1.0
            } else {
                0.0
            };
        }
        1.0 - prod
    };
    let mut total = 0.0;
    let mut prev = f(0.0);
    for i in 1..GRID {
        #[allow(clippy::cast_precision_loss)]
        let x = if i == GRID - 1 { hi } else { i as f64 * step };
        let cur = f(x);
        total += f64::midpoint(prev, cur) * step;
        prev = cur;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ndtr_values() {
        assert!((ndtr(0.0) - 0.5).abs() < 1e-16);
        assert!((ndtr(1.959_963_984_540_054) - 0.975).abs() < 1e-15);
        assert!(ndtr(-40.0) >= 0.0 && ndtr(40.0) <= 1.0);
    }

    #[test]
    fn degenerate_max() {
        assert!((expected_max_normal(&[2.0, 1.0], &[0.0, 0.0]) - 2.0).abs() < 1e-15);
        assert_eq!(expected_max_normal(&[], &[]), 0.0);
    }
}
