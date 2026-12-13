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

/// Cutoff |z| where Φ(-z) < 1.2e-19 (so 1 - prod == 1.0 in f64) and Φ(+z) == 1.0 in f64.
const Z_CUT: f64 = 9.0;

#[derive(Clone, Copy)]
struct NormalGroup {
    m: f64,
    s: f64,
    inv_s: f64,
    count: i32,
}

/// For `count` i.i.d. N(m, s^2), find a safe lower threshold `x_lo` such that
/// `Φ((x - m)/s)^count <= exp(-38)` (so `1 - prod == 1.0` bit-exact in f64) for all `x <= x_lo`.
fn group_lo_threshold(g: NormalGroup) -> f64 {
    if g.count <= 1 {
        return g.m - Z_CUT * g.s;
    }
    let p_cut = (-38.0 / f64::from(g.count)).exp();
    let mut lo = -Z_CUT;
    let mut hi = 6.0;
    for _ in 0..14 {
        let mid = f64::midpoint(lo, hi);
        if ndtr(mid) <= p_cut {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    g.m + lo * g.s
}

/// Evaluate `1 - prod_k Φ((x - m_k)/s_k)^count_k`, pruning completed (`z >= Z_CUT`) groups
/// in-place and returning `None` once all groups reach `1.0` (`f(x) == 0` for this and all
/// larger `x`).
#[inline]
fn eval_tail(groups: &mut [NormalGroup], active: &mut usize, x: f64) -> Option<f64> {
    let mut prod = 1.0;
    let mut k = 0;
    while k < *active {
        let g = groups[k];
        let z = (x - g.m) * g.inv_s;
        if z <= -Z_CUT {
            prod = 0.0;
            break;
        }
        if z >= Z_CUT {
            *active -= 1;
            groups.swap(k, *active);
            continue;
        }
        let p = ndtr(z);
        prod *= if g.count == 1 { p } else { p.powi(g.count) };
        if prod <= 5e-17 {
            prod = 0.0;
            break;
        }
        k += 1;
    }
    if *active == 0 { None } else { Some(1.0 - prod) }
}

/// Positive-half nodes and weights of the 32-point Gauss-Legendre rule on `[-1, 1]`.
const GL32_HALF: [(f64, f64); 16] = [
    (4.830_766_568_773_832e-2, 9.654_008_851_472_758e-2),
    (1.444_719_615_827_965e-1, 9.563_872_007_927_46e-2),
    (2.392_873_622_521_370_7e-1, 9.384_439_908_080_439e-2),
    (3.318_686_022_821_276_7e-1, 9.117_387_869_576_371e-2),
    (4.213_512_761_306_353_3e-1, 8.765_209_300_440_369e-2),
    (5.068_999_089_322_294e-1, 8.331_192_422_694_662e-2),
    (5.877_157_572_407_623e-1, 7.819_389_578_707_012e-2),
    (6.630_442_669_302_152e-1, 7.234_579_410_884_82e-2),
    (7.321_821_187_402_897e-1, 6.582_222_277_636_16e-2),
    (7.944_837_959_679_424e-1, 5.868_409_347_853_546e-2),
    (8.493_676_137_325_7e-1, 5.099_805_926_237_596e-2),
    (8.963_211_557_660_521e-1, 4.283_589_802_222_692_6e-2),
    (9.349_060_759_377_397e-1, 3.427_386_291_302_163e-2),
    (9.647_622_555_875_064e-1, 2.539_206_530_926_273e-2),
    (9.856_115_115_452_683e-1, 1.627_439_473_090_648_6e-2),
    (9.972_638_618_494_816e-1, 7.018_610_009_470_362e-3),
];

/// Composite 32-point Gauss-Legendre integral of `1 - prod_k Φ((x - m_k)/s_k)^count_k` over
/// `[lo, hi]` with adaptive panels sized to the sharpest active group on each panel.
fn integrate_smooth_gl32(groups: &mut [NormalGroup], lo: f64, hi: f64) -> f64 {
    let mut active = groups.len();
    let mut a = lo;
    let mut total = 0.0;
    while a < hi && active > 0 {
        // Drop groups already finished at `a`.
        let mut k = 0;
        while k < active {
            if groups[k].m + Z_CUT * groups[k].s <= a {
                active -= 1;
                groups.swap(k, active);
            } else {
                k += 1;
            }
        }
        if active == 0 {
            break;
        }
        // Choose panel end `b` based on the sharpest group active on `(a, b)`, accounting for
        // multiplicity of groups at a similar scale (extreme-value width ~ s / sqrt(2 ln N)).
        let mut s_min = f64::INFINITY;
        let mut sharp_end = hi;
        for &g in &groups[..active] {
            if g.s < s_min {
                s_min = g.s;
                sharp_end = g.m + Z_CUT * g.s;
            }
        }
        let mut near_count: u64 = 0;
        for &g in &groups[..active] {
            if g.s <= 3.0 * s_min {
                near_count += u64::try_from(g.count).unwrap_or(0);
            }
        }
        #[allow(clippy::cast_precision_loss)]
        let min_eff = s_min / (1.0 + 0.65 * (2.0 * (near_count.max(1) as f64).ln()).sqrt());
        let max_w = 12.0 * min_eff;
        let mut b = if sharp_end > a && sharp_end <= a + 15.0 * min_eff && sharp_end < hi {
            sharp_end
        } else {
            (a + max_w).min(hi)
        };
        if hi - a <= 15.0 * min_eff {
            b = hi;
        }
        if b <= a {
            break;
        }
        let mid = f64::midpoint(a, b);
        let half = 0.5 * (b - a);
        let mut panel_sum = 0.0;
        // Traverse nodes in ascending order so `eval_tail` prunes completed groups monotonically.
        let mut finished = false;
        for &(node, weight) in GL32_HALF.iter().rev() {
            let x = mid - half * node;
            if let Some(v) = eval_tail(groups, &mut active, x) {
                panel_sum += weight * v;
            } else {
                finished = true;
                break;
            }
        }
        if !finished {
            for &(node, weight) in &GL32_HALF {
                let x = mid + half * node;
                if let Some(v) = eval_tail(groups, &mut active, x) {
                    panel_sum += weight * v;
                } else {
                    break;
                }
            }
        }
        total += half * panel_sum;
        a = b;
    }
    total
}

/// Core grouped trapezoid integral for `E[max_d X_d]` truncated at 0.
/// `groups` holds positive-sd groups `(mu, sd, inv_sd, count)` (at least one entry),
/// `det_max` is the maximum mean among zero-variance entries (`NEG_INFINITY` if none).
fn expected_max_from_groups(groups: &mut [NormalGroup], det_max: f64) -> f64 {
    let mut hi = det_max;
    let mut gauss_lo = f64::NEG_INFINITY;
    for &g in groups.iter() {
        hi = hi.max(g.m + 8.0 * g.s);
        gauss_lo = gauss_lo.max(group_lo_threshold(g));
    }
    if hi <= 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let step = hi / (GRID - 1) as f64;

    if groups.len() > 1 {
        groups.sort_by(|a, b| b.m.total_cmp(&a.m).then(a.s.total_cmp(&b.s)));
    }

    let threshold = det_max.max(gauss_lo);
    let mut start_i = if threshold <= 0.0 {
        0
    } else {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let est = ((threshold / step).floor() as usize).min(GRID - 1);
        est.saturating_sub(1)
    };
    while start_i < GRID {
        #[allow(clippy::cast_precision_loss)]
        let x = if start_i == GRID - 1 {
            hi
        } else {
            start_i as f64 * step
        };
        if x >= det_max && x > gauss_lo {
            break;
        }
        start_i += 1;
    }
    if start_i >= GRID {
        return hi;
    }

    // Smooth-tail quadrature: when f(x) == 1.0 on [0, gauss_lo] (no truncation kink at 0 and
    // no deterministic step in (gauss_lo, hi]) and the reference 4097-point step already
    // resolves the sharpest active group, composite 32-point Gauss-Legendre matches the exact
    // analytic integral (and thus the 4097-point trapezoid rule) to < 1e-12 in 32–96 points.
    if gauss_lo > 0.0 && det_max <= gauss_lo && hi > gauss_lo {
        let mut s_min = f64::INFINITY;
        let mut active_count: u64 = 0;
        for &g in groups.iter() {
            if g.m + Z_CUT * g.s > gauss_lo {
                s_min = s_min.min(g.s);
                active_count += u64::try_from(g.count).unwrap_or(0);
            }
        }
        if s_min.is_finite() && active_count > 0 {
            #[allow(clippy::cast_precision_loss)]
            let eff_s = s_min / (1.0 + (active_count as f64).ln().max(0.0).sqrt());
            if step <= eff_s / 3.0 && (GRID - start_i) > 64 {
                return gauss_lo + integrate_smooth_gl32(groups, gauss_lo, hi);
            }
        }
    }

    #[allow(clippy::cast_precision_loss)]
    let mut sum = if start_i == 0 {
        0.0
    } else {
        start_i as f64 - 0.5
    };
    let mut active = groups.len();
    for i in start_i..GRID {
        #[allow(clippy::cast_precision_loss)]
        let x = if i == GRID - 1 { hi } else { i as f64 * step };
        let Some(cur) = eval_tail(groups, &mut active, x) else {
            break;
        };
        let w = if i == 0 || i == GRID - 1 { 0.5 } else { 1.0 };
        sum += w * cur;
    }
    sum * step
}

/// Fast path when devices are already grouped into `(mu, var, count)` buckets (e.g. uniform EP).
pub(crate) fn expected_max_normal_grouped(buckets: &[(f64, f64, usize)]) -> f64 {
    let mut det_max = f64::NEG_INFINITY;
    let mut stack = [NormalGroup {
        m: 0.0,
        s: 0.0,
        inv_s: 0.0,
        count: 0,
    }; 4];
    let mut stack_len = 0usize;
    let mut heap: Vec<NormalGroup> = Vec::new();
    let mut use_heap = false;
    let mut push = |g: NormalGroup| {
        if use_heap {
            heap.push(g);
        } else if stack_len < stack.len() {
            stack[stack_len] = g;
            stack_len += 1;
        } else {
            heap.reserve(buckets.len());
            heap.extend_from_slice(&stack);
            heap.push(g);
            use_heap = true;
        }
    };
    for &(m, v, count) in buckets {
        if count == 0 {
            continue;
        }
        let s = v.max(0.0).sqrt();
        if s == 0.0 {
            det_max = det_max.max(m);
        } else if let Ok(c) = i32::try_from(count) {
            push(NormalGroup {
                m,
                s,
                inv_s: 1.0 / s,
                count: c,
            });
        } else {
            let mut rem = count;
            while rem > 0 {
                let chunk = rem.min(i32::MAX as usize);
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                push(NormalGroup {
                    m,
                    s,
                    inv_s: 1.0 / s,
                    count: chunk as i32,
                });
                rem -= chunk;
            }
        }
    }
    if use_heap {
        expected_max_from_groups(&mut heap, det_max)
    } else {
        if stack_len == 0 {
            return det_max.max(0.0);
        }
        expected_max_from_groups(&mut stack[..stack_len], det_max)
    }
}

/// E[max_d X_d] for independent X_d ~ N(μ_d, σ²_d), truncated at 0 (times are ≥ 0).
///
/// The integral of 1 − Π_d Φ((x − μ_d)/σ_d) over x ∈ [0, max(μ + 8σ)] by the trapezoid rule
/// on 4097 points, exactly as the reference. O(D·G).
pub fn expected_max_normal(mu: &[f64], var: &[f64]) -> f64 {
    if mu.is_empty() {
        return 0.0;
    }
    let mut det_max = f64::NEG_INFINITY;
    // Fast stack buffer for up to 32 distinct positive-sd groups (covers uniform EP and
    // typical EP <= 32 without heap allocation).
    let mut stack = [NormalGroup {
        m: 0.0,
        s: 0.0,
        inv_s: 0.0,
        count: 0,
    }; 32];
    let mut stack_len = 0usize;
    let mut heap: Vec<NormalGroup> = Vec::new();
    let mut use_heap = false;

    for (&m, &v) in mu.iter().zip(var) {
        let s = v.max(0.0).sqrt();
        if s == 0.0 {
            det_max = det_max.max(m);
            continue;
        }
        // Coalesce consecutive identical (m, s) in O(1) (common for uniform/grouped EP).
        let last = if use_heap {
            heap.last_mut()
        } else if stack_len > 0 {
            Some(&mut stack[stack_len - 1])
        } else {
            None
        };
        if let Some(prev) = last
            && prev.m.to_bits() == m.to_bits()
            && prev.s.to_bits() == s.to_bits()
            && prev.count < i32::MAX
        {
            prev.count += 1;
            continue;
        }
        let g = NormalGroup {
            m,
            s,
            inv_s: 1.0 / s,
            count: 1,
        };
        if use_heap {
            heap.push(g);
        } else if stack_len < stack.len() {
            stack[stack_len] = g;
            stack_len += 1;
        } else {
            heap.reserve(mu.len().min(64));
            heap.extend_from_slice(&stack);
            heap.push(g);
            use_heap = true;
        }
    }

    if use_heap {
        let merged = dedup_groups(&mut heap);
        heap.truncate(merged);
        expected_max_from_groups(&mut heap, det_max)
    } else {
        if stack_len == 0 {
            return det_max.max(0.0);
        }
        let slice = &mut stack[..stack_len];
        let merged = dedup_groups(slice);
        expected_max_from_groups(&mut slice[..merged], det_max)
    }
}

/// Merge identical `(m, s)` groups in-place, returning the new length.
fn dedup_groups(groups: &mut [NormalGroup]) -> usize {
    if groups.len() <= 1 {
        return groups.len();
    }
    groups.sort_by(|a, b| b.m.total_cmp(&a.m).then(a.s.total_cmp(&b.s)));
    let mut write = 0usize;
    for read in 1..groups.len() {
        if groups[read].m.to_bits() == groups[write].m.to_bits()
            && groups[read].s.to_bits() == groups[write].s.to_bits()
            && let Some(sum) = groups[write].count.checked_add(groups[read].count)
        {
            groups[write].count = sum;
        } else {
            write += 1;
            groups[write] = groups[read];
        }
    }
    write + 1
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

    fn naive_expected_max_normal(mu: &[f64], var: &[f64]) -> f64 {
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

    #[test]
    fn fast_expected_max_matches_naive() {
        // Uniform high-D, partial zero-var, dominant deterministic, skewed Zipf, negative means.
        let cases: Vec<(Vec<f64>, Vec<f64>)> = vec![
            (vec![10.0; 1024], vec![2.5; 1024]),
            (
                [vec![1.0; 384], vec![0.0; 640]].concat(),
                [vec![0.15; 384], vec![0.0; 640]].concat(),
            ),
            (vec![10.0, 0.0], vec![0.0, 1e-4]),
            (vec![-5.0, -2.0], vec![1.0, 0.5]),
            (vec![-100.0, -50.0], vec![1.0, 1.0]),
            (
                (0..16).map(|i| 16.0 - f64::from(i) * 0.8).collect(),
                (0..16).map(|i| 1e-6 + f64::from(i) * 0.25).collect(),
            ),
            (
                (0..64).map(|i| f64::from(i % 5) * 3.0 + 1.0).collect(),
                (0..64).map(|i| f64::from((i % 7) + 1) * 0.4).collect(),
            ),
        ];
        for (idx, (mu, var)) in cases.iter().enumerate() {
            let want = naive_expected_max_normal(mu, var);
            let got = expected_max_normal(mu, var);
            let scale = want.abs().max(1e-12);
            assert!(
                (got - want).abs() <= 1e-12 * scale,
                "case {idx}: got {got:e} vs want {want:e}"
            );
        }
        let g = expected_max_normal_grouped(&[(1.0, 0.15, 384), (0.0, 0.0, 640)]);
        let w = naive_expected_max_normal(
            &[vec![1.0; 384], vec![0.0; 640]].concat(),
            &[vec![0.15; 384], vec![0.0; 640]].concat(),
        );
        assert!((g - w).abs() <= 1e-12 * w);

        // Stress-test 200 deterministic pseudo-random distributions (uniform, Zipf, mixed
        // deterministic, tiny variance, near-zero mean) against the naive 4097-point rule.
        let mut seed: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            #[allow(clippy::cast_precision_loss)]
            let u = (seed >> 11) as f64 / ((1u64 << 53) as f64);
            u
        };
        for trial in 0..200 {
            let d = 1 + (trial % 32);
            let mut mu = Vec::with_capacity(d);
            let mut var = Vec::with_capacity(d);
            for _ in 0..d {
                let m = if trial % 5 == 0 {
                    next() * 20.0 - 5.0
                } else {
                    next() * 20.0 + 0.5
                };
                let s = if trial % 7 == 0 && next() < 0.3 {
                    0.0
                } else {
                    10f64.powf(next() * 4.0 - 3.0)
                };
                mu.push(m);
                var.push(s * s);
            }
            let want = naive_expected_max_normal(&mu, &var);
            let got = expected_max_normal(&mu, &var);
            let scale = want.abs().max(1e-12);
            assert!(
                (got - want).abs() <= 1e-11 * scale,
                "trial {trial}: got {got:e} vs want {want:e} (rel {:e})",
                (got - want).abs() / scale
            );
        }
    }
}
