//! Probability helpers for MoE expert reads (`cost-model.md` §2).

use std::collections::HashMap;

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

/// Deduplicated `(μ, σ, μ + 9σ, count)` group for fast expected-maximum integration.
#[derive(Clone, Copy)]
struct Group {
    mu: f64,
    sd: f64,
    hi_sat: f64,
    count: usize,
}

#[inline]
fn grid_x(i: usize, hi: f64, step: f64) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    if i == GRID - 1 { hi } else { i as f64 * step }
}

/// Binary search over the monotone CDF for the first grid index where `1.0 - Π Φ` may drop
/// below `1.0` in f64. Uses multiplicity `powi` only for this conservative lower-bound locate
/// (`prod <= 2e-17 < 2^-55`), never for the integrated values themselves.
fn find_tail_start(groups: &[Group], max_det: f64, hi: f64, step: f64) -> usize {
    let is_unit_tail = |x: f64| -> bool {
        if x < max_det {
            return true;
        }
        let mut prod = 1.0_f64;
        for g in groups {
            if g.sd == 0.0 || x >= g.hi_sat {
                continue;
            }
            let z = (x - g.mu) / g.sd;
            if z <= -9.0 {
                return true;
            }
            let p = ndtr(z);
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let c = g.count as i32;
            prod *= if c == 1 { p } else { p.powi(c) };
            if prod <= 2e-17 {
                return true;
            }
        }
        false
    };
    let (mut lo, mut up) = (0usize, GRID);
    while lo < up {
        let mid = lo + (up - lo) / 2;
        if is_unit_tail(grid_x(mid, hi, step)) {
            lo = mid + 1;
        } else {
            up = mid;
        }
    }
    lo
}

/// Bit-identical trapezoid summation starting from the unit-tail prefix `0..lo`.
fn integrate_from(lo: usize, hi: f64, step: f64, mut eval: impl FnMut(usize, f64) -> f64) -> f64 {
    if lo == GRID {
        let mut total = 0.0;
        for _ in 1..GRID {
            total += step;
        }
        return total;
    }
    let mut total = 0.0;
    for _ in 1..lo {
        total += step;
    }
    let mut prev = if lo == 0 { eval(0, 0.0) } else { 1.0 };
    for i in lo.max(1)..GRID {
        let cur = eval(i, grid_x(i, hi, step));
        if prev == 0.0 && cur == 0.0 {
            break;
        }
        total += f64::midpoint(prev, cur) * step;
        prev = cur;
    }
    total
}

#[inline]
fn eval_group_phi(g: Group, x: f64) -> f64 {
    if g.sd > 0.0 {
        if x >= g.hi_sat {
            1.0
        } else {
            ndtr((x - g.mu) / g.sd)
        }
    } else if x >= g.mu {
        1.0
    } else {
        0.0
    }
}

/// E[max_d X_d] for independent X_d ~ N(μ_d, σ²_d), truncated at 0 (times are ≥ 0).
///
/// The integral of 1 − Π_d Φ((x − μ_d)/σ_d) over x ∈ [0, max(μ + 8σ)] by the trapezoid rule
/// on 4097 points, bit-identical (`to_bits`) to the reference loop.
///
/// Identical `(μ, σ)` pairs are evaluated once per grid point (deduplicated by bit pattern),
/// saturated terms (`z ≥ 9`, where `Φ(z) == 1.0` bit-for-bit in IEEE-754 f64) skip `erfc`,
/// binary search over the monotone CDF skips the left prefix where `Π Φ ≤ 2e-17`
/// (`1.0 − Π Φ == 1.0` bit-for-bit in f64), and the product is still formed over all `D` devices
/// in the original order so floating-point rounding is unchanged.
pub fn expected_max_normal(mu: &[f64], var: &[f64]) -> f64 {
    if mu.is_empty() {
        return 0.0;
    }
    let mut hi = f64::NEG_INFINITY;
    let mut max_det = f64::NEG_INFINITY;
    let mut any_stoch = false;
    let mut seen: HashMap<(u64, u64), usize> = HashMap::new();
    let mut unique: Vec<Group> = Vec::new();
    let mut group_of: Vec<usize> = Vec::with_capacity(mu.len());
    for (&m, &v) in mu.iter().zip(var) {
        let s = v.max(0.0).sqrt();
        hi = hi.max(m + 8.0 * s);
        if s == 0.0 {
            max_det = max_det.max(m);
        } else {
            any_stoch = true;
        }
        let key = (m.to_bits(), s.to_bits());
        let gid = if let Some(&pos) = seen.get(&key) {
            unique[pos].count += 1;
            pos
        } else {
            let pos = unique.len();
            seen.insert(key, pos);
            unique.push(Group {
                mu: m,
                sd: s,
                hi_sat: m + 9.0 * s,
                count: 1,
            });
            pos
        };
        group_of.push(gid);
    }
    if !any_stoch {
        return max_det.max(0.0);
    }
    if hi <= 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let step = hi / (GRID - 1) as f64;
    let lo = find_tail_start(&unique, max_det, hi, step);
    let mut phi = vec![0.0_f64; unique.len()];
    integrate_from(lo, hi, step, |_, x| {
        if x < max_det {
            return 1.0;
        }
        for (dst, &g) in phi.iter_mut().zip(&unique) {
            *dst = eval_group_phi(g, x);
        }
        let mut prod = 1.0;
        for &g in &group_of {
            prod *= phi[g];
        }
        1.0 - prod
    })
}

// Independent grid points let the compiler interleave or vectorise the
// products without reassociating any one of them. The caller still sums the
// trapezoids one by one and consumes only the valid lanes of the last batch.
const LANES: usize = 8;

fn group_tails(groups: &[Group], max_det: f64, xs: [f64; LANES]) -> [f64; LANES] {
    let mut products = [1.0; LANES];
    let mut unit_tail = xs.map(|x| x < max_det);
    for &g in groups {
        let mut factors = xs.map(|x| eval_group_phi(g, x));
        if factors.iter().all(|&p| p >= 1.0) {
            continue;
        }
        for (unit, p) in unit_tail.iter_mut().zip(&mut factors) {
            *unit |= *p == 0.0;
            if *p >= 1.0 {
                *p = 1.0;
            }
        }
        for _ in 0..g.count {
            for j in 0..LANES {
                products[j] *= factors[j];
            }
        }
    }
    std::array::from_fn(|j| if unit_tail[j] { 1.0 } else { 1.0 - products[j] })
}

/// Fast path for uniform popularity + contiguous blocks (at most 2 distinct `(mu, var)` groups).
/// Preserves exact device order (`rem` devices of group 0, then `ep - rem` devices of group 1)
/// so the result is bit-identical (`to_bits`) to [`expected_max_normal`].
pub(crate) fn expected_max_normal_from_groups(groups: &[(f64, f64, i32)]) -> f64 {
    let mut hi = f64::NEG_INFINITY;
    let mut max_det = f64::NEG_INFINITY;
    let mut any_stoch = false;
    let mut active: Vec<Group> = Vec::with_capacity(groups.len());
    for &(m, v, count) in groups {
        let Ok(c) = usize::try_from(count) else {
            continue;
        };
        if c == 0 {
            continue;
        }
        let s = v.max(0.0).sqrt();
        hi = hi.max(m + 8.0 * s);
        if s == 0.0 {
            max_det = max_det.max(m);
        } else {
            any_stoch = true;
        }
        active.push(Group {
            mu: m,
            sd: s,
            hi_sat: m + 9.0 * s,
            count: c,
        });
    }
    if active.is_empty() {
        return 0.0;
    }
    if !any_stoch {
        return max_det.max(0.0);
    }
    if hi <= 0.0 {
        return 0.0;
    }
    #[allow(clippy::cast_precision_loss)]
    let step = hi / (GRID - 1) as f64;
    let lo = find_tail_start(&active, max_det, hi, step);
    let mut values = [0.0; LANES];
    integrate_from(lo, hi, step, |i, x| {
        let lane = (i - lo) % LANES;
        if lane == 0 {
            let xs = std::array::from_fn(|j| {
                if j == 0 {
                    x
                } else {
                    grid_x((i + j).min(GRID - 1), hi, step)
                }
            });
            values = group_tails(&active, max_det, xs);
        }
        values[lane]
    })
}

/// Tile size `block_size_m` selected by vLLM's Marlin MoE kernel
/// (`https://github.com/vllm-project/vllm/blob/0b3ba88f165976e77ca5e6a7a3f5bba4562b80af/vllm/model_executor/layers/fused_moe/experts/marlin_moe.py#L325-L331`),
/// floored at 16.
#[must_use]
pub fn marlin_block_m(tokens: f64, top_k: u32, experts: u32) -> u32 {
    if experts == 0 || tokens <= 0.0 || top_k == 0 {
        return 16;
    }
    let avg = tokens * f64::from(top_k) / f64::from(experts);
    let mut block = 64u32;
    for b in [8u32, 16, 32, 48, 64] {
        block = b;
        if avg / f64::from(b) < 0.9 {
            break;
        }
    }
    block.max(16)
}

/// Expected padded row count `E[ceil(N / block_m) * block_m]` for `N ~ Poisson(lam)`.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn expected_padded_rows(lam: f64, block_m: u32) -> f64 {
    if lam <= 0.0 {
        return 0.0;
    }
    if block_m <= 1 {
        return lam;
    }
    let b = f64::from(block_m);
    if lam > 4.0 * b {
        return lam + 0.5 * (b - 1.0);
    }
    let k_max = (lam + 6.0 * lam.max(1.0).sqrt() + 2.0 * b) as u32;
    let mut pk = (-lam).exp();
    let mut e_pad = 0.0;
    for k in 1..=k_max {
        pk *= lam / f64::from(k);
        if pk < 1e-14 && f64::from(k) > lam {
            break;
        }
        let padded = k.div_ceil(block_m) * block_m;
        e_pad += pk * f64::from(padded);
    }
    e_pad
}

/// Expected padded-to-unpadded routed row ratio across all experts for `tokens` routed tokens
/// with per-expert popularity `pop` (or uniform `top_k / experts` when `None`).
#[must_use]
pub fn expected_padded_row_ratio(
    tokens: f64,
    pop: Option<&[f64]>,
    experts: u32,
    top_k: u32,
    block_m: u32,
) -> f64 {
    if tokens <= 0.0 || experts == 0 || top_k == 0 || block_m <= 1 {
        return 1.0;
    }
    let denom = tokens * f64::from(top_k);
    if let Some(p) = pop {
        let padded: f64 = p
            .iter()
            .map(|&pe| expected_padded_rows(tokens * pe, block_m))
            .sum();
        (padded / denom).max(1.0)
    } else {
        let lam = denom / f64::from(experts);
        (expected_padded_rows(lam, block_m) / lam).max(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ndtr_values() {
        assert!((ndtr(0.0) - 0.5).abs() < 1e-16);
        assert!((ndtr(1.959_963_984_540_054) - 0.975).abs() < 1e-15);
        assert!(ndtr(-40.0) >= 0.0 && ndtr(40.0) <= 1.0);
        assert_eq!(ndtr(9.0), 1.0);
        assert!(ndtr(-9.0) <= 5e-17);
    }

    #[test]
    fn degenerate_max() {
        assert!((expected_max_normal(&[2.0, 1.0], &[0.0, 0.0]) - 2.0).abs() < 1e-15);
        assert_eq!(expected_max_normal(&[], &[]), 0.0);
        assert_eq!(expected_max_normal(&[-5.0, -2.0], &[0.0, 0.0]), 0.0);
        assert_eq!(expected_max_normal(&[-100.0], &[1.0]), 0.0);
    }

    #[test]
    fn fast_expected_max_matches_naive() {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_f64 = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            #[allow(clippy::cast_precision_loss)]
            let u = (state >> 11) as f64 / (1u64 << 53) as f64;
            u
        };
        // Edge cases: mixed deterministic + stochastic, high multiplicity, skewed Zipf, small/large mu.
        let fixed_cases: Vec<(Vec<f64>, Vec<f64>)> = vec![
            (vec![100.0; 1024], vec![4.0; 1024]),
            (vec![1e9; 512], vec![1e14; 512]),
            (vec![10.0, 15.0, 20.0], vec![0.0, 2.0, 0.0]),
            (vec![0.0; 64], vec![1.0; 64]),
            (vec![-2.0, -1.0, 0.5], vec![1.0, 0.0, 0.25]),
            (vec![50.0; 16], vec![1e-12; 16]),
        ];
        for (mu, var) in &fixed_cases {
            let got = expected_max_normal(mu, var);
            let want = expected_max_normal_reference(mu, var);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "fixed mismatch: got={got:e} want={want:e}"
            );
        }
        // Grouped fast path must also be bit-identical to naive.
        for &(m0, v0, c0, m1, v1, c1) in &[
            (100.0, 4.0, 512, 80.0, 3.0, 512),
            (1e9, 1e14, 128, 0.0, 0.0, 0),
            (50.0, 1e-10, 7, 45.0, 2e-10, 9),
        ] {
            let mut mu = vec![m0; c0];
            mu.extend(std::iter::repeat_n(m1, c1));
            let mut var = vec![v0; c0];
            var.extend(std::iter::repeat_n(v1, c1));
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let got = expected_max_normal_from_groups(&[(m0, v0, c0 as i32), (m1, v1, c1 as i32)]);
            let want = expected_max_normal_reference(&mu, &var);
            assert_eq!(got.to_bits(), want.to_bits());
        }
        for case in 0..120 {
            let d = 1 + (case * 17) % 128;
            let distinct = 1 + case % 7;
            let base_mu: Vec<f64> = (0..distinct)
                .map(|_| (next_f64() - 0.1) * 10.0_f64.powf(next_f64() * 6.0))
                .collect();
            let base_var: Vec<f64> = (0..distinct)
                .map(|j| {
                    if j == 0 && case % 5 == 0 {
                        0.0
                    } else if j == 1 && case % 7 == 0 {
                        -1e-6
                    } else {
                        next_f64() * base_mu[j].abs().max(1.0).powi(2) * 0.1
                    }
                })
                .collect();
            let mut mu = Vec::with_capacity(d);
            let mut var = Vec::with_capacity(d);
            for i in 0..d {
                let g = i % distinct;
                mu.push(base_mu[g]);
                var.push(base_var[g]);
            }
            let got = expected_max_normal(&mu, &var);
            let want = expected_max_normal_reference(&mu, &var);
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "case {case}: got={got:e} want={want:e}"
            );
        }
    }

    /// The plain O(D·G) evaluation this module used before deduplication.
    fn expected_max_normal_reference(mu: &[f64], var: &[f64]) -> f64 {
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

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(64))]

        /// Deduplicating (μ, σ) pairs must not change a single bit, whatever the mix of
        /// repeats, zero or negative variances, negative means and device counts (up to 1024).
        #[test]
        fn dedup_is_bit_identical(
            pool in proptest::collection::vec(
                (-2.0_f64..5.0, proptest::prop_oneof![
                    proptest::strategy::Just(0.0_f64),
                    proptest::strategy::Just(-0.0_f64),
                    proptest::strategy::Just(-1.0_f64),
                    0.0_f64..4.0,
                    1e-12_f64..1e-6,
                ]),
                1..6,
            ),
            picks in proptest::collection::vec(0_usize..1000, 1..1025),
        ) {
            let mu: Vec<f64> = picks.iter().map(|k| pool[k % pool.len()].0).collect();
            let var: Vec<f64> = picks.iter().map(|k| pool[k % pool.len()].1).collect();
            proptest::prop_assert_eq!(
                expected_max_normal(&mu, &var).to_bits(),
                expected_max_normal_reference(&mu, &var).to_bits()
            );
        }

        /// The final batch is often partial. Check both consecutive device
        /// groups, including a deterministic threshold inside a batch.
        #[test]
        fn grouped_lanes_match_the_scalar_grid(
            mu0 in -2.0_f64..5.0, mu1 in -2.0_f64..5.0,
            v0 in proptest::prop_oneof![proptest::strategy::Just(0.0), 1e-12_f64..4.0],
            v1 in 1e-12_f64..4.0,
            n0 in 0_u16..97, n1 in 1_u16..97,
        ) {
            let groups = [(mu0, v0, i32::from(n0)), (mu1, v1, i32::from(n1))];
            let expand = |x, y| {
                let mut values = vec![x; usize::from(n0)];
                values.extend(std::iter::repeat_n(y, usize::from(n1)));
                values
            };
            proptest::prop_assert_eq!(
                expected_max_normal_from_groups(&groups).to_bits(),
                expected_max_normal_reference(&expand(mu0, mu1), &expand(v0, v1)).to_bits(),
            );
        }

        /// The same when no pair repeats.
        #[test]
        fn distinct_is_bit_identical(
            dev in proptest::collection::vec((-2.0_f64..5.0, 0.0_f64..4.0), 1..65),
        ) {
            let mu: Vec<f64> = dev.iter().map(|d| d.0).collect();
            let var: Vec<f64> = dev.iter().map(|d| d.1).collect();
            proptest::prop_assert_eq!(
                expected_max_normal(&mu, &var).to_bits(),
                expected_max_normal_reference(&mu, &var).to_bits()
            );
        }
    }
}
