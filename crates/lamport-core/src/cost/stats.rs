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

/// Expected unused rows in one expert's last block for X ~ Binomial(n, p).
/// Starting at the mode avoids underflow of P(X=0) in a long prefill. Adjacent
/// PMF ratios cancel the common normalizer. Stop when the tail is below roundoff.
fn unused_rows(n: f64, p: f64, block: f64) -> f64 {
    let pad = |x: f64| (block - x % block) % block;
    if p <= 0.0 || n == 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return pad(n);
    }
    // The nonconstant Fourier modes of X mod b are bounded by exp(-8 Var(X)/b²).
    // For very large batches the expected padding is uniform to machine precision.
    if 8.0 * n * p * (1.0 - p) > (block / f64::EPSILON).ln() * block * block {
        return (block - 1.0) / 2.0;
    }
    // Count failures in the upper tail, keeping the iteration near zero even
    // when a very large token count cannot be incremented exactly in f64.
    let flip = p > 0.5;
    let p = if flip { 1.0 - p } else { p };
    let pad = |x: f64| {
        if flip {
            (x - n % block).rem_euclid(block)
        } else {
            pad(x)
        }
    };
    let mode = ((n + 1.0) * p).floor().min(n);
    let odds = p / (1.0 - p);
    let (mut weight, mut unused) = (1.0, pad(mode));
    for up in [false, true] {
        let (mut x, mut mass) = (mode, 1.0);
        while if up { x < n } else { x > 0.0 } {
            mass *= if up {
                (n - x) * odds / (x + 1.0)
            } else {
                x / ((n - x + 1.0) * odds)
            };
            if mass < f64::EPSILON {
                break;
            }
            x += if up { 1.0 } else { -1.0 };
            weight += mass;
            unused += mass * pad(x);
        }
    }
    unused / weight
}

/// vLLM fused_marlin_moe (BF16): choose the tile on the mean load, then
/// align each expert separately. Only independence across tokens is assumed.
pub(super) fn marlin_padding(n: f64, top_k: u32, experts: u32, pop: Option<&[f64]>) -> f64 {
    let e = f64::from(experts);
    let k = f64::from(top_k);
    let block = [8., 16., 32., 48.]
        .into_iter()
        .find(|&b| n * k / e / b < 0.9)
        .unwrap_or(64.);
    tile_padding(n, k / e, e, block, pop)
}

fn tile_padding(n: f64, p: f64, experts: f64, block: f64, pop: Option<&[f64]>) -> f64 {
    match pop {
        Some(probs) => nonuniform_padding(n, block, probs),
        None => experts * unused_rows(n, p, block),
    }
}

/// One binomial tail per expert is expensive. Successive steps often
/// differ only in KV context, which has no effect on this expectation.
/// Match all inputs exactly, including the full ordered distribution.
/// Bound retained probability data to 32 KiB per thread.
fn nonuniform_padding(n: f64, block: f64, probs: &[f64]) -> f64 {
    struct Entry {
        shape: (u64, u64),
        probabilities: Box<[f64]>,
        padding: f64,
    }
    thread_local! {
        static RECENT: std::cell::RefCell<std::collections::VecDeque<Entry>> =
            const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
    }
    let compute = || probs.iter().map(|&p| unused_rows(n, p, block)).sum();
    if probs.len() > 256 {
        return compute();
    }
    let shape = (n.to_bits(), block.to_bits());
    RECENT.with_borrow_mut(|recent| {
        if let Some(entry) = recent
            .iter()
            .rev()
            .find(|e| e.shape == shape && e.probabilities.as_ref() == probs)
        {
            return entry.padding;
        }
        let padding = compute();
        if recent.len() == 16 {
            recent.pop_front();
        }
        recent.push_back(Entry {
            shape,
            probabilities: probs.into(),
            padding,
        });
        padding
    })
}

/// Extra work in equivalent logical rows relative to the gfx942 benchmark.
/// The published effective rate already includes its own partially filled tiles.
/// A step with better tile utilization can therefore have a negative correction.
pub(super) fn triton_row_delta(
    n: f64,
    top_k: u32,
    experts: u32,
    pop: Option<&[f64]>,
    alignment: u16,
    dequant: f64,
) -> f64 {
    // ROCm/aiter#8454, padded layout, 8192 tokens, top-6 of 384, block M=128.
    static REFERENCE: std::sync::LazyLock<f64> =
        std::sync::LazyLock::new(|| 1.0 + unused_rows(8192.0, 6.0 / 384.0, 128.0) / 128.0);
    let e = f64::from(experts);
    let k = f64::from(top_k);
    let rows = n * k;
    let mean = (rows / e).floor();
    // At 512+ rows the tile also depends on the projection width.
    // Keep the original estimate outside the verified common-tile path.
    if mean >= 512.0 {
        return 0.0;
    }
    let block = if alignment == 128 {
        [16.0, 32.0, 64.0]
            .into_iter()
            .find(|&b| mean <= b)
            .unwrap_or(128.0)
    } else if mean <= 32.0 {
        32.0
    } else {
        64.0
    };
    let padding = tile_padding(n, k / e, e, block, pop);
    // Converting the logical rate to executed rows cannot exceed the BF16 peak.
    (rows + padding) / REFERENCE.min(dequant.recip()) - rows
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
fn integrate_from(lo: usize, hi: f64, step: f64, mut eval: impl FnMut(f64) -> f64) -> f64 {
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
    let mut prev = if lo == 0 { eval(0.0) } else { 1.0 };
    for i in lo.max(1)..GRID {
        let cur = eval(grid_x(i, hi, step));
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
    integrate_from(lo, hi, step, |x| {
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
    integrate_from(lo, hi, step, |x| {
        if x < max_det {
            return 1.0;
        }
        let mut prod = 1.0;
        for &g in &active {
            let p = eval_group_phi(g, x);
            if p >= 1.0 {
                continue;
            }
            if p == 0.0 {
                return 1.0;
            }
            for _ in 0..g.count {
                prod *= p;
            }
        }
        1.0 - prod
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marlin_tile_boundaries() {
        // Deterministic routes make the last block a known size.
        for (n, b) in [
            (7.0_f64, 8.0_f64),
            (8., 16.),
            (14., 16.),
            (15., 32.),
            (28., 32.),
            (29., 48.),
            (43., 48.),
            (44., 64.),
            (64., 64.),
        ] {
            let want = ((n / b).ceil() * b - n) * 4.;
            assert!((marlin_padding(n, 4, 4, None) - want).abs() < 1e-12);
        }
    }

    #[test]
    fn marlin_binomial_limits() {
        // Two tokens, two top-1 experts. Equal choices use one tile, different choices two.
        assert!((marlin_padding(2., 1, 2, None) - 10.).abs() < 1e-12);
        assert!((marlin_padding(2., 1, 3, Some(&[0., 0.75, 0.25])) - 9.).abs() < 1e-12);
        assert!(unused_rows(0., 0.5, 8.).abs() < 1e-12);
        assert!((unused_rows(1e12, 0.5, 64.) - 31.5).abs() < 1e-12);
        for p in [1e-18, 1.0 - f64::EPSILON, 1.] {
            assert!((0.0..=63.0).contains(&unused_rows(1e19, p, 64.)));
        }
    }

    #[test]
    fn padding_reuse_is_exact_across_inputs_and_eviction() {
        let long = vec![1.0 / 300.0; 300];
        for n in (1..=24).chain([1, 24, 24, 1]).map(f64::from) {
            for block in [8., 32., 8.] {
                for probs in [
                    &[0.25, 0.75][..],
                    &[0.5, 0.5],
                    &[1., 0.],
                    &long,
                    &[0.25, 0.75],
                ] {
                    let expected = probs.iter().map(|&p| unused_rows(n, p, block)).sum::<f64>();
                    assert_eq!(
                        nonuniform_padding(n, block, probs).to_bits(),
                        expected.to_bits()
                    );
                }
            }
        }
    }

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
