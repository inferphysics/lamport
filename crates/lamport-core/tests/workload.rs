//! Workload files: steady-state decode contexts (length-biased, exact means), expert popularity,
//! strict parsing.
#![allow(clippy::cast_precision_loss)]

use lamport_core::workload::{Lengths, Workload, WorkloadSchema};

fn w(prompt: Lengths, output: Lengths, b: u32) -> Workload {
    Workload {
        schema: WorkloadSchema::WorkloadV1,
        description: None,
        source: None,
        concurrency: b,
        prompt_tokens: Some(prompt),
        output_tokens: Some(output),
        requests: None,
        expert_skew: None,
        tpot_target_ms: None,
        ttft_target_ms: None,
        images_per_request: None,
        prefix_cache: None,
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

#[test]
fn fixed_lengths_give_prompt_plus_half_output() {
    let c = w(Lengths::Fixed(4000), Lengths::Fixed(1000), 64)
        .contexts()
        .unwrap();
    assert_eq!(c.len(), 64);
    assert!((mean(&c) - 4500.0).abs() < 1e-9, "{}", mean(&c));
    assert!(c.windows(2).all(|p| p[0] <= p[1]));
    assert!(c[0] >= 4000.0 && c[63] <= 5000.0);
}

#[test]
fn lognormal_output_is_length_biased() {
    // Length-biased mean of o/2 is E[o^2] / (2 E[o]) = median * exp(1.5 sigma^2) / 2.
    let (median, p99) = (200.0_f64, 2000.0_f64);
    let sigma = (p99 / median).ln() / 2.326_347_874_040_841;
    let want = 1000.0 + median * (1.5 * sigma * sigma).exp() / 2.0;
    let c = w(
        Lengths::Fixed(1000),
        Lengths::Lognormal { median, p99 },
        256,
    )
    .contexts()
    .unwrap();
    let got = mean(&c);
    assert!((got / want - 1.0).abs() < 0.005, "{got} vs {want}");
    // Unbiased sampling would give 1000 + E[o]/2, clearly lower.
    let unbiased = 1000.0 + median * (0.5 * sigma * sigma).exp() / 2.0;
    assert!(got > unbiased * 1.2);
}

#[test]
fn long_outputs_dominate_the_batch() {
    let mut x = w(Lengths::Fixed(1), Lengths::Fixed(1), 100);
    x.prompt_tokens = None;
    x.output_tokens = None;
    x.requests = Some(vec![[100, 10], [100, 1000]]);
    let c = x.contexts().unwrap();
    // The short request holds 10 / 1010 of the slot-time.
    assert!(c.iter().filter(|&&v| v < 110.0).count() <= 2);
}

#[test]
fn popularity_sums_to_top_k_and_caps_at_one() {
    let mut x = w(Lengths::Fixed(1), Lengths::Fixed(1), 1);
    assert!(x.expert_popularity(128, 8).is_none());
    x.expert_skew = Some(0.0);
    let u = x.expert_popularity(128, 8).unwrap();
    assert!(u.iter().all(|&p| (p - 8.0 / 128.0).abs() < 1e-12));
    x.expert_skew = Some(1.5);
    let p = x.expert_popularity(64, 8).unwrap();
    assert!((p.iter().sum::<f64>() - 8.0).abs() < 1e-9);
    assert!(p.iter().all(|&v| v <= 1.0 + 1e-12));
    assert!(p.windows(2).all(|q| q[0] >= q[1]));
    assert!((p[0] - 1.0).abs() < 1e-12, "hottest expert is capped");
}

#[test]
fn parsing_is_strict() {
    let ok = "schema: workload-v1\nconcurrency: 8\nprompt_tokens: {lognormal: {median: 1000, p99: 8000}}\noutput_tokens: {fixed: 256}\ntpot_target_ms: 30\n";
    let x = Workload::from_yaml_str(ok).unwrap();
    assert_eq!(x.contexts().unwrap().len(), 8);
    for bad in [
        // unknown field
        "schema: workload-v1\nconcurrency: 8\nprompt_tokens: {fixed: 1}\noutput_tokens: {fixed: 1}\narrivals: poisson\n",
        // both forms
        "schema: workload-v1\nconcurrency: 8\nprompt_tokens: {fixed: 1}\noutput_tokens: {fixed: 1}\nrequests: [[1, 1]]\n",
        // p99 below median
        "schema: workload-v1\nconcurrency: 8\nprompt_tokens: {lognormal: {median: 10, p99: 5}}\noutput_tokens: {fixed: 1}\n",
        // zero concurrency
        "schema: workload-v1\nconcurrency: 0\nprompt_tokens: {fixed: 1}\noutput_tokens: {fixed: 1}\n",
        // anchors
        "schema: workload-v1\nconcurrency: 8\nprompt_tokens: &a {fixed: 1}\noutput_tokens: *a\n",
        // wrong schema
        "schema: workload-v2\nconcurrency: 8\nprompt_tokens: {fixed: 1}\noutput_tokens: {fixed: 1}\n",
    ] {
        assert!(Workload::from_yaml_str(bad).is_err(), "accepted: {bad}");
    }
    let zero = "schema: workload-v1\nconcurrency: 4\nrequests: [[10, 0]]\n";
    assert!(Workload::from_yaml_str(zero).unwrap().contexts().is_err());
}

#[test]
fn prefix_caches_are_checked() {
    let base = "schema: workload-v1\nconcurrency: 8\nprompt_tokens: {fixed: 1000}\noutput_tokens: {fixed: 10}\n";
    for ok in [
        "prefix_cache: {hit_rate: 0.5}",
        "prefix_cache: {hit_rate: 0}",
        "prefix_cache: {source: x, block_tokens: 512, cache_s: [1, 2], hit: [[0.1, 0.2], [0.3, 0.2]]}",
        "prefix_cache: {block_tokens: 64, cache_s: [1], hit: [[0.1]], eviction: lfu, adjusted: 0.01}",
        "prefix_cache: {block_tokens: 256, cache_s: [1], hit: [[0.1]], eviction: arc, watermark: {trigger: 0.8, ratio: 0.2}}",
        "prefix_cache: {block_tokens: 512, cache_s: [1, 2], hit: [[0.2], [0.4]], sessions: true}",
        "prefix_cache: {block_tokens: 512, cache_s: [1, 2], hit: [[0.2], [0.4]], sessions: true, delay_s: [1, 2], hit_delayed: [[[0.1], [0.3]], [[0.1], [0.2]]]}",
    ] {
        let w = Workload::from_yaml_str(&format!("{base}{ok}\n"));
        assert!(w.is_ok(), "rejected: {ok}: {w:?}");
    }
    for bad in [
        // a share of 1: some token is always computed
        "prefix_cache: {hit_rate: 1}",
        // both forms
        "prefix_cache: {hit_rate: 0.5, block_tokens: 512, cache_s: [1], hit: [[0.1]]}",
        // a curve missing its sizes
        "prefix_cache: {block_tokens: 512, hit: [[0.1]]}",
        // sizes not increasing
        "prefix_cache: {block_tokens: 512, cache_s: [2, 1], hit: [[0.1], [0.2]]}",
        // the share falls as the cache grows
        "prefix_cache: {block_tokens: 512, cache_s: [1, 2], hit: [[0.3], [0.2]]}",
        // rows of different bins
        "prefix_cache: {block_tokens: 512, cache_s: [1, 2], hit: [[0.1, 0.1], [0.2]]}",
        // unknown field
        "prefix_cache: {hit_rate: 0.5, prompt_edges: [1000]}",
        // a policy nobody runs
        "prefix_cache: {block_tokens: 512, cache_s: [1], hit: [[0.1]], eviction: fifo}",
        // a measured curve's settings on a fixed share
        "prefix_cache: {hit_rate: 0.5, eviction: lru}",
        // a watermark outside (0, 1]
        "prefix_cache: {block_tokens: 512, cache_s: [1], hit: [[0.1]], watermark: {trigger: 0, ratio: 0.2}}",
        "prefix_cache: {block_tokens: 512, cache_s: [1], hit: [[0.1]], watermark: {trigger: 0.8, ratio: 1.5}}",
        // an adjustment that is not a share
        "prefix_cache: {block_tokens: 512, cache_s: [1], hit: [[0.1]], adjusted: -0.1}",
        // delays on a fixed share, or on a curve measured without sessions
        "prefix_cache: {hit_rate: 0.5, sessions: true}",
        "prefix_cache: {block_tokens: 512, cache_s: [1], hit: [[0.2]], delay_s: [1], hit_delayed: [[[0.1]]]}",
        // delays without their curves, or curves of the wrong shape
        "prefix_cache: {block_tokens: 512, cache_s: [1], hit: [[0.2]], sessions: true, delay_s: [1]}",
        "prefix_cache: {block_tokens: 512, cache_s: [1, 2], hit: [[0.2], [0.4]], sessions: true, delay_s: [1], hit_delayed: [[[0.1]]]}",
        // delays not increasing
        "prefix_cache: {block_tokens: 512, cache_s: [1], hit: [[0.2]], sessions: true, delay_s: [2, 1], hit_delayed: [[[0.1]], [[0.1]]]}",
        // waiting longer hits more
        "prefix_cache: {block_tokens: 512, cache_s: [1], hit: [[0.2]], sessions: true, delay_s: [1], hit_delayed: [[[0.3]]]}",
        // a delayed curve that falls as the cache grows
        "prefix_cache: {block_tokens: 512, cache_s: [1, 2], hit: [[0.2], [0.4]], sessions: true, delay_s: [1], hit_delayed: [[[0.2], [0.1]]]}",
    ] {
        assert!(
            Workload::from_yaml_str(&format!("{base}{bad}\n")).is_err(),
            "accepted: {bad}"
        );
    }
}

#[test]
fn price_files_are_strict() {
    use lamport_core::prices::Prices;
    let ok = "schema: prices-v1\ncurrency: relative\nper_device: {price: 10, source: {ref: assumed, confidence: assumed}}\nprices:\n  tier.sram.capacity_bytes: {price: 2, per: 1GB, source: {ref: assumed, confidence: assumed}}\n";
    let p = Prices::from_yaml_str(ok).unwrap();
    assert_eq!(p.prices["tier.sram.capacity_bytes"].per, "1GB");
    for bad in [
        // unknown field
        "schema: prices-v1\ncurrency: x\nprices: {}\nper_device: {price: 1, source: {ref: a, confidence: assumed}}\nextra: 1\n",
        // negative price
        "schema: prices-v1\ncurrency: x\nprices:\n  peak.bf16: {price: -1, per: '1e12', source: {ref: a, confidence: assumed}}\n",
        // nothing priced
        "schema: prices-v1\ncurrency: x\nprices: {}\n",
        // empty currency
        "schema: prices-v1\ncurrency: ' '\nper_device: {price: 1, source: {ref: a, confidence: assumed}}\nprices: {}\n",
        // missing source
        "schema: prices-v1\ncurrency: x\nprices:\n  peak.bf16: {price: 1, per: '1e12'}\n",
        // wrong schema
        "schema: prices-v2\ncurrency: x\nper_device: {price: 1, source: {ref: a, confidence: assumed}}\nprices: {}\n",
    ] {
        assert!(Prices::from_yaml_str(bad).is_err(), "accepted: {bad}");
    }
}

#[test]
fn kv_reserve_moments_are_exact() {
    // Fixed lengths: C = P + U·O with U uniform, so mean P + O/2, variance O²/12, no skew,
    // and the fourth central moment of a uniform, O⁴/80.
    let r = w(Lengths::Fixed(4000), Lengths::Fixed(1200), 8)
        .kv_reserve(0.99)
        .unwrap();
    let [m, c2, c3, c4] = r.moments.unwrap();
    assert!((m - 4600.0).abs() < 1e-6);
    assert!((c2 - 1200.0_f64.powi(2) / 12.0).abs() < 1e-3);
    assert!(c3.abs() < 1e-3 * 1200.0_f64.powi(3));
    assert!((c4 - 1200.0_f64.powi(4) / 80.0).abs() < 1e-6 * 1200.0_f64.powi(4));
    assert!((r.z - 2.326_347_874).abs() < 1e-8);
    assert_eq!(r.contexts.len(), lamport_core::workload::RESERVE_GRID);
    // Observed pairs give the same moments as the equivalent fixed distributions.
    let mut pairs = w(Lengths::Fixed(1), Lengths::Fixed(1), 8);
    pairs.prompt_tokens = None;
    pairs.output_tokens = None;
    pairs.requests = Some(vec![[4000, 1200]; 3]);
    let [m2, v2, _, _] = pairs.kv_reserve(0.99).unwrap().moments.unwrap();
    assert!((m2 - m).abs() < 1e-6 && (v2 - c2).abs() < 1e-3);
    for bad in [0.5, 1.0, 0.2, f64::NAN] {
        assert!(
            w(Lengths::Fixed(1), Lengths::Fixed(1), 1)
                .kv_reserve(bad)
                .is_err()
        );
    }
}

#[test]
fn kv_sum_quantile_bounds() {
    use lamport_core::cost::KvReserve;
    // A point mass: every quantile of the sum is n times it.
    let point = KvReserve {
        contexts: vec![100.0; 16],
        z: 2.33,
        moments: None,
    };
    assert!((point.sum_quantile(8.0, |c| c) - 800.0).abs() < 1e-9);
    // Two values: the quantile lies between the mean and n·max, and grows with z.
    let two = |z| KvReserve {
        contexts: [vec![10.0; 8], vec![1000.0; 8]].concat(),
        z,
        moments: None,
    };
    let (lo, hi) = (
        two(1.28).sum_quantile(4.0, |c| c),
        two(3.09).sum_quantile(4.0, |c| c),
    );
    assert!(4.0 * 505.0 < lo && lo < hi && hi <= 4000.0 + 1e-9);
    // A window caps what a layer stores.
    assert!(two(3.09).sum_quantile(4.0, |c| c.min(64.0)) <= 256.0 + 1e-9);
    assert!(point.context_sum_quantile(0.0).abs() < 1e-12);
}
