//! Tie reporting (cost-model.md §12): every plan within the band, best unchanged.

use std::path::{Path, PathBuf};

use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::{DEFAULT_TIE_BAND, SplitSpace};
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::machine::Machine;
use lamport_core::model::ModelSpec;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn ties_are_within_band_and_do_not_change_the_best() {
    let spec =
        ModelSpec::from_hf_config_path(root().join("models/llama-3.1-70b/config.json")).unwrap();
    let inv = Inventory::from_spec(&spec);
    let m = Machine::load(root().join("machines/h100x8-nvlink.yaml"))
        .unwrap()
        .machine;
    let cm = CostModel::new(&inv, &m, Calib::default());
    let state = State {
        contexts: vec![4096.0; 8],
        ..State::default()
    };
    let space = SplitSpace {
        groups: vec![1, 2],
        ..SplitSpace::new(8)
    };
    let plain = cm
        .search(&Plan::default(), &state, &space, Mode::Hal, true)
        .unwrap();
    let tied = cm
        .search_with_ties(
            &Plan::default(),
            &state,
            &space,
            Mode::Hal,
            true,
            DEFAULT_TIE_BAND,
        )
        .unwrap();
    let best = plain.best.unwrap().step.tpot;
    assert!((tied.best.unwrap().step.tpot - best).abs() <= 1e-12 * best);
    assert!(
        tied.placed >= plain.placed,
        "a wider pruning threshold places at least as many"
    );
    for t in &tied.ties {
        assert!(t.step.tpot >= best && t.step.tpot <= best * (1.0 + DEFAULT_TIE_BAND));
    }
    assert!(plain.ties.is_empty());
}

/// Every contiguous partition of `t` into `pp` non-empty stages (tail on the last).
fn brute(t: &[f64], tail: f64, pp: usize) -> f64 {
    fn go(t: &[f64], tail: f64, pp: usize, start: usize) -> f64 {
        if pp == 1 {
            return t[start..].iter().sum::<f64>() + tail;
        }
        let mut best = f64::INFINITY;
        for end in start + 1..=t.len() - (pp - 1) {
            let here: f64 = t[start..end].iter().sum();
            best = best.min(here.max(go(t, tail, pp - 1, end)));
        }
        best
    }
    go(t, tail, pp, 0)
}

#[test]
fn balance_stages_is_the_exact_min_max_partition() {
    use lamport_core::cost::search::balance_stages;
    let mut x: u64 = 12345;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        #[allow(clippy::cast_precision_loss)]
        let v = (x % 1000) as f64 / 100.0 + 0.01;
        v
    };
    for case in 0..200 {
        let l = 2 + case % 11;
        let pp = 1 + case % l.min(5);
        let t: Vec<f64> = (0..l).map(|_| next()).collect();
        let tail = if case % 3 == 0 { 0.0 } else { next() * 3.0 };
        let sizes = balance_stages(&t, tail, pp);
        assert_eq!(sizes.len(), pp);
        assert_eq!(sizes.iter().sum::<u32>() as usize, l);
        assert!(sizes.iter().all(|&n| n >= 1));
        let mut i = 0;
        let mut worst: f64 = 0.0;
        for (s, &n) in sizes.iter().enumerate() {
            let mut stage: f64 = t[i..i + n as usize].iter().sum();
            if s + 1 == pp {
                stage += tail;
            }
            worst = worst.max(stage);
            i += n as usize;
        }
        let opt = brute(&t, tail, pp);
        assert!(
            (worst - opt).abs() <= 1e-9 * opt,
            "case {case}: {worst} vs {opt}"
        );
    }
}

#[test]
fn uneven_stages_never_lose_and_offload_the_head_stage() {
    let spec =
        ModelSpec::from_hf_config_path(root().join("models/llama-3.1-8b/config.json")).unwrap();
    let inv = Inventory::from_spec(&spec);
    let m = Machine::load(root().join("machines/corsair-2card-bridged.yaml"))
        .unwrap()
        .machine;
    let cm = CostModel::new(&inv, &m, Calib::default());
    let state = State {
        contexts: vec![4096.0; 8],
        ..State::default()
    };
    let base = Plan {
        weight_format: lamport_core::machine::NumFormat::Mxint4,
        kv_format: lamport_core::machine::NumFormat::Fp8,
        ..Plan::default()
    };
    let even = SplitSpace {
        groups: vec![1, 2, 4],
        max_pp: Some(16),
        ..SplitSpace::new(16)
    };
    let uneven = SplitSpace {
        uneven_pp: true,
        ..even.clone()
    };
    let a = cm.search(&base, &state, &even, Mode::Hal, false).unwrap();
    let b = cm.search(&base, &state, &uneven, Mode::Hal, false).unwrap();
    let (a, b) = (a.best.unwrap(), b.best.unwrap());
    assert!(b.step.tpot <= a.step.tpot * (1.0 + 1e-12));
    if let Some(s) = &b.plan.stage_layers {
        assert_eq!(s.iter().sum::<u32>(), 32);
        assert_eq!(s.len(), b.plan.pp as usize);
    }
}
