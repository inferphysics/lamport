//! Tie reporting (cost-model.md §12): every plan within the band, best unchanged.

use std::path::{Path, PathBuf};

use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::{DEFAULT_TIE_BAND, SplitSpace, Stages};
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
        stages: Stages::Rebalanced,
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

#[test]
fn ttft_limited_search_equals_enumeration() {
    use lamport_core::analysis::unloaded_ttft;
    use lamport_core::cost::search::TtftLimit;

    let spec =
        ModelSpec::from_hf_config_path(root().join("models/llama-3.1-70b/config.json")).unwrap();
    let inv = Inventory::from_spec(&spec);
    let m = Machine::load(root().join("machines/corsair-2card-bridged.yaml"))
        .unwrap()
        .machine;
    let cm = CostModel::new(&inv, &m, Calib::default());
    let state = State {
        contexts: vec![4096.0; 16],
        ..State::default()
    };
    let space = SplitSpace {
        groups: vec![1, 2],
        ..SplitSpace::new(16)
    };
    // Corsair: the lowest-TPOT plan (TP over all 16 chiplets) is not the lowest-TTFT one.
    let base: Plan =
        serde_json::from_str(r#"{"weight_format":"mxint4","kv_format":"fp8"}"#).unwrap();
    let prompt = 8192;
    // Every feasible placed plan, unpruned, with its unloaded TTFT.
    let all = cm
        .search_within(&base, &state, &space, Mode::Hal, false, 1e12, None)
        .unwrap();
    let mut plans: Vec<(f64, f64)> = std::iter::once(all.best.unwrap())
        .chain(all.ties)
        .map(|p| {
            let t = unloaded_ttft(&cm, &p.plan, prompt, 0.0, true).unwrap();
            (t, p.step.tpot)
        })
        .collect();
    plans.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert!(plans.len() >= 3);
    let fastest_ttft = plans[0].0;
    let best_tpot = plans.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let mut traded = false;
    for &(limit, _) in &plans {
        let want = plans
            .iter()
            .filter(|(t, _)| *t <= limit)
            .map(|(_, tpot)| *tpot)
            .fold(f64::INFINITY, f64::min);
        let ttft = TtftLimit {
            prompt_tokens: prompt,
            images: 0.0,
            target_s: limit,
        };
        let got = cm
            .search_within(&base, &state, &space, Mode::Hal, true, 0.0, Some(ttft))
            .unwrap()
            .best
            .unwrap();
        assert!(
            (got.step.tpot - want).abs() <= 1e-12 * want,
            "limit {limit}"
        );
        traded |= got.step.tpot > best_tpot * (1.0 + 1e-9);
        assert!(unloaded_ttft(&cm, &got.plan, prompt, 0.0, true).unwrap() <= limit);
    }
    assert!(traded, "some limit must exclude the lowest-TPOT plan");
    let none = TtftLimit {
        prompt_tokens: prompt,
        images: 0.0,
        target_s: fastest_ttft * 0.5,
    };
    let r = cm
        .search_within(&base, &state, &space, Mode::Hal, true, 0.0, Some(none))
        .unwrap();
    assert!(r.best.is_none());
}

struct SearchCase {
    model: &'static str,
    machine: &'static str,
    base: Plan,
    devices: u32,
    batch: usize,
    groups: &'static [u32],
}

fn check_search_case(case: &SearchCase) {
    use lamport_core::cost::search::{candidates, group_state};

    let spec =
        ModelSpec::from_hf_config_path(root().join("models").join(case.model).join("config.json"))
            .unwrap();
    let inv = Inventory::from_spec(&spec);
    let m = Machine::load(
        root()
            .join("machines")
            .join(format!("{}.yaml", case.machine)),
    )
    .unwrap()
    .machine;
    let cm = CostModel::new(&inv, &m, Calib::default());
    let state = State {
        contexts: vec![4096.0; case.batch],
        ..State::default()
    };
    let space = SplitSpace {
        groups: case.groups.to_vec(),
        ..SplitSpace::new(case.devices)
    };
    for mode in [Mode::Hal, Mode::Engine] {
        let pruned = cm
            .search_with_ties(&case.base, &state, &space, mode, true, DEFAULT_TIE_BAND)
            .unwrap();
        let full = cm
            .search_with_ties(&case.base, &state, &space, mode, false, DEFAULT_TIE_BAND)
            .unwrap();
        assert_eq!(pruned.candidates, full.candidates);
        assert!(pruned.placed <= full.placed);
        match (&pruned.best, &full.best) {
            (None, None) => {}
            (Some(p), Some(f)) => {
                assert!(
                    (p.step.tpot - f.step.tpot).abs() <= 1e-6 * f.step.tpot,
                    "{}/{}/{mode:?}: pruned {} vs full {}",
                    case.model,
                    case.machine,
                    p.step.tpot,
                    f.step.tpot
                );
                assert_eq!(
                    pruned.ties.len(),
                    full.ties.len(),
                    "{}/{}/{mode:?}: tie count mismatch",
                    case.model,
                    case.machine
                );
            }
            (p, f) => panic!(
                "{}/{}/{mode:?}: pruned={:?} vs full={:?}",
                case.model,
                case.machine,
                p.as_ref().map(|x| x.step.tpot),
                f.as_ref().map(|x| x.step.tpot)
            ),
        }
        // Bounds stay valid lower bounds on every feasible candidate.
        for cand in candidates(&inv, &case.base, &space, case.batch) {
            if let Ok(Some(r)) = cm.place(&cand, &group_state(&state, &cand), mode)
                && r.step.feasible
            {
                let sb = cm.split_bound(&cand, &state).unwrap();
                assert!(
                    sb <= r.step.tpot * (1.0 + 1e-9),
                    "{}/{}/{mode:?}: split_bound {sb} > {}",
                    case.model,
                    case.machine,
                    r.step.tpot
                );
                let lp = cm.lp_bound(&cand, &state, mode).unwrap().unwrap();
                assert!(
                    lp <= r.step.tpot * (1.0 + 1e-6),
                    "{}/{}/{mode:?}: lp_bound {lp} > {}",
                    case.model,
                    case.machine,
                    r.step.tpot
                );
            }
        }
    }
}

#[test]
fn pruned_search_matches_full_enumeration_across_architectures_and_modes() {
    use lamport_core::machine::NumFormat;

    let cases = [
        SearchCase {
            model: "llama-3.1-70b",
            machine: "h100x8-nvlink",
            base: Plan::default(),
            devices: 8,
            batch: 16,
            groups: &[1, 2],
        },
        SearchCase {
            model: "qwen3-30b-a3b",
            machine: "h100x8-nvlink",
            base: Plan::default(),
            devices: 8,
            batch: 32,
            groups: &[1, 2],
        },
        SearchCase {
            model: "llama-3.1-70b",
            machine: "sn40l-16",
            base: Plan::default(),
            devices: 16,
            batch: 16,
            groups: &[1, 2, 4],
        },
        SearchCase {
            model: "llama-3.1-70b",
            machine: "corsair-2card-bridged",
            base: Plan {
                weight_format: NumFormat::Mxint4,
                compute_format: Some(NumFormat::Mxint4),
                kv_format: NumFormat::Fp8,
                ..Plan::default()
            },
            devices: 16,
            batch: 8,
            groups: &[1, 2, 4],
        },
    ];

    for case in &cases {
        check_search_case(case);
    }
}

#[test]
fn tied_embeddings_pp1_stay_feasible() {
    use lamport_core::machine::NumFormat;

    let cases = [
        (
            "gemma-2-27b",
            "corsair-1card",
            Plan {
                tp: 8,
                weight_format: NumFormat::Mxint8,
                ..Plan::default()
            },
            1,
            1024.0,
        ),
        (
            "gemma-2-27b",
            "h100-host",
            Plan {
                tp: 1,
                ..Plan::default()
            },
            32,
            4096.0,
        ),
        (
            "gemma-3-27b",
            "h100-host",
            Plan {
                tp: 1,
                ..Plan::default()
            },
            32,
            4096.0,
        ),
    ];

    for (model, machine, plan, batch, ctx) in cases {
        let spec =
            ModelSpec::from_hf_config_path(root().join("models").join(model).join("config.json"))
                .unwrap();
        let inv = Inventory::from_spec(&spec);
        let m = Machine::load(root().join("machines").join(format!("{machine}.yaml")))
            .unwrap()
            .machine;
        let cm = CostModel::new(&inv, &m, Calib::default());
        let state = State {
            contexts: vec![ctx; batch],
            ..State::default()
        };
        for mode in [Mode::Hal, Mode::Engine] {
            let placed = cm
                .place(&plan, &state, mode)
                .unwrap()
                .expect("tied-embedding pp=1 plan fits");
            assert!(
                placed.step.feasible,
                "{model}/{machine}/{mode:?}: tied-embedding pp=1 placement overflowed capacity"
            );
            let lp = cm.lp_bound(&plan, &state, mode).unwrap().unwrap();
            assert!(
                lp <= placed.step.tpot * (1.0 + 1e-6),
                "{model}/{machine}/{mode:?}: lp_bound {lp} > tpot {}",
                placed.step.tpot
            );
        }
    }
}
