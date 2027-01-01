//! Exact uneven pipeline stages: the lazy partition search equals brute force over every
//! contiguous partition, jointly with placement, and the partition-free bound holds for all.

use std::path::{Path, PathBuf};

use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::{SplitSpace, Stages, group_state};
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::machine::{Machine, NumFormat};
use lamport_core::model::ModelSpec;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn compositions(l: u32, pp: u32) -> Vec<Vec<u32>> {
    if pp == 1 {
        return vec![vec![l]];
    }
    (1..=l - (pp - 1))
        .flat_map(|first| {
            compositions(l - first, pp - 1)
                .into_iter()
                .map(move |mut rest| {
                    rest.insert(0, first);
                    rest
                })
        })
        .collect()
}

fn brute(cm: &CostModel, split: &Plan, state: &State, mode: Mode) -> Option<(f64, Vec<u32>)> {
    let l = u32::try_from(cm.model.layers.len()).unwrap();
    let st = group_state(state, split);
    let mut best: Option<(f64, Vec<u32>)> = None;
    for sizes in compositions(l, split.pp) {
        let plan = Plan {
            stage_layers: Some(sizes.clone()),
            ..split.clone()
        };
        if let Ok(Some(r)) = cm.place(&plan, &st, mode)
            && r.step.feasible
            && best.as_ref().is_none_or(|(b, _)| r.step.tpot < *b)
        {
            best = Some((r.step.tpot, sizes));
        }
    }
    best
}

#[test]
fn exact_stages_equal_brute_force() {
    // Llama-3.1-8B on two Corsair cards: SRAM is scarce, so stage capacity decides placement
    // and the even split is not always best. One and two groups in flight.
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
    let mut beat_even = false;
    for (tp, pp, groups) in [(8, 2, 1), (4, 3, 1), (8, 2, 2), (4, 3, 2)] {
        let split = Plan {
            tp,
            pp,
            groups_in_flight: groups,
            weight_format: NumFormat::Mxint4,
            kv_format: NumFormat::Fp8,
            ..Plan::default()
        };
        let want = brute(&cm, &split, &state, Mode::Hal);
        let got = cm.exact_stages(&split, &state, Mode::Hal, None).unwrap();
        match (want, got) {
            (None, None) => {}
            (Some((t, sizes)), Some(r)) => {
                assert!(
                    (r.step.tpot - t).abs() <= 1e-6 * t,
                    "tp{tp} pp{pp} G{groups}: exact {} vs brute {t} ({sizes:?})",
                    r.step.tpot
                );
                let bound = cm.partition_free_bound(&split, &state).unwrap();
                assert!(
                    bound <= t * (1.0 + 1e-9),
                    "bound {bound} above the optimum {t}"
                );
                let even = cm
                    .place(&split, &group_state(&state, &split), Mode::Hal)
                    .unwrap()
                    .filter(|e| e.step.feasible)
                    .map_or(f64::INFINITY, |e| e.step.tpot);
                assert!(r.step.tpot <= even * (1.0 + 1e-9));
                beat_even |= r.step.tpot < even * (1.0 - 1e-6);
            }
            (w, g) => panic!(
                "tp{tp} pp{pp} G{groups}: brute {:?}, exact {:?}",
                w.map(|x| x.0),
                g.map(|r| r.step.tpot)
            ),
        }
    }
    assert!(beat_even, "some case should prefer an uneven split");
}

#[test]
fn exact_stages_equal_brute_force_in_engine_mode() {
    // Engine mode charges every stage the engine step overhead c0 (decision 0013): the slowest
    // stage costs `G·(slowest + c0)` and the loop `(pp − 1)·c0` more, so the partition search
    // must minimise that cycle (#493). Before the fix, Llama-3.1-8B on two Corsair cards at
    // tp8 pp2 G2 with c0 = 1 ms chose 16/16 at 6.25 ms/token; 17/15 is 5.66 ms.
    let spec =
        ModelSpec::from_hf_config_path(root().join("models/llama-3.1-8b/config.json")).unwrap();
    let inv = Inventory::from_spec(&spec);
    let m = Machine::load(root().join("machines/corsair-2card-bridged.yaml"))
        .unwrap()
        .machine;
    let state = State {
        contexts: vec![4096.0; 8],
        ..State::default()
    };
    for c0 in [1e-3, 4e-3] {
        let cm = CostModel::new(
            &inv,
            &m,
            Calib {
                c0_s: c0,
                ..Calib::default()
            },
        );
        for groups in [2, 4] {
            let split = Plan {
                tp: 8,
                pp: 2,
                groups_in_flight: groups,
                weight_format: NumFormat::Mxint4,
                kv_format: NumFormat::Fp8,
                ..Plan::default()
            };
            let (t, sizes) = brute(&cm, &split, &state, Mode::Engine).expect("feasible");
            let r = cm
                .exact_stages(&split, &state, Mode::Engine, None)
                .unwrap()
                .expect("exact_stages finds a plan");
            assert!(
                (r.step.tpot - t).abs() <= 1e-6 * t,
                "c0 {c0} G{groups}: exact {} {:?} vs brute {t} {sizes:?}",
                r.step.tpot,
                r.plan.stage_layers
            );
        }
    }
}

#[test]
fn uneven_search_is_never_worse_than_even() {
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
        weight_format: NumFormat::Mxint4,
        kv_format: NumFormat::Fp8,
        ..Plan::default()
    };
    let space = |exact| SplitSpace {
        groups: vec![1, 2],
        stages: if exact { Stages::Exact } else { Stages::Even },
        ..SplitSpace::new(16)
    };
    let even = cm
        .search(&base, &state, &space(false), Mode::Hal, true)
        .unwrap()
        .best
        .unwrap();
    let uneven = cm
        .search(&base, &state, &space(true), Mode::Hal, true)
        .unwrap()
        .best
        .unwrap();
    assert!(uneven.step.tpot <= even.step.tpot * (1.0 + 1e-9));
}
