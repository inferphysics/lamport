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
