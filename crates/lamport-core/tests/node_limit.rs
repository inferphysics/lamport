//! Searches whose placement MILPs reach the node limit still answer (#416). Before, they failed
//! the whole search with `ReachedSolutionLimit`. Inputs from #392's verification (Memnant).

use std::path::Path;

use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::{DEFAULT_TIE_BAND, SplitSpace, Stages, TtftLimit};
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::machine::{Machine, NumFormat};
use lamport_core::model::ModelSpec;

fn search(name: &str, board: &str, weights: NumFormat, ttft: Option<TtftLimit>) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let spec = ModelSpec::from_hf_config_path(root.join(format!("models/{name}/config.json")))
        .expect("model");
    let inventory = Inventory::from_spec(&spec);
    let machine = Machine::load(root.join(format!("machines/{board}.yaml")))
        .expect("machine")
        .machine;
    let cm = CostModel::new(&inventory, &machine, Calib::default());
    let base = Plan {
        weight_format: weights,
        kv_format: NumFormat::Bf16,
        ..Plan::default()
    };
    let state = State {
        contexts: vec![4096.0; 8],
        ..State::default()
    };
    let space = SplitSpace {
        groups: vec![1, 2, 4],
        stages: Stages::Rebalanced,
        ..SplitSpace::new(machine.device_count)
    };
    let r = cm
        .search_within(
            &base,
            &state,
            &space,
            Mode::Engine,
            true,
            DEFAULT_TIE_BAND,
            ttft,
        )
        .unwrap_or_else(|e| panic!("{name} on {board}: {e}"));
    let best = r
        .best
        .unwrap_or_else(|| panic!("{name} on {board}: no plan"));
    assert!(best.step.tpot.is_finite() && best.step.tpot > 0.0);
    assert!(
        (0.0..0.01).contains(&best.mip_gap),
        "{name}: gap {}",
        best.mip_gap
    );
}

#[test]
#[ignore = "about 5 minutes: run with --ignored"]
fn gemma_on_corsair_answers_at_the_node_limit() {
    let ttft = TtftLimit {
        prompt_tokens: 128,
        target_s: 0.005,
        images: 0.0,
    };
    search("gemma-3-4b", "corsair-4card", NumFormat::Mxint4, Some(ttft));
    search("gemma-3-4b", "corsair-4card", NumFormat::Mxint4, None);
}

#[test]
fn gpt_oss_on_fractile_like_answers_at_the_node_limit() {
    let ttft = TtftLimit {
        prompt_tokens: 512,
        target_s: 0.050,
        images: 0.0,
    };
    search("gpt-oss-120b", "fractile-like", NumFormat::Bf16, Some(ttft));
}
