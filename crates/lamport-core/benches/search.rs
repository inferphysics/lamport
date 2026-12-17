//! Plan search at scale (requirement N2): < 10 s for dense <= 405B on <= 64 devices, < 60 s for
//! a 1T MoE on 1,000+ devices, on a laptop CPU. Tracked in CI.
//!
//! The large machines add one synthetic topology level (a cluster of nodes at 50 GB/s per device,
//! 5 us per hop) to a sourced machine file. That level is a benchmark assumption, not a machine
//! description; only the search time is measured here.

use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::{DEFAULT_TIE_BAND, SplitSpace, Stages};
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::machine::{Machine, NumFormat, TopologyLevel};
use lamport_core::model::ModelSpec;
use lamport_core::units::{BytesPerS, Nanos};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn inventory(model: &str) -> Inventory {
    let spec =
        ModelSpec::from_hf_config_path(root().join("models").join(model).join("config.json"))
            .expect("model");
    Inventory::from_spec(&spec)
}

fn scaled(machine: &str, nodes: u32) -> Machine {
    let mut m = Machine::load(root().join("machines").join(format!("{machine}.yaml")))
        .expect("machine")
        .machine;
    m.topology.push(TopologyLevel {
        level: "cluster".to_owned(),
        devices: nodes,
        bytes_per_s: BytesPerS(50e9),
        hop_ns: Nanos(5000.0),
        shared: false,
        link_bytes_per_s: None,
        link_per_unit: false,
        source: None,
    });
    m.device_count *= nodes;
    m
}

fn case(c: &mut Criterion, name: &str, model: &str, m: &Machine, weights: NumFormat, batch: usize) {
    let inv = inventory(model);
    let cm = CostModel::new(&inv, m, Calib::default());
    let base = Plan {
        weight_format: weights,
        kv_format: NumFormat::Bf16,
        ..Plan::default()
    };
    let state = State {
        contexts: vec![4096.0; batch],
        ..State::default()
    };
    let space = SplitSpace {
        groups: vec![1, 2, 4],
        stages: Stages::Rebalanced,
        ..SplitSpace::new(m.device_count)
    };
    c.bench_function(name, |b| {
        b.iter(|| {
            cm.search_with_ties(
                black_box(&base),
                &state,
                &space,
                Mode::Hal,
                true,
                DEFAULT_TIE_BAND,
            )
            .expect("search")
        });
    });
}

fn bench(c: &mut Criterion) {
    case(
        c,
        "search/dense-405b-h100x64",
        "llama-3.1-405b",
        &scaled("h100x8-nvlink", 8),
        NumFormat::Bf16,
        64,
    );
    case(
        c,
        "search/dense-405b-sn40l-64",
        "llama-3.1-405b",
        &scaled("sn40l-16", 4),
        NumFormat::Bf16,
        64,
    );
    case(
        c,
        "search/moe-1t-h100x1024",
        "kimi-k2",
        &scaled("h100x8-nvlink", 128),
        NumFormat::Fp8,
        256,
    );
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(10).measurement_time(Duration::from_secs(20));
    targets = bench
}
criterion_main!(benches);
