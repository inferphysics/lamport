//! Hot path: one cost-model step (engineering-principles.md §3). Tracked in CI.
//!
//! Cases: a dense 80-layer model on Corsair (one distinct layer, cache hit), DeepSeek-V3 with
//! skewed experts and EP on SN40L (expected-maximum integrals per MoE layer), and a per-layer
//! placement (every layer costed).

use std::collections::BTreeMap;
use std::hint::black_box;
use std::path::{Path, PathBuf};

use criterion::{Criterion, criterion_group, criterion_main};
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::machine::{Machine, NumFormat};
use lamport_core::model::ModelSpec;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load(model: &str, machine: &str) -> (Inventory, Machine) {
    let spec =
        ModelSpec::from_hf_config_path(root().join("models").join(model).join("config.json"))
            .expect("model");
    let m =
        Machine::load(root().join("machines").join(format!("{machine}.yaml"))).expect("machine");
    (Inventory::from_spec(&spec), m.machine)
}

fn fr(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
    pairs.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect()
}

fn bench(c: &mut Criterion) {
    let (inv, m) = load("llama-3.1-70b", "corsair-2card-bridged");
    let cm = CostModel::new(&inv, &m, Calib::default());
    let plan = Plan {
        tp: 8,
        pp: 2,
        weight_format: NumFormat::Mxint8,
        compute_format: Some(NumFormat::Mxint8),
        kv_format: NumFormat::Fp8,
        default_placement: Some(fr(&[("sram", 0.1), ("lpddr", 0.9)])),
        ..Plan::default()
    };
    let state = State {
        contexts: vec![32768.0; 32],
        ..State::default()
    };
    c.bench_function("step/dense-70b-corsair", |b| {
        b.iter(|| {
            cm.step(black_box(&plan), black_box(&state), false)
                .expect("step")
        });
    });

    let mut per_layer = plan.clone();
    for i in 0..80u32 {
        let f = if i % 2 == 0 {
            fr(&[("sram", 0.2), ("lpddr", 0.8)])
        } else {
            fr(&[("lpddr", 1.0)])
        };
        per_layer
            .layer_placement
            .insert(i.to_string(), [("mlp".to_owned(), f)].into_iter().collect());
    }
    c.bench_function("step/dense-70b-per-layer", |b| {
        b.iter(|| {
            cm.step(black_box(&per_layer), black_box(&state), false)
                .expect("step")
        });
    });

    let (inv, m) = load("deepseek-v3", "sn40l-16");
    let cm = CostModel::new(&inv, &m, Calib::default());
    let plan = Plan {
        tp: 4,
        dp: 4,
        expert_parallel: true,
        default_placement: Some(fr(&[("hbm", 0.6), ("ddr", 0.4)])),
        ..Plan::default()
    };
    #[allow(clippy::cast_precision_loss)]
    let w: Vec<f64> = (1..=256).map(|i| 1.0 / f64::from(i).powf(0.8)).collect();
    let ws: f64 = w.iter().sum();
    let state = State {
        contexts: vec![8192.0; 64],
        expert_popularity: Some(w.iter().map(|x| 8.0 * x / ws).collect()),
        ..State::default()
    };
    c.bench_function("step/deepseek-v3-ep-sn40l", |b| {
        b.iter(|| {
            cm.step(black_box(&plan), black_box(&state), false)
                .expect("step")
        });
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
