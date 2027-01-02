//! Plan IR and vendor-neutral export: structure, consistency with the cost model, and schema
//! files that match the types.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::machine::{Machine, NumFormat};
use lamport_core::model::ModelSpec;
use lamport_core::plan::{PlanExport, PlanIr, Provenance, Realisation, Workload};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fr(p: &[(&str, f64)]) -> BTreeMap<String, f64> {
    p.iter().map(|(k, v)| ((*k).to_owned(), *v)).collect()
}

fn setup() -> (Inventory, Machine, String) {
    let spec =
        ModelSpec::from_hf_config_path(root().join("models/llama-3.1-70b/config.json")).unwrap();
    let loaded = Machine::load(root().join("machines/corsair-4card.yaml")).unwrap();
    (Inventory::from_spec(&spec), loaded.machine, loaded.sha256)
}

fn provenance(sha: String) -> Provenance {
    Provenance {
        lamport_version: lamport_core::VERSION.into(),
        machine: "corsair-4card".into(),
        machine_sha256: sha,
        model: "llama-3.1-70b".into(),
        config_sha256: "test".into(),
        calibration: "uncalibrated".into(),
        engine: None,
        workload: Workload {
            concurrency: 8,
            mean_context: 4096.0,
            tpot_target_s: Some(0.05),
            file_sha256: None,
        },
        split_space: None,
        bound: None,
    }
}

#[test]
fn ir_compresses_groups_and_export_matches_capacity() {
    let (inv, m, sha) = setup();
    let cm = CostModel::new(&inv, &m, Calib::default());
    let mut plan = Plan {
        tp: 8,
        pp: 4,
        weight_format: NumFormat::Mxint4,
        compute_format: Some(NumFormat::Mxint4),
        kv_format: NumFormat::Fp8,
        default_placement: Some(fr(&[("sram", 1.0)])),
        ..Plan::default()
    };
    plan.placement.insert("kv".into(), fr(&[("lpddr", 1.0)]));
    plan.placement
        .insert("embedding".into(), fr(&[("lpddr", 1.0)]));
    for i in 0..10u32 {
        plan.layer_placement.insert(
            i.to_string(),
            [("mlp".to_owned(), fr(&[("lpddr", 1.0)]))]
                .into_iter()
                .collect(),
        );
    }
    let state = State {
        contexts: vec![4096.0; 8],
        ..State::default()
    };
    let step = cm.step(&plan, &state, true).unwrap();
    let ir = PlanIr::build(&cm, &plan, &step, provenance(sha)).unwrap();

    assert_eq!(ir.split.stages.len(), 4);
    assert_eq!(ir.split.stages[3].devices.start, 24);
    assert_eq!(
        ir.placement.len(),
        2,
        "layers 0-9 and 10-79 form two groups"
    );
    assert_eq!(
        (ir.placement[0].layers.start, ir.placement[0].layers.end),
        (0, 10)
    );
    assert_eq!(ir.realisable["hal_l1"], Realisation::Exact);
    assert!((ir.prediction.tpot_s - step.tpot).abs() < 1e-15);

    let export = PlanExport::from_ir(&cm, &ir, &plan, &state).unwrap();
    // Per-stage totals from the export reproduce the cost model's fullest stage (without heads).
    let mut per_stage = vec![BTreeMap::<String, f64>::new(); 4];
    for g in &export.groups {
        for s in &ir.split.stages {
            let lo = g.layers.start.max(s.layers.start);
            let hi = g.layers.end.min(s.layers.end);
            if lo >= hi {
                continue;
            }
            let idx = ir.split.stages.iter().position(|x| x == s).unwrap();
            for (t, b) in g
                .per_layer
                .weights_bytes
                .iter()
                .chain(&g.per_layer.kv_bytes)
            {
                *per_stage[idx].entry(t.clone()).or_default() += b * f64::from(hi - lo);
            }
        }
    }
    let emb = 128_256.0 * 8192.0 * NumFormat::Mxint4.bits() / 8.0 / 8.0;
    let lpddr_s0 = per_stage[0]["lpddr"] + emb; // embedding on stage 0
    let sram_s3 = per_stage[3]["sram"] + emb; // LM head on stage 3 (default placement: sram)
    let worst_sram = per_stage
        .iter()
        .map(|s| s["sram"])
        .fold(0.0, f64::max)
        .max(sram_s3);
    assert!((worst_sram - step.capacity_used["sram"]).abs() / worst_sram < 1e-12);
    assert!(lpddr_s0 <= step.capacity_used["lpddr"] * (1.0 + 1e-12));
    assert!(export.kv.iter().any(|k| k.tier == "lpddr"));
}

#[test]
fn schemas_are_up_to_date() {
    let to_json = |root: schemars::Schema| serde_json::to_value(root).unwrap();
    let settings = schemars::generate::SchemaSettings::draft2020_12();
    for (file, schema) in [
        ("schemas/plan-v1.json", PlanIr::json_schema()),
        ("schemas/plan-export-v1.json", PlanExport::json_schema()),
        (
            "schemas/deployment-v2.json",
            lamport_core::deployment::Deployment::json_schema(),
        ),
        (
            "schemas/workload-v1.json",
            lamport_core::workload::Workload::json_schema(),
        ),
        (
            "schemas/prices-v1.json",
            lamport_core::prices::Prices::json_schema(),
        ),
        (
            "schemas/serving-v1.json",
            lamport_core::serving::Serving::json_schema(),
        ),
        (
            "schemas/engine-launch-v1.json",
            lamport_core::engine::EngineLaunch::json_schema(),
        ),
        (
            "schemas/calib-measurements-v1.json",
            to_json(
                settings
                    .clone()
                    .into_generator()
                    .into_root_schema_for::<lamport_core::calibrate::Measurements>(),
            ),
        ),
        (
            "schemas/calib-v1.json",
            to_json(
                settings
                    .clone()
                    .into_generator()
                    .into_root_schema_for::<lamport_core::calibrate::Calibration>(),
            ),
        ),
    ] {
        let path = root().join(file);
        let generated = serde_json::to_string_pretty(&schema).unwrap() + "\n";
        if std::env::var_os("UPDATE_SCHEMAS").is_some() {
            std::fs::write(&path, &generated).unwrap();
        }
        let on_disk = std::fs::read_to_string(&path)
            .unwrap_or_default()
            .replace("\r\n", "\n");
        assert_eq!(
            on_disk, generated,
            "{file}: run UPDATE_SCHEMAS=1 cargo test -p lamport-core"
        );
    }
}
