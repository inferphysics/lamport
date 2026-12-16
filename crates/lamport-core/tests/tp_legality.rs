//! Split legality (#163): every candidate's TP splits each whole-unit dimension of every layer
//! group (query heads, KV heads or a whole number of their copies, linear-attention heads,
//! MLP and expert intermediates), as vLLM's layer constructors require.

use std::path::{Path, PathBuf};

use lamport_core::cost::search::{SplitSpace, candidates};
use lamport_core::cost::{Inventory, Plan};
use lamport_core::model::ModelSpec;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn inventory(model: &str) -> Inventory {
    let path = root().join("models").join(model).join("config.json");
    Inventory::from_spec(&ModelSpec::from_hf_config_path(path).unwrap())
}

fn tps(inv: &Inventory, devices: u32) -> Vec<u32> {
    let mut out: Vec<u32> = candidates(inv, &Plan::default(), &SplitSpace::new(devices), 64)
        .iter()
        .map(|p| p.tp)
        .collect();
    out.dedup();
    out
}

#[test]
fn every_candidate_splits_every_unit_whole() {
    for entry in std::fs::read_dir(root().join("models")).unwrap() {
        let dir = entry.unwrap().path();
        if !dir.join("config.json").exists() {
            continue;
        }
        let inv = inventory(dir.file_name().unwrap().to_str().unwrap());
        assert!(!inv.tp_units.is_empty(), "{dir:?}");
        for devices in 1..=64 {
            for p in candidates(&inv, &Plan::default(), &SplitSpace::new(devices), 64) {
                for u in &inv.tp_units {
                    assert!(
                        u.admits(p.tp, p.expert_parallel),
                        "{dir:?} tp {} ep {}: {} {}",
                        p.tp,
                        p.expert_parallel,
                        u.count,
                        u.what
                    );
                }
            }
        }
    }
}

#[test]
fn known_refusals() {
    // (model, devices, TP that vLLM refuses, why)
    let cases = [
        (
            "qwen3.5-27b",
            3,
            3,
            "4 KV heads; layer 0 is linear attention",
        ),
        ("qwen3.5-27b", 16, 16, "24 query heads"),
        ("qwen3-next-80b-a3b", 32, 32, "16 query heads"),
        ("gemma-3-1b", 8, 8, "4 query heads"),
        ("deepseek-v3", 3, 3, "MLA: 128 query heads"),
        ("kimi-k2", 6, 6, "MLA: 64 query heads"),
        ("llama-3.1-70b", 24, 24, "64 query heads"),
        ("qwen3-30b-a3b", 12, 12, "32 query heads"),
        (
            "nemotron-nano-9b-v2",
            16,
            16,
            "8 Mamba-2 groups / 40 query heads",
        ),
        ("glm-4.5", 3, 3, "8 KV heads"),
        ("glm-4.5", 64, 64, "96 query heads"),
        ("glm-4.5-air", 64, 64, "96 query heads"),
        ("glm-4.7-flash", 8, 8, "MLA: 20 query heads"),
        ("glm-4.7-flash", 5, 5, "shared-expert intermediate 1536"),
    ];
    for (model, devices, tp, why) in cases {
        assert!(
            !tps(&inventory(model), devices).contains(&tp),
            "{model} TP{tp}: {why}"
        );
    }
}

#[test]
fn legal_splits_stay() {
    for (model, devices, tp) in [
        ("llama-3.1-70b", 8, 8),
        ("llama-3.1-70b", 64, 64),
        ("deepseek-v3", 16, 16),
        ("qwen3.5-27b", 4, 4),
        ("gemma-3-1b", 4, 4),
        ("nemotron-nano-9b-v2", 8, 8),
        ("glm-4.5", 8, 8),
        ("glm-4.5", 16, 16),
        ("glm-4.5-air", 8, 8),
        ("glm-4.7-flash", 4, 4),
    ] {
        assert!(
            tps(&inventory(model), devices).contains(&tp),
            "{model} TP{tp}"
        );
    }
}
