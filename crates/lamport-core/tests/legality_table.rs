//! The legality regression tables (`tests/fixtures/legality/<engine>-<version>.json`, written by
//! `tools/legality_oracle.py` from each engine's source rules, independently of Lamport). Planning
//! for an engine (its profile, `engines/<engine>/<version>.yaml`) must admit exactly the splits
//! its table calls legal. Rules marked `known_open` would be tolerated; there are none.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use lamport_core::cost::search::{SplitSpace, candidates};
use lamport_core::cost::{Inventory, Plan};
use lamport_core::engine::Engine;
use lamport_core::model::ModelSpec;
use lamport_core::model::facts::CheckpointFacts;
use lamport_core::profile::EngineTarget;
use serde_json::Value;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn key(tp: u32, dp: u32, pp: u32, ep: bool) -> String {
    format!("{tp},{dp},{pp},{}", u8::from(ep))
}

/// The oracle's domain: `tp·dp·pp = n`, `pp ≤ layers`, EP for MoE models when `tp·dp > 1`.
fn domain(inv: &Inventory, n: u32) -> Vec<String> {
    let moe = inv.layers.iter().any(|l| l.moe.is_some());
    #[allow(clippy::cast_possible_truncation)]
    let layers = inv.layers.len() as u32;
    let mut out = Vec::new();
    for tp in (1..=n).filter(|d| n.is_multiple_of(*d)) {
        let rest = n / tp;
        for dp in (1..=rest).filter(|d| rest.is_multiple_of(*d)) {
            let pp = rest / dp;
            if pp > layers {
                continue;
            }
            out.push(key(tp, dp, pp, false));
            if moe && tp * dp > 1 {
                out.push(key(tp, dp, pp, true));
            }
        }
    }
    out
}

/// Mismatches between planning for `engine` and the table in `fixture`.
fn mismatches(engine: Engine, fixture: &str) -> Vec<String> {
    let text =
        std::fs::read_to_string(root().join("tests/fixtures/legality").join(fixture)).unwrap();
    let doc: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(
        doc["engine"]
            .as_str()
            .map(Engine::parse)
            .and_then(Result::ok),
        Some(engine)
    );
    let class: BTreeMap<&str, &str> = doc["rules"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.as_str(), v["class"].as_str().unwrap()))
        .collect();
    let max = u32::try_from(doc["max_devices"].as_u64().unwrap()).unwrap();
    let mut failures = Vec::new();
    for (model, groups) in doc["models"].as_object().unwrap() {
        // Splits Lamport must refuse: those any rule refuses, unless every reason is known-open.
        let mut must_refuse: BTreeMap<String, &str> = BTreeMap::new();
        for (reasons, keys) in groups.as_object().unwrap() {
            if reasons.split('+').all(|r| class[r] == "known_open") {
                continue;
            }
            for k in keys.as_array().unwrap() {
                must_refuse.insert(k.as_str().unwrap().to_owned(), reasons.as_str());
            }
        }
        let path = root().join("models").join(model).join("config.json");
        let spec = ModelSpec::from_hf_config_path(&path).unwrap();
        let inv = Inventory::from_spec(&spec);
        let target = EngineTarget::new(
            engine,
            &spec,
            CheckpointFacts::from_hf_config_path(&path).unwrap(),
        );
        for n in 1..=max {
            let space = SplitSpace {
                targets: vec![target.clone()],
                ..SplitSpace::new(n)
            };
            let got: BTreeSet<String> = candidates(&inv, &Plan::default(), &space, 64)
                .iter()
                .map(|p| key(p.tp, p.dp, p.pp, p.expert_parallel))
                .collect();
            for k in domain(&inv, n) {
                match (got.contains(&k), must_refuse.get(&k)) {
                    (true, Some(why)) => {
                        failures.push(format!("{model} {k}: admitted, {engine:?} refuses ({why})"));
                    }
                    (false, None) => {
                        failures.push(format!("{model} {k}: refused, {engine:?} accepts"));
                    }
                    _ => {}
                }
            }
            assert!(
                got.iter().all(|k| domain(&inv, n).contains(k)),
                "{model}: outside the domain"
            );
        }
    }
    failures
}

#[test]
fn vllm_planning_matches_the_legality_table() {
    let failures = mismatches(Engine::Vllm, "vllm-0.34.0.json");
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn sglang_planning_matches_the_legality_table() {
    let failures = mismatches(Engine::Sglang, "sglang-1.0.0.json");
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
