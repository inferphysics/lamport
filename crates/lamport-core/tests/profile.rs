//! Engine profiles (R2a): the embedded vLLM 0.34.0 profile reproduces the independent legality
//! table exactly, `known_open` included, and broken profiles are rejected when they load.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use lamport_core::cost::{Inventory, Plan};
use lamport_core::model::ModelSpec;
use lamport_core::model::facts::CheckpointFacts;
use lamport_core::model::sharding::descriptors;
use lamport_core::profile::expr::{self, Value};
use lamport_core::profile::{Profile, ProfileError, VLLM_0_34_0};
use serde_json::Value as Json;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn vllm_profile_matches_the_legality_table() {
    let profile = Profile::vllm_0_34_0();
    assert_eq!(profile.id(), "vllm@0.34.0");
    let text =
        std::fs::read_to_string(root().join("tests/fixtures/legality/vllm-0.34.0.json")).unwrap();
    let doc: Json = serde_json::from_str(&text).unwrap();
    let max = u32::try_from(doc["max_devices"].as_u64().unwrap()).unwrap();
    let mut failures = Vec::new();
    for (model, groups) in doc["models"].as_object().unwrap() {
        let refused: BTreeSet<&str> = groups
            .as_object()
            .unwrap()
            .values()
            .flat_map(|k| k.as_array().unwrap().iter().map(|x| x.as_str().unwrap()))
            .collect();
        let path = root().join("models").join(model).join("config.json");
        let spec = ModelSpec::from_hf_config_path(&path).unwrap();
        let facts = CheckpointFacts::from_hf_config_path(&path).unwrap();
        let ds = descriptors(&spec, &facts);
        let inv = Inventory::from_spec(&spec);
        let moe = inv.layers.iter().any(|l| l.moe.is_some());
        #[allow(clippy::cast_possible_truncation)]
        let layers = inv.layers.len() as u32;
        for n in 1..=max {
            for tp in (1..=n).filter(|d| n.is_multiple_of(*d)) {
                let rest = n / tp;
                for dp in (1..=rest).filter(|d| rest.is_multiple_of(*d)) {
                    let pp = rest / dp;
                    if pp > layers {
                        continue;
                    }
                    for ep in [false, true] {
                        if ep && !(moe && tp * dp > 1) {
                            continue;
                        }
                        let plan = Plan {
                            tp,
                            dp,
                            pp,
                            expert_parallel: ep,
                            ..Plan::default()
                        };
                        let key = format!("{tp},{dp},{pp},{}", u8::from(ep));
                        let r = profile.refusals(&ds, &facts, &plan);
                        if r.is_empty() == refused.contains(key.as_str()) {
                            let rules: Vec<_> = r.iter().map(|x| x.rule.as_str()).collect();
                            failures.push(format!("{model} {key}: profile {rules:?}"));
                        }
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} mismatches:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn refusals_name_rule_module_and_source() {
    let path = root().join("models/deepseek-v3/config.json");
    let spec = ModelSpec::from_hf_config_path(&path).unwrap();
    let facts = CheckpointFacts::from_hf_config_path(&path).unwrap();
    let plan = Plan {
        tp: 32,
        ..Plan::default()
    };
    let r = Profile::vllm_0_34_0().refusals(&descriptors(&spec, &facts), &facts, &plan);
    let fp8 = r
        .iter()
        .find(|x| x.rule == "fp8_row")
        .expect("TP32 refused on the FP8 block");
    assert!(fp8.module.ends_with("down_proj"), "{fp8:?}");
    assert!(fp8.source.contains("fp8_utils.py"), "{fp8:?}");
}

fn invalid(text: &str) -> String {
    match Profile::parse(text) {
        Err(ProfileError::Invalid(m) | ProfileError::Parse(m)) => m,
        Ok(_) => panic!("loaded"),
    }
}

#[test]
fn broken_profiles_are_rejected_when_they_load() {
    let base = VLLM_0_34_0;
    let unknown = base.replacen("heads.q % group == 0", "heads.qq % group == 0", 1);
    assert!(
        invalid(&unknown).contains("unknown name"),
        "{}",
        invalid(&unknown)
    );
    let typed = base.replacen(
        "check: \"heads.q % group == 0\"",
        "check: \"heads.q % group\"",
        1,
    );
    assert!(
        invalid(&typed).contains("expected Bool"),
        "{}",
        invalid(&typed)
    );
    let dup = base.replacen("id: mla_q_heads", "id: q_heads", 1);
    assert!(invalid(&dup).contains("duplicate"), "{}", invalid(&dup));
    let prim = base.replacen("primitive: qkv}", "primitive: qkvv}", 1);
    assert!(invalid(&prim).contains("unknown primitive"));
    let reason = base.replacen(
        "    reason: \"vLLM floor-divides num_k_heads by tp without a check, giving wrong shapes\"\n",
        "",
        1,
    );
    assert!(invalid(&reason).contains("needs a reason"));
    let field = base.replacen(
        "schema: engine-profile-v1",
        "schema: engine-profile-v1\nextra: 1",
        1,
    );
    assert!(invalid(&field).contains("extra"), "{}", invalid(&field));
}

fn eval(src: &str) -> Result<Value, String> {
    let e = expr::parse(src)?;
    expr::eval(&e, &|_| None)
}

#[test]
fn expression_language() {
    assert_eq!(eval("2 + 3 * 4"), Ok(Value::Int(14)));
    assert_eq!(eval("1 == 1 || 1 / 0 == 1"), Ok(Value::Bool(true)));
    assert_eq!(eval("true ? 7 : 9"), Ok(Value::Int(7)));
    assert_eq!(
        eval("round_up(131072, 64) % 6"),
        Ok(Value::Int(131_072 % 6))
    );
    assert_eq!(eval("gcd(128, 96) + lcm(4, 6)"), Ok(Value::Int(32 + 12)));
    assert!(eval("7 / 2").unwrap_err().contains("not exact"));
    assert!(eval("1 - 2").unwrap_err().contains("negative"));
    assert!(
        eval("18446744073709551615 + 1")
            .unwrap_err()
            .contains("overflow")
    );
    let deep = format!("{}1{}", "(".repeat(20), ")".repeat(20));
    assert!(expr::parse(&deep).unwrap_err().contains("deeper"));
    assert!(expr::parse("1 +").is_err());
}
