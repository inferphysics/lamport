//! Ranking by serving speed (`cost/serving.rs`): the widened search finds the same plans as
//! scoring every split, and reading is charged per server.

use std::path::{Path, PathBuf};

use lamport_core::cost::placement::{Mode, Placed};
use lamport_core::cost::search::{DEFAULT_TIE_BAND, SplitSpace, Stages, group_state};
use lamport_core::cost::serving::PromptReads;
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
use lamport_core::machine::{Machine, NumFormat};
use lamport_core::model::ModelSpec;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn load(model: &str, machine: &str) -> (Inventory, Machine) {
    let spec =
        ModelSpec::from_hf_config_path(root().join(format!("models/{model}/config.json"))).unwrap();
    let m = Machine::load(root().join(format!("machines/{machine}.yaml")))
        .unwrap()
        .machine;
    (Inventory::from_spec(&spec), m)
}

/// The rule written out: 2,048-token chunks beside the group's decodes, one read per request of
/// each server.
fn by_hand(cm: &CostModel<'_>, p: &Placed, state: &State, reads: &PromptReads, moe: bool) -> f64 {
    let group = group_state(state, &p.plan);
    let decode = cm.step(&p.plan, &group, false).unwrap().cycle;
    let (mut read, mut done) = (0.0, 0);
    while done < reads.prompt_tokens {
        let chunk = (reads.prompt_tokens - done).min(2048);
        let mixed = State {
            prefill_tokens: chunk,
            prefill_context: done,
            ..group.clone()
        };
        read += cm.step(&p.plan, &mixed, false).unwrap().cycle - decode;
        done += chunk;
    }
    let servers = if moe { 1 } else { p.plan.dp as usize };
    let n = u32::try_from(group.contexts.len().div_ceil(servers)).unwrap();
    p.step.tpot + f64::from(n) * read / reads.output_tokens
}

#[test]
fn an_output_length_is_needed() {
    let (inv, m) = load("qwen3-4b", "l40sx2-pcie");
    let cm = CostModel::new(&inv, &m, Calib::default());
    let state = State {
        contexts: vec![1024.0; 4],
        ..State::default()
    };
    let reads = PromptReads {
        prompt_tokens: 1024,
        output_tokens: 0.0,
        images: 0.0,
    };
    let space = SplitSpace::new(m.device_count);
    let r = cm.search_serving(&Plan::default(), &state, &space, Mode::Engine, 0.1, &reads);
    assert!(r.is_err());
}

#[test]
fn widened_search_matches_scoring_every_split() {
    let mut reranked = 0;
    for (model, machine, moe, users, prompt, output) in [
        ("qwen3-4b", "l40sx2-pcie", false, 128, 1024_u32, 256.0),
        ("qwen3-4b", "l40sx2-pcie", false, 32, 64, 256.0),
        ("llama-3.1-8b", "h100x8-nvlink", false, 64, 5000, 100.0),
        ("gemma-3-1b", "h100x8-nvlink", false, 64, 1155, 211.0),
        ("qwen3-30b-a3b", "h100x8-nvlink", true, 64, 3000, 128.0),
        ("gpt-oss-20b", "rtx4090x4", true, 128, 3840, 256.0),
    ] {
        let (inv, m) = load(model, machine);
        let cm = CostModel::new(&inv, &m, Calib::default());
        let base = Plan {
            weight_format: NumFormat::Bf16,
            kv_format: NumFormat::Bf16,
            ..Plan::default()
        };
        let state = State {
            contexts: vec![f64::from(prompt) + output / 2.0; users],
            ..State::default()
        };
        let reads = PromptReads {
            prompt_tokens: u64::from(prompt),
            output_tokens: output,
            images: 0.0,
        };
        for (stages, groups) in [(Stages::Even, vec![1]), (Stages::Rebalanced, vec![1, 2])] {
            let space = SplitSpace {
                stages,
                groups,
                ..SplitSpace::new(m.device_count)
            };
            let case = format!("{model}@{machine} {stages:?}");
            let all = cm
                .search_with_ties(&base, &state, &space, Mode::Engine, false, 1e9)
                .unwrap();
            let mut want: Vec<f64> = all
                .best
                .iter()
                .chain(&all.ties)
                .map(|p| by_hand(&cm, p, &state, &reads, moe))
                .collect();
            want.sort_by(f64::total_cmp);
            let limit = want[0] * (1.0 + DEFAULT_TIE_BAND);
            want.retain(|t| *t <= limit);
            let got = cm
                .search_serving(
                    &base,
                    &state,
                    &space,
                    Mode::Engine,
                    DEFAULT_TIE_BAND,
                    &reads,
                )
                .unwrap();
            let best = got.best.expect(&case);
            let found: Vec<f64> = std::iter::once(&best)
                .chain(&got.ties)
                .map(|s| s.tpot_s)
                .collect();
            assert_eq!(
                found.len(),
                want.len(),
                "{case}: {found:?} against {want:?}"
            );
            for (f, w) in found.iter().zip(&want) {
                assert!((f / w - 1.0).abs() < 1e-9, "{case}: {f} against {w}");
            }
            let first = got.decode_choice.unwrap();
            let choice = all.best.unwrap().plan;
            assert_eq!(
                (first.tp, first.dp, first.pp),
                (choice.tp, choice.dp, choice.pp),
                "{case}: the decode-only choice"
            );
            reranked +=
                usize::from((first.tp, first.dp) != (best.placed.plan.tp, best.placed.plan.dp));
        }
    }
    assert!(
        reranked > 0,
        "no case changes the ranking, so this tests nothing"
    );
}
