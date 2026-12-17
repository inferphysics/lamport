//! Every public machine file loads and validates; the checked-in JSON Schema matches the types;
//! malformed files are rejected with a useful message.

use std::path::{Path, PathBuf};

use lamport_core::machine::validate::{Severity, validate};
use lamport_core::machine::{LoadError, Machine};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn machine_files() -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(repo_root().join("machines"))
        .expect("machines/ exists")
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "yaml"))
        .collect();
    files.sort();
    files
}

#[test]
fn public_machines_are_valid() {
    let files = machine_files();
    assert_ne!(files.len(), 0);
    for f in files {
        let loaded = Machine::load(&f).unwrap_or_else(|e| panic!("{e}"));
        let stem = f.file_stem().unwrap().to_str().unwrap();
        assert_eq!(loaded.machine.name, stem, "name must match the file name");
        let report = validate(&loaded.machine);
        let errors: Vec<String> = report
            .issues
            .iter()
            .filter(|i| i.severity == Severity::Error)
            .map(ToString::to_string)
            .collect();
        assert!(errors.is_empty(), "{}:\n{}", f.display(), errors.join("\n"));
        assert_eq!(
            report.unsourced,
            0,
            "{}: every figure needs a source",
            f.display()
        );
    }
}

#[test]
fn schema_is_up_to_date() {
    let path = repo_root().join("schemas/machine-v1.json");
    let generated = serde_json::to_string_pretty(&Machine::json_schema()).unwrap() + "\n";
    if std::env::var_os("UPDATE_SCHEMAS").is_some() {
        std::fs::write(&path, &generated).unwrap();
    }
    let on_disk = std::fs::read_to_string(&path)
        .unwrap_or_default()
        .replace("\r\n", "\n");
    assert_eq!(
        on_disk, generated,
        "run `UPDATE_SCHEMAS=1 cargo test -p lamport-core` to regenerate"
    );
}

fn rngd() -> Machine {
    Machine::load(repo_root().join("machines/furiosa-rngd8.yaml"))
        .unwrap()
        .machine
}

#[test]
fn rngd_unit_split_follows_the_card_level() {
    // card 8 PEs (256 GB/s, 0.5 us) / switch 4 cards (54 GB/s, 2 us, link_per_unit) /
    // server 2 switch groups (25 GB/s, 4 us), issue #109.
    let m = rngd();
    let mv = lamport_core::cost::MachineView::new(&m);
    for n in [1, 2, 4, 8] {
        assert!(
            mv.unit_split(n).unwrap().is_none(),
            "TP {n} stays inside one card"
        );
    }
    let s = mv.unit_split(16).unwrap().unwrap();
    assert_eq!((s.g, s.k), (8, 2));
    assert!((s.alpha - 2e-6).abs() < 1e-15 && (s.beta - 54e9).abs() < 1.0);
    let s = mv.unit_split(32).unwrap().unwrap();
    assert_eq!((s.g, s.k), (8, 4));
    assert!((s.beta - 54e9).abs() < 1.0);
    // Across the two switch groups: the slower root-complex path and its hop latency.
    let s = mv.unit_split(64).unwrap().unwrap();
    assert_eq!((s.g, s.k), (8, 8));
    assert!((s.alpha - 4e-6).abs() < 1e-15 && (s.beta - 25e9).abs() < 1.0);
    let s = mv.unit_split(40).unwrap().unwrap();
    assert_eq!((s.g, s.k), (8, 5));
    assert!(mv.unit_split(65).is_err());
}

#[test]
fn rngd_card_hbm_is_shared_per_card() {
    let m = rngd();
    let mv = lamport_core::cost::MachineView::new(&m);
    let node = &m.shared_nodes[0];
    assert_eq!(node.id, "card_hbm");
    for (plan, sharers) in [(1, 1.0), (2, 2.0), (4, 4.0), (8, 8.0), (16, 8.0), (64, 8.0)] {
        assert!(
            (mv.node_sharers(node, plan) - sharers).abs() < f64::EPSILON,
            "plan of {plan} PEs"
        );
    }
}

#[test]
fn per_unit_fields_are_checked() {
    let text = std::fs::read_to_string(repo_root().join("machines/furiosa-rngd8.yaml")).unwrap();
    let bad = text.replace("devices: {per: card}", "devices: {per: rack}");
    let report = validate(&Machine::from_yaml_str(&bad).unwrap());
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.at == "shared_nodes[0].devices.per")
    );
    let bad = text.replacen(
        "    hop_ns: 500\n",
        "    hop_ns: 500\n    link_per_unit: true\n",
        1,
    );
    assert_ne!(bad, text);
    let report = validate(&Machine::from_yaml_str(&bad).unwrap());
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.at == "topology[0].link_per_unit")
    );
}

fn corsair_text() -> String {
    std::fs::read_to_string(repo_root().join("machines/corsair-1card.yaml")).unwrap()
}

fn parse_err(text: &str) -> String {
    match Machine::from_yaml_str(text) {
        Err(LoadError::Parse(m)) => m,
        other => panic!("expected a parse error, got {other:?}"),
    }
}

#[test]
fn rejects_unknown_field() {
    let text = corsair_text().replace("capacity_bytes: 250MB", "capacity_byte: 250MB");
    assert!(parse_err(&text).contains("capacity_byte"));
}

#[test]
fn rejects_guessed_unit() {
    let text = corsair_text().replace("capacity_bytes: 250MB", "capacity_bytes: 250Mb");
    assert!(parse_err(&text).contains("Mb"));
}

#[test]
fn rejects_duplicate_keys_and_anchors() {
    let dup = corsair_text().replace(
        "cost_kind: in_memory_compute",
        "cost_kind: in_memory_compute\ncost_kind: layerwise",
    );
    parse_err(&dup);
    let anchors = corsair_text()
        .replacen("hop_ns: 115", "hop_ns: &h 115", 1)
        .replacen("hop_ns: 115", "hop_ns: *h", 1);
    assert!(anchors.contains("*h"));
    parse_err(&anchors);
}

#[test]
fn rejects_custom_tags() {
    for tag in ["!custom", "!!python/object:os.system"] {
        let text =
            corsair_text().replace("name: corsair-1card", &format!("name: {tag} corsair-1card"));
        parse_err(&text);
    }
}

#[test]
fn totals_mismatch_is_an_error() {
    let text = corsair_text().replace("capacity_bytes: 250MB", "capacity_bytes: 256MB");
    let m = Machine::from_yaml_str(&text).unwrap();
    let report = validate(&m);
    assert!(!report.ok());
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.at == "vendor_totals.tiers.sram.capacity_bytes")
    );
}

#[test]
fn tier_order_and_references_are_checked() {
    let text = corsair_text().replace("path: lpddr_bus", "path: nowhere");
    let report = validate(&Machine::from_yaml_str(&text).unwrap());
    assert!(
        report
            .issues
            .iter()
            .any(|i| i.message.contains("not a defined path"))
    );

    let text = corsair_text().replace("device_count: 8", "device_count: 16");
    let report = validate(&Machine::from_yaml_str(&text).unwrap());
    assert!(report.issues.iter().any(|i| i.at == "device_count"));
}

#[test]
fn rejects_oversized_input() {
    let big = "#".repeat(2 << 20);
    assert!(matches!(
        Machine::from_yaml_str(&big),
        Err(LoadError::TooLarge { .. })
    ));
}
