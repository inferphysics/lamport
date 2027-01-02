//! Lamport core: machine model, cost model, planner and sizing for LLM inference.
//!
//! The cost model is specified in `docs/design/cost-model.md`; the machine file format in
//! `docs/design/machine-file.md`. This crate is the production implementation; the NumPy
//! reference model in `python/lamport/reference/` is the test oracle, and the two must agree on
//! the golden vectors.

pub mod analysis;
pub mod calibrate;
pub mod cost;
pub mod deployment;
pub mod engine;
pub mod graph;
pub mod machine;
pub mod model;
pub mod plan;
pub mod prices;
pub mod profile;
pub mod provenance;
pub mod serving;
pub mod units;
pub mod workload;

/// Crate version, recorded in every result's provenance (N13).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
