//! Python bindings for `lamport-core`, exposed as `lamport._core`.
//!
//! The boundary is coarse: each call does a whole unit of work (load a file, run a search) and
//! exchanges JSON, never per-element calls (engineering principles §2).

use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::{DEFAULT_TIE_BAND, SplitSpace, Stages};
use lamport_core::cost::serving::{PromptReads, Served, ServingResult};
use lamport_core::cost::{Calib, CostModel, Inventory, Part, Plan, State};
use lamport_core::machine::{self, Machine};
use lamport_core::model::ModelSpec;
use lamport_core::units;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;

fn to_py_err(e: &machine::LoadError) -> PyErr {
    match e {
        machine::LoadError::Io { .. } => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

fn json<T: serde::Serialize>(v: &T) -> PyResult<String> {
    serde_json::to_string(v).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Load a machine file. Returns `(normalized_json, sha256)`; quantities are in base units.
#[pyfunction]
fn load_machine(path: &str) -> PyResult<(String, String)> {
    let loaded = Machine::load(path).map_err(|e| to_py_err(&e))?;
    Ok((json(&loaded.machine)?, loaded.sha256))
}

/// Load and validate a `workload-v1` file. Returns `(workload_json, sha256)`.
#[pyfunction]
fn load_workload(path: &str) -> PyResult<(String, String)> {
    let loaded = lamport_core::workload::Workload::load(path)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((json(&loaded.workload)?, loaded.sha256))
}

/// Load a `calib-v1` file from `lamport calibrate fit`. Returns `(calibration_json, sha256)`.
#[pyfunction]
fn load_calibration(path: &str) -> PyResult<(String, String)> {
    let bytes = std::fs::read(path).map_err(|e| PyOSError::new_err(format!("{path}: {e}")))?;
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| PyValueError::new_err(format!("{path}: not UTF-8: {e}")))?;
    let c: lamport_core::calibrate::Calibration =
        serde_saphyr::from_str(text).map_err(|e| PyValueError::new_err(format!("{path}: {e}")))?;
    Ok((json(&c)?, hex_sha256(&bytes)))
}

/// Validate a `deployment-v1` record (JSON text) and that roles sharing a machine fit it;
/// `device_counts_json` maps machine SHA-256 to `device_count`. Returns the record,
/// normalised.
#[pyfunction]
fn validate_deployment(text: &str, device_counts_json: &str) -> PyResult<String> {
    let d = lamport_core::deployment::Deployment::parse(text)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let counts: std::collections::BTreeMap<String, u32> = serde_json::from_str(device_counts_json)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    d.check_devices(&counts)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    json(&d)
}

/// Load and validate a `prices-v1` file. Returns `(prices_json, sha256)`.
#[pyfunction]
fn load_prices(path: &str) -> PyResult<(String, String)> {
    let loaded = lamport_core::prices::Prices::load(path)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((json(&loaded.prices)?, loaded.sha256))
}

/// Load and validate a machine file. Returns `(normalized_json, sha256, report_json)`.
#[pyfunction]
fn check_machine(path: &str) -> PyResult<(String, String, String)> {
    let loaded = Machine::load(path).map_err(|e| to_py_err(&e))?;
    let report = machine::validate::validate(&loaded.machine);
    Ok((json(&loaded.machine)?, loaded.sha256, json(&report)?))
}

/// The JSON Schema of the machine file format, as a JSON string.
#[pyfunction]
fn machine_schema() -> PyResult<String> {
    json(&Machine::json_schema())
}

/// Parse one quantity string with the exact unit rules. `dim` is one of `bytes`, `bytes_per_s`,
/// `ns`, `flops_per_s`. Used by the parity tests against the reference parser.
#[pyfunction]
fn parse_quantity(dim: &str, text: &str) -> PyResult<f64> {
    let dim = match dim {
        "bytes" => units::Dim::Bytes,
        "bytes_per_s" => units::Dim::BytesPerS,
        "ns" => units::Dim::Nanos,
        "flops_per_s" => units::Dim::FlopsPerS,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown dimension {other:?}"
            )));
        }
    };
    units::parse_str(dim, text).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Build a model spec from a Hugging Face `config.json`. Returns `(spec_json, summary_json)`.
#[pyfunction]
fn model_spec(config_path: &str) -> PyResult<(String, String)> {
    let spec = ModelSpec::from_hf_config_path(config_path).map_err(|e| match e {
        lamport_core::model::hf::SpecError::Io { .. } => PyOSError::new_err(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    })?;
    Ok((json(&spec)?, json(&spec.summary())?))
}

/// Split legality for `engines` on `devices` devices (`legality-v1`): per engine its profile id
/// (or `null` for an engine without one) and every split with its verdict, the rules a refused
/// split breaks, the nearest legal split and model counterfactuals (`profile::explain`).
/// With `codesign` TP sizes, also the co-design answer per engine (`EngineTarget::codesign`);
/// `devices` 0 skips the per-split table.
#[pyfunction]
#[pyo3(signature = (config_path, engines, devices, codesign = vec![]))]
#[allow(clippy::needless_pass_by_value)] // PyO3 extracts Python lists as owned Vecs
fn legality(
    config_path: &str,
    engines: Vec<String>,
    devices: u32,
    codesign: Vec<u32>,
) -> PyResult<String> {
    let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
    if devices == 0 && codesign.is_empty() {
        return Err(PyValueError::new_err(
            "give devices, codesign TP sizes, or both",
        ));
    }
    let spec = ModelSpec::from_hf_config_path(config_path).map_err(|e| bad(&e))?;
    let facts = lamport_core::model::facts::CheckpointFacts::from_hf_config_path(config_path)
        .map_err(|e| bad(&e))?;
    let inv = Inventory::from_spec(&spec);
    let mut out = serde_json::Map::new();
    for e in engines {
        let engine = lamport_core::engine::Engine::parse(&e).map_err(|e| bad(&e))?;
        let target = lamport_core::profile::EngineTarget::new(engine, &spec, facts.clone());
        out.insert(
            e,
            serde_json::json!({
                "profile": target.profile_id(),
                "splits": if devices > 0 { target.explain(&inv, devices) } else { Vec::new() },
                "codesign": target.codesign(&codesign),
            }),
        );
    }
    json(&serde_json::json!({
        "schema": "legality-v1",
        "model": spec.name,
        "devices": devices,
        "codesign_tp": codesign,
        "engines": out,
    }))
}

/// One cost-model step. Arguments are JSON: the plan and state use the reference field names,
/// `calib_json` may be `"{}"` for defaults. Returns the step result as JSON.
#[pyfunction]
#[pyo3(signature = (config_path, machine_path, plan_json, state_json, calib_json = "{}", hal = false))]
fn step(
    config_path: &str,
    machine_path: &str,
    plan_json: &str,
    state_json: &str,
    calib_json: &str,
    hal: bool,
) -> PyResult<String> {
    let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
    let spec = ModelSpec::from_hf_config_path(config_path).map_err(|e| bad(&e))?;
    let inv = Inventory::from_spec(&spec);
    let machine = Machine::load(machine_path)
        .map_err(|e| to_py_err(&e))?
        .machine;
    let plan: Plan = serde_json::from_str(plan_json).map_err(|e| bad(&e))?;
    let state: State = serde_json::from_str(state_json).map_err(|e| bad(&e))?;
    let calib: Calib = serde_json::from_str(calib_json).map_err(|e| bad(&e))?;
    let r = CostModel::new(&inv, &machine, calib)
        .step(&plan, &state, hal)
        .map_err(|e| bad(&e))?;
    json(&r)
}

/// The outer solve over a deployment graph (decision 0018): pools, units, configurations,
/// edges and links as JSON, as `lamport_core::graph::Graph` reads them. With
/// `target_requests_per_s` the cheapest deployment serving that rate, otherwise the highest
/// rate. Graphs with more than `exact_pools` pools (default `EXACT_POOLS`), or pinning traffic
/// to more than `exact_targets` configurations (default `EXACT_TARGETS`), solve only the most
/// used exactly. Returns the solution as JSON, or `None` if no deployment serves it.
#[pyfunction]
#[pyo3(signature = (graph_json, target_requests_per_s = None, exact_pools = None,
                    exact_targets = None))]
fn solve_graph(
    py: Python<'_>,
    graph_json: &str,
    target_requests_per_s: Option<f64>,
    exact_pools: Option<usize>,
    exact_targets: Option<usize>,
) -> PyResult<Option<String>> {
    use lamport_core::graph::{Goal, Graph, Limits};
    let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
    let g: Graph = serde_json::from_str(graph_json).map_err(|e| bad(&e))?;
    let goal = target_requests_per_s.map_or(Goal::MaxRate, Goal::MinCost);
    let d = Limits::default();
    let limits = Limits {
        pools: exact_pools.unwrap_or(d.pools),
        targets: exact_targets.unwrap_or(d.targets),
    };
    if limits.pools == 0 || limits.targets == 0 {
        return Err(PyValueError::new_err(
            "exact_pools and exact_targets must be >= 1",
        ));
    }
    // Pure Rust: release the GIL so callers can solve graphs in parallel.
    let out = py
        .detach(|| g.solve_limited(goal, limits))
        .map_err(|e| bad(&e))?;
    out.as_ref().map(json).transpose()
}

/// The vendor calibration kit template for a machine (YAML).
#[pyfunction]
fn calibrate_kit(machine_path: &str) -> PyResult<String> {
    let m = Machine::load(machine_path)
        .map_err(|e| to_py_err(&e))?
        .machine;
    Ok(lamport_core::calibrate::kit_template(&m))
}

/// Fit a calibration from a measurements file; returns `<name>.calib.yaml` text.
#[pyfunction]
fn calibrate_fit(measurements_path: &str) -> PyResult<String> {
    let text = std::fs::read_to_string(measurements_path)
        .map_err(|e| PyOSError::new_err(e.to_string()))?;
    let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
    let m = lamport_core::calibrate::parse_measurements(&text).map_err(|e| bad(&e))?;
    let c = lamport_core::calibrate::fit(&m).map_err(|e| bad(&e))?;
    lamport_core::calibrate::to_yaml(&c).map_err(|e| bad(&e))
}

/// A cost model loaded once and evaluated many times (simulators, searches).
#[pyclass(name = "CostModel", module = "lamport._core", frozen)]
struct PyCostModel {
    inv: Inventory,
    /// The model spec and checkpoint facts, for engine targets (legality).
    spec: ModelSpec,
    facts: lamport_core::model::facts::CheckpointFacts,
    machine: Machine,
    calib: Calib,
    machine_sha256: String,
    model_name: String,
    config_sha256: String,
    calibration: String,
    /// The draft model's name and config hash (speculative decoding), if any.
    draft: Option<(String, String)>,
    /// Hash of everything above that a search reads, for the plan cache.
    fingerprint: String,
}

/// Hash of a cost model's inputs: the machine as loaded (after calibration), the calibrated
/// parameters, the model spec and checkpoint facts, the draft model and the calibration file.
fn cost_model_fingerprint(
    machine: &Machine,
    calib: &Calib,
    spec: &ModelSpec,
    facts: &lamport_core::model::facts::CheckpointFacts,
    draft: Option<&(String, String)>,
    calibration: &str,
) -> PyResult<String> {
    let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
    let text = format!(
        "{}\u{0}{}\u{0}{}\u{0}{facts:?}\u{0}{draft:?}\u{0}{calibration}",
        serde_json::to_string(machine).map_err(|e| bad(&e))?,
        serde_json::to_string(calib).map_err(|e| bad(&e))?,
        serde_json::to_string(spec).map_err(|e| bad(&e))?,
    );
    Ok(hex_sha256(text.as_bytes()))
}

/// Results of `CostModel.plan` in this process, keyed by the cost model's fingerprint and
/// every argument (#461). A search's result depends on nothing else (decision 0017), and
/// sizing asks for the same search many times: across batch sizes and instance counts, rates
/// of a mix, and each new sizer for the same machine. Errors are not kept. Oldest entries go
/// first past either bound. `LAMPORT_PLAN_CACHE=0` turns it off.
struct PlanCache {
    map: std::collections::HashMap<String, Option<String>>,
    order: std::collections::VecDeque<String>,
    bytes: usize,
}

const PLAN_CACHE_ENTRIES: usize = 4096;
const PLAN_CACHE_BYTES: usize = 256 << 20;

static PLAN_CACHE: std::sync::LazyLock<std::sync::Mutex<PlanCache>> =
    std::sync::LazyLock::new(|| {
        std::sync::Mutex::new(PlanCache {
            map: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
            bytes: 0,
        })
    });

fn plan_cache_enabled() -> bool {
    std::env::var_os("LAMPORT_PLAN_CACHE").is_none_or(|v| v != "0")
}

// Outer `None`: not cached. Inner `None`: the search found no plan.
#[allow(clippy::option_option)]
fn plan_cache_get(key: &str) -> Option<Option<String>> {
    let cache = PLAN_CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache.map.get(key).cloned()
}

fn plan_cache_put(key: String, value: Option<&str>) {
    let size = key.len() + value.map_or(0, str::len);
    if size > PLAN_CACHE_BYTES {
        return;
    }
    let mut cache = PLAN_CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if cache.map.contains_key(&key) {
        return;
    }
    while cache.order.len() >= PLAN_CACHE_ENTRIES || cache.bytes + size > PLAN_CACHE_BYTES {
        let Some(old) = cache.order.pop_front() else {
            break;
        };
        if let Some(v) = cache.map.remove(&old) {
            cache.bytes -= old.len() + v.as_ref().map_or(0, String::len);
        }
    }
    cache.bytes += size;
    cache.order.push_back(key.clone());
    cache.map.insert(key, value.map(str::to_owned));
}

/// Clear plans and placement stages. Return only the number of complete plans removed.
#[pyfunction]
fn clear_plan_cache() -> usize {
    lamport_core::cost::placement::clear_stage_cache();
    let mut cache = PLAN_CACHE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let n = cache.map.len();
    cache.map.clear();
    cache.order.clear();
    cache.bytes = 0;
    n
}

/// The model's inventory, with a speculative-decoding draft model when one is given.
fn inventory_with_draft(
    spec: &ModelSpec,
    draft_config_path: Option<&str>,
) -> PyResult<(Inventory, Option<(String, String)>)> {
    let inv = Inventory::from_spec(spec);
    let Some(path) = draft_config_path else {
        return Ok((inv, None));
    };
    let draft = ModelSpec::from_hf_config_path(path)
        .map_err(|e| PyValueError::new_err(format!("draft model: {e}")))?;
    if draft.vocab != spec.vocab {
        return Err(PyValueError::new_err(format!(
            "draft model vocabulary {} differs from the model's {}: speculative decoding needs \
             the same tokenizer",
            draft.vocab, spec.vocab
        )));
    }
    let id = (draft.name.clone(), draft.source.config_sha256.clone());
    Ok((inv.with_draft(Inventory::from_spec(&draft)), Some(id)))
}

fn hex_sha256(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let digest = <sha2::Sha256 as sha2::Digest>::digest(bytes);
    digest.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

#[pymethods]
impl PyCostModel {
    /// A cost model on a machine given as normalized JSON (as `load_machine` returns), for
    /// what-if sizing. The machine is validated; its hash is of the JSON text.
    #[staticmethod]
    #[pyo3(signature = (config_path, machine_json, calib_json = "{}", draft_config_path = None))]
    fn from_machine_json(
        config_path: &str,
        machine_json: &str,
        calib_json: &str,
        draft_config_path: Option<&str>,
    ) -> PyResult<Self> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let spec = ModelSpec::from_hf_config_path(config_path).map_err(|e| bad(&e))?;
        let machine: Machine = serde_json::from_str(machine_json).map_err(|e| bad(&e))?;
        let report = lamport_core::machine::validate::validate(&machine);
        if !report.ok() {
            let errs: Vec<String> = report.issues.iter().map(ToString::to_string).collect();
            return Err(PyValueError::new_err(format!(
                "invalid machine: {}",
                errs.join("; ")
            )));
        }
        let calib: Calib = serde_json::from_str(calib_json).map_err(|e| bad(&e))?;
        let (inv, draft) = inventory_with_draft(&spec, draft_config_path)?;
        let facts = lamport_core::model::facts::CheckpointFacts::from_hf_config_path(config_path)
            .map_err(|e| bad(&e))?;
        let calibration = "uncalibrated".to_owned();
        let fingerprint = cost_model_fingerprint(
            &machine,
            &calib,
            &spec,
            &facts,
            draft.as_ref(),
            &calibration,
        )?;
        Ok(Self {
            calibration,
            inv,
            draft,
            facts,
            fingerprint,
            spec: spec.clone(),
            machine,
            calib,
            machine_sha256: hex_sha256(machine_json.as_bytes()),
            model_name: spec.name.clone(),
            config_sha256: spec.source.config_sha256.clone(),
        })
    }

    #[new]
    #[pyo3(signature = (config_path, machine_path, calib_json = "{}", calibration_path = None,
                        draft_config_path = None))]
    fn new(
        config_path: &str,
        machine_path: &str,
        calib_json: &str,
        calibration_path: Option<&str>,
        draft_config_path: Option<&str>,
    ) -> PyResult<Self> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let spec = ModelSpec::from_hf_config_path(config_path).map_err(|e| bad(&e))?;
        let loaded = Machine::load(machine_path).map_err(|e| to_py_err(&e))?;
        let report = lamport_core::machine::validate::validate(&loaded.machine);
        if !report.ok() {
            let errs: Vec<String> = report.issues.iter().map(ToString::to_string).collect();
            return Err(PyValueError::new_err(format!(
                "invalid machine: {}",
                errs.join("; ")
            )));
        }
        let mut calib: Calib = serde_json::from_str(calib_json).map_err(|e| bad(&e))?;
        let mut machine = loaded.machine;
        let mut calibration = "uncalibrated".to_owned();
        if let Some(path) = calibration_path {
            let bytes = std::fs::read(path).map_err(|e| PyOSError::new_err(e.to_string()))?;
            let text = std::str::from_utf8(&bytes).map_err(|e| bad(&e))?;
            let c: lamport_core::calibrate::Calibration =
                serde_saphyr::from_str(text).map_err(|e| bad(&e))?;
            if c.machine != machine.name {
                return Err(PyValueError::new_err(format!(
                    "calibration is for {:?}, machine is {:?}",
                    c.machine, machine.name
                )));
            }
            let (m2, c2) = lamport_core::calibrate::apply(&machine, &c).map_err(|e| bad(&e))?;
            machine = m2;
            calib = Calib {
                reserve_fraction: calib.reserve_fraction,
                ..c2
            };
            calibration = hex_sha256(&bytes);
        }
        let (inv, draft) = inventory_with_draft(&spec, draft_config_path)?;
        let facts = lamport_core::model::facts::CheckpointFacts::from_hf_config_path(config_path)
            .map_err(|e| bad(&e))?;
        let fingerprint = cost_model_fingerprint(
            &machine,
            &calib,
            &spec,
            &facts,
            draft.as_ref(),
            &calibration,
        )?;
        Ok(Self {
            calibration,
            inv,
            draft,
            facts,
            fingerprint,
            spec: spec.clone(),
            machine,
            calib,
            machine_sha256: loaded.sha256,
            model_name: spec.name.clone(),
            config_sha256: spec.source.config_sha256.clone(),
        })
    }

    /// Seconds per output token of one step (`tpot` of [`Self::step`]), `None` if the plan is
    /// infeasible at this state. Returns no JSON, for simulators that call it per engine step.
    #[pyo3(signature = (plan_json, state_json, hal = false))]
    fn step_time(&self, plan_json: &str, state_json: &str, hal: bool) -> PyResult<Option<f64>> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let plan: Plan = serde_json::from_str(plan_json).map_err(|e| bad(&e))?;
        let state: State = serde_json::from_str(state_json).map_err(|e| bad(&e))?;
        let r = CostModel::new(&self.inv, &self.machine, self.calib.clone())
            .step(&plan, &state, hal)
            .map_err(|e| bad(&e))?;
        Ok(r.feasible.then_some(r.tpot))
    }

    /// One step; plan and state as JSON (reference field names). Returns the result as JSON.
    #[pyo3(signature = (plan_json, state_json, hal = false))]
    fn step(&self, plan_json: &str, state_json: &str, hal: bool) -> PyResult<String> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let plan: Plan = serde_json::from_str(plan_json).map_err(|e| bad(&e))?;
        let state: State = serde_json::from_str(state_json).map_err(|e| bad(&e))?;
        let r = CostModel::new(&self.inv, &self.machine, self.calib.clone())
            .step(&plan, &state, hal)
            .map_err(|e| bad(&e))?;
        json(&r)
    }

    /// One logit row per scheduled request, with full-precision vocabulary matrices.
    fn sampled_step(&self, plan_json: &str, state_json: &str, prompts: u64) -> PyResult<String> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let plan: Plan = serde_json::from_str(plan_json).map_err(|e| bad(&e))?;
        let state: State = serde_json::from_str(state_json).map_err(|e| bad(&e))?;
        let r = CostModel::new(&self.inv, &self.machine, self.calib.clone())
            .sampled_step(&plan, &state, prompts)
            .map_err(|e| bad(&e))?;
        json(&r)
    }

    /// Optimal placement for the plan's split (`mode`: "hal" or "engine"). Returns JSON
    /// `{"plan", "step", "objective_s"}`, or `None` if nothing fits.
    #[pyo3(signature = (plan_json, state_json, mode = "hal"))]
    fn place(&self, plan_json: &str, state_json: &str, mode: &str) -> PyResult<Option<String>> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let plan: Plan = serde_json::from_str(plan_json).map_err(|e| bad(&e))?;
        let state: State = serde_json::from_str(state_json).map_err(|e| bad(&e))?;
        let mode = match mode {
            "hal" => Mode::Hal,
            "engine" => Mode::Engine,
            other => return Err(PyValueError::new_err(format!("unknown mode {other:?}"))),
        };
        let cm = CostModel::new(&self.inv, &self.machine, self.calib.clone());
        let placed = cm.place(&plan, &state, mode).map_err(|e| bad(&e))?;
        placed
            .map(|p| {
                json(&serde_json::json!({
                    "plan": p.plan, "step": p.step, "objective_s": p.objective_s
                }))
            })
            .transpose()
    }

    /// Search the split space of `devices` for the lowest-TPOT plan with optimal placement;
    /// with `ttft_target_s`, among the plans whose unloaded TTFT for one
    /// `ttft_prompt_tokens`-token request meets it. Returns JSON
    /// `{"best": {"plan","step","objective_s","ttft_s"?} | null, "candidates", "placed",
    /// "pruned"}`.
    #[pyo3(signature = (base_plan_json, state_json, devices, groups = vec![1], mode = "hal",
                        prune = true, ttft_target_s = None, ttft_prompt_tokens = 0,
                        images_per_request = 0.0))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        py: Python<'_>,
        base_plan_json: &str,
        state_json: &str,
        devices: u32,
        groups: Vec<u32>,
        mode: &str,
        prune: bool,
        ttft_target_s: Option<f64>,
        ttft_prompt_tokens: u64,
        images_per_request: f64,
    ) -> PyResult<String> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let base: Plan = serde_json::from_str(base_plan_json).map_err(|e| bad(&e))?;
        let state: State = serde_json::from_str(state_json).map_err(|e| bad(&e))?;
        let mode = match mode {
            "hal" => Mode::Hal,
            "engine" => Mode::Engine,
            other => return Err(PyValueError::new_err(format!("unknown mode {other:?}"))),
        };
        let space = SplitSpace {
            groups,
            ..SplitSpace::new(devices)
        };
        let ttft = match ttft_target_s {
            Some(t) if !(t.is_finite() && t > 0.0) || ttft_prompt_tokens == 0 => {
                return Err(PyValueError::new_err(
                    "ttft_target_s must be > 0, with ttft_prompt_tokens >= 1",
                ));
            }
            Some(t) => Some(lamport_core::cost::search::TtftLimit {
                prompt_tokens: ttft_prompt_tokens,
                images: images_per_request,
                target_s: t,
            }),
            None => None,
        };
        // The search is pure Rust: release the GIL so callers can plan machines in parallel.
        let out = py.detach(|| -> Result<serde_json::Value, String> {
            let cm = CostModel::new(&self.inv, &self.machine, self.calib.clone());
            let r = cm
                .search_within(&base, &state, &space, mode, prune, 0.0, ttft)
                .map_err(|e| e.to_string())?;
            let best = match r.best {
                None => None,
                Some(p) => {
                    let mut v = serde_json::json!({
                        "plan": p.plan, "step": p.step, "objective_s": p.objective_s
                    });
                    if let Some(l) = ttft {
                        let t = lamport_core::analysis::unloaded_ttft(
                            &cm,
                            &p.plan,
                            l.prompt_tokens,
                            l.images,
                            mode == Mode::Hal,
                        )
                        .map_err(|e| e.to_string())?;
                        v["ttft_s"] = serde_json::json!(t);
                    }
                    Some(v)
                }
            };
            Ok(serde_json::json!({
                "best": best, "candidates": r.candidates, "placed": r.placed, "pruned": r.pruned
            }))
        });
        json(&out.map_err(|e| bad(&e))?)
    }

    /// Plan: search the split space, place optimally, and return the plan IR (and, if asked,
    /// the vendor-neutral export, and engine launch settings per engine) as JSON
    /// `{"ir", "export"?, "launch": {engine: engine-launch-v1}, "search"}`; `None` if nothing fits.
    /// A lower bound on the TPOT of every plan `plan` can return for this state and split space
    /// (the least of the bounds its search prunes by, before any placement); None if no split
    /// is valid. Same split-space arguments as `plan` (#365). With `limit`, each split whose
    /// cheap bound is below it also takes the capacity-aware LP relaxation of its placement in
    /// `mode` (`CostModel::tpot_floor_within`): still a lower bound, and much tighter when
    /// weights spill to a slow tier. With `eval_states_json` (a JSON list of states), each
    /// split is bounded at those states instead, keeping the least.
    #[pyo3(signature = (base_plan_json, state_json, devices, groups = vec![1], engines = vec![],
                        redundant_per_rank = vec![0], uneven_pp = true, exact_pp = false,
                        knobs = vec![], mode = "engine", limit = None,
                        eval_states_json = None))]
    #[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)] // PyO3 owns the lists
    fn tpot_floor(
        &self,
        py: Python<'_>,
        base_plan_json: &str,
        state_json: &str,
        devices: u32,
        groups: Vec<u32>,
        engines: Vec<String>,
        redundant_per_rank: Vec<u32>,
        uneven_pp: bool,
        exact_pp: bool,
        knobs: Vec<String>,
        mode: &str,
        limit: Option<f64>,
        eval_states_json: Option<&str>,
    ) -> PyResult<Option<f64>> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let mode_v = match mode {
            "hal" => Mode::Hal,
            "engine" => Mode::Engine,
            other => return Err(PyValueError::new_err(format!("unknown mode {other:?}"))),
        };
        let base: Plan = serde_json::from_str(base_plan_json).map_err(|e| bad(&e))?;
        let state: State = serde_json::from_str(state_json).map_err(|e| bad(&e))?;
        let stages = if exact_pp {
            Stages::Exact
        } else if uneven_pp {
            Stages::Rebalanced
        } else {
            Stages::Even
        };
        let targets = engines
            .iter()
            .map(|e| {
                let engine = lamport_core::engine::Engine::parse(e).map_err(|e| bad(&e))?;
                lamport_core::profile::EngineTarget::new(engine, &self.spec, self.facts.clone())
                    .with_knobs(&knobs)
                    .map_err(|e| bad(&e))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let space = SplitSpace {
            groups,
            redundant_per_rank,
            stages,
            targets,
            ..SplitSpace::new(devices)
        };
        let cm = CostModel::new(&self.inv, &self.machine, self.calib.clone());
        let eval: Vec<State> = match eval_states_json {
            Some(j) => serde_json::from_str(j).map_err(|e| bad(&e))?,
            None => Vec::new(),
        };
        py.detach(|| cm.tpot_floor_within(&base, &state, &space, mode_v, limit, &eval))
            .map_err(|e| bad(&e))
    }

    #[pyo3(signature = (base_plan_json, state_json, devices, groups = vec![1], mode = "hal",
                        tpot_target_s = None, with_export = false, engines = vec![],
                        max_model_len = None, usd_per_device_hour = None,
                        workload_sha256 = None, redundant_per_rank = vec![0],
                        uneven_pp = true, launch_options_json = None,
                        images_per_request = 0.0, exact_pp = false, knobs = vec![],
                        serving_lengths = None))]
    // PyO3 extracts Python lists as owned Vecs.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::needless_pass_by_value
    )]
    fn plan(
        &self,
        py: Python<'_>,
        base_plan_json: &str,
        state_json: &str,
        devices: u32,
        groups: Vec<u32>,
        mode: &str,
        tpot_target_s: Option<f64>,
        with_export: bool,
        engines: Vec<String>,
        max_model_len: Option<u32>,
        usd_per_device_hour: Option<f64>,
        workload_sha256: Option<String>,
        redundant_per_rank: Vec<u32>,
        uneven_pp: bool,
        launch_options_json: Option<&str>,
        images_per_request: f64,
        exact_pp: bool,
        knobs: Vec<String>,
        serving_lengths: Option<(u64, f64)>,
    ) -> PyResult<Option<String>> {
        let key = plan_cache_enabled().then(|| {
            format!(
                "{}\u{0}{:?}\u{0}{:?}",
                self.fingerprint,
                (
                    base_plan_json,
                    state_json,
                    devices,
                    &groups,
                    mode,
                    tpot_target_s,
                    with_export,
                    &engines,
                    max_model_len,
                ),
                (
                    usd_per_device_hour,
                    &workload_sha256,
                    &redundant_per_rank,
                    uneven_pp,
                    launch_options_json,
                    images_per_request,
                    exact_pp,
                    &knobs,
                    serving_lengths,
                ),
            )
        });
        if let Some(hit) = key.as_deref().and_then(plan_cache_get) {
            return Ok(hit);
        }
        let out = self.plan_uncached(
            py,
            base_plan_json,
            state_json,
            devices,
            groups,
            mode,
            tpot_target_s,
            with_export,
            engines,
            max_model_len,
            usd_per_device_hour,
            workload_sha256,
            redundant_per_rank,
            uneven_pp,
            launch_options_json,
            images_per_request,
            exact_pp,
            knobs,
            serving_lengths,
        )?;
        if let Some(key) = key {
            plan_cache_put(key, out.as_deref());
        }
        Ok(out)
    }

    /// Why `engine` (`"vllm"` or `"sglang"`) refuses the split in `plan_json`, as a JSON list of
    /// messages (rule id, module, source); `[]` when the engine accepts it, judged by the
    /// engine's embedded profile (`profile::EngineTarget`).
    fn engine_refusals(&self, engine: &str, plan_json: &str) -> PyResult<String> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let engine = lamport_core::engine::Engine::parse(engine).map_err(|e| bad(&e))?;
        let plan: Plan = serde_json::from_str(plan_json).map_err(|e| bad(&e))?;
        let target =
            lamport_core::profile::EngineTarget::new(engine, &self.spec, self.facts.clone());
        serde_json::to_string(&target.refusals(&plan)).map_err(|e| bad(&e))
    }

    /// The model's whole-unit TP dimensions (`Inventory::tp_units`), as JSON
    /// `[[what, count, replicable, without_ep], ...]`, for parity with the Python reference.
    fn tp_units(&self) -> String {
        let units: Vec<_> = self
            .inv
            .tp_units
            .iter()
            .map(|u| (u.what, u.count, u.replicable, u.without_ep))
            .collect();
        serde_json::to_string(&units).unwrap_or_default()
    }

    /// The same cost model on one half of every layer, for attention-FFN disaggregation:
    /// `"attention"` (attention, norms, KV, embedding and LM head) or `"ffn"` (dense MLP,
    /// experts and router). Every method then plans and costs that half alone.
    fn part(&self, part: &str) -> PyResult<Self> {
        let p = match part {
            "attention" => Part::Attention,
            "ffn" => Part::Ffn,
            "encoder" => Part::Encoder,
            "text" => Part::Text,
            other => {
                return Err(PyValueError::new_err(format!(
                    "part must be \"attention\", \"ffn\", \"encoder\" or \"text\", not \
                     {other:?}"
                )));
            }
        };
        Ok(Self {
            inv: self.inv.part(p),
            spec: self.spec.clone(),
            facts: self.facts.clone(),
            machine: self.machine.clone(),
            calib: self.calib.clone(),
            machine_sha256: self.machine_sha256.clone(),
            model_name: format!("{}#{part}", self.model_name),
            config_sha256: self.config_sha256.clone(),
            calibration: self.calibration.clone(),
            draft: if p == Part::Ffn {
                None
            } else {
                self.draft.clone()
            },
            fingerprint: hex_sha256(format!("{}#{part}", self.fingerprint).as_bytes()),
        })
    }

    /// The planner state for a `workload-v1` file and this model, as JSON
    /// `{"state", "sha256", "tpot_target_s"}` (`workload.rs`).
    ///
    /// With `kv_probability`, the state carries a `kv_reserve`: KV capacity is sized so a
    /// batch of independent requests fits on a step with that probability.
    #[pyo3(signature = (path, kv_probability = None))]
    fn workload_state(&self, path: &str, kv_probability: Option<f64>) -> PyResult<String> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let loaded = lamport_core::workload::Workload::load(path).map_err(|e| bad(&e))?;
        let moe = self
            .inv
            .layers
            .iter()
            .find_map(|l| l.moe.as_ref().map(|m| (m.experts, m.top_k)));
        let mut state = loaded.workload.state(moe).map_err(|e| bad(&e))?;
        if let Some(p) = kv_probability {
            state.kv_reserve = Some(loaded.workload.kv_reserve(p).map_err(|e| bad(&e))?);
        }
        let (prompt, output) = loaded.workload.mean_lengths();
        json(&serde_json::json!({
            "state": state,
            "sha256": loaded.sha256,
            "tpot_target_s": loaded.workload.tpot_target_ms.map(|t| t / 1e3),
            "images_per_request": loaded.workload.images_per_request.unwrap_or(0.0),
            "mean_prompt_tokens": prompt,
            "mean_output_tokens": output,
            "prefix_cache": loaded.workload.prefix_cache.is_some(),
        }))
    }

    /// Analysis of one plan at one state (`analysis.rs`): bottleneck breakdown, streaming
    /// bounds, unloaded TTFT, goodput and cost, as JSON.
    #[pyo3(signature = (plan_json, state_json, hal = false, tpot_target_s = None,
                        usd_per_device_hour = None, images_per_request = 0.0))]
    fn analyse(
        &self,
        plan_json: &str,
        state_json: &str,
        hal: bool,
        tpot_target_s: Option<f64>,
        usd_per_device_hour: Option<f64>,
        images_per_request: f64,
    ) -> PyResult<String> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let plan: Plan = serde_json::from_str(plan_json).map_err(|e| bad(&e))?;
        let state: State = serde_json::from_str(state_json).map_err(|e| bad(&e))?;
        let cm = CostModel::new(&self.inv, &self.machine, self.calib.clone());
        let step = cm.step(&plan, &state, hal).map_err(|e| bad(&e))?;
        let a = lamport_core::analysis::Analysis::build(
            &cm,
            &plan,
            &state,
            &step,
            hal,
            lamport_core::analysis::Options {
                tpot_target_s,
                usd_per_device_hour,
                images_per_request,
            },
        )
        .map_err(|e| bad(&e))?;
        json(&a)
    }

    /// Pipeline cycle time of one step, seconds (no JSON result: for simulators' inner loops).
    #[pyo3(signature = (plan_json, state_json, hal = false))]
    fn cycle(&self, plan_json: &str, state_json: &str, hal: bool) -> PyResult<f64> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let plan: Plan = serde_json::from_str(plan_json).map_err(|e| bad(&e))?;
        let state: State = serde_json::from_str(state_json).map_err(|e| bad(&e))?;
        let r = CostModel::new(&self.inv, &self.machine, self.calib.clone())
            .step(&plan, &state, hal)
            .map_err(|e| bad(&e))?;
        Ok(r.cycle)
    }
}

/// Native core of the `lamport` package.
#[pymodule]
#[pyo3(name = "_core")]
fn core_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", lamport_core::VERSION)?;
    m.add_function(wrap_pyfunction!(load_machine, m)?)?;
    m.add_function(wrap_pyfunction!(check_machine, m)?)?;
    m.add_function(wrap_pyfunction!(load_workload, m)?)?;
    m.add_function(wrap_pyfunction!(load_prices, m)?)?;
    m.add_function(wrap_pyfunction!(validate_deployment, m)?)?;
    m.add_function(wrap_pyfunction!(clear_plan_cache, m)?)?;
    m.add_function(wrap_pyfunction!(load_calibration, m)?)?;
    m.add_function(wrap_pyfunction!(machine_schema, m)?)?;
    m.add_function(wrap_pyfunction!(parse_quantity, m)?)?;
    m.add_function(wrap_pyfunction!(model_spec, m)?)?;
    m.add_function(wrap_pyfunction!(legality, m)?)?;
    m.add_function(wrap_pyfunction!(step, m)?)?;
    m.add_class::<PyCostModel>()?;
    m.add_function(wrap_pyfunction!(calibrate_kit, m)?)?;
    m.add_function(wrap_pyfunction!(calibrate_fit, m)?)?;
    m.add_function(wrap_pyfunction!(solve_graph, m)?)?;
    Ok(())
}

impl PyCostModel {
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::needless_pass_by_value
    )]
    fn plan_uncached(
        &self,
        py: Python<'_>,
        base_plan_json: &str,
        state_json: &str,
        devices: u32,
        groups: Vec<u32>,
        mode: &str,
        tpot_target_s: Option<f64>,
        with_export: bool,
        engines: Vec<String>,
        max_model_len: Option<u32>,
        usd_per_device_hour: Option<f64>,
        workload_sha256: Option<String>,
        redundant_per_rank: Vec<u32>,
        uneven_pp: bool,
        launch_options_json: Option<&str>,
        images_per_request: f64,
        exact_pp: bool,
        knobs: Vec<String>,
        serving_lengths: Option<(u64, f64)>,
    ) -> PyResult<Option<String>> {
        use lamport_core::plan::{PlanExport, PlanIr, Provenance, Workload};
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let base: Plan = serde_json::from_str(base_plan_json).map_err(|e| bad(&e))?;
        let state: State = serde_json::from_str(state_json).map_err(|e| bad(&e))?;
        let mode_v = match mode {
            "hal" => Mode::Hal,
            "engine" => Mode::Engine,
            other => return Err(PyValueError::new_err(format!("unknown mode {other:?}"))),
        };
        let stages = if exact_pp {
            Stages::Exact
        } else if uneven_pp {
            Stages::Rebalanced
        } else {
            Stages::Even
        };
        let stages_desc = match stages {
            Stages::Exact => "every stage partition (exact)",
            Stages::Rebalanced => "even stages, rebalanced",
            Stages::Even => "even stages",
        };
        let ranking = if serving_lengths.is_some() {
            ", ranked by decode plus prompt reading"
        } else {
            ""
        };
        let space_desc = format!(
            "tp x dp x pp over {devices} devices, EP allowed for MoE, G in {groups:?}, mode {mode}, {stages_desc}{ranking}"
        );
        let targets = engines
            .iter()
            .map(|e| {
                let engine = lamport_core::engine::Engine::parse(e).map_err(|e| bad(&e))?;
                if knobs.iter().any(|k| k == "text_only") && images_per_request > 0.0 {
                    return Err(PyValueError::new_err(
                        "knob text_only: the engine would refuse image input, but the workload \
                         sends images",
                    ));
                }
                lamport_core::profile::EngineTarget::new(engine, &self.spec, self.facts.clone())
                    .with_knobs(&knobs)
                    .map_err(|e| bad(&e))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let space = SplitSpace {
            groups,
            redundant_per_rank,
            stages,
            targets: targets.clone(),
            ..SplitSpace::new(devices)
        };
        let cm = CostModel::new(&self.inv, &self.machine, self.calib.clone());
        // The search is pure Rust: release the GIL so callers can plan machines in parallel.
        let reads = serving_lengths.map(|(prompt_tokens, output_tokens)| PromptReads {
            prompt_tokens,
            output_tokens,
            images: images_per_request,
        });
        let r = py
            .detach(|| match &reads {
                Some(reads) => {
                    cm.search_serving(&base, &state, &space, mode_v, DEFAULT_TIE_BAND, reads)
                }
                None => cm
                    .search_with_ties(&base, &state, &space, mode_v, true, DEFAULT_TIE_BAND)
                    .map(ServingResult::from),
            })
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let split = |p: &Plan| {
            serde_json::json!({
                "tp": p.tp, "dp": p.dp, "pp": p.pp, "expert_parallel": p.expert_parallel,
                "groups_in_flight": p.groups_in_flight,
            })
        };
        let ties: Vec<serde_json::Value> = r
            .ties
            .iter()
            .map(|t| {
                let mut tie = split(&t.placed.plan);
                tie["tpot_s"] = t.placed.step.tpot.into();
                if reads.is_some() {
                    tie["serving_tpot_s"] = t.tpot_s.into();
                }
                tie
            })
            .collect();
        let Some(Served {
            placed: best,
            read_s,
            tpot_s: serving_tpot,
        }) = r.best
        else {
            return Ok(None);
        };
        let serving = reads.map(|reads| {
            serde_json::json!({
                "prompt_tokens": reads.prompt_tokens, "output_tokens": reads.output_tokens,
                "read_s": read_s, "tpot_s": serving_tpot,
                "throughput_tok_s": best.step.throughput * best.step.tpot / serving_tpot,
                "decode_choice": r.decode_choice.as_ref().map(split),
            })
        });
        let n = state.contexts.len();
        #[allow(clippy::cast_precision_loss)]
        let mean_context = if n == 0 {
            0.0
        } else {
            state.contexts.iter().sum::<f64>() / n as f64
        };
        // The tighter of the cheap bound and the capacity-aware LP relaxation.
        let cheap = cm.split_bound(&best.plan, &state).map_err(|e| bad(&e))?;
        let lp = cm
            .lp_bound(&best.plan, &state, mode_v)
            .map_err(|e| bad(&e))?;
        let bound = lp.map_or(cheap, |b| b.max(cheap));
        let provenance = Provenance {
            lamport_version: lamport_core::VERSION.to_owned(),
            machine: self.machine.name.clone(),
            machine_sha256: self.machine_sha256.clone(),
            model: self.model_name.clone(),
            config_sha256: self.config_sha256.clone(),
            calibration: self.calibration.clone(),
            engine: None,
            workload: Workload {
                concurrency: u32::try_from(n).unwrap_or(u32::MAX),
                mean_context,
                tpot_target_s,
                file_sha256: workload_sha256,
            },
            split_space: Some(space_desc),
            bound: Some(lamport_core::plan::BoundGap {
                tpot_bound_s: bound,
                gap: best.step.tpot / bound,
                placement_mip_gap: (best.mip_gap > 0.0).then_some(best.mip_gap),
            }),
        };
        let mut ir = PlanIr::build(&cm, &best.plan, &best.step, provenance).map_err(|e| bad(&e))?;
        if state.spec_k > 0 {
            let placement = best
                .plan
                .placement
                .get("draft")
                .or(best.plan.default_placement.as_ref())
                .cloned()
                .unwrap_or_default();
            ir.speculative = Some(lamport_core::plan::Speculative {
                draft_tokens: state.spec_k,
                acceptance: state.acceptance.clone(),
                tokens_per_step: state.tokens_per_step().map_err(|e| bad(&e))?,
                drafter: self
                    .draft
                    .as_ref()
                    .map_or_else(|| "mtp".to_owned(), |(name, _)| name.clone()),
                draft_config_sha256: self.draft.as_ref().map(|(_, sha)| sha.clone()),
                placement,
            });
        }
        let gs = lamport_core::cost::search::group_state(&state, &best.plan);
        ir.analysis = Some(
            lamport_core::analysis::Analysis::build(
                &cm,
                &best.plan,
                &gs,
                &best.step,
                mode_v == Mode::Hal,
                lamport_core::analysis::Options {
                    tpot_target_s,
                    usd_per_device_hour,
                    images_per_request,
                },
            )
            .map_err(|e| bad(&e))?,
        );
        let export = if with_export {
            Some(PlanExport::from_ir(&cm, &ir, &best.plan, &gs).map_err(|e| bad(&e))?)
        } else {
            None
        };
        let mut opts: lamport_core::engine::LaunchOptions = match launch_options_json {
            Some(j) => serde_json::from_str(j).map_err(|e| bad(&e))?,
            None => lamport_core::engine::LaunchOptions::default(),
        };
        opts.max_model_len = opts.max_model_len.or(max_model_len);
        let engine_groups = engines
            .iter()
            .zip(&targets)
            .map(|(engine, target)| {
                Ok((
                    engine.clone(),
                    target
                        .sharding_groups(&best.plan)
                        .map_err(PyValueError::new_err)?,
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        let mut launch = serde_json::Map::new();
        for (e, target) in engines.iter().zip(&targets) {
            ir.targets.insert(e.clone(), target.verdict(&best.plan));
        }
        for (e, target) in engines.into_iter().zip(&targets) {
            let l = lamport_core::engine::EngineLaunch::build(&cm, &best.plan, &ir, target, &opts)
                .map_err(|e| bad(&e))?;
            launch.insert(e, serde_json::to_value(l).map_err(|e| bad(&e))?);
        }
        let mut out = serde_json::json!({
            "ir": ir, "export": export, "launch": launch, "plan": best.plan,
            "search": {"candidates": r.candidates, "placed": r.placed, "pruned": r.pruned},
            "engine_groups": engine_groups,
            "ties": {"band": DEFAULT_TIE_BAND, "plans": ties}
        });
        if let Some(serving) = serving {
            out["serving"] = serving;
        }
        json(&out).map(Some)
    }
}
