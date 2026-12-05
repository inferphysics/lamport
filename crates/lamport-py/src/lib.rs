//! Python bindings for `lamport-core`, exposed as `lamport._core`.
//!
//! The boundary is coarse: each call does a whole unit of work (load a file, run a search) and
//! exchanges JSON, never per-element calls (engineering principles §2).

use lamport_core::cost::placement::Mode;
use lamport_core::cost::search::SplitSpace;
use lamport_core::cost::{Calib, CostModel, Inventory, Plan, State};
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

/// A cost model loaded once and evaluated many times (simulators, searches).
#[pyclass(name = "CostModel", module = "lamport._core", frozen)]
struct PyCostModel {
    inv: Inventory,
    machine: Machine,
    calib: Calib,
}

#[pymethods]
impl PyCostModel {
    #[new]
    #[pyo3(signature = (config_path, machine_path, calib_json = "{}"))]
    fn new(config_path: &str, machine_path: &str, calib_json: &str) -> PyResult<Self> {
        let bad = |e: &dyn std::fmt::Display| PyValueError::new_err(e.to_string());
        let spec = ModelSpec::from_hf_config_path(config_path).map_err(|e| bad(&e))?;
        let machine = Machine::load(machine_path)
            .map_err(|e| to_py_err(&e))?
            .machine;
        let calib: Calib = serde_json::from_str(calib_json).map_err(|e| bad(&e))?;
        Ok(Self {
            inv: Inventory::from_spec(&spec),
            machine,
            calib,
        })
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

    /// Search the split space of `devices` for the lowest-TPOT plan with optimal placement.
    /// Returns JSON `{"best": {"plan","step","objective_s"} | null, "candidates", "placed",
    /// "pruned"}`.
    #[pyo3(signature = (base_plan_json, state_json, devices, groups = vec![1], mode = "hal", prune = true))]
    fn search(
        &self,
        base_plan_json: &str,
        state_json: &str,
        devices: u32,
        groups: Vec<u32>,
        mode: &str,
        prune: bool,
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
        let cm = CostModel::new(&self.inv, &self.machine, self.calib.clone());
        let r = cm
            .search(&base, &state, &space, mode, prune)
            .map_err(|e| bad(&e))?;
        let best = r.best.map(|p| {
            serde_json::json!({
                "plan": p.plan, "step": p.step, "objective_s": p.objective_s
            })
        });
        json(&serde_json::json!({
            "best": best, "candidates": r.candidates, "placed": r.placed, "pruned": r.pruned
        }))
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
    m.add_function(wrap_pyfunction!(machine_schema, m)?)?;
    m.add_function(wrap_pyfunction!(parse_quantity, m)?)?;
    m.add_function(wrap_pyfunction!(model_spec, m)?)?;
    m.add_function(wrap_pyfunction!(step, m)?)?;
    m.add_class::<PyCostModel>()?;
    Ok(())
}
