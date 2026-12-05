//! Python bindings for `lamport-core`, exposed as `lamport._core`.
//!
//! The boundary is coarse: each call does a whole unit of work (load a file, run a search) and
//! exchanges JSON, never per-element calls (engineering principles §2).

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
    Ok(())
}
