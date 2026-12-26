use pyo3::prelude::*;

#[pyfunction]
fn core_version() -> &'static str {
    harmonies_core::CRATE_VERSION
}

#[pymodule]
fn harmonies_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    Ok(())
}
