mod eval_bridge;
mod vec_env;

use harmonies_core::{
    HEX_COUNT, MAX_HEXES, NEIGHBORS, NO_HEX, NUM_SIDES, OBS_CARD_VOCAB, OBS_STATIC_CARD_PROP_DIM,
    STATIC_CARD_PROPS_V1,
};
use numpy::{PyArray1, PyArray2, PyArray3, PyArrayMethods};
use pyo3::prelude::*;

use eval_bridge::{
    extract_replay_dataset, rust_arena_eval, rust_eval_human_replays,
    rust_generate_reanalyze_batch, rust_search_advise_from_seed,
};
use vec_env::{rust_hrm1_forward_batch, HarmoniesVecEnv};

#[pyfunction]
fn core_version() -> &'static str {
    harmonies_core::CRATE_VERSION
}

/// Returns the static `[73, 22]` card property table from `harmonies-core` (`row 0` = empty).
#[pyfunction]
fn static_card_props_v1<'py>(py: Python<'py>) -> PyResult<Py<PyArray2<f32>>> {
    let mut flat = Vec::with_capacity(OBS_CARD_VOCAB * OBS_STATIC_CARD_PROP_DIM);
    for row in &STATIC_CARD_PROPS_V1 {
        flat.extend_from_slice(row);
    }
    Ok(PyArray1::from_vec(py, flat)
        .reshape([OBS_CARD_VOCAB, OBS_STATIC_CARD_PROP_DIM])?
        .unbind())
}

/// Returns the `[4, 26, 6]` hex neighbor table from `harmonies-core` (`-1` for missing neighbors).
#[pyfunction]
fn neighbors_table<'py>(py: Python<'py>) -> PyResult<Py<PyArray3<i32>>> {
    let mut flat = Vec::with_capacity(NUM_SIDES * MAX_HEXES * 6);
    for side in 0..NUM_SIDES {
        for h in 0..MAX_HEXES {
            for d in 0..6 {
                let nb = NEIGHBORS[side][h][d];
                flat.push(if nb == NO_HEX { -1 } else { nb as i32 });
            }
        }
    }
    Ok(PyArray1::from_vec(py, flat)
        .reshape([NUM_SIDES, MAX_HEXES, 6])?
        .unbind())
}

/// Returns `[23, 25, 26, 25]` active hex counts for BoardSides A..D.
#[pyfunction]
fn hex_counts() -> [usize; NUM_SIDES] {
    HEX_COUNT
}

#[pymodule]
fn harmonies_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add_function(wrap_pyfunction!(static_card_props_v1, m)?)?;
    m.add_function(wrap_pyfunction!(neighbors_table, m)?)?;
    m.add_function(wrap_pyfunction!(hex_counts, m)?)?;
    m.add_function(wrap_pyfunction!(rust_hrm1_forward_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rust_arena_eval, m)?)?;
    m.add_function(wrap_pyfunction!(rust_search_advise_from_seed, m)?)?;
    m.add_function(wrap_pyfunction!(rust_eval_human_replays, m)?)?;
    m.add_function(wrap_pyfunction!(extract_replay_dataset, m)?)?;
    m.add_function(wrap_pyfunction!(rust_generate_reanalyze_batch, m)?)?;
    m.add_class::<HarmoniesVecEnv>()?;
    Ok(())
}
