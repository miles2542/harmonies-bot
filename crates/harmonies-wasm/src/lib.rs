use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub fn core_version() -> String {
    harmonies_core::CRATE_VERSION.to_owned()
}
