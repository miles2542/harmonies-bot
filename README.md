# harmonies-bot

Clean-slate v2 rebuild of a read-only Board Game Arena (BGA) engine and advisor for **Harmonies**.

The previous heuristic prototype is preserved on branch `archive/legacy-v1`.

## Fair-Play Constraint

This project is strictly **read-only** against BGA: future browser integrations only observe visible state and display local analysis. They never click DOM elements, submit forms, dispatch synthetic events, or send game actions.

This repository is not affiliated with Board Game Arena or Libellud.

## Workspace Architecture

- `crates/harmonies-core` — Zero-dependency, `wasm32`-clean game rules, board state, scoring, and search core (`#![forbid(unused_must_use)]`).
- `crates/harmonies-cli` — Native CLI runner (`harmonies-core`, `serde`, `serde_json`).
- `crates/harmonies-wasm` — `wasm-bindgen` browser bridge (`cdylib`, `rlib`).
- `crates/harmonies-py` — Python bindings crate (`pyo3`, `numpy`, `rayon`) excluded from the root Cargo workspace so core builds and tests do not require Python dev headers.

## Reference Assets

- `docs/GAME_RULES.md` — Verified rules, legal stack states, scoring, Spirit card table, Solo mode, and pending BGA parity checks.
- `docs/cards_database.json` — Card catalog (`type_arg` `1..=42`).
- `docs/LIBELLUD_HARMONIES_RULES_EN-1 (downloaded from BGA).pdf` — Official rulebook.
- `docs/animalCards.webp` — Card art sprite sheet.
- `fixtures/score_parity/` — Temporary Side A final-score smoke oracle retained until raw BGA replay fixtures replace it.

## Quick Verification

```sh
cargo check --workspace
cargo test --workspace
cargo check -p harmonies-core --target wasm32-unknown-unknown
```

Python tooling uses `uv` with minimal configuration in `pyproject.toml`.

## License

Apache-2.0. See [LICENSE](LICENSE).
