# harmonies-bot

Public solo repo (`miles2542/harmonies-bot`). Clean-slate v2 rebuild of a Harmonies rules engine and read-only Board Game Arena (BGA) advisor. Previous heuristic v1 lives on branch `archive/legacy-v1`.

## Constraints & Overrides

- **Read-only Fair-Play invariant:** Any browser integration or live BGA probe only observes state and displays advice. Never click DOM elements, submit forms, dispatch synthetic events, or send BGA game actions.
- **Public repository:** Keep secrets, personal identifiers, local machine paths, and private captures out of tracked files. Store local captures, replays, and trained weights in gitignored directories (`captures/`, `replays/`, `weights/`, `models/`). Keep local continuity state (e.g., `.scratch/PROJECT_TRACKER.md`) and repo-local workflow overrides in gitignored `.scratch/`.
- **Zero-dependency portable core:** Keep `crates/harmonies-core` at zero external dependencies with `#![forbid(unused_must_use)]`, free of `std::time`, `std::env`, `rayon`, `serde_json`, OS, or filesystem calls so it compiles identically for native and `wasm32-unknown-unknown`.
- **Workspace isolation for Python bindings:** `crates/harmonies-py` stays in `[workspace].exclude` with its own `[workspace]` table so `cargo test --workspace` succeeds without Python dev headers.
- **Branch & merge workflow:** Work on feature/chore branches off `main` and merge via squash-merged pull requests; do not push directly to `main`. Split non-trivial PRs into logical, atomic commits by concern (e.g., geometry/board, card catalog, scoring, state/simulator, CLI/tests) rather than a single monolithic commit; trivial single-concern PRs stay single-commit.
- **Iterative improvement discipline:** Evaluate changes quantitatively against real benchmarks and held-out high-Elo human replays, profile before optimizing, and replace components when a new approach proves measurably stronger. Never compare incompatible metrics across architectures (e.g., raw simulator micro-steps vs. legacy macro-turn search nodes).

## Where Code Lives

- `crates/harmonies-core/` — Pure rules, scoring, and engine core (zero deps, `wasm32`-clean).
- `crates/harmonies-cli/` — Native CLI binary (`harmonies-core`, `serde`, `serde_json`).
- `crates/harmonies-wasm/` — `wasm-bindgen` (`=0.2.130`) `cdylib`/`rlib` target.
- `crates/harmonies-py/` — Standalone PyO3 + NumPy + Rayon crate (`abi3-py311`, `extension-module` feature).
- `fixtures/score_parity/` — Temporary Side A final-score smoke oracle (note: stores 25 rectangular `5x5` cells with `(1, 4)` and `(3, 4)` always empty; Side A itself is 23 hexes) until raw BGA replay fixtures replace it.

## Build, Test & Verify

- `cargo check --workspace` — Checks `harmonies-core`, `harmonies-cli`, and `harmonies-wasm` (excludes `harmonies-py`).
- `cargo test --workspace` — Runs Rust workspace unit tests without Python dev headers.
- `cargo check -p harmonies-core --target wasm32-unknown-unknown` — Verifies `wasm32` cleanliness of the core crate.
- Python tooling (when added) is managed via `uv` using `pyproject.toml`.

## Context Pointers

- Rules, stacking states (15 states; Buildings max height 2), scoring, Nature's Spirit table (`33..=42`), Solo mode, and pending BGA parity items: read `docs/GAME_RULES.md` before implementing rules, board geometry, scoring, or BGA parsers.
- Card patterns and Spirit scoring strings: read `docs/cards_database.json` when encoding or verifying card definitions (`colors` arrays are top-to-bottom; `[6, 7]` denotes any legal Building).
- Official rulebook (primary source if `docs/GAME_RULES.md` appears ambiguous): `docs/LIBELLUD_HARMONIES_RULES_EN-1 (downloaded from BGA).pdf`.
- Card art sprite sheet (visual cross-check for patterns and Solo Spirit icons): `docs/animalCards.webp`.
- Legacy v1 implementation (reference only; do not copy its architecture or assumptions): git branch `archive/legacy-v1`.
