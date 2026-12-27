#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[run_cloud] Python: $(python3 --version)"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi

if ! command -v cargo >/dev/null 2>&1; then
  echo "[run_cloud] Installing Rust toolchain..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  export PATH="$HOME/.cargo/bin:$PATH"
fi

python3 -m pip install -q --upgrade pip maturin pytest numpy

WHEEL_DIR="$(mktemp -d)"
trap 'rm -rf "$WHEEL_DIR"' EXIT

echo "[run_cloud] Building harmonies-py release wheel..."
maturin build --release -m crates/harmonies-py/Cargo.toml --out "$WHEEL_DIR"
python3 -m pip install -q --no-deps --force-reinstall "$WHEEL_DIR"/harmonies_py-*.whl

echo "[run_cloud] Running quick sanity tests..."
python3 -m pytest -q crates/harmonies-py/tests/test_vec_env.py training/tests/test_hrm1_parity.py

echo "[run_cloud] Launching PPO trainer..."
exec python3 -m training.train_ppo "$@"
