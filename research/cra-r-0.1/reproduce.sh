#!/bin/bash
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd -P)
cd -- "$root"
unset PYTHONPATH PYTHONHOME
export TMPDIR="$root/tmp" CRA_TEST_CHECKPOINTS="$root/checkpoints"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=0
export CARGO_HOME="$root/tmp/cargo-home" CARGO_TARGET_DIR="$root/tmp/cargo-target"
export UV_NO_CONFIG=1 UV_CACHE_DIR="$root/tmp/uv-cache"
mkdir -p "$TMPDIR" "$CRA_TEST_CHECKPOINTS" "$CARGO_HOME" "$CARGO_TARGET_DIR" "$UV_CACHE_DIR"

run() {
  local status before
  before=$SECONDS
  printf '\nstart=%s cwd=%s command=' "$(date -u +%FT%TZ)" "$PWD"
  printf '%q ' "$@"
  printf '\n'
  if "$@"; then status=0; else status=$?; fi
  printf 'end=%s elapsed_s=%s exit=%s\n' "$(date -u +%FT%TZ)" "$((SECONDS-before))" "$status"
  return "$status"
}

run .venv/bin/python --version
run uv pip check --offline --python "$root/.venv/bin/python"
run cargo --version
run cargo fmt --manifest-path rust-reference/Cargo.toml -- --check
run cargo test --offline --locked --manifest-path rust-reference/Cargo.toml
run .venv/bin/python -B -m unittest discover -s tests -v
