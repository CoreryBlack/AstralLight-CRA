#!/usr/bin/env bash
set -euo pipefail
cargo build --release --locked -p cra-general --example primary_four
src=crates/cra-general/examples/primary_four/internal/shared/residual/paths
clang -O3 -fobjc-arc -framework Foundation -framework Metal "$src/host.m" \
  -o "${CARGO_TARGET_DIR:-target}/release/examples/primary_four_metal"
