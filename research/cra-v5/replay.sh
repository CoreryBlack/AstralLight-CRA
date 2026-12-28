#!/usr/bin/env bash
# Run in the workspace root. NEW is created once and never reused.
set -euo pipefail
base="${1:?root with V3 and V4 experiments, or archive}"
new="${2:?new output directory}"
mkdir -p "$(dirname "$new")"
mkdir "$new"
if [[ "$base" == archive ]]; then
  shasum -a 256 -c experiments/verification/cra-v5/freeze.sha256
  base="$new/v4"
  mkdir "$base"
  tar -xzf experiments/runs/cra-v5/baseline/v4.tar.gz -C "$base"
  (cd "$base"; shasum -a 256 -c experiments/verification/cra-v5/{v4-files,v4-code}.sha256 > baseline-checks.txt)
fi
cargo build --release --locked -p cra-general --example primary_four
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
for s in 11 23 37; do
  mkdir -p "$new/snapshots/$s"
  for arm in parent uniform focus located random cpu; do
    "$exe" internal shared residual paths trace collect \
      "$base/experiments/runs/cra-primary-four-v3" \
      "$base/experiments/runs/cra-primary-four-v4" \
      "$base/experiments/verification/cra-primary-four-v4" \
      "$new/snapshots/$s/$arm" "$s" "$arm"
  done
done
"$exe" internal shared residual paths trace measure "$new/snapshots" "$new/transitions.jsonl" > "$new/results.json"
