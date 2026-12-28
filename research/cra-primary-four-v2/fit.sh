#!/usr/bin/env bash
set -euo pipefail
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
root="${1:?training directory}"
for s in 11 23 37; do
 base="$root/$s"
 "$exe" internal fit "$base/joint.ckpt" "$base/single" "$s"
 "$exe" internal robust "$base/joint.ckpt" "$base/robust" "$s"
done
