#!/usr/bin/env bash
set -euo pipefail
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
parent="${1:?V3 run}"
run="${2:?new V4 run directory}"
mkdir "$run"
for seed in 11 23 37; do
    src="$parent/$seed/judges/gate.ckpt"
    "$exe" internal shared residual paths bench "$src" > "$run/$seed-bench.json"
    "$exe" internal shared residual paths train "$src" "$run/$seed" "$seed"
done
for seed in 11 23 37; do
    "$exe" internal shared residual paths calibrate "$parent/$seed/judges/gate.ckpt" "$run/$seed"
done
