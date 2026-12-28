#!/usr/bin/env bash
set -euo pipefail
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
parent="${1:?V3 run}"
run="${2:?V4 run}"
out="${3:?new destination}"
mkdir "$out"
pids=()
for seed in 11 23 37; do
 (
    src="$parent/$seed/judges/gate.ckpt"
    folder="$run/$seed"
    cp "$run/$seed-bench.json" "$out/"
    "$exe" internal shared residual paths eval "$src" "$folder" "$out/$seed"
    "$exe" internal shared residual paths diagnose "$src" "$seed" > "$out/$seed/diagnosis.json"
    "$exe" internal shared residual paths guard "$folder/located.ckpt" "$folder/located.policy.json" > "$out/$seed/guard.json"
    (cd "$folder" && shasum -a 256 ./*.ckpt ./*.policy.json) > "$out/$seed/artifacts.sha256"
 ) &
 pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
"$exe" internal shared residual paths report "$run" "$out" > "$out/summary.json"
