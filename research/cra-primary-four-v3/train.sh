#!/usr/bin/env bash
# Run from the workspace root after building the release example.
set -euo pipefail
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
prior="${1:?directory with the V2 joint and robust/feedback files}"
out="${2:?new run directory}"
mkdir "$out"
pids=()
for s in 11 23 37; do
  (
    base="$out/$s"
    "$exe" internal shared train "$prior/$s/joint.ckpt" "$prior/$s/robust/feedback.json" "$base" "$s" > "$out/$s-training.jsonl"
    for branch in live near; do
      "$exe" internal shared residual train "$base/guided.ckpt" "$base/$branch" "$branch" > "$base/$branch-training.jsonl"
    done
    "$exe" internal shared residual continue "$base/live/model.ckpt" "$base/continued" > "$base/continued-training.jsonl"
    "$exe" internal shared residual fit-gate "$base/continued/model.ckpt" "$base/judges" "$s" > "$base/judges-training.jsonl"
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
