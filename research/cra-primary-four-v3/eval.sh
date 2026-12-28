#!/usr/bin/env bash
# The V2 teacher file is deliberately absent from this interface.
set -euo pipefail
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
root="${1:?run directory}"
report="${2:?new report directory}"
mkdir "$report"
pids=()
for s in 11 23 37; do
  (
    src="$root/$s"
    dst="$report/$s"
    mkdir "$dst"
    cp "$root/$s-training.jsonl" "$dst/training.jsonl"
    cp "$src"/*-training.jsonl "$dst/"
    gzip -nc "$src/actions.jsonl" > "$dst/actions.jsonl.gz"
    (cd "$src" && shasum -a 256 ./*.ckpt ./*/*.ckpt) > "$dst/checkpoints.sha256"
    "$exe" internal shared credit "$src/guided.ckpt" > "$dst/credit.json"
    for branch in live near continued; do
      mkdir "$dst/$branch"
      cp "$src/$branch"/actions-*.json "$dst/$branch/"
    done
    for part in train dev test transfer fresh far sealed; do
      for arm in guided indirect solo; do
        "$exe" internal shared eval "$src/$arm.ckpt" "$part" > "$dst/$arm-$part.json"
      done
      for arm in live near continued; do
        "$exe" internal shared residual eval "$src/$arm/model.ckpt" "$part" > "$dst/$arm-$part.json"
      done
      for arm in gate shuffled; do
        "$exe" internal shared residual eval-gate "$src/judges/$arm.ckpt" "$part" > "$dst/$arm-$part.json"
      done
    done
    "$exe" internal shared residual audit "$src/judges/gate.ckpt" > "$dst/gate-audit.json"
  ) &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done
"$exe" internal shared report "$report" > "$report/summary.json"
