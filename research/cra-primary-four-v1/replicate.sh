#!/usr/bin/env bash
set -euo pipefail
# Run from the workspace root. Never replace an earlier run.
seed="${1:?supply a numeric seed}"
[[ "$seed" =~ ^[0-9]+$ ]] || exit 2
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
root="experiments/runs/cra-primary-four-v1/replica-$seed"
mkdir -p "$(dirname "$root")"
mkdir "$root"
"$exe" train "$root/base" 120 "$seed" > "$root/train.jsonl"
for mode in demo rl; do
  "$exe" post "$mode" "$root/base/sft.ckpt" "$root/$mode" 30 > "$root/$mode.jsonl"
done
for pair in initial:base/initial sft:base/sft demo:demo/end rl:rl/end; do
  for split in train dev test transfer; do
    "$exe" eval "$root/${pair#*:}.ckpt" "$split" > "$root/${pair%:*}-$split.json"
  done
done
(cd "$root" && shasum -a 256 base/initial.ckpt base/sft.ckpt demo/end.ckpt rl/end.ckpt > checkpoints.sha256)
for split in train dev test transfer; do
  "$exe" review "$root/rl/end.ckpt" experiments/verification/cra-primary-four-v1/relations.json "$split" > "$root/relations-$split.json"
done
