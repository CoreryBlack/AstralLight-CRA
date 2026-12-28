#!/usr/bin/env bash
set -euo pipefail
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
base=experiments/runs/cra-primary-four-v1
dir="${1:?choose a new run directory}"
mkdir "$dir"
pids=()
for seed in 11 23 37; do
  if [[ $seed == 11 ]]; then
    parent="$base/seed11/sft.ckpt"
  else
    parent="$base/replica-$seed/base/sft.ckpt"
  fi
  "$exe" internal train "$parent" "$dir/$seed" "$seed" > "$dir/$seed.jsonl" &
  pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"

