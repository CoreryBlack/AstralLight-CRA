#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
root=${1:?output}
ref=experiments/verification/cra-novelty-v1/baseline
mkdir -p "$root/old-m"
for seed in 101 211 307; do
    cmp "$root/N/state-$seed.ckpt" "$ref/state-$seed.ckpt"
    cmp "$root/N/fold-$seed.ckpt" "$ref/fold-$seed.ckpt"
    cmp "$root/N/fold-$seed.json" "$ref/fold-$seed.json"
done
cp "$root"/N/{state-*.ckpt,fold-*.json} "$root/old-m/"
target/release/examples/genesis test "$root/old-m" 4 89172513 >"$root/old-m/results.jsonl"
cmp "$root/old-m/results.jsonl" experiments/verification/cra-genesis-v1/fresh/results.jsonl
echo 'M inherited checkpoint files and 11016 regression rows identical'
