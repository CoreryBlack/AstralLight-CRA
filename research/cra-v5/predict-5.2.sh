#!/usr/bin/env bash
# Only stdin reaches the observer. No arm, seed, fold, paths or labels.
set -euo pipefail
exe="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
obs="$2/observations"
mkdir "$3"
pred="$(cd "$3" && pwd)"
mode="${4:-infer}"
[[ "$mode" == infer || "$mode" == infer-own ]] || exit 2
cd "$obs"
for seed in 11 23 37; do
  {
    for s in 11 23 37; do
      if [[ "$mode" == infer && "$s" != "$seed" ]] || [[ "$mode" == infer-own && "$s" == "$seed" ]]; then
        cat "learn-$s.jsonl"
      fi
    done
    cat "hold-$seed.jsonl"
  } | "$exe" internal shared residual paths trace blind "$mode" > "$pred/$seed.json"
done
