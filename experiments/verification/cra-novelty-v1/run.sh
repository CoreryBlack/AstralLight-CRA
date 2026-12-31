#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
root=${1:?new output}
v=experiments/verification/cra-novelty-v1
b=target/release/examples
mkdir -p "$root/N"
cargo build --release -p cra-general --offline --locked --example novelty --example fold --example duration --example reversible --example genesis
"$b/novelty" train "$root/N" >"$root/train.jsonl"
"$b/novelty" test "$root/N" 6 83941128 >"$root/results.jsonl"
python3 "$v/score.py" "$root/results.jsonl" >"$root/scores.txt"
bash "$v/regression.sh" "$root" >"$root/retention.log" 2>&1
bash "$v/compat.sh" "$root" >"$root/compat.log"
python3 "$v/audit.py" "$root" >"$root/audit.txt"
for file in train.jsonl results.jsonl scores.txt audit.txt; do
    cmp "$v/$file" "$root/$file"
done
cmp "$v/math.json" "$root/N/summary.json"
for seed in 101 211 307; do
    cmp "$v/archive-$seed.json" "$root/N/archive-$seed.json"
    cmp "$v/shuffled-$seed.json" "$root/N/shuffled-$seed.json"
done
echo 'CRA N replay and regression checks passed'
