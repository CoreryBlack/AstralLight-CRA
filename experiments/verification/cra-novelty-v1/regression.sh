#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
root=${1:?paired run directory}
b=target/release/examples
export CRA_OLD_PAPER=experiments/verification/cra-number-dynamics-v1/grade
for arm in N; do
    trial=$root/$arm
    "$b/fold" "$trial" predict
    python3 experiments/verification/cra-fold-v1/score.py "$trial" > "$trial/summary.json"
    "$b/duration" retain "$trial" "$trial/old" adaptive
    "$b/duration" paper "$trial" "$trial/paper" adaptive
    "$b/reversible" "$trial/check" retest "$trial"
    (cd "$trial" && shasum -a 256 -c -) < experiments/verification/cra-novelty-v1/regression.sha256
    echo "$arm 15 regression files identical"
done
