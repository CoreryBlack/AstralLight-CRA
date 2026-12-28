#!/usr/bin/env bash
# Run from the project root, or the unpacked V5.3 counterevidence bundle.
set -euo pipefail
work="${1:?new output directory}"
mode="${2:-observations}"
[[ "$mode" == observations || "$mode" == archive ]] || exit 2
mkdir -p "$(dirname "$work")"
mkdir "$work"
work=$(cd "$work" && pwd)
data=experiments/runs/cra-v5.3-doubt
r=experiments/verification/cra-v5.3-doubt
ref=experiments/verification/cra-v5
{
    shasum -a 256 -c "$ref/freeze.sha256" "$r"/{history,committed,repeated,scores,final}.sha256
    sed -e "s@  crates/.*/experience/doubt.rs@  $r/before-score.rs@" \
        -e "s@  crates/.*/experience/doubt/@  $r/first/@" "$r/plan.sha256" | shasum -a 256 -c -
    sed -e "s@  crates/.*/experience/doubt.rs@  $r/before-recheck.rs@" \
        "$r/repeat-plan.sha256" | shasum -a 256 -c -
} > "$work/hashes.log"
cargo build --release --locked -p cra-general --example primary_four
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
observer(){ "$exe" internal shared residual paths experience doubt "$@"; }
mkdir "$work/models"
ln -s "$PWD/$data/history" "$work/history"
if [[ "$mode" == archive ]]; then
    mkdir "$work/v4" "$work/blind" "$work/repeat"
    tar -xzf experiments/runs/cra-v5/baseline/v4.tar.gz -C "$work/v4"
    (cd "$work/v4"; shasum -a 256 -c "$ref"/{v4-code,v4-files}.sha256 > "$work/v4.log")
else
    for x in blind repeat; do ln -s "$PWD/$data/$x" "$work/$x"; done
fi
individual(){
    local s="$1"
    observer study "$work/history/$s" "$work/models/$s"
    observer schedule "$work" "$s"
    diff -qr "$data/models/$s" "$work/models/$s"
    if [[ "$mode" == archive ]]; then
        observer simulate "$work/v4" "$work" "$s" > "$work/blind-$s.log"
        observer repeat "$work/v4" "$work" "$s" > "$work/repeat-$s.log"
        for x in blind repeat; do diff -qr "$data/$x/$s" "$work/$x/$s"; done
    fi
    observer verify "$work" "$s"
    observer recheck "$work" "$s"
}
pids=()
for s in 11 23 37; do individual "$s" & pids+=("$!"); done
for pid in "${pids[@]}"; do wait "$pid"; done
observer score "$work" > "$work/results.json"
observer review "$work" > "$work/review.json"
observer inspect "$work" > "$work/inspection.json"
for x in results review inspection; do cmp "$work/$x.json" "$r/$x.json"; done
echo "Both batches matched ($mode), including policy snapshots, forecasts and scores."
