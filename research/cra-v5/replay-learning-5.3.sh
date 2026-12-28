#!/usr/bin/env bash
# Run from the repository or unpacked experiment root. Use a new directory.
set -euo pipefail
new="${1:?new output directory}"
mode="${2:-observations}"
[[ "$mode" == archive || "$mode" == observations ]] || exit 2
mkdir -p "$(dirname "$new")"
mkdir "$new"
new=$(cd "$new" && pwd)
data=experiments/runs/cra-v5.3-learning
r=experiments/verification/cra-v5.3-learning
ref=experiments/verification/cra-v5
snapshot=experiments/verification/cra-v5.3-doubt/predecessor
# The later observer adds a CLI branch and exposes four internal APIs. Keep
# the original content checks against the pre-extension copies.
check_sources(){
    sed -e "s@  crates/.*/paths/experience.rs@  $snapshot/experience.rs@" \
        -e "s@  crates/.*/experience/world.rs@  $snapshot/world.rs@" \
        -e "s@  crates/.*/experience/learn.rs@  $snapshot/learn.rs@" \
        -e "s@  research/cra-v5/replay-learning-5.3.sh@  $snapshot/replay-learning-5.3.sh@" |
        shasum -a 256 -c -
}
{
    shasum -a 256 -c "$ref/freeze.sha256" "$r"/{protocol,confirm-commits,audit-commits}.sha256
    check_sources < "$r/final.sha256"
    # Only remap superseded files to archived sources from each blind pass.
    sed -e "s@  crates/.*/paths/experience.rs@  $r/initial/experience.rs@" \
        -e "s@  crates/.*/experience/world.rs@  $r/initial/world.rs@" \
        -e "s@  crates/.*/experience/report.rs@  $r/initial/report.rs@" \
        "$r/before-score.sha256" "$r/initial/results.sha256" | check_sources
    sed -e "s@  crates/.*/paths/experience.rs@  $r/second/experience.rs@" \
        -e "s@  crates/.*/experience/report.rs@  $r/second/report.rs@" \
        -e "s@  crates/.*/experience/contrast.rs@  $r/final/contrast.rs@" \
        "$r/confirm-plan.sha256" | check_sources
    sed -e "s@  crates/.*/paths/experience.rs@  $r/final/experience.rs@" \
        -e "s@  crates/.*/experience/contrast.rs@  $r/final/contrast.rs@" \
        "$r/audit-plan.sha256" | check_sources
} > "$new/hashes.log"
cargo build --release --locked -p cra-general --example primary_four
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
experience(){ "$exe" internal shared residual paths experience "$@"; }
if [[ "$mode" == archive ]]; then
    mkdir "$new/v4"
    tar -xzf experiments/runs/cra-v5/baseline/v4.tar.gz -C "$new/v4"
    (cd "$new/v4"; shasum -a 256 -c "$ref"/{v4-code,v4-files}.sha256 > "$new/v4.log")
fi
replay_seed(){
    local seed="$1" folder="$root/$1"
    if [[ "$mode" == archive ]]; then
        experience "$command" "$new/v4" "$folder" "$seed" > "$new/$batch-$seed.log"
        if [[ "$batch" != runs ]]; then
            experience verdicts "$folder" > "$folder/verdicts.jsonl"
        fi
    fi
    experience criteria "$folder" > "$new/$batch-$seed.json"
    cmp "$new/$batch-$seed.json" "$r/criteria-$seed.json"
    experience verify "$folder"
    for f in bank.json past.jsonl phase-{1,2,3,4}.json; do
        cmp "$data/runs/$seed/$f" "$folder/$f"
    done
}
for batch in runs confirm audit; do
    root="$data/$batch"
    command=$batch
    score=$batch
    if [[ "$batch" == runs ]]; then command=simulate; score=results; fi
    if [[ "$mode" == archive ]]; then root="$new/$batch"; mkdir "$root"; fi
    pids=()
    for seed in 11 23 37; do
        replay_seed "$seed" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    if [[ "$mode" == archive ]]; then diff -qr "$root" "$data/$batch"; fi
    experience score "$root" > "$new/$score.json"
    cmp "$new/$score.json" "$r/$score.json"
    if [[ "$batch" != runs ]]; then
        dest=contrast
        if [[ "$batch" == audit ]]; then dest=audit-contrast; fi
        experience compare "$root" > "$new/$dest.json"
        cmp "$new/$dest.json" "$r/$dest.json"
    fi
    if [[ "$batch" == audit ]]; then
        experience margins "$root" > "$new/margins.json"
        cmp "$new/margins.json" "$r/margins.json"
    fi
    echo "$batch $mode matched"
done
