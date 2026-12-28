#!/usr/bin/env bash
# Usage from the project root or the unpacked V5.3 bundle.
set -euo pipefail
new="${1:?new output directory}"
mode="${2:-observations}"
[[ "$mode" == archive || "$mode" == observations ]] || exit 2
mkdir -p "$(dirname "$new")"; mkdir "$new"
new=$(cd "$new" && pwd)
v51=experiments/runs/cra-v5
ref=experiments/verification/cra-v5
data=experiments/runs/cra-v5.3
r=experiments/verification/cra-v5.3
shasum -a 256 -c "$ref"/{freeze,snapshots}.sha256 > "$new/check-v51.log"
shasum -a 256 -c "$r"/{protocol,views-plan,peers-plan,risk-plan,confirm-plan,paired,fresh,confirm}.sha256 > "$new/check-files.log"
# Reuse the byte-identical primary transcripts in paired.
sed -e "s@/trials/@/paired/@" -e "s@  crates/.*/inquiry/learner.rs@  $r/initial/learner.rs@" \
  -e "s@  crates/.*/inquiry/world.rs@  $r/initial/world.rs@" -e "s@  crates/.*/inquiry.rs@  $r/initial/inquiry.rs@" \
  "$r/before-reveal.sha256" | shasum -a 256 -c - >> "$new/check-files.log"
cargo build --release --locked -p cra-general --example primary_four
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
inquiry(){ "$exe" internal shared residual paths trace inquiry "$@"; }
if [[ "$mode" == archive ]]; then
  mkdir "$new/v4"
  tar -xzf "$v51/baseline/v4.tar.gz" -C "$new/v4"
  (cd "$new/v4"; shasum -a 256 -c "$ref"/{v4-code,v4-files}.sha256 > "$new/check-v4.log")
fi
for batch in paired fresh confirm; do
  root="$data/$batch"
  command_name="$batch"
  if [[ "$batch" == paired ]]; then command_name=simulate; fi
  if [[ "$mode" == archive ]]; then
    root="$new/$batch"; mkdir "$root"
    pids=()
    for seed in 11 23 37; do
      inquiry "$command_name" "$new/v4" "$v51/snapshots" "$root/$seed" "$seed" > "$new/$batch-$seed.log" &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    diff -qr "$root" "$data/$batch"
  fi
  for seed in 11 23 37; do inquiry verify "$root/$seed/trace.jsonl"; done
  base="$batch-base"; views="$batch-views"; risk="$batch-risk"
  if [[ "$batch" == paired ]]; then base=results; views=views; fi
  if [[ "$batch" == fresh ]]; then risk=risk; fi
  inquiry score "$root" > "$new/$base.json"
  inquiry views "$root" > "$new/$views.json"
  cmp "$new/$base.json" "$r/$base.json"
  cmp "$new/$views.json" "$r/$views.json"
  if [[ "$batch" != paired ]]; then
    inquiry risk "$root" > "$new/$risk.json"
    cmp "$new/$risk.json" "$r/$risk.json"
  fi
  echo "$batch $mode matched"
done
