#!/usr/bin/env bash
# From a source or package root. Use a new destination for each run.
set -euo pipefail
out="${1:?new directory}"
mode="${2:-archive}"
[[ "$mode" == archive || "$mode" == observations ]] || exit 2
mkdir -p "$(dirname "$out")"
mkdir "$out"
out="$(cd "$out" && pwd)"
plan=research/cra-v5
base=experiments/runs/cra-v5
original=experiments/runs/cra-v5.2
v51=experiments/verification/cra-v5
r=experiments/verification/cra-v5.2
shasum -a 256 -c "$v51/freeze.sha256"
shasum -a 256 -c "$v51/snapshots.sha256" > "$out/check-snapshots.txt"
shasum -a 256 -c "$r"/{protocol,supplement,personal-plan,panels,own}.sha256 > "$out/check-inputs.txt"
# The first code hashes identify the generator and reader at the first unblinding.
sed -e "s@  .*/blind/world.rs@  $r/world-initial.rs@" \
    -e "s@  .*/blind/observer.rs@  $r/observer-initial.rs@" "$r/before-scoring.sha256" | shasum -a 256 -c - >> "$out/check-inputs.txt"
cargo build --release --locked -p cra-general --example primary_four
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
blind(){ "$exe" internal shared residual paths trace blind "$@"; }
inputs="$original"
if [[ "$mode" == archive ]]; then
  inputs="$out"
  mkdir "$out/v4"
  tar -xzf "$base/baseline/v4.tar.gz" -C "$out/v4"
  (cd "$out/v4"; shasum -a 256 -c "$v51"/{v4-code,v4-files}.sha256 > "$out/check-v4.txt")
  blind make "$out/v4" "$base/snapshots" "$out/trial"
  for n in 4 6 8; do
    blind panel "$out/v4" "$base/snapshots" "$out/panel-$n" "$n"
  done
  for d in trial panel-4 panel-6 panel-8; do
    diff -qr "$out/$d" "$original/$d"
  done
  echo 'All observations and keys match'
fi
for protocol in cross personal; do
  suffix=""
  main=predictions
  prefix=pred
  report=results
  file=panel
  if [[ "$protocol" == personal ]]; then
    suffix=-own
    main=own
    prefix=own
    report=own
    file=own
  fi
  bash "$plan/predict-5.2.sh" "$exe" "$inputs/trial" "$out/$main" "infer$suffix"
  diff -qr "$out/$main" "$original/$main"
  blind "score$suffix" "$inputs/trial" "$out/$main" > "$out/$report.json"
  cmp "$out/$report.json" "$r/$report.json"
  for n in 4 6 8; do
    bash "$plan/predict-5.2.sh" "$exe" "$inputs/panel-$n" "$out/$prefix-$n" "infer$suffix"
    diff -qr "$out/$prefix-$n" "$original/$prefix-$n"
    blind "compare$suffix" "$inputs/panel-$n" "$out/$prefix-$n" "$inputs/trial" "$out/$main" "$n" > "$out/$file-$n.json"
    cmp "$out/$file-$n.json" "$r/$file-$n.json"
  done
  echo "$protocol predictions and reports match"
done
