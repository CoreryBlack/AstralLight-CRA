#!/usr/bin/env bash
set -euo pipefail
exe="${CARGO_TARGET_DIR:-target}/release/examples/primary_four"
root="${1:?training directory}"
report="${2:?report directory}"
mkdir "$report"
parts=(train dev test transfer fresh far)
for split in "${parts[@]}"; do
 "$exe" internal legacy-control "$split" > "$report/legacy-$split.json"
done
for s in 11 23 37; do
  out="$report/$s"
  base="$root/$s"
  mkdir -p "$out"
  cp "$root/$s.jsonl" "$out/train.jsonl"
  gzip -nc "$base/receipts.jsonl" > "$out/receipts.jsonl.gz"
  (cd "$base" && shasum -a 256 joint.ckpt sham.ckpt) > "$out/checkpoints.sha256"
  for t in single robust; do
    mkdir -p "$out/$t"
    cp "$base/$t/"*.json "$out/$t/"
  done
  for split in "${parts[@]}"; do
    for m in joint sham; do
      "$exe" internal eval "$base/$m.ckpt" "$split" > "$out/$m-$split.json"
    done
    for t in single robust; do
      for m in affine demos feedback shuffled receipts guided; do
        "$exe" internal score "$base/joint.ckpt" "$base/$t/$m.json" "$split" > "$out/$t/$m-$split.json"
      done
    done
  done
done
for s in 11 23 37; do
  for part in test transfer fresh far; do
    "$exe" internal intervene "$root/$s/joint.ckpt" "$root/$s/robust/feedback.json" "$part" > "$report/$s/intervene-$part.json"
  done
done
"$exe" internal report "$report" > "$report/summary.json"
