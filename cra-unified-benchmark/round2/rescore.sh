#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
d=${1:?fresh output path}
mkdir "$d"
shasum -a 256 -c --quiet baseline.sha256
shasum -a 256 -c --quiet tools.sha256
shasum -a 256 -c --quiet results.sha256
cargo build --locked --release --offline
"$CARGO_TARGET_DIR/release/oracle2" "$d/oracle.csv"
cmp oracle.csv "$d/oracle.csv"
"$CARGO_TARGET_DIR/release/score2" first/run "$d/pred"
"$CARGO_TARGET_DIR/release/stats2" first/run "$d/pred" "$d/reports"
for x in REPORT.md by_seed.csv curves.csv;do
 cmp "reports/$x" "$d/reports/$x"
done
"$CARGO_TARGET_DIR/release/check2" first/pred "$d/pred"
