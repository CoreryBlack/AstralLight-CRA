#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
d=${1:?new output path}
mkdir "$d"
for manifest in baseline tools results;do shasum -a 256 -c --quiet "$manifest.sha256";done
cargo build --release --locked --offline
p="$CARGO_TARGET_DIR/release"
"$p/oracle3" "$d/oracle.csv"
cmp oracle.csv "$d/oracle.csv"
"$p/eval3" dev/run "$d/pred"
"$p/check3" "$d/pred"
"$p/stats3" dev/run "$d/pred" "$d/reports"
for x in REPORT.md by_seed.csv curves.csv; do cmp "reports/$x" "$d/reports/$x";done
