#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
cargo run --offline --locked --release --bin check3 -- confirm
cargo run --offline --locked --release --bin stats3 -- dev/run confirm rechecked
for x in REPORT.md by_seed.csv curves.csv;do cmp "reports/$x" "rechecked/$x";done
echo verified
