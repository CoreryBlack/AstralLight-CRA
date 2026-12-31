#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
d=${1:?new directory}
mkdir "$d" "$d/run"
for s in 101 211 307;do
for m in static main;do
"$CARGO_TARGET_DIR/release/life" "$d/run" test "$s" F compute "$m"
done;done
"$CARGO_TARGET_DIR/release/score2" "$d/run" "$d/pred"
