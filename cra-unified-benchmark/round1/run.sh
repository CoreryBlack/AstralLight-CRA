#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
shasum -a 256 -c baseline.sha256 >/dev/null
shasum -a 256 -c split.sha256 >/dev/null
cargo build --offline --release --locked
out=${1:?new output directory}
mkdir "$out"
for s in 101 211 307;do for t in 1 2 3;do for a in A B C D E F G;do
    echo "$s $t $a"
    "$CARGO_TARGET_DIR/release/worker" "$a" "$s" "$t" "$out"
done;done;done
"$CARGO_TARGET_DIR/release/eval" "$out" "$out/predictions"
