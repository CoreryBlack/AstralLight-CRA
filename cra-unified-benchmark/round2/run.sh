#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
shasum -a 256 -c --quiet baseline.sha256
(cd ../round1; for x in baseline split results delivery;do shasum -a 256 -c --quiet "$x.sha256";done)
cargo build --locked --offline --release
d=${1:?fresh directory}
mkdir "$d" "$d/run"
for s in 101 211 307;do
for split in val test; do for a in A B C D E F G;do for b in feedback compute;do
echo "$split $s $a $b"
"$CARGO_TARGET_DIR/release/life" "$d/run" "$split" "$s" "$a" "$b" main
done;done;done
for m in no_reuse no_history static cold fixed random replay native; do
echo "$s $m"
"$CARGO_TARGET_DIR/release/life" "$d/run" test "$s" F feedback "$m"
done
done
"$CARGO_TARGET_DIR/release/score2" "$d/run" "$d/pred"
