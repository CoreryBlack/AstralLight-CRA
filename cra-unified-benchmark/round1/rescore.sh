#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
out=${1:?new directory required}
mkdir "$out"
shasum -a 256 -c audit/seal.sha256 >"$out/seals.log"
for m in baseline split results tools; do shasum -a 256 -c "$m.sha256" >"$out/$m.log"; done
cargo build --offline --locked --release --bin inspect --bin report --bin counter
b=$CARGO_TARGET_DIR/release
"$b/inspect" run01 replay01 "$out/check"
"$b/report" run01 "$out/main"
"$b/report" replay01 "$out/repeat"
"$b/counter" run01 "$out/counter"
diff -qr reports "$out/main"
diff -qr replay_report "$out/repeat"
diff -qr inspection "$out/check"
diff -qr ablations "$out/counter"
echo 'All scores, traces and counterfactuals reproduced.'
