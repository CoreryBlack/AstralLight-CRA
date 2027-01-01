#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
out=${1:-tmp/engine}
mkdir -p "$out"
cargo build --release --locked --offline --no-default-features -j3 --bin horizon --bin assess
cp "$BIN"/{horizon,assess} "$out/"
rustc -O --edition 2024 audit/exact.rs -o "$out/exact"
rustc -O --edition 2024 audit/paired.rs -o "$out/paired"
rustc -O --edition 2024 audit/score.rs -o "$out/score"
(cd "$out" && shasum -a 256 assess exact horizon paired score >build.sha256)
