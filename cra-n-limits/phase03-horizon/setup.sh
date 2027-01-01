#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
bash scripts/build.sh tmp/engine
cargo build --release --offline --locked --bin prepare
cargo build --release --offline --locked --manifest-path demo/Cargo.toml
cp "$BIN/prepare" "$BIN/cra-horizon-demo" tmp/engine/
(cd tmp/engine && shasum -a 256 prepare cra-horizon-demo > extra.sha256)
python3 scripts/rebuild_inputs.py
