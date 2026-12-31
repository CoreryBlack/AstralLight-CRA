#!/bin/bash
set -eu
source env.sh
cargo build --offline --locked --release --bin stats2
"$CARGO_TARGET_DIR/release/stats2" "$@"
