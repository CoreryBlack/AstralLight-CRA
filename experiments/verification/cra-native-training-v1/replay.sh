#!/bin/sh
# Repeat all updates in a new directory. Leave local research checkpoints alone.
set -eu
dir=$(CDPATH='' cd -- "$(dirname "$0")" && pwd)
cd "$dir/../../.."
shasum -a 256 --check "$dir/evidence.sha256" >/dev/null
tmp=$(mktemp -d "${TMPDIR:-/tmp}/cra-training.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
run() { cargo run --release --offline --locked -p cra-general --example native_training -- "$@"; }
run train "$tmp/checkpoints"
cmp "$dir/trace.json" "$tmp/checkpoints/trace.json"
(cd "$tmp/checkpoints" && shasum -a 256 --check "$dir/checkpoints.sha256")
run score "$tmp/checkpoints" > "$tmp/results.json"
cmp "$dir/results.json" "$tmp/results.json"
echo "Matched training trace, 15 checkpoints and held-out scores."
