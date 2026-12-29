#!/bin/sh
# Frozen rescoring by default. Pass --train to reproduce every V2 update.
set -eu
dir=$(CDPATH='' cd -- "$(dirname "$0")" && pwd)
cd "$dir/../../.."
case "${1:-}" in ''|--train) ;; *) echo "usage: $0 [--train]" >&2; exit 2;; esac
shasum -a 256 -c "$dir/evidence.sha256" >/dev/null
tmp=$(mktemp -d "${TMPDIR:-/tmp}/cra-working.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
run() { cargo run --release --offline --locked -p cra-general --example "$@"; }
source_dir=${CRA_V1_CHECKPOINTS:-experiments/runs/cra-native-training-v1/run-01}
trial=experiments/runs/cra-native-training-v2/run-02
if [ "${1:-}" = --train ]; then
    trial="$tmp/trained"
    if [ ! -d "$source_dir" ]; then
        source_dir="$tmp/v1"
        run native_training -- train "$source_dir"
    fi
fi
if [ ! -d "$source_dir" ] || { [ "${1:-}" != --train ] && [ ! -d "$trial" ]; }; then
    echo "Local checkpoints missing. Run $0 --train to rebuild them in a temporary directory." >&2
    exit 1
fi
grep '  episode-' "$dir/../cra-native-training-v1/checkpoints.sha256" >"$tmp/parents"
(cd "$source_dir" && shasum -a 256 -c "$tmp/parents")
export CRA_V1_CHECKPOINTS="$source_dir"
if [ "${1:-}" = --train ]; then
    run working_memory -- train "$trial"
fi
cmp "$dir/trace.json" "$trial/trace.json"
(cd "$trial" && shasum -a 256 -c "$dir/checkpoints.sha256")
run working_memory -- score "$trial" >"$tmp/results"
cmp "$dir/results.json" "$tmp/results"
echo 'Parent weights, V2 training trace, 15 checkpoints and frozen scores match.'
