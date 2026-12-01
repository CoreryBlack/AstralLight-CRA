#!/bin/bash
# Launcher only; evaluation, assertions and checkpoint replay are in Rust.
set -eu
: "${CRA_DECODER_RUN_DIR:?set an absolute new output directory for this invocation}"
: "${CRA_DECODER_ORACLE_DIR:?set absolute path to hash-checked CPU oracle outputs}"
: "${CRA_DECODER_SOURCE_SHA256:?set hash of the checked source manifest}"
: "${CRA_DECODER_BIN_DIR:?set absolute path to the compiled host fixture binaries}"
export CRA_DECODER_P1="$CRA_DECODER_BIN_DIR/host-f32" CRA_DECODER_P1_BACKEND=host-f32
export CRA_DECODER_P2="$CRA_DECODER_BIN_DIR/host-bf16" CRA_DECODER_P2_BACKEND=host-bf16
export CRA_DECODER_P3="$CRA_DECODER_BIN_DIR/host-bf16-fp32-selection" CRA_DECODER_P3_BACKEND=host-bf16-fp32-selection
export CRA_DECODER_ORACLE_DIR CRA_DECODER_SOURCE_SHA256
set -x
case "${1:?use regression, mixed, train10 or train100}" in
  regression)
    for mode in f32 f64; do
      CRA_DECODER_EXECUTABLE="$CRA_DECODER_BIN_DIR/host-$mode" CRA_DECODER_BACKEND="host-$mode" \
        cargo test -p cra-models --test cuda_decoder --locked --offline cuda_decoder_ -- --ignored --nocapture --test-threads=1
    done ;;
  mixed)
    cargo test -p cra-models --test cuda_decoder --locked --offline decoder_bf16_matches_independent_oracle -- --ignored --nocapture --test-threads=1
    CRA_DECODER_DIAGNOSTICS_OUT="$CRA_DECODER_RUN_DIR/counterfactual.json" \
      cargo test -p cra-models --test cuda_decoder --locked --offline decoder_precision_counterfactual -- --ignored --nocapture --test-threads=1 ;;
  train10|train100)
    CRA_DECODER_TRAIN_OUT="$CRA_DECODER_RUN_DIR/${1}" CRA_DECODER_TRAIN_STEPS="${1#train}" \
      cargo test -p cra-models --test cuda_decoder --locked --offline decoder_micro_adamw_checkpoint_replay -- --ignored --nocapture --test-threads=1 ;;
  *) exit 2 ;;
esac
