#!/usr/bin/env bash
# Bounded capacity and recovery follow-up; requires an idle authorized A100.
set -uo pipefail
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=${1:?output directory required}
mkdir "$out" || exit
run() {
    local name=$1; shift
    local started code
    started=$(date -u +%FT%TZ)
    timeout 180s python3 "$@" --output "$out/$name.json" > "$out/$name.log" 2>&1
    code=$?
    printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$started" "$(date -u +%FT%TZ)" "$code" "$*" |
        tee -a "$out/run-index.tsv"
    return "$code"
}
run parity-memory-b8 tools/verify_flashcra.py --variant combined-memory --batch 8
memory_parity=$?
run checkpoint-memory tools/bench_flashcra_trainer.py --variant combined-memory --batch 2 --checkpoint
memory_checkpoint=$?
if [[ $memory_parity == 0 && $memory_checkpoint == 0 ]]; then
    run trainer-memory-b8 tools/bench_flashcra_trainer.py --variant combined-memory --batch 8 --steps 20
    # B8 measured at ~11 GB allocated; linear 2x capacity estimate leaves
    # >10 GiB headroom. Run B16 only through the memory-remat path.
    run bench-memory-b16 tools/bench_flashcra.py --variant combined-memory --batch 16
fi
run parity-tc-native-b8 tools/verify_flashcra.py --variant tc-selection --precision bf16_native --batch 8
run checkpoint-tc-native tools/bench_flashcra_trainer.py --variant tc-selection --precision bf16_native --batch 2 --checkpoint
run parity-c0-reference-recheck tools/verify_flashcra.py --variant combined --batch 1 --packed --seed 409
