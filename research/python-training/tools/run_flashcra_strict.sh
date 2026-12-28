#!/usr/bin/env bash
# Recheck contenders without CUTLASS FastF32; run in an isolated output root.
set -uo pipefail
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=${1:?output directory required}
mkdir "$out" || exit
run() {
    local name=$1; shift
    local started code
    started=$(date -u +%FT%TZ)
    timeout 190s python3 "$@" --output "$out/$name.json" > "$out/$name.log" 2>&1
    code=$?
    printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$started" "$(date -u +%FT%TZ)" "$code" "$*" | tee -a "$out/run-index.tsv"
    return "$code"
}
for v in strict-remat strict-memory; do
    run "parity-$v-b8" tools/verify_flashcra.py --variant "$v" --batch 8
    run "parity-$v-packed" tools/verify_flashcra.py --variant "$v" --batch 2 --packed --seed 142
    run "checkpoint-$v" tools/bench_flashcra_trainer.py --variant "$v" --batch 2 --checkpoint
    run "bench-$v-b4" tools/bench_flashcra.py --variant "$v" --batch 4 --profile
    run "bench-$v-b8" tools/bench_flashcra.py --variant "$v" --batch 8
    run "trainer-$v-b8" tools/bench_flashcra_trainer.py --variant "$v" --batch 8 --steps 12
    for t in 128 256 512; do
        run "context-$v-t$t" tools/bench_flashcra.py --variant "$v" --batch 4 --context "$t" --packed
    done
done
run parity-combined-b8 tools/verify_flashcra.py --variant combined --batch 8
run bench-combined-b8 tools/bench_flashcra.py --variant combined --batch 8
run soak20-combined tools/bench_flashcra_trainer.py --variant combined --batch 8 --steps 20
run soak100-strict-remat tools/bench_flashcra_trainer.py --variant strict-remat --batch 8 --steps 100
run soak20-strict-memory tools/bench_flashcra_trainer.py --variant strict-memory --batch 8 --steps 20
run bench-strict-memory-b16 tools/bench_flashcra.py --variant strict-memory --batch 16
for a in T0 L0; do
    run "trainer-$a-math-b8" tools/bench_flashcra_trainer.py --variant dense-sdpa-math --arm "$a" --batch 8 --steps 12
done
run ncu-probe tools/probe_flashcra_counters.py
started=$(date -u +%FT%TZ)
CRA_SCALING_S4=1 timeout 150s python3 -m unittest discover -s tests -v > "$out/tests.log" 2>&1
code=$?
printf 'tests\t%s\t%s\t%s\t%s\n' "$started" "$(date -u +%FT%TZ)" "$code" 'CRA_SCALING_S4=1 python3 -m unittest discover -s tests -v' | tee -a "$out/run-index.tsv"
exit "$code"
