#!/usr/bin/env bash
# Run from research/python-training. OUT must be a new, run-scoped directory.
set -uo pipefail
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
out=${1:?output directory required}
mkdir -p "$out"
run() {
    local name=$1; shift
    local started ended code
    started=$(date -u +%FT%TZ)
    timeout 220s python3 "$@" --output "$out/$name.json" > "$out/$name.log" 2>&1
    code=$?
    ended=$(date -u +%FT%TZ)
    printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$started" "$ended" "$code" "$*" | tee -a "$out/run-index.tsv"
}

run_power() (
    local_name=$1; shift
    nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu,clocks.sm \
        --format=csv,noheader,nounits -lms 500 > "$out/$local_name.power.csv" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null' EXIT
    run "$local_name" "$@"
)

# Finalist screening precedes stable training measurements. Each failed/OOM
# case exits its own process so no PyTorch allocator state leaks to the next.
run parity-final-fp32 tools/verify_flashcra.py --variant combined-split-all --batch 8
run parity-final-packed tools/verify_flashcra.py --variant combined-split-all --batch 2 --packed --seed 142
run parity-memory tools/verify_flashcra.py --variant combined-memory --batch 4
run parity-memory-packed tools/verify_flashcra.py --variant combined-memory --batch 2 --packed --seed 142
run bench-memory-b4 tools/bench_flashcra.py --variant combined-memory --batch 4
run bench-memory-b8 tools/bench_flashcra.py --variant combined-memory --batch 8
run bench-final-b8 tools/bench_flashcra.py --variant combined-split-all --batch 8
run bench-final-b4 tools/bench_flashcra.py --variant combined-split-all --batch 4 --profile
run bench-reference-b4 tools/bench_flashcra.py --variant eager --batch 4 --profile
run bench-final-b16-t256 tools/bench_flashcra.py --variant combined-split-all --batch 16 --context 256
run checkpoint-final tools/bench_flashcra_trainer.py --variant combined-split-all --checkpoint --batch 2
run checkpoint-combined tools/bench_flashcra_trainer.py --variant combined --checkpoint --batch 2
run soak20-final tools/bench_flashcra_trainer.py --variant combined-split-all --batch 8 --steps 20
run_power soak100-final tools/bench_flashcra_trainer.py --variant combined-split-all --batch 8 --steps 100
run trainer-reference-b4 tools/bench_flashcra_trainer.py --variant eager --batch 4 --steps 12
run_power trainer-reference-b8 tools/bench_flashcra_trainer.py --variant eager --batch 8 --steps 12
run_power trainer-tc-b8 tools/bench_flashcra_trainer.py --variant tc-selection --precision bf16_native --batch 8 --steps 20
run trainer-t0-b8 tools/bench_flashcra_trainer.py --variant dense-sdpa --arm T0 --batch 8 --steps 12
run trainer-l0-b8 tools/bench_flashcra_trainer.py --variant dense-sdpa --arm L0 --batch 8 --steps 12
for b in 1 2 4 8; do
  for v in eager combined-split-all; do
    run "accum-$v-b$b" tools/bench_flashcra_trainer.py --variant "$v" --batch "$b" --accumulation "$((8/b))" --steps 3
  done
done
for t in 128 256 512; do
  for v in eager combined-split-all; do
    run "context-$v-t$t" tools/bench_flashcra.py --variant "$v" --batch 4 --context "$t" --packed
  done
  for a in T0 L0; do
    run "context-$a-t$t" tools/bench_flashcra.py --variant dense-sdpa --arm "$a" --batch 4 --context "$t" --packed
  done
done
for item in 'C0 eager' 'C0 combined' 'T0 dense-sdpa' 'L0 dense-sdpa'; do
  set -- $item
  run "prefill-$1-$2" tools/bench_flashcra_prefill.py --arm "$1" --variant "$2"
done
for p in bf16_native tf32; do
  for a in T0 L0; do
    run "mixed-$a-$p" tools/bench_flashcra.py --arm "$a" --precision "$p" --batch 8
  done
done
started=$(date -u +%FT%TZ)
CRA_SCALING_S4=1 timeout 150s python3 -m unittest discover -s tests -v > "$out/tests.log" 2>&1
code=$?
printf 'tests\t%s\t%s\t%s\t%s\n' "$started" "$(date -u +%FT%TZ)" "$code" 'CRA_SCALING_S4=1 python3 -m unittest discover -s tests -v' | tee -a "$out/run-index.tsv"
exit "$code"
