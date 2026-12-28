#!/usr/bin/env bash
# Confirm finalists with 100-step synthetic runs and capture native BF16 dispatch.
set -uo pipefail
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8
out=${1:?output directory required}
mkdir "$out" || exit
run() {
    local name=$1; shift
    local start code
    start=$(date -u +%FT%TZ)
    timeout 180s python3 "$@" --output "$out/$name.json" > "$out/$name.log" 2>&1
    code=$?
    printf '%s\t%s\t%s\t%s\t%s\n' "$name" "$start" "$(date -u +%FT%TZ)" "$code" "$*" |
        tee -a "$out/run-index.tsv"
    return "$code"
}
run_power() (
    name=$1; shift
    nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,memory.used,temperature.gpu,clocks.sm \
        --format=csv,noheader,nounits -lms 500 > "$out/$name.power.csv" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null; wait "$sampler" 2>/dev/null' EXIT
    run "$name" "$@"
)
run_power soak100-combined tools/bench_flashcra_trainer.py --variant combined --batch 8 --steps 100
fp32=$?
run_power soak100-tc-native tools/bench_flashcra_trainer.py --variant tc-selection --precision bf16_native --batch 8 --steps 100
bf16=$?
run bench-tc-native-profile tools/bench_flashcra.py --variant tc-selection --precision bf16_native --batch 4 --profile
profile=$?
run bench-combined-b4-profile tools/bench_flashcra.py --variant combined --batch 4 --profile
strict_profile=$?
exit "$((fp32 || bf16 || profile || strict_profile))"
