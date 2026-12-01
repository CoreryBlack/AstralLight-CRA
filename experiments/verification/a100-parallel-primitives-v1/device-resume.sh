#!/usr/bin/env bash
set -euo pipefail
umask 077
previous=${1:?original immutable attempt}
run=${2:?new continuation directory}
cd "$run"
mkdir -p home tmp
export HOME="$run/home" TMPDIR="$run/tmp" CUDA_CACHE_PATH="$run/tmp/cuda-cache" CUDA_CACHE_MAXSIZE=33554432
export CUDA_VISIBLE_DEVICES=GPU-9fa6138c-37ec-2bf8-b4ea-ccefa87be0c5 CRA_GPU_DEVICE=0
export CRA_GPU_PAIR_PTX="$previous/bin/pair.ptx" CRA_GPU_RMS_NORM_PTX="$previous/bin/norm.ptx"
printf 'operation=cra-exp001-a100-parallel-20261201-r1\nparent=%s\n' "$previous"
date -u +%FT%TZ
cd "$previous"
sha256sum -c <<'SUMS'
4535d78d26adfaa6100abb1961c6100c23d763e0a393ba5bafc59ab3048d2513  run.log
4969ee93b10e8f3fb0457f6768682e7cabb08d96cfb0ad0377dca8fb75f00d8a  target/release/deps/gemm-554fd57dd7725535
c8e5e9397cfdc2fe301e816101f2a6334b42c0ac984c2f4d2d04d265479a2cc6  target/release/deps/pair_proposal-94f2e2fa8e105a6e
132fdd36351b11178932d17fae2f066d127f9c2957da690beeea9eced838181d  target/release/deps/rms_norm-caf8a968b5795af0
1afa02350f140d097168e30547af4852037d6699e073524fbc242d93e43862fd  bin/pair.ptx
365b71d0ed0448c4f2b16ba33481dcce80a63ba7cd11660b483d9a5b5aaf03cb  bin/norm.ptx
SUMS
grep -Fxq 'phase=gemm exit=0 end=2026-12-01T13:56:08Z' run.log
! grep -q '^phase=\(rms_norm\|pair_proposal\)' run.log
query=(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,name,driver_version,compute_cap,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)
apps=(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
wait_idle() {
    local observed clients prefix consecutive=0 n
    prefix='GPU-9fa6138c-37ec-2bf8-b4ea-ccefa87be0c5, NVIDIA A100-PCIE-40GB, 580.119.02, 8.0, 0, 40442, '
    for n in 1 2 3 4 5 6 7 8; do
        observed=$("${query[@]}"); clients=$("${apps[@]}")
        printf '%s attempt=%s gpu=%s compute_clients=%s\n' "$1" "$n" "$observed" "$(printf '%s' "$clients" | grep -c . || true)"
        [[ "$observed" == "$prefix"* && -z "$clients" ]] || return 3
        if [[ "$observed" == "${prefix}0" ]]; then
            consecutive=$((consecutive+1))
            if ((consecutive == 2)); then return 0; fi
        else
            consecutive=0
        fi
        sleep 1
    done
    return 4
}
wait_idle gpu_before_remaining
failed=0
for task in rms_norm pair_proposal; do
    if [[ "$task" == rms_norm ]]; then
        exe=target/release/deps/rms_norm-caf8a968b5795af0
        test=device::cuda_rms_norm_forward_backward
    else
        exe=target/release/deps/pair_proposal-94f2e2fa8e105a6e
        test=device::cuda_pair_proposal_matches_fp32_oracle
    fi
    printf 'phase=%s start=%s\n' "$task" "$(date -u +%FT%TZ)"
    set -x
    if timeout -k 5s 100s "$exe" "$test" --ignored --exact --nocapture --test-threads=1; then rc=0; else rc=$?; fi
    set +x
    printf 'phase=%s exit=%s end=%s\n' "$task" "$rc" "$(date -u +%FT%TZ)"
    if ((rc != 0)); then failed=1; fi
    wait_idle "gpu_after_$task"
done
if ((failed)); then exit 1; fi
printf 'postcondition=remaining_two_device_checks_completed_gpu_idle\n'
date -u +%FT%TZ
