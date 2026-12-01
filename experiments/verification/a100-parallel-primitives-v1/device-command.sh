#!/usr/bin/env bash
# Run only from the separately approved, hash-checked staging directory on an idle SM80.
set -euo pipefail
umask 077
operation=cra-exp001-a100-parallel-20261201-v1
run=${1:?new run directory}
base=${2:?verified toolchain and dependency seed}
cd "$run"
printf 'operation=%s\n' "$operation"
date -u +%FT%TZ
sha256sum -c staged.SHA256SUMS
mkdir tree bin cargo target tmp home
# The Rust sources are our verified host snapshot. No unpacked third-party files are executed here.
tar -xzf source-snapshot.tar.gz -C tree
(cp -a "$base/cargo/." cargo/)
mapfile -t tools < <(find "$base/rustup/toolchains" -mindepth 1 -maxdepth 1 -type d)
test "${#tools[@]}" -eq 1
export PATH="${tools[0]}/bin:/usr/local/cuda/bin:/usr/bin:/bin"
export RUSTC="${tools[0]}/bin/rustc" CARGO_HOME="$run/cargo" CARGO_TARGET_DIR="$run/target" TMPDIR="$run/tmp" HOME="$run/home"
export CARGO_BUILD_JOBS=2 CUDA_CACHE_PATH="$run/tmp/cuda-cache" CUDA_CACHE_MAXSIZE=33554432
export CUDA_VISIBLE_DEVICES=GPU-9fa6138c-37ec-2bf8-b4ea-ccefa87be0c5 CRA_GPU_DEVICE=0
export CRA_GPU_PAIR_PTX="$run/bin/pair.ptx" CRA_GPU_RMS_NORM_PTX="$run/bin/norm.ptx"
cd tree
printf 'cwd=%s\n' "$PWD"
sha256sum -c "$run/source.SHA256SUMS"
rustc -Vv
cargo -V
nvcc --version
query=(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=uuid,name,driver_version,compute_cap,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)
apps=(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
assert_idle() {
    local baseline clients
    baseline=$("${query[@]}")
    clients=$("${apps[@]}")
    printf '%s=%s compute_clients=%s\n' "$1" "$baseline" "$(printf '%s' "$clients" | grep -c . || true)"
    [[ "$baseline" == 'GPU-9fa6138c-37ec-2bf8-b4ea-ccefa87be0c5, NVIDIA A100-PCIE-40GB, 580.119.02, 8.0, 0, 40442, 0' && -z "$clients" ]]
}
assert_idle gpu_before
printf 'phase=compile start=%s\n' "$(date -u +%FT%TZ)"
set -x
timeout -k 5s 120s nvcc --ptx -arch=compute_80 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
    crates/cra-gpu/kernels/pair_proposal.cu -o "$CRA_GPU_PAIR_PTX"
timeout -k 5s 120s nvcc --ptx -arch=compute_80 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
    crates/cra-gpu/kernels/rms_norm.cu -o "$CRA_GPU_RMS_NORM_PTX"
timeout -k 5s 120s cargo test --release -p cra-gpu --locked --offline --no-run --message-format=json > "$run/cargo-artifacts.jsonl"
set +x
if command -v jq >/dev/null; then
    jq -r 'select(.reason=="compiler-artifact" and .executable!=null)|.executable' "$run/cargo-artifacts.jsonl" | LC_ALL=C sort | xargs sha256sum
else
    find "$run/target/release/deps" -maxdepth 1 -type f -executable \( -name 'gemm-*' -o -name 'rms_norm-*' -o -name 'pair_proposal-*' -o -name 'cra_gpu-*' \) -print0 | sort -z | xargs -0 sha256sum
fi
sha256sum "$CRA_GPU_PAIR_PTX" "$CRA_GPU_RMS_NORM_PTX"
printf 'phase=compile exit=0 end=%s\n' "$(date -u +%FT%TZ)"
failed=0
for task in gemm rms_norm pair_proposal; do
    printf 'phase=%s start=%s\n' "$task" "$(date -u +%FT%TZ)"
    set -x
    if timeout -k 5s 150s cargo test --release -p cra-gpu --test "$task" --locked --offline -- --ignored --nocapture --test-threads=1; then rc=0; else rc=$?; fi
    set +x
    printf 'phase=%s exit=%s end=%s\n' "$task" "$rc" "$(date -u +%FT%TZ)"
    if ((rc != 0)); then failed=1; fi
    assert_idle "gpu_after_$task"
done
if ((failed)); then
    printf 'postcondition=at_least_one_device_assertion_failed_gpu_idle\n'
    exit 1
fi
printf 'postcondition=all_three_device_tests_passed_gpu_idle\n'
date -u +%FT%TZ
