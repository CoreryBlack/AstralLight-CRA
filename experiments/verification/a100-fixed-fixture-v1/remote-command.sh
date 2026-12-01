set -euo pipefail
umask 077
export LC_ALL=C
root=/root/rivermind-data/cra-exp001-sm80-prep-20261201-v1
uuid=GPU-9fa6138c-37ec-2bf8-b4ea-ccefa87be0c5
operation=cra-exp001-a100-fixed-fixture-20261201-v1
run="$root/$operation"
test "$(stat -c '%U:%a' "$root")" = root:700
test "$(findmnt -n -T "$root" -o FSTYPE)" = ext4
printf '%s  %s\n' 8aa3d4eba5ce8a8d40e72748cc130d7dfdfa1c45a8d77bed6f275d00bc325bb7 "$root/source/snapshot.tar.gz" | sha256sum -c -
mkdir -m 700 "$run"
exec > >(tee "$run/run.log") 2>&1
printf 'operation=%s cwd=%s\n' "$operation" "$run"
date -u '+start=%FT%TZ'
printf '%s' "$payload" | base64 -d > "$run/overlay.tgz"
printf '%s  %s\n' "$sha" "$run/overlay.tgz" | sha256sum -c -
mkdir "$run/tree" "$run/bin" "$run/tmp" "$run/target"
tar -xzf "$root/source/snapshot.tar.gz" -C "$run/tree"
tar -xzf "$run/overlay.tgz" -C "$run/tree"
cd "$run/tree"
export HOME="$root/home" CARGO_HOME="$root/cargo" RUSTUP_HOME="$root/rustup" CARGO_TARGET_DIR="$run/target" TMPDIR="$run/tmp" CARGO_BUILD_JOBS=2
export PATH="$CARGO_HOME/bin:/usr/local/cuda/bin:$PATH" CUDA_VISIBLE_DEVICES="$uuid" CRA_FIXED_REPEATS=32
rustc -V
cargo -V
nvcc --version
nvidia-smi -i "$uuid" --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader,nounits
(cd experiments/verification/backward/cra-fixed-torch-v1 && sha256sum -c SHA256SUMS)
sha256sum Cargo.lock reference/cuda/* crates/cra-reference/tests/cuda_fixed.rs crates/cra-reference/tests/cuda_fixed/precision_paths.rs
idle() {
  local used util clients
  clients=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits) || return
  IFS=, read -r used util < <(nvidia-smi -i "$uuid" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  printf 'gpu_idle_check used_mib=%s utilization_pct=%s compute_clients=%s\n' "$used" "$util" "${clients:-0}"
  test -z "$clients" && test "$used" -le 64 && test "$util" -eq 0
}
for mode in f64 f32 bf16 p3; do
  flags=()
  case "$mode" in f64) flags=(-DCRA_FIXTURE_FP64);; bf16) flags=(-DCRA_FIXTURE_BF16);; p3) flags=(-DCRA_FIXTURE_BF16 -DCRA_FIXTURE_FP32_SELECTION);; esac
  printf 'phase=compile mode=%s\n' "$mode"
  timeout -k 5s 60s nvcc -std=c++17 -arch=compute_80 -code=sm_80 --fmad=false -O2 "${flags[@]}" reference/cuda/fixed_fixture.cu -o "$run/bin/cuda-$mode"
  cuobjdump --list-elf "$run/bin/cuda-$mode" | grep 'sm_80'
  sha256sum "$run/bin/cuda-$mode"
done
idle || { printf 'blocked=GPU is not idle\n'; exit 21; }
for mode in f64 f32; do
  date -u '+phase_start=%FT%TZ'
  rc=0
  CRA_FIXED_EXECUTABLE="$run/bin/cuda-$mode" CRA_FIXED_BACKEND="cuda-sm80-$mode" timeout -k 5s 90s cargo test -p cra-reference --test cuda_fixed --locked --offline -- --ignored --exact cuda_fixed_exec_l1_fixture_verification --nocapture || rc=$?
  printf 'phase=baseline mode=%s exit=%s\n' "$mode" "$rc"
  test "$rc" -eq 0 || exit "$rc"
done
rc=0
CRA_PRECISION_PLATFORM=cuda-sm80 CRA_P1_EXECUTABLE="$run/bin/cuda-f32" CRA_P2_EXECUTABLE="$run/bin/cuda-bf16" CRA_P3_EXECUTABLE="$run/bin/cuda-p3" timeout -k 5s 90s cargo test -p cra-reference --test cuda_fixed --locked --offline -- --ignored --exact precision_paths::bf16_counterfactual_drift_only --nocapture || rc=$?
printf 'phase=counterfactual_drift_only exit=%s\n' "$rc"
nvidia-smi -i "$uuid" --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits
clients=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
printf 'compute_clients_after=%s\n' "${clients:-0}"
date -u '+end=%FT%TZ'
exit "$rc"
