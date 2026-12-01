set -euo pipefail
umask 077
export LC_ALL=C
base=/root/rivermind-data/cra-exp001-sm80-prep-20261201-v1
parent="$base/cra-exp001-a100-decoder-20261201-v1"
operation=cra-exp001-a100-decoder-20261201-r1
run="$base/$operation"
uuid=GPU-9fa6138c-37ec-2bf8-b4ea-ccefa87be0c5
test "$(stat -c '%U:%a' "$base")" = root:700
test "$(findmnt -n -T "$base" -o FSTYPE)" = ext4
test -d "$parent/tree"
grep -F '2 errors detected in the compilation' "$parent/run.log"
if grep -q '^phase=decoder_and_adamw' "$parent/run.log" || compgen -G "$parent/bin/cuda-*" >/dev/null; then
  printf 'blocked=unexpected first-attempt result\n'; exit 24
fi
sha256sum "$parent/run.log"
(cd "$parent/tree" && sha256sum -c "$parent/payload/overlay-source.SHA256SUMS")
mkdir -m 700 "$run"
exec > >(tee "$run/run.log") 2>&1
printf 'operation=%s previous_run_reconciled=no_decoder_kernel\n' "$operation"
date -u '+start=%FT%TZ'
dd of="$run/patch.tgz" bs=64K count=2 iflag=fullblock status=none
printf '%s  %s\n' "$patch_sha" "$run/patch.tgz" | sha256sum -c -
mkdir "$run/payload" "$run/tree" "$run/bin" "$run/tmp" "$run/target"
tar -xzf "$run/patch.tgz" -C "$run/payload"
cp -a "$parent/tree/." "$run/tree/"
tar -xzf "$run/payload/cuda-portability.tar.gz" -C "$run/tree"
cd "$run/tree"
printf 'cwd=%s\n' "$PWD"
sha256sum -c "$run/payload/cuda-portability.SHA256SUMS"
export HOME="$base/home" CARGO_HOME="$base/cargo" RUSTUP_HOME="$base/rustup" CARGO_TARGET_DIR="$run/target" TMPDIR="$run/tmp" CARGO_BUILD_JOBS=2
export PATH="$CARGO_HOME/bin:/usr/local/cuda/bin:$PATH" CUDA_VISIBLE_DEVICES="$uuid"
rustc -V
cargo -V
nvcc --version
nvidia-smi -i "$uuid" --query-gpu=name,driver_version,compute_cap,memory.total --format=csv,noheader,nounits
state() {
  local inventory clients used free util
  clients=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits) || return
  inventory=$(nvidia-smi -i "$uuid" --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits) || return
  IFS=, read -r used free util <<< "$inventory"
  printf '%s=%s compute_clients=%s\n' "$1" "$inventory" "${clients:-0}"
  test -z "$clients" && test "$used" -le 64 && test "$util" -eq 0
}
for mode in f32 f64; do
  flags=()
  if test "$mode" = f64; then flags=(-DCRA_FIXTURE_FP64); fi
  date -u '+phase_start=%FT%TZ'
  printf 'phase=compile mode=%s\n' "$mode"
  timeout -k 5s 75s nvcc -std=c++17 -arch=compute_80 -code=sm_80 --fmad=false -O2 "${flags[@]}" reference/cuda/decoder_fixture.cu -o "$run/bin/cuda-$mode"
  cuobjdump --list-elf "$run/bin/cuda-$mode" | grep 'sm_80'
  sha256sum "$run/bin/cuda-$mode"
done
state gpu_before || { printf 'blocked=GPU busy or unavailable\n'; exit 21; }
for mode in f32 f64; do
  date -u '+phase_start=%FT%TZ'
  rc=0
  CRA_DECODER_EXECUTABLE="$run/bin/cuda-$mode" CRA_DECODER_BACKEND="cuda-sm80-$mode" timeout -k 5s 100s cargo test -p cra-models --test cuda_decoder --locked --offline -- --ignored --nocapture --test-threads=1 || rc=$?
  printf 'phase=decoder_and_adamw mode=%s exit=%s\n' "$mode" "$rc"
  if test "$rc" -ne 0; then state gpu_after_failure || true; exit "$rc"; fi
done
sleep 3
state gpu_after
printf 'postcondition=both_precisions_passed_and_gpu_idle\n'
date -u '+end=%FT%TZ'
