set -euo pipefail
umask 077
export LC_ALL=C
base=/root/rivermind-data/cra-exp001-sm80-prep-20261201-v1
parent="$base/cra-exp001-a100-fixed-fixture-20261201-v1"
run="$base/cra-exp001-a100-oracle-20261201-v1"
uuid=GPU-9fa6138c-37ec-2bf8-b4ea-ccefa87be0c5
test "$(stat -c '%U:%a' "$base")" = root:700
test "$(findmnt -n -T "$base" -o FSTYPE)" = ext4
test -d "$parent/tree/crates"
mkdir -m 700 "$run"
exec > >(tee "$run/run.log") 2>&1
date -u '+start=%FT%TZ'
printf 'operation=%s bundle_sha256=%s\n' "${run##*/}" "$expected_bundle"
dd of="$run/bundle.tgz" bs=64K count=8 iflag=fullblock status=none
printf '%s  %s\n' "$expected_bundle" "$run/bundle.tgz" | sha256sum -c -
mkdir "$run/payload" "$run/tree" "$run/tmp" "$run/target"
tar -xzf "$run/bundle.tgz" -C "$run/payload"
(cd "$run/payload" && sha256sum -c bf16-oracle.SHA256SUMS)
cp -a "$parent/tree/." "$run/tree/"
cp "$run/payload/crates/cra-reference/tests/cuda_fixed/precision_paths.rs" "$run/tree/crates/cra-reference/tests/cuda_fixed/precision_paths.rs"
cd "$run/tree"
printf 'cwd=%s\n' "$PWD"
(cd experiments/verification/backward/cra-fixed-torch-v1 && sha256sum -c SHA256SUMS)
printf '%s  %s\n' d7c34c6f52459337c8e12bfe5556a6eed69fe6e6b39f03b0993667f0b02d1c00 "$parent/bin/cuda-f32" 670eb8b52e59be32bc69f5bbdd062a02c05814364798a7fa2d6fc0646d8fd51f "$parent/bin/cuda-bf16" e0c933a1cbe4dc39000e13ae5b705a5d96233afe09a5f2143f1c25758d53fe3b "$parent/bin/cuda-p3" | sha256sum -c -
sha256sum Cargo.lock crates/cra-reference/tests/cuda_fixed/precision_paths.rs
export CARGO_HOME="$base/cargo" RUSTUP_HOME="$base/rustup" CARGO_TARGET_DIR="$run/target" TMPDIR="$run/tmp" CARGO_BUILD_JOBS=2
export PATH="$CARGO_HOME/bin:/usr/local/cuda/bin:$PATH" CUDA_VISIBLE_DEVICES="$uuid" CRA_FIXED_REPEATS=32
export CRA_PRECISION_PLATFORM=cuda-sm80 CRA_P1_EXECUTABLE="$parent/bin/cuda-f32" CRA_P2_EXECUTABLE="$parent/bin/cuda-bf16" CRA_P3_EXECUTABLE="$parent/bin/cuda-p3" CRA_BF16_ORACLE_DIR="$run/payload/bf16-oracle"
rustc -V
cargo -V
clients=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
inventory=$(nvidia-smi -i "$uuid" --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)
IFS=, read -r used free util <<< "$inventory"
printf 'gpu_before=%s clients=%s\n' "$inventory" "${clients:-0}"
test -z "$clients" && test "$used" -le 64 && test "$util" -eq 0 || exit 21
rc=0
timeout -k 5s 100s cargo test -p cra-reference --test cuda_fixed --locked --offline -- --ignored --exact precision_paths::bf16_fixed_pair_counterfactual_archived --nocapture || rc=$?
printf 'phase=bf16_archived_oracle exit=%s\n' "$rc"
printf 'gpu_after=%s\n' "$(nvidia-smi -i "$uuid" --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)"
clients=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
printf 'compute_clients_after=%s\n' "${clients:-0}"
date -u '+end=%FT%TZ'
exit "$rc"
