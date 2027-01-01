export TMPDIR="$PWD/tmp" CARGO_TARGET_DIR="$PWD/tmp/target" CARGO_INCREMENTAL=0 PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0
export PATH="$(dirname "$(rustup which cargo)"):$PATH" RUSTC_WRAPPER=""
export RAW="$PWD/raw/experiments/2027.01.01_长期选择_CRAN-B-270101-001"
export BIN="$CARGO_TARGET_DIR/release"
mkdir -p "$TMPDIR"
