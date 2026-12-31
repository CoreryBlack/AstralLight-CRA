#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
d=${1:?new directory}
mkdir "$d"
for s in 101 211 307;do for mode in main static;do for g in six left hidden right;do
"$CARGO_TARGET_DIR/release/trial3" "$d" test "$s" F feedback "$mode" "$g"
done;done;done
find "$d" -name '*.z' | while read -r file;do cmp "$file" "dev/run/${file#"$d"/}";done
find "$d" -name '*.z'|wc -l
