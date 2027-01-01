#!/bin/bash
# Only needs the public files, Python's standard library and shasum.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
shasum -a 256 --quiet -c SHA256SUMS
python3 scripts/findings_check.py
mkdir -p tmp
audit_dir=$(mktemp -d tmp/check.XXXXXXXX)
python3 scripts/stat_audit.py all reports/analysis "$audit_dir"
for batch in main replica; do
  cmp "review/statistics/$batch.csv" "$audit_dir/$batch.csv"
done
echo "Both tables reproduced exactly in $audit_dir"
