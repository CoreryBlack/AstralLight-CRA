#!/bin/bash
# Run in this study directory only. Training ZIPs must already be sealed.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
test -e review/closed.json
python3 scripts/lock.py verify
for list in review/{formal,extension,prefix,influence,accounting,crossover}.sha256; do
  shasum -a 256 --quiet -c "$list"
done
date -u
python3 -u scripts/score.py all evidence
date -u
python3 -u scripts/stats.py all evidence reports/analysis
python3 -u scripts/stat_audit.py all reports/analysis review/statistics
python3 -u scripts/closure.py all review/coverage
python3 -u scripts/export.py all models
date -u
JOBS=2 python3 -u scripts/profiles.py all review/paired
python3 -u scripts/dissection.py all review/dissection
python3 -u scripts/crossover.py count all review/crossover/all
python3 -u scripts/influence.py all review/history
python3 -u scripts/accounting.py all review/account
python3 scripts/lock.py verify
date -u
