#!/bin/bash
# Rebuild all generated (not editorial) pages from existing audited CSVs.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
mode=$1; dest=$2
python3 scripts/report.py "$mode" "$dest"
python3 scripts/attribution_report.py "$mode" "$dest"
python3 scripts/crossover.py report "$mode" "$dest"
python3 scripts/diagnosis.py "$mode" "$dest"
python3 scripts/figures.py "$mode" "$dest"
python3 scripts/vote.py report "$mode" "$dest"
python3 scripts/stability.py "$mode" "$dest"
python3 scripts/after.py "$mode" "$dest"
python3 scripts/set_report.py report "$mode" "$dest"
python3 scripts/set_view.py "$mode" "$dest"
python3 scripts/meter_report.py "$mode" "$dest"
python3 scripts/provenance.py report "$mode" "$dest"
