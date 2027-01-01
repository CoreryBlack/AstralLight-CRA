#!/bin/bash
# Read-only verification of supplemental numeric records without retraining.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
phase=$1
target=$2
case "$phase" in
    all) groups_to_check='main replica';;
    dev) groups_to_check='dev';;
    *) echo "First argument must be dev or all"; exit 2;;
esac
mkdir "$target"
date -u
python3 scripts/localview.py summary "$phase" review/local "$target/local"
python3 scripts/tail.py summary "$phase" review/timeline "$target/timeline"
python3 scripts/components.py summary "$phase" review/parts "$target/parts"
python3 scripts/vote.py run "$phase" "$target/votes"
python3 scripts/first_error.py "$phase" "$target/first"
python3 scripts/remeter.py verify "$phase" review/remeter "$target/remeter"
python3 scripts/universe.py original "$phase" "$target/domain"
python3 scripts/universe.py meter "$phase" "$target/domain"
python3 scripts/direct.py summary "$phase" review/direct "$target/direct"
python3 scripts/set_report.py verify "$phase"
python3 -u scripts/scope.py "$phase" "$target/ranges" review/span
PYTHONPATH=scripts python3 - "$target" $groups_to_check <<'PY'
from common import *
root=Path(sys.argv[1])
expected=set()
for h in sys.argv[2:]:
    for folder in ('local','timeline','parts','votes','first','remeter','domain/meter','domain/original','direct','ranges'):
        source=Path('review')/folder/h
        for x in source.iterdir():
            if x.is_file() and x.name.endswith(('.csv','.gz')):
                expected.add(x.relative_to('review'))
seen={v.relative_to(root) for v in root.rglob('*')if v.is_file()}
assert seen==expected,(seen-expected,expected-seen)
out={}
for item in sorted(seen):
    a=sha((root/item).read_bytes())
    b=sha((Path('review')/item).read_bytes())
    assert a==b,(item,a,b)
    out[str(item)]=a
print('Verified byte-identical supplemental tables and counts',len(seen),sha(dump(out)))
PY
date -u
