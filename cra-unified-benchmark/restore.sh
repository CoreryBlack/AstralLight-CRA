#!/bin/bash
# Run inside the published Git clone. Verify each payload before unpacking.
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
rev=c5a38029fb3f892d6b8f590b377d4dd5d1ef4222
if ! git cat-file -e "$rev^{commit}" 2>/dev/null; then
  git fetch --no-tags origin refs/heads/data/cra-ucb-v1-dev
fi
git cat-file -e "$rev^{commit}"
mkdir -p tmp
work=$(mktemp -d "$here/tmp/restore.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
for i in 1 2 3; do
  archive="raw$i.tar.xz"
  git ls-tree --full-tree --name-only "$rev" | grep "^raw${i}\.part" | while read -r f; do
    git cat-file blob "$rev:$f"
  done > "$work/$archive"
  (cd "$work"; grep "  $archive$" "$here/archives.sha256" | shasum -a 256 -c -)
  tar -xkf "$work/$archive"
  rm "$work/$archive"
done
for d in round1 round2 round3; do
  (cd "$d"; for file in *.sha256; do shasum -a 256 -c --quiet "$file"; done)
done
echo "All three rounds verified."
