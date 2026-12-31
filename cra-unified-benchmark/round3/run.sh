#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
shasum -a 256 -c --quiet baseline.sha256
for d in ../round1 ../round2;do (cd "$d";for x in *.sha256;do shasum -a 256 -c --quiet "$x";done);done
cargo build --release --locked --offline
d=${1:?new directory}
mkdir "$d" "$d/run"
trial(){ "$CARGO_TARGET_DIR/release/trial3" "$d/run" "$split" "$s" "$1" "$b" "$2" "$3"; }
for split in val test;do for s in 101 211 307;do for b in feedback compute;do
echo "$split $s $b"
for g in six hidden left right;do
 for a in A B C D E F G;do trial "$a" main "$g";done
 trial F static "$g"
 if [[ $split = test ]];then
 if [[ $g = six ]];then
 for m in given wrong isolated blocked residual;do trial F "$m" six;done
 trial D tree six
 else
 for m in probe witness fixed random;do trial F "$m" "$g";done
 for m in fixed random;do trial D "$m" "$g";done
 fi
 fi
done
if [[ $split = test ]];then for m in main static residual;do trial F "$m" easy;done;fi
done;done;done
"$CARGO_TARGET_DIR/release/eval3" "$d/run" "$d/pred"
