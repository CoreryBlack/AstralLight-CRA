#!/bin/sh
set -eu
arm=$1; seconds=$2
here=$(cd "$(dirname "$0")" && pwd)
"$here/run_arm.sh" formal "$arm" "$seconds" --until 16777216
