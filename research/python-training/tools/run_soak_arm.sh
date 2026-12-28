#!/bin/sh
# One 100-step acceptance arm with a controlled stop and a new-process resume.
set -eu
arm=$1; pause_seconds=$2; resume_seconds=$3
here=$(cd "$(dirname "$0")" && pwd)
"$here/run_arm.sh" soak100 "$arm" "$pause_seconds" --pause-after-step 50
remote="/root/rivermind-data/cra-formal-run/primary/soak100/$arm"
lines=$(ssh -S "$CRA_SSH_DIR/control" -o BatchMode=yes -o StrictHostKeyChecking=yes \
  -o UserKnownHostsFile="$CRA_SSH_DIR/host-key" -o HostKeyAlgorithms=ssh-ed25519 \
  -p 30106 root@fj02-ssh.gpuhome.cc "wc -l < $remote/events.jsonl")
CRA_START_INDEX=$lines "$here/run_arm.sh" soak100 "$arm" "$resume_seconds" --resume
