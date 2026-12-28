#!/bin/sh
# Launch one formal-driver arm with the independent mirror controller.
# Env: CRA_SSH_DIR, CRA_MIRROR, CRA_EVIDENCE, [CRA_REMOTE_TREE], [CRA_START_INDEX]
set -eu
stage=$1; arm=$2; seconds=$3; shift 3
: "${CRA_SSH_DIR:?}"; : "${CRA_MIRROR:?}"; : "${CRA_EVIDENCE:?}"
repo=$(cd "$(dirname "$0")/../../.." && pwd)
tree=${CRA_REMOTE_TREE:-/root/cra-gpu/formal-ready-v1}
remote="/root/rivermind-data/cra-formal-run/primary/$stage/$arm"
scope="cra-v1-three-arm.$stage.$arm"
launch="$repo/experiments/formal-pretraining/cra-v1-three-arm/infrastructure/formal-launch-gate.json"
sha=$(shasum -a 256 "$launch" | cut -d' ' -f1)
start_index=${CRA_START_INDEX:-0}
ssh_run() {
  ssh -S "$CRA_SSH_DIR/control" -o BatchMode=yes -o StrictHostKeyChecking=yes \
    -o UserKnownHostsFile="$CRA_SSH_DIR/host-key" -o HostKeyAlgorithms=ssh-ed25519 \
    -p 30106 root@fj02-ssh.gpuhome.cc "$@"
}
cd "$repo/research/python-training"
PYTHONPATH=. uv run --no-project --offline --python 3.12 --with torch==2.8.0 \
  python -B tools/mirror_controller.py --host root@fj02-ssh.gpuhome.cc --port 30106 \
  --known-hosts "$CRA_SSH_DIR/host-key" --control-path "$CRA_SSH_DIR/control" \
  --remote "$remote" --local-root "$CRA_MIRROR" --scope "$scope" \
  --deadline-seconds $((seconds + 900)) --start-index "$start_index" \
  > "$CRA_EVIDENCE/controller-$stage-$arm.log" 2>&1 &
ctrl=$!
sleep 2
set +e
ssh_run "cd $tree/research/python-training && PYTHONPATH=. OMP_NUM_THREADS=1 NVIDIA_TF32_OVERRIDE=0 timeout $((seconds + 300)) python3 -B -m cra_training.formal_driver run --stage $stage --arm $arm --seconds $seconds $* --launch ../../experiments/formal-pretraining/cra-v1-three-arm/infrastructure/formal-launch-gate.json --launch-sha256 $sha --data-gate ../../experiments/data-specialist/cra-math-v1/formal-release-v1/data-gate-status.json" > "$CRA_EVIDENCE/driver-$stage-$arm.log" 2>&1
rc=$?
wait $ctrl
crc=$?
set -e
ssh_run "cat $remote/events.jsonl" > "$CRA_EVIDENCE/events-$stage-$arm.jsonl" || true
printf 'driver=%d controller=%d\n' "$rc" "$crc"
exit $((rc + crc))
