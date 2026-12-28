#!/usr/bin/env python3
"""Acknowledge checkpoint publications from the independent mirror.

Runs on the independent node. Polls the remote arm's events.jsonl for
mirror_pending records, copies and verifies each payload into the local mirror,
and writes the acknowledgement back over the pinned SSH session.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path, PurePosixPath

from cra_training.formal_data_gate import GateError, object_json
from cra_training.formal_offhost import PinnedSSH, mirror_and_ack


class MirrorSSH(PinnedSSH):
    """Allow large checkpoint reads more time than the library default."""

    def run(self, argv, output=None):
        return subprocess.run([*self.command, shlex.join(argv)], stdout=output or subprocess.PIPE,
                              timeout=1800, check=True).stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--known-hosts", required=True, type=Path)
    parser.add_argument("--control-path", required=True, type=Path)
    parser.add_argument("--remote", required=True, type=PurePosixPath)
    parser.add_argument("--local-root", required=True, type=Path)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--deadline-seconds", required=True, type=int)
    parser.add_argument("--start-index", type=int, default=0, help="ignore events before this line for resume runs")
    parser.add_argument("--ssh-timeout", type=int, default=600, help="seconds allowed for one remote checkpoint read")
    args = parser.parse_args()
    ssh = MirrorSSH(args.host, args.port, args.known_hosts, args.control_path)
    command = ssh.command

    def run_with_timeout(argv, output=None):
        return subprocess.run([*command, shlex.join(argv)], stdout=output or subprocess.PIPE,
                              timeout=args.ssh_timeout, check=True).stdout

    ssh.run = run_with_timeout
    mirror_root = args.local_root.resolve(strict=True)
    deadline = time.monotonic() + args.deadline_seconds
    handled: set[str] = set()
    idle_after_stop = 0
    while time.monotonic() < deadline:
        try:
            raw = ssh.run(["cat", str(args.remote / "events.jsonl")])
        except Exception:
            time.sleep(1)
            continue
        rows = [object_json(line) for line in raw.splitlines() if line.strip()][args.start_index:]
        pending = [row for row in rows if row.get("event") == "mirror_pending"]
        for row in pending:
            step = f"step-{int(row['step']):012d}"
            if step in handled:
                continue
            try:
                proof = mirror_and_ack(ssh, args.remote, mirror_root, args.scope, step, acknowledge=True)
            except Exception as exc:
                print(json.dumps({"retry": step, "error": type(exc).__name__, "detail": str(exc)[:200]}), flush=True)
                time.sleep(2)
                continue
            if proof["sha256"] != row["sha256"]:
                raise GateError("mirror payload does not match the pending digest")
            handled.add(step)
            print(json.dumps({"acknowledged": step, "sha256": proof["sha256"], "scope": args.scope}), flush=True)
        stopped = any(row.get("event") == "stopped" for row in rows)
        if stopped and len(handled) == len({f"step-{int(row['step']):012d}" for row in pending}):
            idle_after_stop += 1
            if idle_after_stop >= 2:
                print(json.dumps({"status": "MIRROR_COMPLETE", "acknowledged": len(handled)}), flush=True)
                return
        else:
            idle_after_stop = 0
        time.sleep(1)
    raise SystemExit("mirror controller deadline reached before the run stopped")


if __name__ == "__main__":
    main()
