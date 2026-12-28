"""Pull an immutable checkpoint over pinned SSH, fsync it, then acknowledge it."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

from .formal_data_gate import GateError, object_json, require_digest, sha256_file

STEP = re.compile(r"step-[0-9]{12}")
SCOPE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_synced(path: Path, raw: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())


def pull_checkpoint(ssh, remote: PurePosixPath, target: Path, scope: str, step: str) -> str:
    if not remote.is_absolute() or ".." in remote.parts or not STEP.fullmatch(step) or not SCOPE.fullmatch(scope):
        raise GateError("invalid checkpoint mirror scope or source")
    remote_step = remote / step
    receipt_bytes = ssh.run(["cat", str(remote_step / "receipt.json")])
    receipt = object_json(receipt_bytes)
    expected = require_digest(receipt.get("payload_sha256"))
    binding = receipt.get("binding", {})
    if (
        receipt.get("format") != "cra-formal-checkpoint-v1"
        or f"step-{receipt['progress']['step']:012d}" != step
        or not SCOPE.fullmatch(binding.get("arm", ""))
    ):
        raise GateError("invalid remote checkpoint receipt")
    mirror = target / scope
    mirror.mkdir(exist_ok=True, mode=0o700)
    fsync_directory(target)
    final = mirror / step
    if not final.exists():
        with tempfile.TemporaryDirectory(prefix=".mirror-", dir=mirror) as temporary:
            stage = Path(temporary)
            with (stage / "state.pt").open("xb") as handle:
                ssh.run(["cat", str(remote_step / "state.pt")], output=handle)
                handle.flush()
                os.fsync(handle.fileno())
            if sha256_file(stage / "state.pt") != expected:
                raise GateError("off-host readback checksum mismatch")
            write_synced(stage / "receipt.json", receipt_bytes)
            fsync_directory(stage)
            stage.rename(final)
            fsync_directory(mirror)
    if sha256_file(final / "state.pt") != expected or (final / "receipt.json").read_bytes() != receipt_bytes:
        raise GateError("existing off-host checkpoint conflicts; no acknowledgement sent")
    return expected


class PinnedSSH:
    def __init__(self, host: str, port: int, known_hosts: Path, control_path: Path | None = None):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+@[a-zA-Z0-9.-]+", host):
            raise GateError("invalid SSH destination")
        self.command = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o",
                        "HostKeyAlgorithms=ssh-ed25519", "-o", f"UserKnownHostsFile={known_hosts.resolve(strict=True)}",
                        "-o", "GlobalKnownHostsFile=/dev/null", "-o", "ClearAllForwardings=yes", "-p", str(port)]
        if control_path is not None:
            self.command += ["-S", str(control_path)]
        self.command.append(host)

    def run(self, argv: list[str], output=None) -> bytes:
        return subprocess.run([*self.command, shlex.join(argv)], stdout=output or subprocess.PIPE,
                              timeout=180, check=True).stdout


def mirror_and_ack(ssh: PinnedSSH, remote: PurePosixPath, target: Path, scope: str, step: str, *, acknowledge: bool) -> dict:
    digest = pull_checkpoint(ssh, remote, target, scope, step)
    proof = {"step": step, "sha256": digest, "scope": scope, "independent_copy_verified": True}
    if acknowledge:
        # The SSH holder is the trusted publication controller, not the GPU worker.
        ack_path = remote / step / "offhost.json"
        code = """import os, pathlib, sys, tempfile
path=pathlib.Path(sys.argv[1]); raw=sys.argv[2].encode()+b'\\n'
fd, temporary = tempfile.mkstemp(prefix='.offhost-', dir=path.parent)
try:
    with os.fdopen(fd, 'wb') as file:
        file.write(raw); file.flush(); os.fsync(file.fileno())
    try: os.link(temporary, path)
    except FileExistsError:
        if path.read_bytes()!=raw: raise
finally:
    os.unlink(temporary)
fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
try: os.fsync(fd)
finally: os.close(fd)
"""
        ssh.run(["python3", "-I", "-c", code, str(ack_path), json.dumps(proof, sort_keys=True)])
    return proof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--known-hosts", required=True, type=Path)
    parser.add_argument("--control-path", type=Path)
    parser.add_argument("--remote", required=True, type=PurePosixPath)
    parser.add_argument("--local-root", required=True, type=Path)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--step", required=True)
    parser.add_argument("--acknowledge", action="store_true")
    args = parser.parse_args()
    ssh = PinnedSSH(args.host, args.port, args.known_hosts, args.control_path)
    proof = mirror_and_ack(ssh, args.remote, args.local_root.resolve(strict=True), args.scope,
                           args.step, acknowledge=args.acknowledge)
    print(json.dumps(proof, sort_keys=True))


if __name__ == "__main__":
    main()
