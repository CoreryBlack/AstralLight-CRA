#!/usr/bin/env python3
"""Read baseline source and released metadata; never open model/data payloads."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(root, *args):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    return subprocess.check_output(["git", "-C", str(root), *args], env=env)


def report(old, unrelated):
    root = Path(__file__).resolve().parents[1]
    old = old.resolve(strict=True)
    unrelated = unrelated.resolve(strict=True)
    if old == root or root.is_relative_to(old) or old.is_relative_to(root):
        raise ValueError("research and baseline source roots overlap")
    run = old / "experiments/formal-pretraining/cra-v1-three-arm"
    package = old / "research/python-training/cra_training"
    snapshots = {path.name: sha(path) for path in sorted(package.glob("*.py"))}
    calculated = hashlib.sha256("".join(f"{name}\0{value}\n" for name, value in snapshots.items()).encode()).hexdigest()
    env = run / "run-v1/environment-fingerprint.json"
    release = run / "infrastructure/a100-release-host-verification.json"
    frozen = json.loads(env.read_text())["source_sha256"]
    reported = json.loads(release.read_text())["source_sha256"]
    return {
        "task_id": "cra-next-20261202-local-cpu",
        "root": str(root), "baseline_root": str(old), "baseline_head": git(old, "rev-parse", "HEAD").decode().strip(),
        "baseline_status_sha256": hashlib.sha256(git(old, "status", "--porcelain=v1", "-z")).hexdigest(),
        "unrelated_status_sha256": hashlib.sha256(git(unrelated, "status", "--porcelain=v1", "-z")).hexdigest(),
        "baseline_package_files": snapshots,
        "published_package_sha256": frozen, "archived_release_receipt_package_sha256": reported,
        "recordings_agree": frozen == reported,
        "local_package_sha256": calculated, "local_matches_published": calculated == frozen,
        "metadata_sha256": {str(p.relative_to(old)): sha(p) for p in (
            env, release, run / "run-v1/frozen-model-config.json", run / "run-v1/real-data-acceptance-soak100.json",
            run / "infrastructure/raw/mechanism-probe-soak100-C0.json",
        )},
        "scope": "Physical sibling isolation on this host; repository reads only. No remote runtime attestation.",
        "research_origin": "Independent implementation from audited equations; no checkout, formal data, tokenizer, checkpoint, environment or GPU shared.",
    }


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), sort_keys=True, indent=2))
