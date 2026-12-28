#!/usr/bin/env python3
"""Build the formal checkpoint ledger from mirrored receipts and event logs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ARMS = ("T0", "L0", "C0")
SCOPE = "cra-v1-three-arm.formal.{}"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror", type=Path, required=True)
    parser.add_argument("--events-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ledger = {"format": "cra-formal-checkpoint-ledger-v1", "arms": {}}
    for arm in ARMS:
        root = args.mirror / SCOPE.format(arm)
        if not root.exists():
            continue
        steps = []
        for directory in sorted(root.iterdir()):
            if not directory.name.startswith("step-"):
                continue
            receipt = directory / "receipt.json"
            state = directory / "state.pt"
            if not receipt.exists() or not state.exists():
                raise SystemExit(f"incomplete mirror entry: {directory}")
            payload = json.loads(receipt.read_text())
            digest = sha(state)
            if digest != payload["payload_sha256"]:
                raise SystemExit(f"mirror payload mismatch at {directory}")
            steps.append({
                "step": payload["progress"]["step"],
                "tokens": payload["progress"]["tokens"],
                "payload_sha256": digest,
                "state_bytes": state.stat().st_size,
                "receipt_sha256": sha(receipt),
                "binding": payload["binding"],
            })
        events = args.events_dir / f"events-formal-{arm}.jsonl"
        acknowledged = 0
        reached = False
        if events.exists():
            for line in events.read_text().splitlines():
                row = json.loads(line)
                if row["event"] == "checkpoint":
                    acknowledged += 1
                elif row["event"] == "stopped":
                    reached = bool(row["reached"])
        ledger["arms"][arm] = {
            "mirror_root": str(root.relative_to(args.mirror)),
            "checkpoints": steps,
            "acknowledged_checkpoints": acknowledged,
            "reached_target": reached,
            "events_sha256": sha(events) if events.exists() else None,
        }
    args.output.write_text(json.dumps(ledger, indent=2) + "\n")
    print(json.dumps({arm: len(row["checkpoints"]) for arm, row in ledger["arms"].items()}))


if __name__ == "__main__":
    main()
