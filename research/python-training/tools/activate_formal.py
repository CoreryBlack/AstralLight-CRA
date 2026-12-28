#!/usr/bin/env python3
"""Promote G12/G13 and freeze the formal launch receipt after acceptance."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infrastructure", type=Path, required=True)
    parser.add_argument("--soak-report", type=Path, required=True)
    parser.add_argument("--lifecycle-report", type=Path, required=True)
    parser.add_argument("--formal-seconds", type=int, default=14400)
    args = parser.parse_args()
    infra = args.infrastructure.resolve()
    soak = args.soak_report.resolve()
    lifecycle = args.lifecycle_report.resolve()
    for path in (soak, lifecycle):
        if path.parent != infra:
            raise SystemExit("evidence reports must live inside the launch root")
    budget = infra / "budget-verification.json"
    payload = json.loads(budget.read_text())
    payload["max_invocation_seconds"]["formal"] = args.formal_seconds
    payload["formal_start_authorized"] = True
    budget.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    for name in ("hardware-gate-status.json", "formal-launch-gate.json"):
        gate = json.loads((infra / name).read_text())
        gate["gates"]["G12"].update(
            status="PASS", evidence={"path": soak.name, "sha256": sha(soak)},
            configuration="Three arms, 100 optimizer updates each with a controlled 50-step stop and new-process resume; independent mirror checkpoints verified",
            blocking_reasons=[], limitations=["Single run per arm; no replacement-instance recovery."])
        gate["gates"]["G13"].update(
            status="PASS", evidence={"path": lifecycle.name, "sha256": sha(lifecycle)},
            configuration="Real-data start, pause, resume, status, inspect and mirror acknowledgement exercised",
            blocking_reasons=[], limitations=["Release/recreate recovery remains NOT_RUN."])
        gate["gates"]["G03"]["evidence"] = {"path": budget.name, "sha256": sha(budget)}
        gate["decision"] = "FORMAL_TRAINING_READY"
        gate["allow_formal_launch"] = True
        for item in gate["gates"].values():
            item["evidence"] = {"path": item["evidence"]["path"], "sha256": sha(infra / item["evidence"]["path"])}
        for key in ("protocol", "follow_up", "postflight", "non_data_blockers"):
            if key in gate:
                gate[key] = {"path": gate[key]["path"], "sha256": sha(infra / gate[key]["path"])}
        (infra / name).write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"decision": "FORMAL_TRAINING_READY", "launch_sha256": sha(infra / "formal-launch-gate.json")}))


if __name__ == "__main__":
    main()
