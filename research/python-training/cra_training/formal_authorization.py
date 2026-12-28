"""Fail-closed launch verification for the CRA three-arm experiment."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import ARMS, CANDIDATE_45M
from .formal_data_gate import GateError, VerifiedData, object_json, read_artifact, require_digest, verify_handoff

MILESTONES = (0, *(2**power for power in range(20, 29)))
GATES = tuple(f"G{number:02d}" for number in range(1, 14))
EVENT_AUDIT = {"smoke10": GATES[:10], "soak100": GATES[:11], "formal": GATES}


@dataclass(frozen=True)
class RunAuthorization:
    protocol: dict[str, Any]
    protocol_sha256: str
    environment_sha256: str
    data: VerifiedData


def verify_launch(path: Path, expected_sha256: str, stage: str, data_gate: Path) -> RunAuthorization:
    if stage not in EVENT_AUDIT:
        raise GateError("unknown launch stage")
    path = path.resolve(strict=True)
    root = path.parent
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != require_digest(expected_sha256):
        raise GateError("launch receipt checksum mismatch")
    launch = object_json(raw)
    if launch.get("format") != "cra-formal-launch-v1":
        raise GateError("unsupported or draft launch receipt")
    if stage == "formal" and launch.get("decision") != "FORMAL_TRAINING_READY":
        raise GateError("formal training is not authorized")
    if stage != "formal" and launch.get("decision") not in {"REAL_DATA_ACCEPTANCE_READY", "FORMAL_TRAINING_READY"}:
        raise GateError("real-data acceptance is not authorized")
    protocol_digest = launch["protocol"]["sha256"]
    protocol = object_json(read_artifact(root, launch["protocol"]))
    if protocol.get("format") != "cra-formal-protocol-v1" or protocol.get("frozen") is not True:
        raise GateError("training protocol is not frozen")
    if (
        protocol.get("arms") != list(ARMS) or protocol.get("precision") != "fp32"
        or protocol.get("context") != CANDIDATE_45M.context or protocol.get("vocab") != CANDIDATE_45M.vocab
        or protocol.get("milestones") != list(MILESTONES)
        or protocol.get("microbatch") != 8 or protocol.get("accumulation") != 4
    ):
        raise GateError("protocol disagrees with the formal three-arm contract")
    if (
        type(protocol.get("seed")) is not int or type(protocol.get("stream_seed")) is not int
        or not (0 <= protocol["seed"] < 2**63 and 0 <= protocol["stream_seed"] < 2**63)
        or type(protocol.get("schedule_steps")) is not int or protocol["schedule_steps"] < 2
        or protocol.get("target_tokens") not in MILESTONES[1:]
    ):
        raise GateError("invalid seeds, schedule or target")
    for role in ("source_sha256", "environment_sha256", "data_gate_sha256", "train_stream_sha256", "validation_stream_sha256"):
        require_digest(protocol.get(role))
    init = protocol.get("initial_weights_sha256")
    if not isinstance(init, dict) or init.keys() != set(ARMS) or init["T0"] != init["L0"]:
        raise GateError("initial weight binding is incomplete")
    for digest in init.values():
        require_digest(digest)

    for key in EVENT_AUDIT[stage]:
        gate = launch["gates"][key]
        if gate.get("status") != "PASS":
            raise GateError(f"{key} did not pass")
        evidence = read_artifact(root, gate["evidence"])
        if not evidence.strip() or not gate.get("environment_identity") or not gate.get("configuration"):
            raise GateError(f"{key} lacks traceable evidence")
        if gate.get("blocking_reasons") != [] or not isinstance(gate.get("limitations"), list):
            raise GateError(f"{key} has blockers or lacks limitations")
    budget = object_json(read_artifact(root, launch["gates"]["G03"]["evidence"]))
    limit = _budget_limit(budget, stage, protocol_digest, root)
    data = verify_handoff(data_gate, protocol["data_gate_sha256"], vocab=protocol["vocab"], context=protocol["context"])
    return RunAuthorization({**protocol, "run_limit_seconds": limit}, protocol_digest, protocol["environment_sha256"], data)


def _budget_limit(budget: dict[str, Any], stage: str, protocol_digest: str, root: Path) -> float:
    """Return the authorized wall-clock cap; user-owned budgets skip amount checks."""
    if budget.get("authorization") == "USER_OWNED":
        record = object_json(read_artifact(root, budget["user_instruction_record"]))
        if (
            record.get("authorization") != "USER_OWNED" or record.get("owner") != "user"
            or record.get("agent_verifies_amounts") is not False
            or record.get("formal_start_requires_explicit_user_command") is not True
        ):
            raise GateError("user-owned budget record is incomplete")
        if budget.get("formal_start_authorized") is not True and stage == "formal":
            raise GateError("budget grants acceptance only, not formal training")
    else:
        if not read_artifact(root, budget["account_evidence"]).strip() or not budget.get("billing_mode"):
            raise GateError("actual provider billing evidence is required")
        hours = budget.get("authorized_billable_hours")
        rate = budget.get("effective_rate")
        credit = budget.get("remaining_account_credit")
        spending_cap = budget.get("authorized_currency_cap")
        if (any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                for value in (hours, rate, credit, spending_cap)) or hours <= 0 or not budget.get("currency")):
            raise GateError("billing rate, remaining funds, and authorized limits are not verified")
        paid_hours = hours if rate == 0 else min(hours, spending_cap / rate, credit / rate)
        seconds = budget.get("max_invocation_seconds", {})
        if (
            not isinstance(seconds, dict) or not seconds or not set(seconds) <= EVENT_AUDIT.keys()
            or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in seconds.values())
            or sum(seconds.values()) > paid_hours * 3600
        ):
            raise GateError("stage reservations exceed authorized billable time or cost")
    seconds = budget.get("max_invocation_seconds", {})
    try:
        limit = seconds[stage]
        if (
            budget.get("protocol_sha256") != protocol_digest or type(limit) not in (int, float)
            or not math.isfinite(limit) or limit <= 0
        ):
            raise GateError("GPU budget is not bound to this invocation and frozen protocol")
    except (KeyError, TypeError) as exc:
        raise GateError("no authorized GPU time for this stage") from exc
    if stage == "formal" and budget.get("formal_start_authorized") is not True:
        raise GateError("budget grants acceptance only, not formal training")
    return limit
