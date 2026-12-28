"""CRA-R/0.1 exploratory training on the HV-COMPACT candidate stream.

This driver is deliberately separate from the frozen three-arm formal protocol.
It refuses to start unless the HV exploratory authorization is present, the
source/data/config hashes match the frozen protocol, and the frozen execution
environment is visible.  It trains only the CRA decoder with the β rescoring
term; no other architecture is constructed.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from cra_training.config import Profile, config_for
from cra_training.data import PackedStream, Packing
from cra_training.flashcra import make_model
from cra_training.formal_batch import EffectiveBatchTrainer
from cra_training.formal_checkpoint import (
    CheckpointBinding,
    CheckpointProgress,
    CheckpointStore,
)
from cra_training.formal_driver import (
    GateError,
    append_event,
    environment,
    evaluate,
    reserve,
    run_updates,
)
from cra_training.formal_model import initial_models
from cra_training.optimizer import AdamW, CosineSchedule, ScheduleConfig

from . import data_gate

SCHEMA = "cra-r-hv-protocol-v1"
ARMS = ("C0",)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_sha256() -> str:
    digest = hashlib.sha256()
    packages = (
        Path(__file__).resolve().parent.parent / "cra_training",
        Path(__file__).resolve().parent,
    )
    for package in packages:
        for path in sorted(package.glob("*.py")):
            digest.update(f"{package.name}/{path.name}\0{sha256_file(path)}\n".encode())
    return digest.hexdigest()


def _object(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise GateError(f"{path} is not a JSON object")
    return raw


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise GateError(f"{label}: invalid sha256")
    return value


def _expected_splits(protocol: dict[str, Any] | None = None) -> tuple[str, ...]:
    if protocol is None:
        return (data_gate.TRAIN_SPLIT, *data_gate.EVAL_SPLITS)
    return (data_gate.TRAIN_SPLIT, *protocol["evaluation"]["splits"])


def verify(root: Path, protocol_path: Path, protocol_sha: str, gate: Path,
           gate_sha: str, authorization: Path) -> tuple[dict[str, Any], data_gate.ExploratoryHvData]:
    if sha256_file(protocol_path) != _digest(protocol_sha, "protocol"):
        raise GateError("protocol hash mismatch")
    protocol = _object(protocol_path)
    if protocol.get("schema") != SCHEMA or protocol.get("status") != "FROZEN":
        raise GateError("protocol is not a frozen CRA-R HV protocol")
    if protocol.get("source_sha256") != source_sha256():
        raise GateError("runtime source differs from the frozen protocol")
    expected = config_for("C0", Profile.PARAM_MATCHED)
    if protocol.get("model") != expected.to_json():
        raise GateError("model configuration differs from the verified 45M C0 shape")
    if protocol.get("arm") != "C0" or protocol.get("variant") != "combined":
        raise GateError("CRA-R must execute the verified combined decoder path")
    beta = protocol.get("rescore_beta")
    if type(beta) is not float or not 0.0 < beta <= 1.0:
        raise GateError("rescore beta must be a frozen positive float")
    if protocol.get("seed") != 20261202 or protocol.get("stream_seed") != 20261202:
        raise GateError("unexpected seed")
    for key in ("initial_weights_sha256", "train_stream_sha256", "environment_sha256"):
        _digest(protocol.get(key), key)
    limit = protocol.get("run_limit_seconds")
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise GateError("run limit must be a positive integer or null")
    if not isinstance(protocol.get("milestones"), list) or not protocol["milestones"]:
        raise GateError("milestones are missing")
    data = data_gate.verify(root, gate, gate_sha, authorization)
    frozen = protocol["data"]
    if frozen.get("gate_sha256") != gate_sha:
        raise GateError("protocol is bound to a different HV gate")
    if frozen.get("authorization_sha256") != data.authorization_sha256:
        raise GateError("protocol is bound to a different authorization")
    if frozen.get("tokenizer_sha256") != data.tokenizer_sha256:
        raise GateError("protocol is bound to a different tokenizer")
    if frozen.get("context") != data.context or frozen.get("vocab") != data.vocab:
        raise GateError("protocol context/vocab mismatch")
    if frozen.get("special") != data.special:
        raise GateError("protocol special-token ids mismatch")
    for name in _expected_splits(protocol):
        split = data.splits[name]
        pin = frozen["splits"].get(name)
        if not isinstance(pin, dict):
            raise GateError(f"protocol does not pin split {name}")
        if pin.get("documents") != len(split.documents) or pin.get("corpus_tokens") != split.corpus_tokens:
            raise GateError(f"{name}: document/token count differs from the protocol")
        if pin.get("manifest_sha256") != split.manifest_sha256:
            raise GateError(f"{name}: manifest hash differs from the protocol")
    train = data.splits[data_gate.TRAIN_SPLIT]
    if train.corpus_tokens < protocol["target_tokens"]:
        raise GateError("HV-COMPACT cannot reach the frozen target in one pass")
    batch = protocol["batch"]
    if batch["microbatch"] * batch["accumulation"] * data.context != batch["allocated_positions"]:
        raise GateError("batch arithmetic mismatch")
    if not 0 < batch.get("final_batch_rows", 0) <= batch["microbatch"]:
        raise GateError("final packed batch row count is missing or invalid")
    schedule = protocol["schedule"]
    if schedule["warmup_steps"] != math.ceil(0.02 * schedule["total_steps"]):
        raise GateError("warmup is not 2% of the frozen schedule")
    milestones = protocol["milestones"]
    if milestones != sorted(set(milestones)) or milestones[-1] != protocol["target_tokens"]:
        raise GateError("milestones must be strictly increasing and end at the target")
    return protocol, data


def attach_beta(model, beta: float) -> None:
    model.rescore_beta = float(beta)
    for module in model.modules():
        if hasattr(module, "rescore_beta"):
            module.rescore_beta = float(beta)


def build_model(protocol: dict[str, Any]):
    models = initial_models(protocol["seed"])
    model = models["C0"]
    del models
    attach_beta(model, protocol["rescore_beta"])
    return model


def initial_hash(model) -> str:
    import io

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return hashlib.sha256(buffer.getvalue()).hexdigest()


def evaluation(model, data, protocol, deadline):
    packing = Packing(data.context, protocol["batch"]["microbatch"], data.vocab)
    result = {}
    for name in _expected_splits(protocol):
        documents = data.documents(name)
        result[name] = evaluate(model, documents, packing, protocol["stream_seed"], deadline)
    return {"splits": result}


def run(args) -> None:
    root = Path(args.root).resolve(strict=True)
    protocol, data = verify(root, args.protocol.resolve(strict=True), args.protocol_sha,
                            args.data_gate.resolve(strict=True), args.data_gate_sha,
                            args.authorization.resolve(strict=True))
    if args.command == "preflight":
        model = build_model(protocol)
        print(json.dumps({
            "status": "CRA_R_PREFLIGHT_VERIFIED",
            "protocol_sha256": args.protocol_sha,
            "source_sha256": protocol["source_sha256"],
            "initial_weights_sha256": initial_hash(model),
            "train_stream_sha256": PackedStream(
                data.documents(data_gate.TRAIN_SPLIT),
                Packing(data.context, protocol["batch"]["microbatch"], data.vocab),
                protocol["stream_seed"],
            ).input_sha256.hex(),
        }))
        return
    if args.command != "run":
        raise GateError("unknown command")
    if not args.stage:
        raise GateError("run requires --stage")
    limit = protocol["run_limit_seconds"]
    if limit is None:
        if args.seconds is not None:
            raise GateError("this protocol has no hard deadline; omit --seconds")
    else:
        if not args.seconds or args.seconds <= 0:
            raise GateError("run requires a positive time budget")
        if limit < args.seconds:
            raise GateError("requested invocation exceeds the frozen limit")
    primary = Path(protocol["primary_root"]).resolve(strict=True)
    replica = Path(protocol["replica_root"]).resolve(strict=True)
    if primary == replica or primary in replica.parents or replica in primary.parents:
        raise GateError("primary and replica must be separate roots")
    os.umask(0o077)
    stage = args.stage
    stop_steps = {"smoke10": 10, "soak100": 100, "formal": protocol["schedule"]["total_steps"]}[stage]
    if stop_steps > protocol["schedule"]["total_steps"]:
        raise GateError("stage exceeds the frozen schedule")
    arm = protocol["arm"]
    left, right = primary / stage / arm, replica / stage / arm
    for path in (left, right):
        path.mkdir(parents=True, exist_ok=True)
    binding = CheckpointBinding(
        f"{protocol['run_id']}:{stage}", arm, protocol["variant"], args.protocol_sha,
        protocol["train_stream_sha256"], protocol["environment_sha256"],
    )
    scope = f"{protocol['run_id']}.{stage}.{arm}"
    with (replica / ".cra-r-hv-writer.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        store = CheckpointStore(left, right, binding)
        if not args.resume and any((path / "step-000000000000").exists() for path in (left, right)):
            raise GateError("existing initialization; use verified resume")
        reserve_seconds = float(protocol["publication_reserve_seconds"])
        if limit is not None and not 0 < reserve_seconds < args.seconds:
            raise GateError("invocation cannot cover the checkpoint reserve")
        started = time.monotonic()
        if limit is None:
            deadline = float("inf")
        else:
            reserve(replica / "allocations.jsonl", stage, limit, args.seconds, args.protocol_sha)
            deadline = started + args.seconds
        current = environment()
        environment_sha = hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
        if environment_sha != protocol["environment_sha256"]:
            raise GateError("current GPU environment is not the frozen environment")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        random.seed(protocol["seed"])
        torch.manual_seed(protocol["seed"])
        model = build_model(protocol)
        actual_hash = initial_hash(model)
        if actual_hash != protocol["initial_weights_sha256"]:
            raise GateError("initial weights differ from the frozen preflight hash")
        model.cuda()
        packing = Packing(data.context, protocol["batch"]["microbatch"], data.vocab)
        train = PackedStream(data.documents(data_gate.TRAIN_SPLIT), packing, protocol["stream_seed"])
        if train.input_sha256.hex() != protocol["train_stream_sha256"]:
            raise GateError("packed training stream identity changed")
        optimizer = AdamW(model.named_parameters(), validate=False)
        schedule = CosineSchedule(ScheduleConfig(
            peak_lr=protocol["schedule"]["peak_lr"],
            min_lr=protocol["schedule"]["min_lr"],
            warmup_steps=protocol["schedule"]["warmup_steps"],
            total_steps=protocol["schedule"]["total_steps"],
        ))
        trainer = EffectiveBatchTrainer(model, optimizer, schedule, train,
                                        protocol["batch"]["accumulation"])
        evaluate_at = None if args.no_eval else (lambda: evaluation(model, data, protocol, deadline))
        run_updates(
            trainer, store, right / "events.jsonl", scope,
            resume=args.resume, stop_steps=stop_steps, invocation_stop=stop_steps,
            until=protocol["target_tokens"] if stage == "formal" else None,
            started=started, deadline=deadline, reserve_seconds=reserve_seconds,
            evaluate_at=evaluate_at, evaluate_at_end=evaluate_at,
            milestones=tuple(protocol["milestones"]),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "run"))
    parser.add_argument("--root", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha", required=True)
    parser.add_argument("--data-gate", type=Path, required=True)
    parser.add_argument("--data-gate-sha", required=True)
    parser.add_argument("--authorization", type=Path, required=True)
    parser.add_argument("--stage", choices=("smoke10", "soak100", "formal"))
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-eval", action="store_true")
    args = parser.parse_args()
    try:
        run(args)
    except (GateError, data_gate.HvDataError, OSError, ValueError) as exc:
        parser.exit(2, f"launch refused: {exc}\n")


if __name__ == "__main__":
    main()
