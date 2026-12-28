"""The formal run loop. No synthetic or candidate fallback is available here."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import signal
import subprocess
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import ARMS
from .data import PackedStream, Packing, batch_tensors
from .formal_authorization import EVENT_AUDIT, MILESTONES, verify_launch
from .formal_batch import EffectiveBatchTrainer, TokenCounts
from .formal_checkpoint import CheckpointBinding, CheckpointProgress, CheckpointStore
from .formal_data_gate import GateError, object_json, sha256_file
from .formal_model import FORMAL_VARIANTS, initial_models, initial_weights_sha256
from .model import Backend, causal_targets_packed
from .optimizer import AdamW, CosineSchedule, ScheduleConfig
from .runtime import TrainingError


def source_sha256() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(f"{path.name}\0{sha256_file(path)}\n".encode())
    return digest.hexdigest()


def environment() -> dict:
    import triton

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (8, 0):
        raise GateError("one approved SM80 A100 must be visible")
    name = torch.cuda.get_device_name(0)
    if name != "NVIDIA A100-PCIE-40GB":
        raise GateError("this protocol has not validated the visible accelerator")
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,driver_version", "--format=csv,noheader"], text=True, timeout=5,
    ).strip().splitlines()
    if len(gpu) != 1:
        raise GateError("device inventory mismatch")
    return dict(gpu=gpu[0], name=name, torch=str(torch.__version__), cuda=torch.version.cuda, triton=triton.__version__)


def append_event(path: Path, event: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def reserve(path: Path, stage: str, cap: float, requested: int, protocol_sha256: str) -> None:
    if not 0 < requested <= cap:
        raise GateError("time reservation exceeds authorization")
    used = 0
    if path.is_file():
        for line in path.read_bytes().splitlines():
            row = object_json(line)
            if row["protocol_sha256"] != protocol_sha256 or type(row["seconds"]) is not int or row["seconds"] <= 0:
                raise GateError("time reservation ledger is inconsistent")
            if row["stage"] == stage:
                used += row["seconds"]
    if used + requested > cap:
        raise GateError("cumulative time reservation exceeds authorization")
    # A crash never restores the allocation automatically. Reconcile it against
    # official billing before changing the approved protocol or granting a refill.
    append_event(path, dict(stage=stage, seconds=requested, protocol_sha256=protocol_sha256))


@torch.no_grad()
def evaluate(model, documents, packing, seed: int, deadline: float) -> dict:
    """Evaluate only the pre-approved Development split, weighted by labels."""
    model.eval()
    stream = PackedStream(documents, packing, seed)
    backend = Backend("fp32")
    nlls, supervised = [], 0
    with backend.math_mode():
        while (rows := stream.next_batch()) is not None:
            if time.monotonic() >= deadline:
                return dict(status="NOT_RUN_TO_COMPLETION", supervised=supervised)
            tokens, segments = batch_tensors(rows)
            labels = causal_targets_packed(tokens, segments).cuda()
            mask = labels >= 0
            logits, _ = model(tokens.cuda(), segments.cuda(), backend=backend)
            nlls.append(float(F.cross_entropy(logits[mask], labels[mask], reduction="sum")))
            supervised += int(mask.count_nonzero())
    if not supervised or not all(map(math.isfinite, nlls)):
        raise TrainingError("missing or nonfinite validation supervision")
    return dict(status="PASS", loss=math.fsum(nlls) / supervised, supervised=supervised)


def require_offhost_ack(root: Path, progress: CheckpointProgress, digest: str, scope: str, deadline: float) -> None:
    path = root / progress.name / "offhost.json"
    while not path.is_file() and time.monotonic() < deadline:
        time.sleep(0.5)
    if not path.is_file() or object_json(path.read_bytes()) != {
        "step": progress.name, "sha256": digest, "scope": scope, "independent_copy_verified": True,
    }:
        raise GateError("checkpoint is not confirmed by the independent mirror")


@contextmanager
def pause_signal():
    requested = False

    def stop(_signum, _frame):
        nonlocal requested
        requested = True

    signals = (signal.SIGTERM, signal.SIGINT)
    previous = {number: signal.signal(number, stop) for number in signals}
    try:
        yield lambda: requested
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def run_updates(trainer, store: CheckpointStore, log: Path, scope: str, *,
                resume: bool, stop_steps: int, invocation_stop: int, until: int | None,
                started: float, deadline: float, reserve_seconds: float,
                checkpoint_at: int | None = None, evaluate_at=None,
                evaluate_at_end=None, milestones=None) -> CheckpointProgress:
    """Commit only whole updates; publish an off-host-acknowledged stop receipt."""
    with pause_signal() as stopped:
        if time.monotonic() + reserve_seconds >= deadline:
            raise GateError("preparation consumed the time available before checkpoint reserve")
        right = store.roots[1]

        def publish(current):
            digest = store.save_trainer(trainer, current)
            append_event(log, dict(event="mirror_pending", step=current.step, sha256=digest))
            require_offhost_ack(right, current, digest, scope, deadline)
            append_event(log, dict(event="checkpoint", step=current.step, sha256=digest))

        if resume:
            progress = store.restore_trainer(trainer)
            digest = sha256_file(right / progress.name / "state.pt")
            require_offhost_ack(right, progress, digest, scope, deadline)
        else:
            progress = CheckpointProgress(0, TokenCounts(0, 0, 0, 0))
            publish(progress)
        last_saved = progress.step
        last_evaluated = None
        if not resume and evaluate_at is not None:
            trainer.model.eval()
            append_event(log, dict(event="validation", step=progress.step, milestone=0,
                                   **evaluate_at()))
            trainer.model.train()
            last_evaluated = progress.step
        append_event(log, dict(event="start", resume=resume, step=progress.step, pid=os.getpid()))
        is_cuda = trainer.device.type == "cuda"
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(trainer.device)
        while (
            not stopped() and time.monotonic() + reserve_seconds < deadline
            and progress.step < invocation_stop and (until is None or progress.tokens.corpus < until)
        ):
            before = progress
            start_step = time.monotonic()
            update = trainer.step()
            memory = {}
            if is_cuda:
                torch.cuda.synchronize(trainer.device)
                memory = dict(peak_allocated=torch.cuda.max_memory_allocated(trainer.device),
                              peak_reserved=torch.cuda.max_memory_reserved(trainer.device))
            totals = {key: getattr(before.tokens, key) + value for key, value in asdict(update.tokens).items()}
            progress = CheckpointProgress(before.step + 1, TokenCounts(**totals))
            append_event(log, dict(event="update", step=progress.step, elapsed_seconds=time.monotonic()-start_step,
                                   total_tokens=asdict(progress.tokens), **memory, **asdict(update)))
            crossings = [m for m in (MILESTONES if milestones is None else milestones)
                         if before.tokens.corpus < m <= progress.tokens.corpus]
            if crossings or progress.step == checkpoint_at:
                publish(progress)
                last_saved = progress.step
                if crossings:
                    append_event(log, dict(event="milestone", step=progress.step, milestones=crossings))
                    if evaluate_at is not None and time.monotonic() + reserve_seconds < deadline:
                        trainer.model.eval()
                        append_event(log, dict(event="validation", step=progress.step,
                                               milestone=crossings[-1], **evaluate_at()))
                        trainer.model.train()
                        last_evaluated = progress.step
        if progress.step > last_saved:
            publish(progress)
        reached = progress.tokens.corpus >= until if until is not None else progress.step == stop_steps
        if (reached and not stopped() and evaluate_at_end is not None
                and last_evaluated != progress.step and time.monotonic() + reserve_seconds < deadline):
            append_event(log, dict(event="validation", step=progress.step, **evaluate_at_end()))
        append_event(log, dict(event="stopped", reached=reached, paused=stopped(),
                               elapsed_seconds=time.monotonic()-started, **asdict(progress)))
        return progress


def run(args) -> None:
    auth = verify_launch(args.launch, args.launch_sha256, args.stage, args.data_gate)
    plan = auth.protocol
    if source_sha256() != plan["source_sha256"]:
        raise GateError("formal runtime source differs from frozen source")
    if args.command == "preflight":
        print(json.dumps({"status": "RECEIPTS_VERIFIED", "stage": args.stage, "protocol_sha256": auth.protocol_sha256}))
        return
    replica = Path(plan["replica_root"]).resolve(strict=True)
    primary = Path(plan["primary_root"]).resolve(strict=True)
    if primary == replica or primary in replica.parents or replica in primary.parents or primary.stat().st_dev == replica.stat().st_dev:
        raise GateError("the verified plan must point to separate mounted storage")
    if args.command == "run" and args.stage == "formal" and args.until not in MILESTONES[1:]:
        raise GateError("an exact registered milestone is required")
    if args.command == "run" and args.stage == "formal" and not 0 < args.until <= plan["target_tokens"]:
        raise GateError("milestone exceeds the common authorized target")
    if args.stage != "formal" and args.until is not None:
        raise GateError("real-data acceptance uses fixed optimizer-step limits")
    if args.pause_after_step is not None and (args.stage != "soak100" or not 1 <= args.pause_after_step < 100):
        raise GateError("controlled interruption is valid only inside the 100-step acceptance")
    os.umask(0o077)
    stage_primary = primary / args.stage
    stage_replica = replica / args.stage
    left, right = stage_primary / args.arm, stage_replica / args.arm
    binding = CheckpointBinding(
        f"{plan['run_id']}:{args.stage}", args.arm, FORMAL_VARIANTS[args.arm], auth.protocol_sha256,
        plan["train_stream_sha256"], auth.environment_sha256,
    )
    scope = f"{plan['run_id']}.{args.stage}.{args.arm}"
    if not left.resolve().is_relative_to(primary) or not right.resolve().is_relative_to(replica):
        raise GateError("checkpoint stage or arm escaped the approved storage roots")
    if args.command != "run":
        # Published step files are immutable. Read without claiming the writer
        # lease or creating paths, including while another process trains.
        store = CheckpointStore(left, right, binding)
        if args.command == "inspect-checkpoint":
            print(json.dumps(store.inspect_replicas(args.step, expected_sha256=args.checkpoint_sha256)))
            return
        progress, expected = store.current_receipt()
        require_offhost_ack(right, progress, expected, scope, time.monotonic())
        print(json.dumps(asdict(progress)))
        return
    with (replica / ".cra-formal-writer.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        for root in (left, right):
            root.mkdir(parents=True, exist_ok=True)
        store = CheckpointStore(left, right, binding)
        if not args.resume and any((root / "step-000000000000").exists() for root in (left, right)):
            raise GateError("existing initialization; use verified resume")
        reserve_seconds = float(plan["publication_reserve_seconds"])
        if not math.isfinite(reserve_seconds) or reserve_seconds <= 0 or reserve_seconds >= args.seconds:
            raise GateError("invocation time cannot cover the frozen checkpoint reserve")
        started = time.monotonic()
        reserve(replica / "allocations.jsonl", args.stage, plan["run_limit_seconds"], args.seconds, auth.protocol_sha256)
        deadline = started + args.seconds
        environment_digest = hashlib.sha256(json.dumps(environment(), sort_keys=True).encode()).hexdigest()
        if environment_digest != auth.environment_sha256:
            raise GateError("current GPU environment is not the frozen environment")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        random.seed(plan["seed"])
        torch.manual_seed(plan["seed"])
        models = initial_models(plan["seed"])
        model = models[args.arm]
        if initial_weights_sha256(model) != plan["initial_weights_sha256"][args.arm]:
            raise GateError("frozen initial weights differ")
        del models
        model.cuda()
        packing = Packing(plan["context"], plan["microbatch"], plan["vocab"])
        ids = set()
        train = PackedStream(auth.data.documents("train", ids), packing, plan["stream_seed"])
        development = auth.data.documents("validation", ids)
        del ids
        check_development = PackedStream(development, packing, plan["stream_seed"])
        if train.input_sha256.hex() != plan["train_stream_sha256"] or check_development.input_sha256.hex() != plan["validation_stream_sha256"]:
            raise GateError("sample order or packed stream identity changed")
        del check_development
        if args.stage == "formal" and sum(map(len, train.documents)) < plan["target_tokens"]:
            raise GateError("single-pass released stream cannot reach the authorized common target")
        optimizer = AdamW(model.named_parameters(), validate=False)
        steps = plan["schedule_steps"]
        schedule = CosineSchedule(ScheduleConfig(warmup_steps=math.ceil(0.02 * steps), total_steps=steps))
        trainer = EffectiveBatchTrainer(model, optimizer, schedule, train, plan["accumulation"])
        stop_steps = {"smoke10": 10, "soak100": 100}.get(args.stage, steps)
        run_updates(
            trainer, store, right / "events.jsonl", scope,
            resume=args.resume, stop_steps=stop_steps, invocation_stop=args.pause_after_step or stop_steps,
            until=args.until, started=started, deadline=deadline, reserve_seconds=reserve_seconds,
            checkpoint_at=50 if args.stage == "soak100" else None,
            evaluate_at=lambda: evaluate(model, development, packing, plan["stream_seed"], deadline),
            evaluate_at_end=lambda: evaluate(model, development, packing, plan["stream_seed"], deadline),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "status", "inspect-checkpoint", "run"))
    parser.add_argument("--launch", required=True, type=Path)
    parser.add_argument("--launch-sha256", required=True)
    parser.add_argument("--data-gate", required=True, type=Path)
    parser.add_argument("--stage", choices=EVENT_AUDIT, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--until", type=int)
    parser.add_argument("--seconds", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pause-after-step", type=int)
    parser.add_argument("--step", type=int)
    parser.add_argument("--checkpoint-sha256")
    args = parser.parse_args()
    if args.command != "preflight" and not args.arm:
        parser.error("--arm is required for this command")
    if args.command == "inspect-checkpoint" and args.step is None:
        parser.error("--step is required to inspect replicas")
    if args.command == "run" and not args.seconds:
        parser.error("--seconds is required for run")
    try:
        run(args)
    except (GateError, OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"launch refused: {exc}\n")


if __name__ == "__main__":
    main()
