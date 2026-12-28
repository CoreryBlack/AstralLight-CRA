#!/usr/bin/env python3
"""Synthetic GPU acceptance checks for the formal three-arm Python trainer.

The default invocation is a metadata-only dry run.  The execution path is
explicitly CUDA-only because this tool is intended for the formal GPU runner,
not as a CPU acceptance test.
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import tempfile
from typing import Any
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

# A tool launched by path does not otherwise have the training package's parent
# on sys.path.  This also makes the isolated child-process invocation explicit.
TOOLS = Path(__file__).resolve().parent
TRAINING_ROOT = TOOLS.parent
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

import torch
import torch.nn.functional as F

from cra_training.config import ARMS, Profile, config_for, executions
from cra_training.data import PackedStream, Packing, batch_tensors
from cra_training.flashcra import make_model
from cra_training.formal_batch import EffectiveBatchTrainer, TokenCounts
from cra_training.formal_checkpoint import (
    CheckpointBinding,
    CheckpointProgress,
    CheckpointStore,
)
from cra_training.formal_model import (
    FORMAL_VARIANTS,
    initial_models,
    initial_weights_sha256,
)
from cra_training.model import Backend, causal_targets_packed
from cra_training.optimizer import AdamW, CosineSchedule, ScheduleConfig
from cra_training.runtime import TrainingError


FP32_TOLERANCE = 2.0e-5
LOSS_TOLERANCE = 1.0e-5
ACCUMULATION_FACTORS = (1, 2, 3)
STREAM_SEED = 17
CONTEXT = 16
ROWS_PER_BATCH = 1
SCHEDULE = ScheduleConfig(peak_lr=3.0e-4, min_lr=3.0e-5, warmup_steps=1, total_steps=12)


def synthetic_documents() -> list[list[int]]:
    """Include short docs, packed docs, context cuts, and final padding."""

    return [
        [1, 2],
        [3, 4, 5, 6, 7],
        list(range(8, 25)),
        [25, 26, 27],
        list(range(28, 48)),
        [48, 49],
        list(range(50, 67)),
        [67, 68, 69, 70, 71, 72],
        list(range(73, 91)),
        [91, 92, 93],
        list(range(94, 111)),
        [111, 112],
        list(range(113, 132)),
        [132, 133, 134, 135],
        list(range(136, 151)),
        [151, 152],
    ]


def stream_for(config, *, seed: int = STREAM_SEED) -> PackedStream:
    return PackedStream(
        synthetic_documents(),
        Packing(CONTEXT, ROWS_PER_BATCH, config.vocab),
        seed=seed,
    )


def token_counts(stream: PackedStream, before, after, supervised: int) -> TokenCounts:
    corpus = supervised + after.document - before.document
    corpus += int(after.offset > 0) - int(before.offset > 0)
    return TokenCounts(
        allocated=ROWS_PER_BATCH * CONTEXT,
        non_padding=0,
        supervised=supervised,
        corpus=corpus,
    )


def collect_batches(stream: PackedStream, accumulation_steps: int):
    before = stream.checkpoint()
    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    allocated = 0
    non_padding = 0
    supervised = 0
    for _ in range(accumulation_steps):
        rows = stream.next_batch()
        if rows is None or len(rows) != ROWS_PER_BATCH:
            raise RuntimeError("synthetic stream is too short for the requested accumulation")
        tokens, segments = batch_tensors(rows)
        labels = torch.full_like(tokens, -1)
        if tokens.shape[1] > 1:
            same = (segments[:, 1:] == segments[:, :-1]) & (segments[:, 1:] >= 0)
            labels[:, :-1] = torch.where(
                same, tokens[:, 1:], torch.full_like(tokens[:, 1:], -1)
            )
        valid = int((labels >= 0).sum())
        allocated += int(tokens.numel())
        non_padding += int((segments >= 0).sum())
        supervised += valid
        batches.append((tokens, segments, labels))
    if supervised == 0:
        raise RuntimeError("synthetic reference batch unexpectedly has no supervision")
    after = stream.checkpoint()
    counts = TokenCounts(
        allocated,
        non_padding,
        supervised,
        supervised + after.document - before.document
        + int(after.offset > 0)
        - int(before.offset > 0),
    )
    return batches, counts


def make_model_from_source(arm: str, source, device: str):
    model = make_model(source.config, arm, FORMAL_VARIANTS[arm])
    model.load_state_dict(source.state_dict(), strict=True)
    return model.to(device)


def make_trainer(arm: str, source, device: str, accumulation_steps: int):
    model = make_model_from_source(arm, source, device)
    optimizer = AdamW(model.named_parameters())
    scheduler = CosineSchedule(SCHEDULE)
    stream = stream_for(model.config)
    return EffectiveBatchTrainer(model, optimizer, scheduler, stream, accumulation_steps)


def make_trainer_from_seed(arm: str, seed: int, device: str, accumulation_steps: int):
    models = initial_models(seed)
    source = models[arm]
    trainer = make_trainer(arm, source, device, accumulation_steps)
    del models
    return trainer


def tensor_digest(named_tensors) -> str:
    digest = sha256()
    for name, tensor in sorted(named_tensors, key=lambda item: item[0]):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def model_digest(model) -> str:
    return tensor_digest(model.named_parameters())


def optimizer_digest(optimizer) -> dict[str, str]:
    return {
        "first": tensor_digest(optimizer.first.items()),
        "second": tensor_digest(optimizer.second.items()),
    }


def jsonable(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def result_dict(result) -> dict[str, Any]:
    return {
        "tokens": asdict(result.tokens),
        "loss": result.loss,
        "lr": result.lr,
        "grad_norm": result.grad_norm,
        "clip": result.clip,
    }


def max_named_difference(left, right) -> tuple[float, str]:
    maximum = 0.0
    worst = ""
    left_items = dict(left)
    right_items = dict(right)
    if left_items.keys() != right_items.keys():
        raise AssertionError("named tensor layouts differ")
    for name in left_items:
        a = left_items[name].detach().cpu()
        b = right_items[name].detach().cpu()
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f"tensor layout differs for {name}")
        difference = float((a - b).abs().max()) if a.numel() else 0.0
        if difference > maximum:
            maximum, worst = difference, name
    return maximum, worst


def capture_ledgers(model, batches, backend: Backend):
    ledgers = []
    was_training = model.training
    model.eval()
    with torch.no_grad(), backend.math_mode():
        for tokens, segments, _labels in batches:
            _logits, pairs = model(
                tokens.to(model.embedding.weight.device),
                segments.to(model.embedding.weight.device),
                backend=backend,
                record_pairs=True,
            )
            ledgers.append(jsonable(pairs))
    model.train(was_training)
    return ledgers


def run_reference_step(trainer: EffectiveBatchTrainer, batches, counts: TokenCounts):
    model = trainer.model
    backend = Backend("fp32")
    optimizer = trainer.optimizer
    captured_grads: dict[str, torch.Tensor] = {}
    original_step = optimizer.step

    def capture_step(lr):
        captured_grads.update(
            {
                name: parameter.grad.detach().cpu().clone()
                for name, parameter in optimizer.parameters.items()
            }
        )
        return original_step(lr)

    optimizer.step = capture_step
    try:
        model.train()
        model.zero_grad(set_to_none=True)
        tokens = torch.cat([batch[0] for batch in batches], dim=0).to(model.embedding.weight.device)
        segments = torch.cat([batch[1] for batch in batches], dim=0).to(model.embedding.weight.device)
        labels = torch.cat([batch[2] for batch in batches], dim=0).to(model.embedding.weight.device)
        with backend.math_mode():
            logits, _ = model(tokens, segments, backend=backend)
            mask = labels >= 0
            nll = F.cross_entropy(logits[mask], labels[mask], reduction="sum")
            loss = nll / counts.supervised
            loss.backward()
        lr = trainer.scheduler.learning_rate()
        optimizer.step(lr)
        trainer.scheduler.advance()
    finally:
        optimizer.step = original_step
    return {
        "tokens": counts,
        "loss": float(loss.detach()),
        "lr": lr,
        "grad_norm": optimizer.last_grad_norm,
        "clip": optimizer.last_clip,
        "grads": captured_grads,
    }


def run_actual_step(trainer: EffectiveBatchTrainer, accumulation_steps: int):
    captured_grads: dict[str, torch.Tensor] = {}
    original_step = trainer.optimizer.step
    call_counts = {}

    def capture_step(lr):
        captured_grads.update(
            {
                name: parameter.grad.detach().cpu().clone()
                for name, parameter in trainer.optimizer.parameters.items()
            }
        )
        return original_step(lr)

    with contextlib.ExitStack() as stack:
        for number in range(1, trainer.model.config.blocks + 1):
            block = getattr(trainer.model.block, str(number))
            call_counts[number] = stack.enter_context(
                patch.object(block, "run", wraps=block.run)
            )
        trainer.optimizer.step = capture_step
        try:
            result = trainer.step()
        finally:
            trainer.optimizer.step = original_step
    live_counts = {number: mock.call_count for number, mock in call_counts.items()}
    expected_counts = {
        number: sum(stage["block"] == number for stage in trainer.model.stages())
        * accumulation_steps
        for number in call_counts
    }
    return result, captured_grads, live_counts, expected_counts


def compare_accumulation(arm: str, source, device: str, accumulation_steps: int):
    trainer = make_trainer(arm, source, device, accumulation_steps)
    reference = make_trainer(arm, source, device, accumulation_steps)
    reference_batches, reference_counts = collect_batches(
        reference.stream, accumulation_steps
    )
    expected = run_reference_step(reference, reference_batches, reference_counts)
    actual_result, actual_grads, live_counts, expected_counts = run_actual_step(
        trainer, accumulation_steps
    )

    if actual_result.tokens != expected["tokens"]:
        raise AssertionError(f"{arm} accumulation {accumulation_steps}: token counters differ")
    if trainer.stream.checkpoint().to_json() != reference.stream.checkpoint().to_json():
        raise AssertionError(f"{arm} accumulation {accumulation_steps}: stream cursor differs")
    if trainer.optimizer.step_count != reference.optimizer.step_count:
        raise AssertionError(f"{arm} accumulation {accumulation_steps}: optimizer counter differs")
    if trainer.scheduler.state_dict() != reference.scheduler.state_dict():
        raise AssertionError(f"{arm} accumulation {accumulation_steps}: scheduler differs")
    if live_counts != expected_counts:
        raise AssertionError(
            f"{arm} accumulation {accumulation_steps}: live execution counts "
            f"{live_counts} != {expected_counts}"
        )

    gradient_diff, gradient_name = max_named_difference(actual_grads.items(), expected["grads"].items())
    parameter_diff, parameter_name = max_named_difference(
        trainer.model.named_parameters(), reference.model.named_parameters()
    )
    first_diff, first_name = max_named_difference(
        trainer.optimizer.first.items(), reference.optimizer.first.items()
    )
    second_diff, second_name = max_named_difference(
        trainer.optimizer.second.items(), reference.optimizer.second.items()
    )
    loss_diff = abs(actual_result.loss - expected["loss"])
    norm_diff = abs(actual_result.grad_norm - expected["grad_norm"])
    clip_diff = abs(actual_result.clip - expected["clip"])
    if gradient_diff > FP32_TOLERANCE:
        raise AssertionError(f"{arm} accumulation {accumulation_steps}: gradient diff {gradient_diff} at {gradient_name}")
    if parameter_diff > FP32_TOLERANCE:
        raise AssertionError(f"{arm} accumulation {accumulation_steps}: parameter diff {parameter_diff} at {parameter_name}")
    if first_diff > FP32_TOLERANCE or second_diff > FP32_TOLERANCE:
        raise AssertionError(f"{arm} accumulation {accumulation_steps}: optimizer moment diff exceeds tolerance")
    if loss_diff > LOSS_TOLERANCE:
        raise AssertionError(f"{arm} accumulation {accumulation_steps}: loss diff {loss_diff}")
    if norm_diff > FP32_TOLERANCE or clip_diff > FP32_TOLERANCE:
        raise AssertionError(f"{arm} accumulation {accumulation_steps}: optimizer metric differs")

    report = {
        "arm": arm,
        "accumulation_steps": accumulation_steps,
        "tokens": asdict(actual_result.tokens),
        "loss_abs_diff": loss_diff,
        "gradient_max_abs_diff": gradient_diff,
        "gradient_worst_parameter": gradient_name,
        "parameter_max_abs_diff": parameter_diff,
        "parameter_worst_parameter": parameter_name,
        "first_moment_max_abs_diff": first_diff,
        "first_moment_worst_parameter": first_name,
        "second_moment_max_abs_diff": second_diff,
        "second_moment_worst_parameter": second_name,
        "grad_norm_abs_diff": norm_diff,
        "clip_abs_diff": clip_diff,
        "live_execution_counts": live_counts,
        "expected_execution_counts": expected_counts,
        "scheduler": trainer.scheduler.state_dict(),
        "stream_cursor": trainer.stream.checkpoint().to_json(),
    }
    del trainer, reference
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def fair_initialization_report(models) -> dict[str, Any]:
    baseline = dict(models["T0"].named_parameters())
    arms = {}
    for arm in ARMS:
        model = models[arm]
        shared = 0
        aliases = []
        for name, parameter in model.named_parameters():
            source = baseline.get(name)
            if source is not None and source.shape == parameter.shape:
                if not torch.equal(parameter, source):
                    raise AssertionError(f"{arm}: shared initialization differs for {name}")
                if arm != "T0" and parameter.data_ptr() == source.data_ptr():
                    aliases.append(name)
                shared += parameter.numel()
        if aliases:
            raise AssertionError(f"{arm}: shared initialization aliases T0 storage")
        stage_counts = {}
        for stage in model.stages():
            stage_counts[str(stage["block"])] = stage_counts.get(str(stage["block"]), 0) + 1
        arms[arm] = {
            "variant": FORMAL_VARIANTS[arm],
            "config": model.config.to_json(),
            "stored_blocks": len(list(model.block.children())),
            "executed_stages": len(model.stages()),
            "executions_by_block": stage_counts,
            "parameters": model.parameter_count(),
            "shared_parameters_equal_to_t0": shared,
            "initial_weights_sha256": initial_weights_sha256(model),
        }
    return arms


def assert_unequal_supervision(seed: int = STREAM_SEED):
    config = config_for("T0", Profile.PARAM_MATCHED)
    stream = stream_for(config, seed=seed)
    first, _ = collect_batches(stream, 1)
    second, _ = collect_batches(stream, 1)
    counts = [int((batch[2] >= 0).sum()) for batch in (*first, *second)]
    if counts[0] == counts[1]:
        raise AssertionError("synthetic fixture did not produce unequal microbatch supervision")
    return counts


def zero_supervision_probe(device: str, seed: int):
    trainer = make_trainer_from_seed("T0", seed, device, 1)
    original_cursor = trainer.stream.checkpoint().to_json()
    context = trainer.stream.packing.context
    zero_rows = [[(index + 1, index) for index in range(context)]]
    trainer.stream.next_batch = lambda: zero_rows
    try:
        try:
            trainer.step()
        except TrainingError as exc:
            if "no supervised tokens" not in str(exc):
                raise AssertionError(f"unexpected zero-supervision error: {exc}") from exc
        else:
            raise AssertionError("zero-supervision batch was accepted")
    finally:
        trainer.stream.next_batch = PackedStream.next_batch.__get__(trainer.stream)
    if trainer.stream.checkpoint().to_json() != original_cursor:
        raise AssertionError("zero-supervision rejection moved the stream cursor")
    if trainer.optimizer.step_count != 0 or trainer.scheduler.step != 0:
        raise AssertionError("zero-supervision rejection advanced trainer state")
    del trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"rejected": True, "cursor_unchanged": True, "state_unchanged": True}


def checkpoint_binding(trainer, arm: str, seed: int):
    return CheckpointBinding(
        run_id=f"formal-gpu-synthetic-{seed}",
        arm=arm,
        variant=FORMAL_VARIANTS[arm],
        protocol_sha256=sha256(b"cra-formal-checkpoint-v1").hexdigest(),
        stream_sha256=trainer.stream.input_sha256.hex(),
        environment_sha256=sha256(b"formal-gpu-synthetic-acceptance-v1").hexdigest(),
    )


def checkpoint_observation(trainer, result, ledgers, random_draw, torch_draw):
    return {
        "random_draw": random_draw,
        "torch_draw": torch_draw.tolist(),
        "torch_cuda_draw": torch.rand(4, device="cuda").tolist(),
        "result": result_dict(result),
        "model_digest": model_digest(trainer.model),
        "optimizer_digest": optimizer_digest(trainer.optimizer),
        "scheduler": trainer.scheduler.state_dict(),
        "cursor": trainer.stream.checkpoint().to_json(),
        "ledgers": ledgers,
    }


def child_resume(args):
    if not args.device.startswith("cuda"):
        raise RuntimeError("child resume is CUDA-only")
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed + 100)
    torch.manual_seed(args.seed + 100)
    trainer = make_trainer_from_seed(
        args.arm, args.seed, args.device, args.accumulation_steps
    )
    binding = checkpoint_binding(trainer, args.arm, args.seed)
    store = CheckpointStore(Path(args.primary), Path(args.replica), binding)
    progress = store.restore_trainer(trainer)
    random_draw = random.random()
    torch_draw = torch.rand(4)
    preview_stream = stream_for(trainer.model.config)
    preview_stream.restore(trainer.stream.checkpoint())
    preview_batches, _ = collect_batches(preview_stream, args.accumulation_steps)
    backend = Backend("fp32")
    ledgers = capture_ledgers(trainer.model, preview_batches, backend) if args.arm == "C0" else []
    # Run the actual continuation with pair capture so the restart comparison
    # checks the ordered C0 ledger emitted by the resumed process.
    captured = []
    original_forward = trainer.model.forward
    if args.arm == "C0":
        def forward_with_pairs(tokens, segments, *positional, **keyword):
            keyword = dict(keyword)
            keyword["record_pairs"] = True
            logits, pairs = original_forward(tokens, segments, *positional, **keyword)
            captured.append(jsonable(pairs))
            return logits, pairs

        trainer.model.forward = forward_with_pairs
    try:
        result = trainer.step()
    finally:
        trainer.model.forward = original_forward
    if args.arm == "C0" and captured != ledgers:
        raise AssertionError("child C0 ledger changed between diagnostic and training forward")
    observation = checkpoint_observation(
        trainer, result, captured, random_draw, torch_draw
    )
    observation["restored_progress"] = asdict(progress)
    Path(args.output).write_text(json.dumps(observation, sort_keys=True) + "\n")


def run_checkpoint_resume(arm: str, source, device: str, accumulation_steps: int, seed: int):
    trainer = make_trainer(arm, source, device, accumulation_steps)
    with tempfile.TemporaryDirectory(prefix="cra-formal-gpu-checkpoint-") as root_name:
        root = Path(root_name)
        primary = root / "primary"
        replica = root / "replica"
        primary.mkdir()
        replica.mkdir()
        store = CheckpointStore(primary, replica, checkpoint_binding(trainer, arm, seed))
        zero = CheckpointProgress(0, TokenCounts(0, 0, 0, 0))
        store.save_trainer(trainer, zero)
        first = trainer.step()
        progress = CheckpointProgress(1, first.tokens)
        store.save_trainer(trainer, progress)
        random_draw = random.random()
        torch_draw = torch.rand(4)
        captured = []
        original_forward = trainer.model.forward
        if arm == "C0":
            def forward_with_pairs(tokens, segments, *positional, **keyword):
                keyword = dict(keyword)
                keyword["record_pairs"] = True
                logits, pairs = original_forward(tokens, segments, *positional, **keyword)
                captured.append(jsonable(pairs))
                return logits, pairs

            trainer.model.forward = forward_with_pairs
        try:
            second = trainer.step()
        finally:
            trainer.model.forward = original_forward
        expected = checkpoint_observation(
            trainer, second, captured, random_draw, torch_draw
        )
        output = root / "child.json"
        command = [
            sys.executable,
            "-I",
            str(Path(__file__).resolve()),
            "--child-resume",
            "--device",
            device,
            "--arm",
            arm,
            "--seed",
            str(seed),
            "--accumulation-steps",
            str(accumulation_steps),
            "--primary",
            str(primary),
            "--replica",
            str(replica),
            "--output",
            str(output),
        ]
        completed = subprocess.run(
            command,
            cwd=str(TRAINING_ROOT),
            text=True,
            capture_output=True,
            check=False,
            timeout=1800,
        )
        if completed.returncode != 0 or not output.exists():
            detail = (completed.stderr or completed.stdout)[-4000:]
            raise RuntimeError(f"checkpoint child failed ({completed.returncode}): {detail}")
        observed = json.loads(output.read_text())
        if observed["random_draw"] != expected["random_draw"]:
            raise AssertionError(f"{arm}: Python RNG did not restore across process")
        if observed["torch_draw"] != expected["torch_draw"]:
            raise AssertionError(f"{arm}: Torch CPU RNG did not restore across process")
        for key in ("model_digest", "optimizer_digest", "scheduler", "cursor", "ledgers", "torch_cuda_draw"):
            if observed[key] != expected[key]:
                raise AssertionError(f"{arm}: checkpoint continuation differs for {key}")
        observed_result = observed["result"]
        expected_result = expected["result"]
        if observed_result["tokens"] != expected_result["tokens"]:
            raise AssertionError(f"{arm}: resumed token counters differ")
        for key, tolerance in (("loss", LOSS_TOLERANCE), ("lr", FP32_TOLERANCE), ("grad_norm", FP32_TOLERANCE), ("clip", FP32_TOLERANCE)):
            if abs(observed_result[key] - expected_result[key]) > tolerance:
                raise AssertionError(f"{arm}: resumed {key} differs")
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "arm": arm,
            "checkpoint_step": progress.step,
            "restored_progress": observed["restored_progress"],
            "python_rng_exact": True,
            "torch_cpu_rng_exact": True,
            "torch_cuda_rng_exact": True,
            "model_digest_exact": True,
            "optimizer_moments_exact": True,
            "scheduler_exact": True,
            "cursor_exact": True,
            "c0_ledger_exact": arm == "C0",
            "child_command": shlex.join(command),
            "child_cwd": str(TRAINING_ROOT),
        }


def dry_report(args):
    arms = []
    for arm in ARMS:
        config = config_for(arm, Profile.PARAM_MATCHED)
        per_block = {
            str(block): executions(config, arm, block) for block in range(1, config.blocks + 1)
        }
        arms.append(
            {
                "arm": arm,
                "variant": FORMAL_VARIANTS[arm],
                "stored_blocks": config.blocks,
                "executions_by_block": per_block,
                "executed_stages": sum(per_block.values()),
            }
        )
    return {
        "status": "NOT_RUN",
        "mode": "dry-run",
        "cwd": str(Path.cwd()),
        "cli": shlex.join([sys.executable, *sys.argv]),
        "probe_shape": {
            "profile": Profile.PARAM_MATCHED,
            "context": CONTEXT,
            "rows_per_batch": ROWS_PER_BATCH,
            "documents": len(synthetic_documents()),
            "accumulation_steps": list(ACCUMULATION_FACTORS),
            "zero_supervision_segments": "all positions use distinct segments",
        },
        "arms": arms,
        "checks_deferred": [
            "weighted supervised-token accumulation against concatenated reference",
            "loss, full gradients, parameter updates, AdamW moments, scheduler, and counters",
            "fair same-name initialization and live block execution counts",
            "two-copy CheckpointStore restart in a new OS process, RNG, and C0 ledger",
        ],
        "limitations": [
            "No CUDA availability query, model allocation, GPU execution, or child process is performed in dry-run mode.",
            "Input activation gradients are not captured because ThreeArmDecoder performs embedding with functional F.embedding and exposes no input-activation hook without changing source.",
            "This synthetic probe does not establish A100, Rust parity, throughput, or formal experiment acceptance.",
        ],
    }


def execute(args):
    if not args.device.startswith("cuda"):
        raise SystemExit("--execute requires a CUDA device")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; refusing to run the GPU acceptance path")
    torch.use_deterministic_algorithms(True)
    random.seed(args.seed + 100)
    torch.manual_seed(args.seed + 100)
    torch.cuda.manual_seed_all(args.seed + 100)

    fair_models = initial_models(args.seed)
    initialization = fair_initialization_report(fair_models)
    unequal = assert_unequal_supervision()
    accumulation = []
    if args.phase == "all":
        for arm in ARMS:
            for factor in ACCUMULATION_FACTORS:
                accumulation.append(compare_accumulation(arm, fair_models[arm], args.device, factor))
        zero = zero_supervision_probe(args.device, args.seed)
    else:
        zero = {"status": "NOT_RUN"}
    checkpoints = []
    for arm in ARMS:
        checkpoints.append(
            run_checkpoint_resume(arm, fair_models[arm], args.device, 2, args.seed)
        )
    del fair_models
    return {
        "status": "PASS",
        "mode": "gpu-execute",
        "phase": args.phase,
        "cwd": str(Path.cwd()),
        "cli": shlex.join([sys.executable, *sys.argv]),
        "torch": str(torch.__version__),
        "device": args.device,
        "seed": args.seed,
        "tolerances": {"fp32_max_abs": FP32_TOLERANCE, "loss_max_abs": LOSS_TOLERANCE},
        "probe_shape": {
            "profile": Profile.PARAM_MATCHED,
            "context": CONTEXT,
            "rows_per_batch": ROWS_PER_BATCH,
            "documents": len(synthetic_documents()),
            "accumulation_steps": list(ACCUMULATION_FACTORS),
        },
        "initialization": initialization,
        "unequal_supervision_counts": unequal,
        "zero_supervision": zero,
        "accumulation": accumulation,
        "checkpoint_resume": checkpoints,
        "limitations": [
            "This replay harness does not capture input activation gradients; see probe_weighted_runtime.py for the B8×4 activation gradient comparison.",
            "This remains synthetic acceptance evidence and does not replace the formal A100 runner, Rust parity, or throughput evidence.",
        ],
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--execute", action="store_true", help="run the explicit CUDA path")
    result.add_argument("--phase", choices=("all", "replay"), default="all", help="run isolated replay even if a partition control fails")
    result.add_argument("--device", default="cuda", help="CUDA device for --execute")
    result.add_argument("--seed", type=int, default=20261202)
    result.add_argument("--accumulation-steps", type=int, default=2, help=argparse.SUPPRESS)
    result.add_argument("--child-resume", action="store_true", help=argparse.SUPPRESS)
    result.add_argument("--arm", choices=ARMS, help=argparse.SUPPRESS)
    result.add_argument("--primary", help=argparse.SUPPRESS)
    result.add_argument("--replica", help=argparse.SUPPRESS)
    result.add_argument("--output", help=argparse.SUPPRESS)
    return result


def main():
    args = parser().parse_args()
    if args.child_resume:
        if not all((args.arm, args.primary, args.replica, args.output)):
            raise SystemExit("child resume arguments are incomplete")
        child_resume(args)
        return
    report = execute(args) if args.execute else dry_report(args)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
