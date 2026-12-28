"""End-to-end Trainer benchmark/soak/checkpoint on the optimized backend."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import torch

from cra_training.checkpoint import CheckpointIdentity
from cra_training.config import Profile, config_for
from cra_training.data import PackedStream, Packing
from cra_training.model import ThreeArmDecoder
from cra_training.optimizer import AdamW, AdamWConfig, CosineSchedule, ScheduleConfig
from cra_training.runtime import TrainConfig, Trainer, TrainingAuthorization

DEVICE = "cuda"


def documents(seed: int = 7, count: int = 20000) -> list[list[int]]:
    generator = random.Random(seed)
    return [
        [generator.randrange(1, 8192) for _ in range(generator.randrange(48, 160))]
        for _ in range(count)
    ]


def build(arm: str, rows: int, context: int, precision: str, chunk: int, seed: int):
    config = config_for(arm, Profile.PARAM_MATCHED)
    stream = PackedStream(
        documents(), Packing(context=context, rows_per_batch=rows, vocab=config.vocab), seed
    )
    model = ThreeArmDecoder(config, arm)
    model.initialize(seed=seed)
    optimizer = AdamW(
        list(model.named_parameters()), AdamWConfig(), validate=False
    )
    scheduler = CosineSchedule(
        ScheduleConfig(peak_lr=1e-4, min_lr=1e-5, warmup_steps=2, total_steps=1000)
    )
    identity = CheckpointIdentity(
        run_name=f"opt-{arm}-{precision}-rows{rows}",
        arm=arm,
        config=config,
        precision=precision,
        data_sha256=stream.input_sha256.hex(),
        tokenizer_sha256=hashlib.sha256(b"synthetic").hexdigest(),
        source_revision="optimization-v1",
        torch_version=str(torch.__version__),
    )
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        stream=stream,
        config=TrainConfig(
            context=context,
            rows_per_batch=rows,
            precision=precision,
            chunk=chunk,
        ),
        authorization=TrainingAuthorization(profile="synthetic"),
        identity=identity,
        device=DEVICE,
    )
    return trainer


def weights_sha256(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        flat = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(bytes(flat.tolist()))
    return digest.hexdigest()


def run(args, trainer) -> dict[str, Any]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(args.warmup):
        trainer.step()
    torch.cuda.synchronize()
    started = time.perf_counter()
    start_tokens = trainer.tokens_seen
    history = []
    for step in range(args.steps):
        step_start = time.perf_counter()
        metrics = trainer.step()
        torch.cuda.synchronize()
        step_seconds = time.perf_counter() - step_start
        history.append(
            {
                "step": step + 1,
                "loss": metrics["loss"],
                "gradient_norm": metrics["grad_norm"],
                "step_seconds": step_seconds,
                "allocated_bytes": int(torch.cuda.memory_allocated()),
                "reserved_bytes": int(torch.cuda.memory_reserved()),
                "finite": bool(torch.isfinite(torch.tensor(metrics["loss"]))),
            }
        )
    elapsed = time.perf_counter() - started
    tokens = trainer.tokens_seen - start_tokens
    tokens_per_second = tokens / elapsed if elapsed > 0 else 0.0
    return {
        "mode": args.mode,
        "arm": args.arm,
        "rows": args.rows,
        "context": args.context,
        "precision": args.precision,
        "chunk": args.chunk,
        "steps": args.steps,
        "warmup_steps": args.warmup,
        "tokens": tokens,
        "elapsed_seconds": elapsed,
        "tokens_per_second": tokens_per_second,
        "gpu_hours_for_268435456_tokens": 268_435_456 / tokens_per_second / 3600.0,
        "step_seconds_median": statistics.median(item["step_seconds"] for item in history),
        "step_seconds_min": min(item["step_seconds"] for item in history),
        "step_seconds_max": max(item["step_seconds"] for item in history),
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "finite": all(item["finite"] for item in history),
        "history": history,
    }


def checkpoint_mode(args, trainer) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "checkpoint.ckpt"
        trainer.run(3)
        trainer.save(path)
        saved_tokens = trainer.tokens_seen
        continued = trainer.run(3)
        reference_weights = weights_sha256(trainer.model)
        reference_losses = [item["loss"] for item in continued]
        replay = build(
            args.arm, args.rows, args.context, args.precision, args.chunk, args.seed
        )
        state = replay.resume(path)
        replayed = replay.run(3)
        replayed_losses = [item["loss"] for item in replayed]
        return {
            "mode": "checkpoint",
            "arm": args.arm,
            "rows": args.rows,
            "precision": args.precision,
            "restored_global_step": state["global_step"],
            "restored_tokens_seen": state["tokens_seen"],
            "saved_tokens_seen": saved_tokens,
            "weights_sha256_match": weights_sha256(replay.model) == reference_weights,
            "losses_exactly_equal": replayed_losses == reference_losses,
            "max_loss_abs_delta": max(
                (abs(a - b) for a, b in zip(replayed_losses, reference_losses)),
                default=0.0,
            ),
            "tokens_seen_match": replay.tokens_seen == trainer.tokens_seen,
            "sampler_cursor_match": replay.stream.checkpoint().to_json()
            == trainer.stream.checkpoint().to_json(),
            "status": "PASS"
            if weights_sha256(replay.model) == reference_weights
            and replayed_losses == reference_losses
            else "FAIL",
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["bench", "soak", "checkpoint"], default="bench")
    parser.add_argument("--arm", default="C0")
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    trainer = build(
        args.arm, args.rows, args.context, args.precision, args.chunk, args.seed
    )
    result = (
        checkpoint_mode(args, trainer)
        if args.mode == "checkpoint"
        else run(args, trainer)
    )
    payload = {
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
        },
        "result": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                key: value
                for key, value in result.items()
                if key != "history"
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
