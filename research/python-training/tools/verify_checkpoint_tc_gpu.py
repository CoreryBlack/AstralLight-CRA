"""Complete checkpoint save/resume under a Tensor Core precision policy on GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from cra_training.checkpoint import CheckpointError, CheckpointIdentity
from cra_training.config import ModelConfig
from cra_training.data import PackedStream, Packing
from cra_training.model import ThreeArmDecoder
from cra_training.optimizer import AdamW, AdamWConfig, CosineSchedule, ScheduleConfig
from cra_training.runtime import TrainConfig, Trainer, TrainingAuthorization

TINY = ModelConfig(
    width=16,
    heads=2,
    ffn=32,
    blocks=3,
    vocab=64,
    context=16,
    selected=(1, 2, 3),
    relation=4,
    slot_width=6,
    slots=3,
    shortlist=4,
    pair_cap=6,
    rounds=2,
)

DOCUMENTS = [
    [1 + (index * 7) % 60 for index in range(2 + index % 6)]
    for index in range(24)
]


def identity(precision: str) -> CheckpointIdentity:
    return CheckpointIdentity(
        run_name="tc-checkpoint",
        arm="C0",
        config=TINY,
        precision=precision,
        data_sha256=hashlib.sha256(b"tc-checkpoint-data").hexdigest(),
        tokenizer_sha256=hashlib.sha256(b"tc-checkpoint-tokenizer").hexdigest(),
        source_revision="tensor-core-v1",
        torch_version=str(torch.__version__),
    )


def build(precision: str) -> Trainer:
    model = ThreeArmDecoder(TINY, "C0")
    model.initialize(seed=11)
    optimizer = AdamW(
        list(model.named_parameters()),
        AdamWConfig(
            beta1=0.9,
            beta2=0.95,
            epsilon=1e-8,
            weight_decay=0.1,
            max_grad_norm=1.0,
        ),
    )
    scheduler = CosineSchedule(
        ScheduleConfig(peak_lr=1e-3, min_lr=1e-4, warmup_steps=2, total_steps=20)
    )
    stream = PackedStream(
        DOCUMENTS, Packing(context=16, rows_per_batch=2, vocab=64), 7
    )
    return Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        stream=stream,
        config=TrainConfig(
            context=16,
            rows_per_batch=2,
            precision=precision,
            log_interval=1,
        ),
        authorization=TrainingAuthorization(profile="synthetic"),
        identity=identity(precision),
        device="cuda",
    )


def snapshot(trainer: Trainer) -> dict[str, Any]:
    return {
        "step": trainer.global_step,
        "tokens": trainer.tokens_seen,
        "cursor": trainer.stream.checkpoint().to_json(),
        "scheduler": trainer.scheduler.state_dict(),
        "parameters": {
            name: tensor.detach().cpu().clone()
            for name, tensor in trainer.model.named_parameters()
        },
        "first": {
            name: tensor.detach().cpu().clone()
            for name, tensor in trainer.optimizer.first.items()
        },
        "second": {
            name: tensor.detach().cpu().clone()
            for name, tensor in trainer.optimizer.second.items()
        },
    }


def compare(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    parameter_delta = 0.0
    for name, tensor in first["parameters"].items():
        parameter_delta = max(
            parameter_delta, float((tensor - second["parameters"][name]).abs().max())
        )
    moment_delta = 0.0
    for name, tensor in first["first"].items():
        moment_delta = max(
            moment_delta, float((tensor - second["first"][name]).abs().max())
        )
    for name, tensor in first["second"].items():
        moment_delta = max(
            moment_delta, float((tensor - second["second"][name]).abs().max())
        )
    return {
        "step_equal": first["step"] == second["step"],
        "tokens_equal": first["tokens"] == second["tokens"],
        "cursor_equal": first["cursor"] == second["cursor"],
        "scheduler_equal": first["scheduler"] == second["scheduler"],
        "parameter_max_abs_delta": parameter_delta,
        "moment_max_abs_delta": moment_delta,
        "bitwise_equal": (
            all(
                torch.equal(tensor, second["parameters"][name])
                for name, tensor in first["parameters"].items()
            )
            and all(
                torch.equal(tensor, second["first"][name])
                for name, tensor in first["first"].items()
            )
            and all(
                torch.equal(tensor, second["second"][name])
                for name, tensor in first["second"].items()
            )
        ),
    }


def run_precision(precision: str, directory: Path) -> dict[str, Any]:
    torch.cuda.empty_cache()
    checkpoint = directory / f"{precision}.pt"
    straight = build(precision)
    straight.step()
    straight.step()
    straight.save(checkpoint)
    for _ in range(2):
        straight.step()
    reference = snapshot(straight)

    resumed = build(precision)
    resumed.resume(checkpoint)
    for _ in range(2):
        resumed.step()
    replayed = snapshot(resumed)

    mismatch_rejected = False
    try:
        other = build("fp32")
        other.identity = identity("fp32")
        other.resume(checkpoint)
    except (CheckpointError, ValueError):
        mismatch_rejected = True

    parameter_dtypes = sorted(
        {str(parameter.dtype) for parameter in straight.model.parameters()}
    )
    return {
        "precision": precision,
        "comparison": compare(reference, replayed),
        "identity_mismatch_rejected": mismatch_rejected,
        "parameter_dtypes": parameter_dtypes,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--directory", type=Path, default=Path("/root/cra-gpu/checkpoints"))
    parser.add_argument("--policies", default="bf16_tc,fp16_tc,tf32")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    args.directory.mkdir(parents=True, exist_ok=True)
    results = [
        run_precision(policy.strip(), args.directory)
        for policy in args.policies.split(",")
        if policy.strip()
    ]
    payload = {
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
