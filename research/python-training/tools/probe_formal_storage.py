#!/usr/bin/env python3
"""Synthetic GPU checkpoint for a two-mount and independent mirror probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from cra_training.config import ModelConfig
from cra_training.data import PackedStream, Packing
from cra_training.flashcra import make_model
from cra_training.formal_batch import EffectiveBatchTrainer
from cra_training.formal_checkpoint import CheckpointBinding, CheckpointProgress, CheckpointStore
from cra_training.formal_model import FORMAL_VARIANTS, initial_models
from cra_training.optimizer import AdamW, CosineSchedule, ScheduleConfig


def fixture(arm):
    if arm == "C0":
        model = initial_models(982)[arm]
        generator = torch.Generator().manual_seed(107)
        documents = torch.randint(1, model.config.vocab, (72, 1024), generator=generator).tolist()
        packing = Packing(1024, 8, model.config.vocab)
        accumulation = 4
    else:
        cfg = ModelConfig(8, 2, 16, 3, 32, 8, (1, 2, 3), 3, 4, 3, 3, 4, 2)
        model = make_model(cfg, arm, "dense-sdpa-math")
        model.initialize(982)
        documents = [list(range(i, i + 8)) for i in range(1, 19)]
        packing = Packing(8, 1, 32)
        accumulation = 2
    model.cuda()
    optimizer = AdamW(model.named_parameters())
    scheduler = CosineSchedule(ScheduleConfig(warmup_steps=1, total_steps=5))
    return EffectiveBatchTrainer(model, optimizer, scheduler, PackedStream(documents, packing, 7), accumulation)


def digest_tensor(digest, value) -> None:
    digest.update(value.detach().cpu().contiguous().numpy().tobytes())


def export(trainer):
    rng = (random.random(), torch.rand(8).tolist(), torch.rand(8, device="cuda").tolist())
    update = trainer.step()
    digest = hashlib.sha256()
    for state in (trainer.model.state_dict(), trainer.optimizer.first, trainer.optimizer.second):
        for key, value in sorted(state.items()):
            digest.update(key.encode() + b"\0")
            digest_tensor(digest, value)
    return dict(rng=rng, tensors_sha256=digest.hexdigest(), update=asdict(update), scheduler=trainer.scheduler.step,
                optimizer=trainer.optimizer.step_count, cursor=trainer.stream.checkpoint().to_json())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("create", "restore"))
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--replica", type=Path, required=True)
    parser.add_argument("--arm", choices=("T0", "C0"), default="T0", help="C0 enables the full B8×4 checkpoint probe")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if args.arm == "C0":
        torch.use_deterministic_algorithms(True)
    torch.manual_seed(75 if args.phase == "create" else 999)
    random.seed(76 if args.phase == "create" else 888)
    trainer = fixture(args.arm)
    binding = CheckpointBinding("storage-probe-v1", args.arm, FORMAL_VARIANTS[args.arm], "a" * 64,
                                trainer.stream.input_sha256.hex(), "b" * 64)
    store = CheckpointStore(args.primary, args.replica, binding)
    if args.phase == "create":
        progress = CheckpointProgress(1, trainer.step().tokens)
    start_io = time.monotonic()
    if args.phase == "create":
        payload_hash = store.save_trainer(trainer, progress)
    else:
        progress = store.restore_trainer(trainer)
        with (args.primary / progress.name / "state.pt").open("rb") as handle:
            payload_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    record = {"phase": args.phase, "arm": args.arm, "storage_seconds": time.monotonic() - start_io,
              "checkpoint_size": (args.primary / progress.name / "state.pt").stat().st_size,
              "checkpoint_sha256": payload_hash, "progress": asdict(progress), "next": export(trainer)}
    print(json.dumps(record, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
