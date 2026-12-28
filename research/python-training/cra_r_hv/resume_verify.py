"""Exact next-step checkpoint restore test for the CRA-R trainer on GPU."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path

import torch

from cra_training.data import PackedStream, Packing
from cra_training.formal_batch import EffectiveBatchTrainer, TokenCounts
from cra_training.formal_checkpoint import CheckpointBinding, CheckpointProgress, CheckpointStore
from cra_training.optimizer import AdamW, CosineSchedule, ScheduleConfig

from . import data_gate
from .train import attach_beta, build_model, verify


def state_hash(model) -> str:
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return hashlib.sha256(buffer.getbuffer()).hexdigest()


def optimizer_hash(optimizer) -> str:
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    return hashlib.sha256(buffer.getbuffer()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--protocol-sha", required=True)
    parser.add_argument("--data-gate", required=True, type=Path)
    parser.add_argument("--data-gate-sha", required=True)
    parser.add_argument("--authorization", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = Path(args.root).resolve(strict=True)
    protocol, data = verify(root, args.protocol.resolve(strict=True), args.protocol_sha,
                            args.data_gate.resolve(strict=True), args.data_gate_sha,
                            args.authorization.resolve(strict=True))
    packing = Packing(data.context, 8, data.vocab)
    accumulation = protocol["batch"]["accumulation"]
    schedule_config = ScheduleConfig(
        peak_lr=protocol["schedule"]["peak_lr"],
        min_lr=protocol["schedule"]["min_lr"],
        warmup_steps=protocol["schedule"]["warmup_steps"],
        total_steps=protocol["schedule"]["total_steps"],
    )

    def trainer():
        model = build_model(protocol)
        model.cuda()
        optimizer = AdamW(model.named_parameters(), validate=False)
        scheduler = CosineSchedule(schedule_config)
        stream = PackedStream(data.documents(data_gate.TRAIN_SPLIT), packing, 20261202)
        return EffectiveBatchTrainer(model, optimizer, scheduler, stream, accumulation)

    first = trainer()
    progress = CheckpointProgress(0, TokenCounts(0, 0, 0, 0))
    for _ in range(2):
        result = first.step()
        progress = CheckpointProgress(progress.step + 1, TokenCounts(
            progress.tokens.allocated + result.tokens.allocated,
            progress.tokens.non_padding + result.tokens.non_padding,
            progress.tokens.supervised + result.tokens.supervised,
            progress.tokens.corpus + result.tokens.corpus,
        ))
    with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right:
        binding = CheckpointBinding("cra-r-hv-resume", "C0", protocol["variant"],
                                    args.protocol_sha, protocol["train_stream_sha256"],
                                    protocol["environment_sha256"])
        store = CheckpointStore(Path(left), Path(right), binding)
        store.save_trainer(first, progress)
        # Continue the original and record the next update.
        original = first.step()
        original_hash = state_hash(first.model)
        original_optimizer = optimizer_hash(first.optimizer)
        restored = trainer()
        restored_progress = store.restore_trainer(restored)
        replay = restored.step()
        report = {
            "format": "cra-r-hv-resume-verify-v1",
            "status": "PASS",
            "checkpoint_step": progress.step,
            "restored_step": restored_progress.step,
            "next_loss_original": original.loss,
            "next_loss_restored": replay.loss,
            "state_hash_original": original_hash,
            "state_hash_restored": state_hash(restored.model),
            "optimizer_hash_original": original_optimizer,
            "optimizer_hash_restored": optimizer_hash(restored.optimizer),
            "tokens_original": original.tokens.__dict__,
            "tokens_restored": replay.tokens.__dict__,
        }
        report["exact"] = (
            report["state_hash_original"] == report["state_hash_restored"]
            and report["optimizer_hash_original"] == report["optimizer_hash_restored"]
            and report["next_loss_original"] == report["next_loss_restored"]
            and report["tokens_original"] == report["tokens_restored"]
        )
        if not report["exact"]:
            report["status"] = "FAIL"
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))


if __name__ == "__main__":
    main()
