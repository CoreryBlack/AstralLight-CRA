"""Synthetic Trainer timing and deterministic recovery for opted-in FlashCRA."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import tempfile
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from bench_flashcra import fingerprint
from bench_trainer import documents
from cra_training.checkpoint import CheckpointIdentity
from cra_training.config import Profile, config_for
from cra_training.data import PackedStream, Packing
from cra_training.flashcra import make_model
from cra_training.model import ThreeArmDecoder
from cra_training.optimizer import AdamW, AdamWConfig, CosineSchedule, ScheduleConfig
from cra_training.runtime import TrainConfig, Trainer, TrainingAuthorization


def build(args):
    cfg = config_for(args.arm, Profile.PARAM_MATCHED)
    model = (ThreeArmDecoder(cfg, args.arm) if args.variant == "eager"
             else make_model(cfg, args.arm, args.variant))
    model.initialize(seed=11)
    stream = PackedStream(documents(), Packing(context=args.context, rows_per_batch=args.batch,
                                             vocab=cfg.vocab), 11)
    return Trainer(
        model=model, optimizer=AdamW(list(model.named_parameters()), AdamWConfig(), validate=False),
        scheduler=CosineSchedule(ScheduleConfig(peak_lr=1e-4, min_lr=1e-5, warmup_steps=2, total_steps=1000)),
        stream=stream, config=TrainConfig(context=args.context, rows_per_batch=args.batch,
                                        precision=args.precision, chunk=256, accumulation_steps=args.accumulation),
        authorization=TrainingAuthorization(profile="synthetic"), device="cuda",
        identity=CheckpointIdentity(run_name="flashcra-v1", arm=args.arm, config=cfg,
                                    precision=args.precision, data_sha256=stream.input_sha256.hex(),
                                    tokenizer_sha256=hashlib.sha256(b"synthetic").hexdigest(),
                                    source_revision=f"flashcra-v1:{args.variant}", torch_version=str(torch.__version__)),
    )


def snapshot(trainer):
    return dict(weights=fingerprint(sorted(trainer.model.named_parameters())),
                first=fingerprint(sorted(trainer.optimizer.first.items())),
                second=fingerprint(sorted(trainer.optimizer.second.items())),
                cursor=trainer.stream.checkpoint().to_json(), scheduler=trainer.scheduler.state_dict(),
                rng=fingerprint([("CPU", torch.get_rng_state()), ("CUDA", torch.cuda.get_rng_state())]),
                python_rng=repr(random.getstate()), step=trainer.global_step, tokens=trainer.tokens_seen)


def checkpoint(args):
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix="flashcra-checkpoint-") as directory:
        path = Path(directory) / "resume.pt"
        direct = build(args)
        direct.run(2)
        direct.save(path)
        reference_losses = [r["loss"] for r in direct.run(2)]
        reference = snapshot(direct)
        del direct
        torch.cuda.empty_cache()
        replay = build(args)
        replay.resume(path)
        replay_losses = [r["loss"] for r in replay.run(2)]
        target = snapshot(replay)
    matches = {k: v == target[k] for k, v in reference.items()}
    matches["losses"] = replay_losses == reference_losses
    return dict(status="PASS" if all(matches.values()) else "FAIL", matches=matches,
                deterministic_algorithms=True)


def measure(args):
    trainer = build(args)
    weights_before = fingerprint(sorted(trainer.model.named_parameters()))
    start = time.perf_counter()
    trainer.run(args.warmup)
    torch.cuda.synchronize()
    warmup_seconds = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    results = []
    for _ in range(args.steps):
        start = time.perf_counter()
        metrics = trainer.step()
        torch.cuda.synchronize()
        results.append(dict(seconds=time.perf_counter() - start, tokens=metrics["tokens"],
                            supervised=metrics["supervised_tokens"], loss=metrics["loss"],
                            grad_norm=metrics["grad_norm"], allocated=torch.cuda.memory_allocated(),
                            reserved=torch.cuda.memory_reserved()))
    max_allocated = torch.cuda.max_memory_allocated()
    max_reserved = torch.cuda.max_memory_reserved()
    tensors = [*trainer.model.parameters(), *trainer.optimizer.first.values(), *trainer.optimizer.second.values()]
    finite = all(math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]) for r in results) and bool(
        torch.stack([torch.isfinite(t).all() for t in tensors]).all()
    )
    updated = weights_before != fingerprint(sorted(trainer.model.named_parameters()))
    return dict(status="PASS" if finite and updated else "FAIL", history=results,
                tokens_per_second=sum(r["tokens"] for r in results) / sum(r["seconds"] for r in results),
                median_step_seconds=statistics.median(r["seconds"] for r in results),
                peak_allocated=max_allocated, peak_reserved=max_reserved,
                warmup_seconds=warmup_seconds, finite=finite, updated=updated)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="C0")
    parser.add_argument("--variant", default="eager")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=1)
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = checkpoint(args) if args.checkpoint else measure(args)
    result["args"] = {**vars(args), "output": str(args.output)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.variant, result.get("tokens_per_second"), result["status"], flush=True)
    if result["status"] != "PASS":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
