"""Deterministic optimization benchmark for the Python CRA backend.

Every run records the source hashes, model/token hashes, config, timings and
memory so before/after comparisons use identical inputs and weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from cra_training.config import ARMS, Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from cra_training.optimizer import AdamW, AdamWConfig

DEVICE = torch.device("cuda")
SOURCE_FILES = (
    "cra_training/config.py",
    "cra_training/selection.py",
    "cra_training/model.py",
    "cra_training/optimizer.py",
    "cra_training/runtime.py",
    "cra_training/scaling.py",
)


def source_hashes() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    return {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in SOURCE_FILES
    }


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    flat = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return bytes(flat.tolist())


def setup(arm: str, batch: int, context: int, seed: int):
    config = config_for(arm, Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(config, arm)
    model.initialize(seed=seed)
    weight_hash = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        weight_hash.update(name.encode())
        weight_hash.update(tensor_bytes(tensor))
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    tokens = torch.randint(0, config.vocab, (batch, context), generator=generator)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens, segments)
    token_hash = hashlib.sha256(tensor_bytes(tokens)).hexdigest()
    model = model.to(DEVICE)
    tokens = tokens.to(DEVICE)
    segments = segments.to(DEVICE)
    labels = labels.to(DEVICE)
    return config, model, tokens, segments, labels, weight_hash.hexdigest(), token_hash


def run_config(
    arm: str,
    batch: int,
    context: int,
    precision: str,
    *,
    seed: int,
    iterations: int,
    warmup: int,
    chunk: int,
    validate_optimizer: bool,
    activation_checkpointing: bool = False,
) -> dict[str, Any]:
    config, model, tokens, segments, labels, weight_hash, token_hash = setup(
        arm, batch, context, seed
    )
    kwargs = {}
    try:
        optimizer = AdamW(
            list(model.named_parameters()),
            AdamWConfig(),
            validate=validate_optimizer,
        )
    except TypeError:
        optimizer = AdamW(list(model.named_parameters()), AdamWConfig())
    backend = Backend("fp32" if precision == "bf16_native" else precision)
    autocast = precision == "bf16_native"
    import contextlib

    def step():
        for parameter in model.parameters():
            parameter.grad = None
        context_manager = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if autocast
            else contextlib.nullcontext()
        )
        start = torch.cuda.Event(enable_timing=True)
        middle = torch.cuda.Event(enable_timing=True)
        backward_end = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with context_manager:
            logits, _ = model(
                tokens,
                segments,
                backend=backend,
                chunk=chunk,
                activation_checkpointing=activation_checkpointing,
            )
            loss = causal_loss(logits, labels)
        middle.record()
        loss.backward()
        backward_end.record()
        optimizer.step(1e-4)
        end.record()
        torch.cuda.synchronize()
        forward_ms = start.elapsed_time(middle)
        backward_ms = middle.elapsed_time(backward_end)
        optimizer_ms = backward_end.elapsed_time(end)
        return {
            "forward_ms": forward_ms,
            "backward_ms": backward_ms,
            "optimizer_ms": optimizer_ms,
            "total_ms": start.elapsed_time(end),
            "loss": float(loss.detach().cpu()),
            "gradient_norm": float(optimizer.last_grad_norm),
            "finite": bool(torch.isfinite(loss)),
        }

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        step()
    samples = [step() for _ in range(iterations)]
    total = statistics.median(item["total_ms"] for item in samples)
    tokens_per_second = batch * context / (total / 1000.0)
    return {
        "arm": arm,
        "batch": batch,
        "context": context,
        "precision": precision,
        "chunk": chunk,
        "activation_checkpointing": activation_checkpointing,
        "validate_optimizer": validate_optimizer,
        "parameter_count": model.parameter_count(),
        "tokens": batch * context,
        "seed": seed,
        "weight_sha256": weight_hash,
        "token_sha256": token_hash,
        "iterations": iterations,
        "forward_ms_median": statistics.median(item["forward_ms"] for item in samples),
        "backward_ms_median": statistics.median(item["backward_ms"] for item in samples),
        "optimizer_ms_median": statistics.median(item["optimizer_ms"] for item in samples),
        "total_ms_median": total,
        "total_ms_min": min(item["total_ms"] for item in samples),
        "total_ms_max": max(item["total_ms"] for item in samples),
        "tokens_per_second": tokens_per_second,
        "gpu_hours_for_268435456_tokens": 268_435_456 / tokens_per_second / 3600.0,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "loss_final": samples[-1]["loss"],
        "gradient_norm": samples[-1]["gradient_norm"],
        "finite": all(item["finite"] for item in samples),
        "config": config.to_json(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--validate-optimizer", action="store_true")
    parser.add_argument("--configs", default="C0:1,C0:2,C0:4,T0:8,L0:8")
    parser.add_argument("--precisions", default="fp32")
    parser.add_argument("--activation-checkpointing", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    def seed_for(*parts: object) -> int:
        digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
        return int(digest[:8], 16) & 0x7FFFFFFF

    specs = []
    for item in args.configs.split(","):
        arm, batch = item.split(":")
        specs.append((arm.strip(), int(batch)))
    results = []
    for arm, batch in specs:
        for precision in [item.strip() for item in args.precisions.split(",") if item.strip()]:
            results.append(
                run_config(
                    arm,
                    batch,
                    args.context,
                    precision,
                    seed=seed_for(arm, batch, args.context, precision),
                    iterations=args.iterations,
                    warmup=args.warmup,
                    chunk=args.chunk,
                    validate_optimizer=args.validate_optimizer,
                    activation_checkpointing=args.activation_checkpointing,
                )
            )
            print(
                f"{arm} B{batch} {precision}: "
                f"{results[-1]['tokens_per_second']:.1f} tok/s, "
                f"{results[-1]['total_ms_median']:.1f} ms, "
                f"{results[-1]['peak_memory_bytes'] / 1e9:.2f} GB",
                flush=True,
            )
    payload = {
        "variant": args.variant,
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "cudnn_version": str(torch.backends.cudnn.version()),
        },
        "source_sha256": source_hashes(),
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
