"""Profile one training step to locate host syncs, kernel launches and hot ops."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from cra_training.optimizer import AdamW, AdamWConfig

DEVICE = torch.device("cuda")


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    flat = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return bytes(flat.tolist())


def setup(arm: str, batch: int, context: int, seed: int):
    config = config_for(arm, Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(config, arm)
    model.initialize(seed=seed)
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    tokens = torch.randint(0, config.vocab, (batch, context), generator=generator)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens, segments)
    model = model.to(DEVICE)
    return config, model, tokens.to(DEVICE), segments.to(DEVICE), labels.to(DEVICE)


def step(model, optimizer, tokens, segments, labels, precision, chunk):
    for parameter in model.parameters():
        parameter.grad = None
    context_manager = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if precision == "bf16_native"
        else contextlib.nullcontext()
    )
    with context_manager:
        logits, _ = model(tokens, segments, backend=Backend("fp32"), chunk=chunk)
        loss = causal_loss(logits, labels)
    loss.backward()
    optimizer.step(1e-4)
    return float(loss.detach().cpu())


def profile_config(
    arm: str, batch: int, context: int, precision: str, chunk: int, seed: int
) -> dict[str, Any]:
    config, model, tokens, segments, labels = setup(arm, batch, context, seed)
    optimizer = AdamW(list(model.named_parameters()), AdamWConfig(), validate=False)
    for _ in range(1):
        step(model, optimizer, tokens, segments, labels, precision, chunk)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        record_shapes=False,
        profile_memory=True,
        with_stack=False,
    ) as profiler:
        loss = step(model, optimizer, tokens, segments, labels, precision, chunk)
    torch.cuda.synchronize()
    rows = []
    for row in profiler.key_averages():
        cpu = float(getattr(row, "self_cpu_time_total", 0.0))
        device = float(
            getattr(
                row,
                "self_device_time_total",
                getattr(row, "self_cuda_time_total", 0.0),
            )
        )
        rows.append(
            {
                "key": row.key,
                "count": int(row.count),
                "self_cpu_us": cpu,
                "self_device_us": device,
            }
        )
    kernel_rows = [row for row in rows if row["self_device_us"] > 0]
    sync_rows = [
        row
        for row in rows
        if any(
            token in row["key"].lower()
            for token in ("synchronize", "sync", "memcpy", "cuda")
        )
    ]
    return {
        "arm": arm,
        "batch": batch,
        "context": context,
        "precision": precision,
        "chunk": chunk,
        "parameter_count": model.parameter_count(),
        "loss": loss,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "kernel_launch_count": sum(row["count"] for row in kernel_rows),
        "kernel_device_time_us": sum(row["self_device_us"] for row in kernel_rows),
        "top_cpu": sorted(rows, key=lambda row: row["self_cpu_us"], reverse=True)[:20],
        "top_device": sorted(rows, key=lambda row: row["self_device_us"], reverse=True)[:20],
        "sync_rows": sorted(sync_rows, key=lambda row: row["self_cpu_us"], reverse=True)[
            :20
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--configs", default="C0:1,C0:4,T0:8")
    parser.add_argument("--precisions", default="fp32")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")

    def seed_for(*parts: object) -> int:
        digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
        return int(digest[:8], 16) & 0x7FFFFFFF

    results = []
    for item in args.configs.split(","):
        arm, batch = item.split(":")
        for precision in [p.strip() for p in args.precisions.split(",") if p.strip()]:
            results.append(
                profile_config(
                    arm.strip(),
                    int(batch),
                    args.context,
                    precision,
                    args.chunk,
                    seed_for(arm, batch, args.context, precision),
                )
            )
            result = results[-1]
            print(
                f"{result['arm']} B{result['batch']} {precision}: "
                f"{result['kernel_launch_count']} kernels, "
                f"{result['kernel_device_time_us'] / 1000:.1f} ms device, "
                f"{result['peak_memory_bytes'] / 1e9:.2f} GB",
                flush=True,
            )
    payload = {
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
