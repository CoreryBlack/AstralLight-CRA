"""Compare eager and torch.compile modes for one C0 training step."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from cra_training.optimizer import AdamW, AdamWConfig

DEVICE = torch.device("cuda")


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    return bytes(
        tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()
    )


def build(arm: str, batch: int, context: int, seed: int):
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
    return (
        config,
        model.to(DEVICE),
        tokens.to(DEVICE),
        segments.to(DEVICE),
        labels.to(DEVICE),
        weight_hash.hexdigest(),
    )


def step(model, optimizer, tokens, segments, labels, chunk):
    for parameter in model.parameters():
        parameter.grad = None
    start = torch.cuda.Event(enable_timing=True)
    middle = torch.cuda.Event(enable_timing=True)
    backward_end = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    logits, _ = model(tokens, segments, backend=Backend("fp32"), chunk=chunk)
    loss = causal_loss(logits, labels)
    middle.record()
    loss.backward()
    backward_end.record()
    optimizer.step(1e-4)
    end.record()
    torch.cuda.synchronize()
    return {
        "forward_ms": start.elapsed_time(middle),
        "backward_ms": middle.elapsed_time(backward_end),
        "optimizer_ms": backward_end.elapsed_time(end),
        "total_ms": start.elapsed_time(end),
        "loss": float(loss.detach().cpu()),
        "gradient_norm": float(optimizer.last_grad_norm),
    }


def run(mode: str, arm: str, batch: int, context: int, chunk: int, seed: int):
    config, model, tokens, segments, labels, weight_hash = build(
        arm, batch, context, seed
    )
    optimizer = AdamW(
        list(model.named_parameters()), AdamWConfig(), validate=False
    )
    if mode != "eager":
        model = torch.compile(
            model,
            mode=mode,
            dynamic=False,
            fullgraph=False,
        )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    compile_started = time.perf_counter()
    first = step(model, optimizer, tokens, segments, labels, chunk)
    torch.cuda.synchronize()
    compile_seconds = time.perf_counter() - compile_started
    samples = [
        step(model, optimizer, tokens, segments, labels, chunk) for _ in range(3)
    ]
    total = statistics.median(item["total_ms"] for item in samples)
    tokens_per_second = batch * context / (total / 1000.0)
    return {
        "mode": mode,
        "arm": arm,
        "batch": batch,
        "context": context,
        "chunk": chunk,
        "weight_sha256": weight_hash,
        "first_step_seconds_including_compile": compile_seconds,
        "forward_ms_median": statistics.median(item["forward_ms"] for item in samples),
        "backward_ms_median": statistics.median(item["backward_ms"] for item in samples),
        "optimizer_ms_median": statistics.median(item["optimizer_ms"] for item in samples),
        "total_ms_median": total,
        "total_ms_min": min(item["total_ms"] for item in samples),
        "total_ms_max": max(item["total_ms"] for item in samples),
        "tokens_per_second": tokens_per_second,
        "gpu_hours_for_268435456_tokens": 268_435_456 / tokens_per_second / 3600.0,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "loss_first": first["loss"],
        "loss_last": samples[-1]["loss"],
        "finite": all(torch.isfinite(torch.tensor(item["loss"])) for item in samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs", default="C0:4")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--modes", default="eager,default,reduce-overhead,max-autotune")
    args = parser.parse_args()
    results = []
    for spec in args.configs.split(","):
        arm, batch = spec.split(":")
        seed = int(
            hashlib.sha256(f"{arm}:{batch}:{args.context}".encode()).hexdigest()[:8],
            16,
        ) & 0x7FFFFFFF
        for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
            try:
                results.append(
                    run(
                        mode,
                        arm.strip(),
                        int(batch),
                        args.context,
                        args.chunk,
                        seed,
                    )
                )
                result = results[-1]
                print(
                    f"{arm} B{batch} {mode}: {result['tokens_per_second']:.1f} tok/s, "
                    f"{result['total_ms_median']:.1f} ms, "
                    f"{result['peak_memory_bytes'] / 1e9:.2f} GB, "
                    f"compile {result['first_step_seconds_including_compile']:.1f}s",
                    flush=True,
                )
            except Exception as error:  # noqa: BLE001
                results.append(
                    {
                        "mode": mode,
                        "arm": arm,
                        "batch": int(batch),
                        "status": "FAIL",
                        "error": f"{type(error).__name__}: {error}",
                    }
                )
                print(f"{arm} B{batch} {mode}: FAIL {error}", flush=True)
    payload = {
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "triton_version": __import__("triton").__version__,
        },
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
