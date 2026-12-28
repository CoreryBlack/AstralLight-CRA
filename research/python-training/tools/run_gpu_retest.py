"""Re-measure batch/microbatch throughput, memory, utilization and stability.

Run on the authorized A100 host.  Modes:
  sweep  - B=1,2,4,8 at context 1024 for T0/L0/C0 in FP32 and BF16
  soak   - bounded stability/memory-growth run at the largest fitting batch

Only measured values are reported; OOM is recorded as OOM, not as a failure of
the model.  No formal pretraining is started.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from cra_training.config import (
    ARM_CRA,
    ARM_LOOP,
    ARM_TRANSFORMER,
    ARMS,
    Profile,
    config_for,
)
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from cra_training.optimizer import AdamW, AdamWConfig

DEVICE = torch.device("cuda")
TOTAL_TOKENS = 268_435_456


def synchronize() -> None:
    torch.cuda.synchronize()


def build(arm: str):
    config = config_for(arm, Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(config, arm).to(DEVICE)
    model.chunk = chunk
    optimizer = AdamW(
        list(model.named_parameters()), AdamWConfig(), validate=False
    )
    tokens = torch.randint(0, config.vocab, (1, 1024), device=DEVICE)
    return config, model, optimizer, tokens


class GpuSampler:
    def __init__(self, interval: float = 0.2):
        self.interval = interval
        self.samples: list[list[float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                output = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=2,
                ).stdout.strip()
                values = [float(item.strip()) for item in output.split(",")[:3]]
                self.samples.append(values)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        self._thread.join(timeout=5)
        return False

    def summary(self) -> dict[str, Any]:
        if not self.samples:
            return {"samples": 0}
        utilization = [item[0] for item in self.samples]
        memory = [item[1] for item in self.samples]
        power = [item[2] for item in self.samples]
        return {
            "samples": len(self.samples),
            "gpu_utilization_percent_mean": statistics.mean(utilization),
            "gpu_memory_used_mib_mean": statistics.mean(memory),
            "power_watts_mean": statistics.mean(power),
            "power_watts_max": max(power),
        }


def step_once(model, optimizer, tokens, segments, labels, backend, autocast_bf16):
    for parameter in model.parameters():
        parameter.grad = None
    context_manager = (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if autocast_bf16
        else contextlib.nullcontext()
    )
    synchronize()
    start = time.perf_counter()
    with context_manager:
        logits, _ = model(tokens, segments, backend=backend)
        loss = causal_loss(logits, labels)
    synchronize()
    forward = time.perf_counter() - start
    start = time.perf_counter()
    loss.backward()
    synchronize()
    backward = time.perf_counter() - start
    start = time.perf_counter()
    optimizer.step(1e-4)
    synchronize()
    optimizer_time = time.perf_counter() - start
    return {
        "forward": forward,
        "backward": backward,
        "optimizer": optimizer_time,
        "total": forward + backward + optimizer_time,
        "loss": float(loss.detach().cpu()),
        "gradient_norm": float(optimizer.last_grad_norm),
        "finite": bool(torch.isfinite(loss) and torch.isfinite(logits).all()),
    }


def measure(
    arm: str,
    batch: int,
    context: int,
    precision: str,
    iterations: int = 3,
    chunk: int = 256,
) -> dict[str, Any]:
    config = config_for(arm, Profile.PARAM_MATCHED)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.reset_accumulated_memory_stats()
    allocated_before = torch.cuda.memory_allocated()
    model = ThreeArmDecoder(config, arm).to(DEVICE)
    model.chunk = chunk
    optimizer = AdamW(
        list(model.named_parameters()), AdamWConfig(), validate=False
    )
    tokens = torch.randint(0, config.vocab, (batch, context), device=DEVICE)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    backend = Backend("fp32" if precision == "bf16_native" else precision)
    autocast_bf16 = precision == "bf16_native"
    try:
        step_once(
            model, optimizer, tokens, segments, labels, backend, autocast_bf16
        )
        with GpuSampler() as sampler:
            results = [
                step_once(
                    model, optimizer, tokens, segments, labels, backend, autocast_bf16
                )
                for _ in range(iterations)
            ]
        sampled = sampler.summary()
    except torch.cuda.OutOfMemoryError:
        return {
            "arm": arm,
            "batch": batch,
            "context": context,
            "precision": precision,
            "tokens": batch * context,
            "status": "OOM",
            "peak_memory_bytes": None,
            "tokens_per_second": None,
        }
    total = statistics.median(item["total"] for item in results)
    tokens_per_second = batch * context / total
    return {
        "arm": arm,
        "batch": batch,
        "context": context,
        "precision": precision,
        "tokens": batch * context,
        "status": "PASS" if all(item["finite"] for item in results) else "FAIL",
        "parameter_count": model.parameter_count(),
        "forward_seconds_median": statistics.median(item["forward"] for item in results),
        "backward_seconds_median": statistics.median(item["backward"] for item in results),
        "optimizer_seconds_median": statistics.median(item["optimizer"] for item in results),
        "step_seconds_median": total,
        "tokens_per_second": tokens_per_second,
        "gpu_hours_for_268435456_tokens": TOTAL_TOKENS / tokens_per_second / 3600.0,
        "allocated_before_bytes": int(allocated_before),
        "allocated_after_bytes": int(torch.cuda.memory_allocated()),
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "loss_final": results[-1]["loss"],
        "gradient_norm": results[-1]["gradient_norm"],
        **sampled,
    }


def sweep(batches: list[int], context: int, arms: list[str]) -> dict[str, Any]:
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = []
    for arm in arms:
        for precision in ("fp32", "bf16_native"):
            for batch in batches:
                results.append(measure(arm, batch, context, precision))
    return {
        "device": torch.cuda.get_device_name(0),
        "context": context,
        "batches": batches,
        "results": results,
    }


def soak(arm: str, batch: int, context: int, steps: int, precision: str = "fp32") -> dict[str, Any]:
    torch.use_deterministic_algorithms(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    config = config_for(arm, Profile.PARAM_MATCHED)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = ThreeArmDecoder(config, arm).to(DEVICE)
    model.chunk = chunk
    optimizer = AdamW(
        list(model.named_parameters()), AdamWConfig(), validate=False
    )
    tokens = torch.randint(0, config.vocab, (batch, context), device=DEVICE)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    backend = Backend("fp32" if precision == "bf16_native" else precision)
    autocast_bf16 = precision == "bf16_native"
    history = []
    for step in range(steps):
        result = step_once(
            model, optimizer, tokens, segments, labels, backend, autocast_bf16
        )
        history.append(
            {
                "step": step + 1,
                "loss": result["loss"],
                "gradient_norm": result["gradient_norm"],
                "finite": result["finite"],
                "allocated_bytes": int(torch.cuda.memory_allocated()),
                "reserved_bytes": int(torch.cuda.memory_reserved()),
                "step_seconds": result["total"],
            }
        )
    allocated = [item["allocated_bytes"] for item in history]
    reserved = [item["reserved_bytes"] for item in history]
    baseline_index = min(4, len(history) - 1)
    allocated_growth = max(allocated[baseline_index:]) - allocated[baseline_index]
    reserved_growth = max(reserved[baseline_index:]) - reserved[baseline_index]
    finite = all(item["finite"] for item in history)
    tolerance = max(64 * 1024 * 1024, int(0.05 * max(allocated[baseline_index], 1)))
    leak_free = allocated_growth <= tolerance and reserved_growth <= tolerance
    return {
        "arm": arm,
        "batch": batch,
        "context": context,
        "steps": steps,
        "precision": precision,
        "status": "PASS" if finite and leak_free else "FAIL",
        "finite": finite,
        "allocated_growth_bytes": allocated_growth,
        "reserved_growth_bytes": reserved_growth,
        "growth_tolerance_bytes": tolerance,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sweep", "soak"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--batches", default="1,2,4,8")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--arms", default="T0,L0,C0")
    parser.add_argument("--soak-batch", type=int, default=0)
    parser.add_argument("--precision", choices=["fp32", "bf16_native"], default="fp32")
    args = parser.parse_args()
    arms = [item.strip() for item in args.arms.split(",") if item.strip()]
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    environment = {
        "device": torch.cuda.get_device_name(0),
        "total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
    }
    if args.mode == "sweep":
        batches = [int(item) for item in args.batches.split(",") if item.strip()]
        payload = {
            "environment": environment,
            "sweep": sweep(batches, args.context, arms),
        }
    else:
        results = []
        for arm in arms:
            batch = args.soak_batch
            if batch <= 0:
                batch = 8 if arm != ARM_CRA else 4
            results.append(
                soak(arm, batch, args.context, args.steps, args.precision)
            )
        payload = {"environment": environment, "soak": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"mode": args.mode, "written": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
