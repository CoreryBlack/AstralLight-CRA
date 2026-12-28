"""Sampled power/utilization measurement for one policy (not NVML counters).

``nvidia-smi --query-gpu=power.draw,utilization.gpu -lms 500`` is sampled at
2 Hz while the training step runs; energy is the mean sampled power times
elapsed wall time.  This is an estimate, not an integrated energy counter.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import torch

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from cra_training.optimizer import AdamW, AdamWConfig

DEVICE = torch.device("cuda")


def sample(stop: threading.Event, samples: list[dict[str, float]]) -> None:
    process = subprocess.Popen(
        [
            "nvidia-smi",
            "--query-gpu=power.draw,utilization.gpu",
            "--format=csv,noheader,nounits",
            "-lms",
            "500",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    while not stop.is_set():
        line = process.stdout.readline()
        if not line:
            break
        parts = [part.strip() for part in line.split(",")]
        try:
            samples.append({"power_w": float(parts[0]), "utilization_pct": float(parts[1])})
        except (ValueError, IndexError):
            continue
    process.terminate()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", default="bf16_tc")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")

    cfg = config_for("C0", Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(cfg, "C0")
    model.initialize(seed=77)
    model = model.to(DEVICE)
    generator = torch.Generator(device="cpu").manual_seed(78)
    tokens = torch.randint(0, cfg.vocab, (args.batch, args.context), generator=generator).to(DEVICE)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    optimizer = AdamW(list(model.named_parameters()), AdamWConfig(), validate=False)
    backend = Backend(args.policy)

    def step() -> None:
        for parameter in model.parameters():
            parameter.grad = None
        logits, _ = model(tokens, segments, backend=backend)
        loss = causal_loss(logits, labels)
        loss.backward()
        optimizer.step(1e-4)

    for _ in range(args.warmup):
        step()
    torch.cuda.synchronize()

    samples: list[dict[str, float]] = []
    stop = threading.Event()
    thread = threading.Thread(target=sample, args=(stop, samples))
    thread.start()
    time.sleep(0.6)
    started = time.perf_counter()
    for _ in range(args.steps):
        step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    stop.set()
    thread.join(timeout=5)

    tokens_processed = args.batch * args.context * args.steps
    powers = [item["power_w"] for item in samples]
    utilizations = [item["utilization_pct"] for item in samples]
    mean_power = statistics.mean(powers) if powers else None
    energy_joules = mean_power * elapsed if mean_power is not None else None
    payload: dict[str, Any] = {
        "policy": args.policy,
        "batch": args.batch,
        "context": args.context,
        "steps": args.steps,
        "elapsed_seconds": elapsed,
        "tokens": tokens_processed,
        "tokens_per_second": tokens_processed / elapsed,
        "samples": len(samples),
        "power_mean_w": mean_power,
        "power_min_w": min(powers) if powers else None,
        "power_max_w": max(powers) if powers else None,
        "utilization_mean_pct": statistics.mean(utilizations) if utilizations else None,
        "energy_joules": energy_joules,
        "joules_per_token": energy_joules / tokens_processed if energy_joules else None,
        "gpu_hours_for_268435456_tokens": 268_435_456
        / (tokens_processed / elapsed)
        / 3600.0,
        "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "method": "nvidia-smi sampled at 2 Hz; estimate, not an energy counter",
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
