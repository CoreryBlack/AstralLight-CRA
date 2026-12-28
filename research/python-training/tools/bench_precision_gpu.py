"""Warmed Tensor Core policy benchmark with pair parity and honest P3 cost.

For every policy this records:
  - warmed forward/backward/optimizer medians and tokens/s,
  - peak allocated/reserved VRAM,
  - exact ordered-pair agreement against a strict FP32 recording.

P3 policies are timed as a whole: the FP32 trajectory forward is measured
separately and added to the P3 training step, so no TC-only number is reported
as the P3 cost.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import torch

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from cra_training.optimizer import AdamW, AdamWConfig

DEVICE = torch.device("cuda")


def build(arm: str, batch: int, context: int, seed: int):
    cfg = config_for(arm, Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(cfg, arm)
    model.initialize(seed=seed)
    model = model.to(DEVICE)
    generator = torch.Generator(device="cpu").manual_seed(seed + 1)
    tokens = torch.randint(0, cfg.vocab, (batch, context), generator=generator).to(DEVICE)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    return cfg, model, tokens, segments, labels


def pair_stats(reference, replay) -> dict[str, Any]:
    exact = same_set = different = total = 0
    for sample_ref, sample_rep in zip(reference, replay):
        for read_ref, read_rep in zip(sample_ref, sample_rep):
            total += 1
            a = [tuple(pair) for pair in read_ref]
            b = [tuple(pair) for pair in read_rep]
            if a == b:
                exact += 1
            elif set(a) == set(b):
                same_set += 1
            else:
                different += 1
    return {
        "reads": total,
        "exact": exact,
        "exact_rate": exact / total if total else None,
        "same_set_different_order": same_set,
        "different_set": different,
    }


class Timer:
    def __init__(self) -> None:
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    def record(self, index: int) -> None:
        self.events[index].record()

    def ms(self, start: int, end: int) -> float:
        return self.events[start].elapsed_time(self.events[end])


def train_step(model, tokens, segments, labels, optimizer, policy: str, trajectory, chunk: int):
    for parameter in model.parameters():
        parameter.grad = None
    backend = Backend(policy)
    kwargs = {"backend": backend, "chunk": chunk}
    if trajectory is not None:
        kwargs["replay_trajectory"] = trajectory
    timer = Timer()
    timer.record(0)
    logits, _ = model(tokens, segments, **kwargs)
    loss = causal_loss(logits, labels)
    timer.record(1)
    loss.backward()
    timer.record(2)
    optimizer.step(1e-4)
    timer.record(3)
    torch.cuda.synchronize()
    return {
        "forward_ms": timer.ms(0, 1),
        "backward_ms": timer.ms(1, 2),
        "optimizer_ms": timer.ms(2, 3),
        "total_ms": timer.ms(0, 3),
        "loss": float(loss.detach().cpu()),
        "gradient_norm": float(optimizer.last_grad_norm),
        "finite": bool(torch.isfinite(loss)),
    }


def trajectory_forward(model, tokens, segments, chunk: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.no_grad():
        start.record()
        model(tokens, segments, backend=Backend("fp32"), record_trajectory=True, chunk=chunk)
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end)


def flush(path: Path, cfg, parity, results) -> None:
    """Persist partial results so a later hard failure keeps earlier policies."""

    payload = {
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        },
        "config": cfg.to_json(),
        "parity": parity,
        "results": results,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", default="C0")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--policies",
        default=(
            "fp32,tf32,bf16_tc,fp16_tc,"
            "tf32_p1sel,bf16_tc_p1sel,fp16_tc_p1sel,"
            "bf16_tc_p1qk,fp16_tc_p1qk,p3_bf16,p3_fp16"
        ),
    )
    parser.add_argument("--chunk", type=int, default=64)
    parser.add_argument("--skip-parity", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    cfg, model, tokens, segments, labels = build(args.arm, args.batch, args.context, 77)
    policies = [item.strip() for item in args.policies.split(",") if item.strip()]

    reference_logits = None
    reference_ledger = None
    parity: dict[str, Any] = {}
    trajectory = None
    if not args.skip_parity:
        with torch.no_grad():
            reference_logits, reference_ledger = model(
                tokens, segments, backend=Backend("fp32"), record_pairs=True
            )
            model(
                tokens,
                segments,
                backend=Backend("fp32"),
                record_trajectory=True,
                chunk=args.chunk,
            )
            trajectory = model.trajectory
        for policy in policies:
            with torch.no_grad():
                kwargs = {"record_pairs": True}
                if policy.startswith("p3_"):
                    kwargs["replay_trajectory"] = trajectory
                logits, ledger = model(
                    tokens, segments, backend=Backend(policy), **kwargs
                )
            parity[policy] = {
                "pairs": pair_stats(reference_ledger, ledger),
                "logits_max_abs_delta_vs_fp32": float(
                    (logits - reference_logits).abs().max()
                ),
                "finite": bool(torch.isfinite(logits).all()),
            }
            print(
                f"parity {policy}: exact {parity[policy]['pairs']['exact_rate']:.4f}, "
                f"logit delta {parity[policy]['logits_max_abs_delta_vs_fp32']:.3e}",
                flush=True,
            )

    optimizer = AdamW(list(model.named_parameters()), AdamWConfig(), validate=False)
    results = []
    for policy in policies:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            trajectory_ms = None
            if policy.startswith("p3_"):
                for _ in range(args.warmup):
                    trajectory_forward(model, tokens, segments, args.chunk)
                samples = [trajectory_forward(model, tokens, segments, args.chunk) for _ in range(args.iterations)]
                trajectory_ms = statistics.median(samples)
                replay = model.trajectory
            else:
                replay = None
            samples = []
            for _ in range(args.warmup):
                train_step(model, tokens, segments, labels, optimizer, policy, replay, args.chunk)
            for _ in range(args.iterations):
                samples.append(
                    train_step(model, tokens, segments, labels, optimizer, policy, replay, args.chunk)
                )
        except torch.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            results.append(
                {
                    "policy": policy,
                    "arm": args.arm,
                    "batch": args.batch,
                    "context": args.context,
                    "status": "OOM",
                    "error": str(error).splitlines()[0],
                    "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
                }
            )
            print(f"{policy}: OOM ({results[-1]['peak_memory_bytes'] / 1e9:.2f} GB)", flush=True)
            flush(args.output, cfg, parity, results)
            continue
        total_ms = statistics.median(item["total_ms"] for item in samples)
        effective_ms = total_ms + (trajectory_ms or 0.0)
        tokens_per_second = args.batch * args.context / (total_ms / 1000.0)
        effective_tokens_per_second = args.batch * args.context / (effective_ms / 1000.0)
        results.append(
            {
                "policy": policy,
                "arm": args.arm,
                "batch": args.batch,
                "context": args.context,
                "status": "PASS",
                "iterations": args.iterations,
                "warmup": args.warmup,
                "forward_ms_median": statistics.median(
                    item["forward_ms"] for item in samples
                ),
                "backward_ms_median": statistics.median(
                    item["backward_ms"] for item in samples
                ),
                "optimizer_ms_median": statistics.median(
                    item["optimizer_ms"] for item in samples
                ),
                "total_ms_median": total_ms,
                "total_ms_min": min(item["total_ms"] for item in samples),
                "total_ms_max": max(item["total_ms"] for item in samples),
                "trajectory_ms_median": trajectory_ms,
                "effective_total_ms": effective_ms,
                "tokens_per_second": tokens_per_second,
                "effective_tokens_per_second": effective_tokens_per_second,
                "peak_memory_bytes": int(torch.cuda.max_memory_allocated()),
                "reserved_bytes": int(torch.cuda.memory_reserved()),
                "loss_final": samples[-1]["loss"],
                "gradient_norm": samples[-1]["gradient_norm"],
                "finite": all(item["finite"] for item in samples),
            }
        )
        print(
            f"{policy}: {tokens_per_second:.1f} tok/s, "
            f"effective {effective_tokens_per_second:.1f} tok/s, "
            f"{total_ms:.1f} ms (+{trajectory_ms or 0.0:.1f} traj), "
            f"{results[-1]['peak_memory_bytes'] / 1e9:.2f} GB",
            flush=True,
        )
        flush(args.output, cfg, parity, results)

    flush(args.output, cfg, parity, results)


if __name__ == "__main__":
    main()
