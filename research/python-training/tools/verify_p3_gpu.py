"""P3 trajectory replay on the formal shape: exact indices and measured cost."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from cra_training.optimizer import AdamW, AdamWConfig

DEVICE = torch.device("cuda")


def build(batch: int):
    cfg = config_for("C0", Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(cfg, "C0")
    model.initialize(seed=77)
    model = model.to(DEVICE)
    generator = torch.Generator(device="cpu").manual_seed(78)
    tokens = torch.randint(0, cfg.vocab, (batch, 1024), generator=generator).to(DEVICE)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    return cfg, model, tokens, segments, labels


def pair_compare(reference, replay):
    exact = same_set = different = total = 0
    for sample_ref, sample_rep in zip(reference, replay):
        for read_ref, read_rep in zip(sample_ref, sample_rep):
            total += 1
            a = [tuple(pair) for pair in read_ref]
            b = [tuple(pair) for pair in read_rep]
            exact += a == b
            if a == b:
                pass
            elif set(a) == set(b):
                same_set += 1
            else:
                different += 1
    return {
        "reads": total,
        "exact": exact,
        "exact_rate": exact / total,
        "same_set_different_order": same_set,
        "different_set": different,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    cfg, model, tokens, segments, labels = build(args.batch)
    # FP32 reference pair ledger and trajectory.
    with torch.no_grad():
        reference_logits, reference_ledger = model(
            tokens, segments, backend=Backend("fp32"), record_pairs=True
        )
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        model(tokens, segments, backend=Backend("fp32"), record_trajectory=True)
        end.record()
        torch.cuda.synchronize()
        trajectory_seconds = start.elapsed_time(end) / 1000.0
    trajectory = model.trajectory
    assert trajectory is not None
    results = {
        "batch": args.batch,
        "context": 1024,
        "trajectory_layers": len(trajectory),
        "fp32_trajectory_forward_seconds": trajectory_seconds,
        "replays": {},
    }
    for policy in ("p3_bf16", "p3_fp16"):
        with torch.no_grad():
            replayed_logits, replayed_ledger = model(
                tokens,
                segments,
                backend=Backend(policy),
                record_pairs=True,
                replay_trajectory=trajectory,
            )
        results["replays"][policy] = {
            "pairs": pair_compare(reference_ledger, replayed_ledger),
            "logits_max_abs_delta_vs_fp32": float(
                (replayed_logits - reference_logits).abs().max()
            ),
            "finite": bool(torch.isfinite(replayed_logits).all()),
        }
    # Cost of a P3 training step: FP32 trajectory generation + P3 forward/backward/AdamW.
    for policy in ("p3_bf16", "p3_fp16"):
        optimizer = AdamW(
            list(model.named_parameters()), AdamWConfig(), validate=False
        )
        for _ in range(1):
            with torch.no_grad():
                model(tokens, segments, backend=Backend("fp32"), record_trajectory=True)
            trajectory = model.trajectory
            for parameter in model.parameters():
                parameter.grad = None
            start = torch.cuda.Event(enable_timing=True)
            middle = torch.cuda.Event(enable_timing=True)
            backward_end = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            logits, _ = model(
                tokens,
                segments,
                backend=Backend(policy),
                replay_trajectory=trajectory,
            )
            loss = causal_loss(logits, labels)
            middle.record()
            loss.backward()
            backward_end.record()
            optimizer.step(1e-4)
            end.record()
            torch.cuda.synchronize()
            results["replays"][policy]["p3_step_seconds"] = start.elapsed_time(end) / 1000.0
            results["replays"][policy]["p3_forward_seconds"] = start.elapsed_time(middle) / 1000.0
            results["replays"][policy]["p3_backward_seconds"] = middle.elapsed_time(backward_end) / 1000.0
            results["replays"][policy]["p3_optimizer_seconds"] = backward_end.elapsed_time(end) / 1000.0
            results["replays"][policy]["total_with_trajectory_seconds"] = (
                trajectory_seconds + start.elapsed_time(end) / 1000.0
            )
            results["replays"][policy]["peak_memory_bytes"] = int(
                torch.cuda.max_memory_allocated()
            )
    payload = {
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
        },
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
