"""Gradient and master-weight parity for every precision policy on GPU.

Forward logits/pair parity does not say whether the backward pass and the
FP32 master weights/moments stay sane.  This compares each policy's parameter
gradients against a strict FP32 reference on the same batch.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets
from cra_training.optimizer import AdamW, AdamWConfig

DEVICE = torch.device("cuda")


def build(batch: int, context: int):
    cfg = config_for("C0", Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(cfg, "C0")
    model.initialize(seed=77)
    model = model.to(DEVICE)
    generator = torch.Generator(device="cpu").manual_seed(78)
    tokens = torch.randint(0, cfg.vocab, (batch, context), generator=generator).to(DEVICE)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    return cfg, model, tokens, segments, labels


def gradients(model, tokens, segments, labels, policy: str, trajectory):
    for parameter in model.parameters():
        parameter.grad = None
    kwargs: dict[str, Any] = {"backend": Backend(policy)}
    if trajectory is not None:
        kwargs["replay_trajectory"] = trajectory
    logits, _ = model(tokens, segments, **kwargs)
    loss = causal_loss(logits, labels)
    loss.backward()
    return {
        name: parameter.grad.detach().clone()
        for name, parameter in model.named_parameters()
    }, float(loss.detach()), float(logits.detach().abs().max())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument(
        "--policies",
        default=(
            "tf32,bf16_tc,fp16_tc,tf32_p1sel,bf16_tc_p1sel,fp16_tc_p1sel,"
            "bf16_tc_p1qk,bf16_tc_p1state,bf16_tc_cra_fp32,p3_bf16,p3_fp16"
        ),
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    cfg, model, tokens, segments, labels = build(args.batch, args.context)
    reference, reference_loss, _ = gradients(
        model, tokens, segments, labels, "fp32", None
    )
    with torch.no_grad():
        model(tokens, segments, backend=Backend("fp32"), record_trajectory=True)
        trajectory = model.trajectory

    results = []
    for policy in [item.strip() for item in args.policies.split(",") if item.strip()]:
        policy_trajectory = trajectory if policy.startswith("p3_") else None
        current, loss, logit_max = gradients(
            model, tokens, segments, labels, policy, policy_trajectory
        )
        squared = 0.0
        reference_squared = 0.0
        current_squared = 0.0
        dot = 0.0
        max_abs = 0.0
        for name, tensor in reference.items():
            other = current[name]
            squared += float((tensor - other).pow(2).sum())
            reference_squared += float(tensor.pow(2).sum())
            current_squared += float(other.pow(2).sum())
            dot += float((tensor * other).sum())
            max_abs = max(max_abs, float((tensor - other).abs().max()))
        relative = (squared ** 0.5) / (reference_squared ** 0.5)
        cosine = dot / ((current_squared ** 0.5) * (reference_squared ** 0.5))
        # Master weights/moments are allocated FP32 by construction; no step is
        # taken here or the next policy would be compared on different weights.
        optimizer = AdamW(list(model.named_parameters()), AdamWConfig(), validate=False)
        master_dtypes = sorted(
            {str(tensor.dtype) for tensor in optimizer.first.values()}
            | {str(tensor.dtype) for tensor in optimizer.second.values()}
        )
        parameter_dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
        results.append(
            {
                "policy": policy,
                "gradient_relative_l2_error_vs_fp32": relative,
                "gradient_cosine_vs_fp32": cosine,
                "gradient_max_abs_delta_vs_fp32": max_abs,
                "loss": loss,
                "loss_delta_vs_fp32": loss - reference_loss,
                "logit_max_abs": logit_max,
                "finite_gradients": all(
                    bool(torch.isfinite(gradient).all()) for gradient in current.values()
                ),
                "master_dtypes": master_dtypes,
                "parameter_dtypes": parameter_dtypes,
            }
        )
        print(
            f"{policy}: relL2 {relative:.4e} cos {cosine:.8f} "
            f"lossΔ {loss - reference_loss:+.4e} masters {master_dtypes}",
            flush=True,
        )

    payload = {
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "batch": args.batch,
            "context": args.context,
        },
        "reference_loss": reference_loss,
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
