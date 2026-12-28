"""Pair/数值 parity for Tensor Core precision policies vs strict FP32."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets

DEVICE = torch.device("cuda")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=1)
    args = parser.parse_args()
    cfg = config_for("C0", Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(cfg, "C0")
    model.initialize(seed=91)
    model = model.to(DEVICE)
    generator = torch.Generator(device="cpu").manual_seed(92)
    tokens = torch.randint(
        0, cfg.vocab, (args.batch, 1024), generator=generator
    ).to(DEVICE)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    with torch.no_grad():
        reference_logits, reference_ledger = model(
            tokens, segments, backend=Backend("fp32"), record_pairs=True
        )
        reference_loss = float(causal_loss(reference_logits, labels))
    results = {}
    for policy in (
        "bf16_tc",
        "fp16_tc",
        "tf32",
        "bf16_tc_p1sel",
        "fp16_tc_p1sel",
        "tf32_p1sel",
        "bf16_tc_p1qk",
    ):
        with torch.no_grad():
            logits, ledger = model(
                tokens, segments, backend=Backend(policy), record_pairs=True
            )
            loss = float(causal_loss(logits, labels))
        exact = same_set = total = 0
        for sample_ref, sample_var in zip(reference_ledger, ledger):
            for read_ref, read_var in zip(sample_ref, sample_var):
                total += 1
                a = [tuple(pair) for pair in read_ref]
                b = [tuple(pair) for pair in read_var]
                exact += a == b
                same_set += a != b and set(a) == set(b)
        results[policy] = {
            "pair_reads": total,
            "pair_exact": exact,
            "pair_exact_rate": exact / total,
            "same_set_different_order": same_set,
            "logits_max_abs_delta": float((logits - reference_logits).abs().max()),
            "loss_fp32": reference_loss,
            "loss_policy": loss,
            "loss_abs_delta": abs(loss - reference_loss),
            "finite": bool(torch.isfinite(logits).all()),
        }
    payload = {
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
        },
        "batch": args.batch,
        "context": 1024,
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
