"""Verify chunk/column slicing preserves logits, gradients and exact pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets

DEVICE = torch.device("cuda")


def run(model, tokens, segments, labels, chunk):
    for parameter in model.parameters():
        parameter.grad = None
    logits, ledger = model(
        tokens, segments, backend=Backend("fp32"), chunk=chunk, record_pairs=True
    )
    loss = causal_loss(logits, labels)
    loss.backward()
    gradients = {
        name: (
            parameter.grad.detach().clone()
            if parameter.grad is not None
            else torch.zeros_like(parameter)
        )
        for name, parameter in model.named_parameters()
    }
    return logits.detach(), float(loss.detach()), gradients, ledger


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = config_for("C0", Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(config, "C0")
    model.initialize(seed=321)
    model = model.to(DEVICE)
    generator = torch.Generator(device="cpu").manual_seed(654)
    tokens = torch.randint(0, config.vocab, (1, 1024), generator=generator).to(DEVICE)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    reference = None
    results = []
    for chunk in (64, 128, 256, 512, 1024):
        output = run(model, tokens, segments, labels, chunk)
        if reference is None:
            reference = output
            results.append(
                {
                    "chunk": chunk,
                    "logits_max_abs_delta": 0.0,
                    "loss_abs_delta": 0.0,
                    "gradients_max_abs_delta": 0.0,
                    "pairs_exact": True,
                    "pair_read_mismatches": 0,
                }
            )
            continue
        logits_delta = float((output[0] - reference[0]).abs().max())
        loss_delta = abs(output[1] - reference[1])
        grad_delta = max(
            float((output[2][name] - reference[2][name]).abs().max())
            for name in reference[2]
        )
        mismatches = 0
        for sample_got, sample_ref in zip(output[3], reference[3]):
            for read_got, read_ref in zip(sample_got, sample_ref):
                if [list(pair) for pair in read_got] != [list(pair) for pair in read_ref]:
                    mismatches += 1
        results.append(
            {
                "chunk": chunk,
                "logits_max_abs_delta": logits_delta,
                "loss_abs_delta": loss_delta,
                "gradients_max_abs_delta": grad_delta,
                "pairs_exact": mismatches == 0,
                "pair_read_mismatches": mismatches,
            }
        )
    payload = {
        "environment": {"device": torch.cuda.get_device_name(0)},
        "results": results,
        "status": "PASS"
        if all(
            item["pairs_exact"]
            and item["logits_max_abs_delta"] <= 1e-5
            and item["gradients_max_abs_delta"] <= 1e-4
            for item in results
        )
        else "FAIL",
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
