#!/usr/bin/env python3
"""Inspect the parameter-matched initial weights without starting training."""

from __future__ import annotations

import argparse
import json

import torch

from cra_training.formal_model import FORMAL_VARIANTS, initial_models, initial_weights_sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    models = initial_models(args.seed)
    baseline = dict(models["T0"].named_parameters())
    arms = {}
    for arm, model in models.items():
        shared = 0
        for name, parameter in model.named_parameters():
            if name in baseline and parameter.shape == baseline[name].shape:
                if not torch.equal(parameter, baseline[name]):
                    raise RuntimeError(f"{arm}: shared initialization differs for {name}")
                if arm != "T0" and parameter.data_ptr() == baseline[name].data_ptr():
                    raise RuntimeError(f"{arm}: shared initialization aliases T0 storage for {name}")
                shared += parameter.numel()
        arms[arm] = {
            "variant": FORMAL_VARIANTS[arm],
            "config": model.config.to_json(),
            "stored_blocks": len(list(model.block.children())),
            "executed_blocks": len(model.stages()),
            "parameters": model.parameter_count(),
            "shared_parameters_equal_to_t0": shared,
            "initial_weights_sha256": initial_weights_sha256(model),
        }
    if arms["T0"]["initial_weights_sha256"] != arms["L0"]["initial_weights_sha256"]:
        raise RuntimeError("T0 and L0 initial weight artifacts differ")
    print(json.dumps({"device": "cpu", "torch": str(torch.__version__), "seed": args.seed, "arms": arms}, indent=2))


if __name__ == "__main__":
    main()
