#!/usr/bin/env python3
"""Explain the exact T0 three-microbatch versus concatenated FP32 counterexample."""

from __future__ import annotations

import json
import math

import torch

from cra_training.formal_model import initial_models
from verify_formal_gpu_acceptance import (
    FP32_TOLERANCE, collect_batches, make_trainer, max_named_difference,
    run_actual_step, run_reference_step,
)


def scalar(tensor, index):
    return float(tensor.detach().flatten()[index])


def main():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    model = initial_models(20261202)["T0"]
    actual = make_trainer("T0", model, "cuda", 3)
    expected = make_trainer("T0", model, "cuda", 3)
    batches, counts = collect_batches(expected.stream, 3)
    reference = run_reference_step(expected, batches, counts)
    result, split_gradients, live, declared = run_actual_step(actual, 3)
    assert actual.stream.checkpoint() == expected.stream.checkpoint()
    assert result.tokens == counts and live == declared
    grad_diff, grad_parameter = max_named_difference(split_gradients.items(), reference["grads"].items())
    parameter_diff, parameter = max_named_difference(actual.model.named_parameters(), expected.model.named_parameters())
    config = actual.optimizer.config
    split_weight = actual.optimizer.parameters[parameter]
    joined_weight = expected.optimizer.parameters[parameter]
    index = int((split_weight - joined_weight).abs().argmax())
    starting = scalar(dict(model.named_parameters())[parameter], index)

    def describe(trainer, grads, clip):
        optimizer = trainer.optimizer
        first = scalar(optimizer.first[parameter], index)
        second = scalar(optimizer.second[parameter], index)
        denom = math.sqrt(second / (1 - config.beta2)) + config.epsilon
        predicted = starting * (1-result.lr*config.weight_decay) - result.lr * (first / (1-config.beta1)) / denom
        return dict(gradient=scalar(grads[parameter], index), clip=clip, first=first, second=second,
                    denominator=denom, weight=scalar(optimizer.parameters[parameter], index),
                    weight_from_actual_moments=predicted)

    split = describe(actual, split_gradients, result.clip)
    joined = describe(expected, reference["grads"], reference["clip"])
    if abs(split["weight_from_actual_moments"]-split["weight"]) > 1e-7 or abs(joined["weight_from_actual_moments"]-joined["weight"]) > 1e-7:
        raise AssertionError("first-step update did not match the scalar calculation using recorded moments")
    print(json.dumps({
        "partition_status": "PASS" if parameter_diff <= FP32_TOLERANCE else "FAIL",
        "arm": "T0", "accumulation": 3, "torch": str(torch.__version__),
        "optimizer": {"epsilon": config.epsilon, "learning_rate": result.lr},
        "weight_absolute_tolerance": FP32_TOLERANCE, "weight_maximum_difference": parameter_diff,
        "gradient_maximum_difference": grad_diff, "gradient_worst_parameter": grad_parameter,
        "worst_weight": {"parameter": parameter, "flat_index": index, "initial": starting,
                         "split": split, "concatenated": joined},
        "loss_absolute_difference": abs(result.loss-reference["loss"]),
        "shape": list(batches[0][0].shape), "label_counts": [int((b[2]>=0).sum()) for b in batches],
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
