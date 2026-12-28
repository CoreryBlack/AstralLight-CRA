"""Compare foreach AdamW with scalar AdamW and the archived FP64 oracle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cra_training.optimizer import AdamW, AdamWConfig

DEVICE = torch.device("cuda")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    case = json.loads((args.fixtures / "input.json").read_text())
    oracle = json.loads((args.fixtures / "torch.json").read_text())
    config = AdamWConfig(**case["config"])
    parameters = {
        name: torch.nn.Parameter(
            torch.tensor(spec["values"], dtype=torch.float32, device=DEVICE)
        )
        for name, spec in case["parameters"].items()
    }
    fast = AdamW(
        [(name, parameter) for name, parameter in parameters.items()],
        config,
        validate=False,
        foreach=True,
    )
    slow = AdamW(
        [(name, parameter) for name, parameter in parameters.items()],
        config,
        validate=False,
        foreach=False,
    )
    # Independent copies for the scalar path.
    slow_parameters = {
        name: torch.nn.Parameter(parameter.detach().clone())
        for name, parameter in parameters.items()
    }
    slow = AdamW(
        [(name, parameter) for name, parameter in slow_parameters.items()],
        config,
        validate=False,
        foreach=False,
    )
    for name, spec in case["parameters"].items():
        fast.decay[name] = bool(spec["decay"])
        slow.decay[name] = bool(spec["decay"])
    report = {"steps": []}
    for entry, expected in zip(case["updates"], oracle["steps"]):
        for name, parameter in parameters.items():
            parameter.grad = torch.tensor(
                entry["gradients"][name], dtype=torch.float32, device=DEVICE
            )
        for name, parameter in slow_parameters.items():
            parameter.grad = torch.tensor(
                entry["gradients"][name], dtype=torch.float32, device=DEVICE
            )
        fast.step(entry["lr"])
        slow.step(entry["lr"])
        torch.cuda.synchronize()
        weight_delta = max(
            float((parameters[name] - slow_parameters[name]).abs().max())
            for name in parameters
        )
        moment_delta = max(
            max(
                float((fast.first[name] - slow.first[name]).abs().max()),
                float((fast.second[name] - slow.second[name]).abs().max()),
            )
            for name in parameters
        )
        oracle_delta = 0.0
        for name in parameters:
            wanted = expected["tensors"][name]
            oracle_delta = max(
                oracle_delta,
                float(
                    (
                        parameters[name].detach().cpu().double()
                        - torch.tensor(wanted["values"], dtype=torch.float64)
                    )
                    .abs()
                    .max()
                ),
                float(
                    (
                        fast.first[name].detach().cpu().double()
                        - torch.tensor(wanted["m"], dtype=torch.float64)
                    )
                    .abs()
                    .max()
                ),
                float(
                    (
                        fast.second[name].detach().cpu().double()
                        - torch.tensor(wanted["v"], dtype=torch.float64)
                    )
                    .abs()
                    .max()
                ),
            )
        report["steps"].append(
            {
                "step": fast.step_count,
                "foreach_vs_scalar_weights_max_abs_delta": weight_delta,
                "foreach_vs_scalar_moments_max_abs_delta": moment_delta,
                "foreach_vs_fp64_oracle_max_abs_delta": oracle_delta,
            }
        )
    report["status"] = (
        "PASS"
        if all(
            item["foreach_vs_scalar_weights_max_abs_delta"] <= 1e-6
            and item["foreach_vs_scalar_moments_max_abs_delta"] <= 1e-6
            and item["foreach_vs_fp64_oracle_max_abs_delta"] <= 1e-4
            for item in report["steps"]
        )
        else "FAIL"
    )
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
