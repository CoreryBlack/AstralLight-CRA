"""CPU FP64 AdamW oracle for externally supplied gradient fixtures."""

import json
import sys

import torch


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    case = json.load(sys.stdin)
    config = case["config"]
    parameters = {
        name: torch.nn.Parameter(torch.tensor(spec["values"], dtype=torch.float64))
        for name, spec in case["parameters"].items()
    }
    groups = [
        {"params": [parameters[name]], "weight_decay": config["weight_decay"] if spec["decay"] else 0.0}
        for name, spec in case["parameters"].items()
    ]
    optimizer = torch.optim.AdamW(
        groups, betas=(config["beta1"], config["beta2"]), eps=config["epsilon"],
        fused=False, foreach=False,
    )
    steps = []
    for step, entry in enumerate(case["updates"], start=1):
        gradients = {
            name: torch.tensor(entry["gradients"][name], dtype=torch.float64)
            for name in parameters
        }
        # Exact global clipping convention; clip_grad_norm_ adds epsilon to
        # its denominator, which this candidate policy does not use.
        norm = torch.linalg.vector_norm(torch.cat(list(gradients.values()))).item()
        scale = min(1.0, config["max_grad_norm"] / norm) if norm else 1.0
        for group in optimizer.param_groups:
            group["lr"] = entry["lr"]
        for name, parameter in parameters.items():
            parameter.grad = gradients[name] * scale
        optimizer.step()
        steps.append({
            "step": step, "grad_norm": norm, "clipping_scale": scale,
            "tensors": {
                name: {
                    "values": parameter.detach().tolist(),
                    "m": optimizer.state[parameter]["exp_avg"].tolist(),
                    "v": optimizer.state[parameter]["exp_avg_sq"].tolist(),
                }
                for name, parameter in parameters.items()
            },
        })
    json.dump({"torch_version": str(torch.__version__), "steps": steps}, sys.stdout, allow_nan=False)


if __name__ == "__main__":
    main()
