"""Shared fixture loaders and tolerance policy for the acceptance tests."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from cra_training.config import ModelConfig
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets

REPOSITORY = Path(__file__).resolve().parents[3]
FIXTURE_ROOT = (
    REPOSITORY / "experiments/verification/backward/three-arm-decoder-torch-cpu-v1"
)
ADAMW_FIXTURE = REPOSITORY / "experiments/verification/adamw-torch-cpu-v1"

#: Maximum allowed absolute deviation per precision policy.  FP64 is limited by
#: summation order; FP32 by accumulated rounding; BF16 by quantization choices.
TOLERANCE = {
    "fp64": 1.0e-10,
    "fp32": 2.0e-5,
    "bf16_simulated": 2.0e-6,
}


def load_case(arm: str) -> tuple[dict, dict, dict]:
    case = json.loads((FIXTURE_ROOT / f"{arm}.input.json").read_text())
    reference = json.loads((FIXTURE_ROOT / f"{arm}.torch.json").read_text())
    rust = json.loads((FIXTURE_ROOT / f"{arm}.rust.json").read_text())
    return case, reference, rust


def build_model(case: dict, policy: str = "fp64") -> tuple[ThreeArmDecoder, Backend]:
    backend = Backend(policy)
    config = ModelConfig.from_json(case["config"])
    model = ThreeArmDecoder(config, case["arm"]).to(backend.dtype)
    state = {
        name: torch.tensor(spec["values"], dtype=backend.dtype).reshape(spec["shape"])
        for name, spec in case["leaves"].items()
    }
    model.load_state_dict(state, strict=True)
    return model, backend


def case_tensors(case: dict) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    lengths = [len(sample) for sample in case["batch"]]
    width = max(lengths)
    tokens = torch.tensor(
        [
            [row["token"] if row is not None else 0 for row in sample]
            + [0] * (width - len(sample))
            for sample in case["batch"]
        ],
        dtype=torch.int64,
    )
    segments = torch.tensor(
        [
            [row["segment"] if row is not None else -1 for row in sample]
            + [-1] * (width - len(sample))
            for sample in case["batch"]
        ],
        dtype=torch.int64,
    )
    return tokens, segments, lengths


def flatten_valid(logits: torch.Tensor, lengths: list[int]) -> torch.Tensor:
    return torch.cat([logits[sample, : length] for sample, length in enumerate(lengths)], dim=0)


def run_case(case: dict, policy: str = "fp64", record_pairs: bool = True):
    model, backend = build_model(case, policy)
    tokens, segments, lengths = case_tensors(case)
    labels = causal_targets(tokens, segments)
    logits, ledger = model(tokens, segments, backend=backend, record_pairs=record_pairs)
    loss = causal_loss(logits, labels)
    gradients = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)
    named = {
        name: (gradient if gradient is not None else torch.zeros_like(parameter))
        for (name, parameter), gradient in zip(model.named_parameters(), gradients)
    }
    return {
        "model": model,
        "logits": logits.detach(),
        "loss": loss.detach(),
        "gradients": named,
        "pairs": ledger,
        "labels": labels,
        "lengths": lengths,
    }


def reference_gradients(reference: dict) -> dict[str, torch.Tensor]:
    return {
        name: torch.tensor(values, dtype=torch.float64)
        for name, values in reference["fp64"]["gradients"].items()
    }
