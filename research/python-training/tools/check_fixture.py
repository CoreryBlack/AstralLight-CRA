"""Compare the vectorized backend with one archived oracle fixture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cra_training.config import ModelConfig
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets

FIXTURE_ROOT = (
    Path(__file__).resolve().parents[3]
    / "experiments/verification/backward/three-arm-decoder-torch-cpu-v1"
)


def load(arm: str):
    source = FIXTURE_ROOT / f"{arm}.input.json"
    torch_reference = FIXTURE_ROOT / f"{arm}.torch.json"
    rust_reference = FIXTURE_ROOT / f"{arm}.rust.json"
    return (
        json.loads(source.read_text()),
        json.loads(torch_reference.read_text()),
        json.loads(rust_reference.read_text()),
    )


def build(case: dict, dtype: str) -> tuple[ThreeArmDecoder, Backend]:
    config = ModelConfig.from_json(case["config"])
    backend = Backend(dtype)
    model = ThreeArmDecoder(config, case["arm"]).to(backend.dtype)
    state = {}
    for name, spec in case["leaves"].items():
        state[name] = torch.tensor(spec["values"], dtype=backend.dtype).reshape(spec["shape"])
    model.load_state_dict(state, strict=True)
    return model, backend


def tensors(case: dict):
    lengths = [len(sample) for sample in case["batch"]]
    width = max(lengths)
    tokens = []
    segments = []
    for sample in case["batch"]:
        tokens.append([row["token"] if row is not None else 0 for row in sample] + [0] * (width - len(sample)))
        segments.append([row["segment"] if row is not None else -1 for row in sample] + [-1] * (width - len(sample)))
    return torch.tensor(tokens, dtype=torch.long), torch.tensor(segments, dtype=torch.long)


def valid_logits(logits: torch.Tensor, segments: torch.Tensor, lengths: list[int]):
    rows = []
    for sample, length in enumerate(lengths):
        rows.append(logits[sample, :length])
    return torch.cat(rows, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", default="C0")
    parser.add_argument("--dtype", default="fp64")
    parser.add_argument("--pairs", action="store_true")
    args = parser.parse_args()

    case, reference, rust = load(args.arm)
    model, backend = build(case, args.dtype)
    tokens, segments = tensors(case)
    labels = causal_targets(tokens, segments)
    logits, ledger = model(tokens, segments, backend=backend, record_pairs=args.pairs)
    loss = causal_loss(logits, labels)
    grads = torch.autograd.grad(loss, tuple(model.parameters()), allow_unused=True)

    expected = reference["fp64"]
    lengths = [len(sample) for sample in case["batch"]]
    expected_logits = torch.tensor(
        [row for sample in expected["logits"] for row in sample], dtype=torch.float64
    )
    ours = valid_logits(logits.detach().cpu().double(), segments, lengths)
    print("loss ours/ref", float(loss), expected["mean_loss"], "delta", abs(float(loss) - expected["mean_loss"]))
    print("logits max abs delta", float((ours - expected_logits).abs().max()))
    print("logits vs rust max abs delta", float((ours - torch.tensor([row for sample in rust["logits"] for row in sample])).abs().max()))

    named = dict(model.named_parameters())
    worst = []
    for name, gradient in zip(named, grads):
        if gradient is None:
            gradient = torch.zeros_like(named[name])
        target = torch.tensor(expected["gradients"][name], dtype=torch.float64).reshape(named[name].shape)
        worst.append((float((gradient.detach().cpu().double() - target).abs().max()), name))
    worst.sort(reverse=True)
    print("worst gradient deltas:", worst[:5])
    if args.pairs:
        flat = ledger[0]
        reference_pairs = expected["pairs"][0]
        print("reads ours/ref", len(flat), len(reference_pairs))
        mismatch = sum(
            1 for a, b in zip(flat, reference_pairs) if [list(item) for item in a] != b
        )
        print("pair read mismatches", mismatch)
        if mismatch:
            for index, (a, b) in enumerate(zip(flat, reference_pairs)):
                if [list(item) for item in a] != b:
                    print("first mismatch read", index, "ours", a[:4], "ref", b[:4])
                    break
        print("rust pairs == reference pairs", reference_pairs == rust["pairs"][0])


if __name__ == "__main__":
    main()
