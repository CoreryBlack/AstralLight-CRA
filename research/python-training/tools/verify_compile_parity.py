"""Verify torch.compile preserves eager logits, gradients and ordered pairs."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from cra_training.config import ModelConfig, Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets

DEVICE = torch.device("cuda")


def load_fixture(root: Path, arm: str):
    case = json.loads((root / f"{arm}.input.json").read_text())
    reference = json.loads((root / f"{arm}.torch.json").read_text())
    return case, reference


def build_from_case(case: dict, policy: str = "fp32"):
    backend = Backend(policy)
    config = ModelConfig.from_json(case["config"])
    model = ThreeArmDecoder(config, case["arm"]).to(DEVICE, dtype=backend.dtype)
    state = {
        name: torch.tensor(
            spec["values"], dtype=backend.dtype, device=DEVICE
        ).reshape(spec["shape"])
        for name, spec in case["leaves"].items()
    }
    model.load_state_dict(state, strict=True)
    lengths = [len(sample) for sample in case["batch"]]
    width = max(lengths)
    tokens = torch.tensor(
        [
            [row["token"] if row is not None else 0 for row in sample]
            + [0] * (width - len(sample))
            for sample in case["batch"]
        ],
        dtype=torch.int64,
        device=DEVICE,
    )
    segments = torch.tensor(
        [
            [row["segment"] if row is not None else -1 for row in sample]
            + [-1] * (width - len(sample))
            for sample in case["batch"]
        ],
        dtype=torch.int64,
        device=DEVICE,
    )
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    return model, tokens, segments, labels, lengths


def forward_backward(model, tokens, segments, labels, chunk):
    for parameter in model.parameters():
        parameter.grad = None
    logits, ledger = model(
        tokens, segments, backend=Backend("fp32"), chunk=chunk, record_pairs=True
    )
    loss = causal_loss(logits, labels)
    loss.backward()
    gradients = {
        name.replace("_orig_mod.", ""): (
            parameter.grad.detach().clone()
            if parameter.grad is not None
            else torch.zeros_like(parameter)
        )
        for name, parameter in model.named_parameters()
    }
    return logits.detach(), loss.detach(), gradients, ledger


def compare(eager, compiled, lengths):
    eager_logits, eager_loss, eager_grads, eager_pairs = eager
    compiled_logits, compiled_loss, compiled_grads, compiled_pairs = compiled
    logits_delta = float((eager_logits - compiled_logits).abs().max())
    loss_delta = abs(float(eager_loss) - float(compiled_loss))
    grad_delta = max(
        float((eager_grads[name] - compiled_grads[name]).abs().max())
        for name in eager_grads
    )
    pairs_equal = eager_pairs == compiled_pairs
    mismatch_reads = 0
    if not pairs_equal:
        for sample_eager, sample_compiled in zip(eager_pairs, compiled_pairs):
            for read_eager, read_compiled in zip(sample_eager, sample_compiled):
                if [list(pair) for pair in read_eager] != [
                    list(pair) for pair in read_compiled
                ]:
                    mismatch_reads += 1
    return {
        "logits_max_abs_delta": logits_delta,
        "loss_abs_delta": loss_delta,
        "gradients_max_abs_delta": grad_delta,
        "pairs_exact": pairs_equal,
        "pair_read_mismatches": mismatch_reads,
        "pair_reads": sum(len(sample) for sample in eager_pairs),
    }


def main() -> None:
    root = Path(sys.argv[1])
    output = Path(sys.argv[2])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    results = {}

    # Width-8 fixture: exact oracle-backed input.
    case, reference = load_fixture(root, "C0")
    model, tokens, segments, labels, lengths = build_from_case(case)
    eager = forward_backward(model, tokens, segments, labels, 64)
    compiled_model = torch.compile(model, dynamic=False, fullgraph=False)
    started = time.perf_counter()
    compiled = forward_backward(
        compiled_model, tokens, segments, labels, 64
    )
    torch.cuda.synchronize()
    compile_seconds = time.perf_counter() - started
    fixture = compare(eager, compiled, lengths)
    expected_logits = torch.tensor(
        [row for sample in reference["fp32"]["logits"] for row in sample],
        dtype=torch.float64,
        device=DEVICE,
    )
    ours = torch.cat(
        [compiled[0][sample, : length] for sample, length in enumerate(lengths)]
    ).double()
    fixture["compiled_vs_oracle_logits_max_abs_delta"] = float(
        (ours - expected_logits).abs().max()
    )
    fixture["compile_seconds"] = compile_seconds
    results["fixture_width8"] = fixture

    # Formal-shape random check, one sample to bound compile time.
    config = config_for("C0", Profile.PARAM_MATCHED)
    model = ThreeArmDecoder(config, "C0")
    model.initialize(seed=1234)
    model = model.to(DEVICE)
    generator = torch.Generator(device="cpu").manual_seed(5678)
    tokens = torch.randint(0, config.vocab, (1, 1024), generator=generator).to(DEVICE)
    segments = torch.zeros_like(tokens)
    labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
    eager = forward_backward(model, tokens, segments, labels, 1024)
    compiled_model = torch.compile(model, dynamic=False, fullgraph=False)
    started = time.perf_counter()
    compiled = forward_backward(compiled_model, tokens, segments, labels, 1024)
    torch.cuda.synchronize()
    formal = compare(eager, compiled, [1024])
    formal["compile_seconds"] = time.perf_counter() - started
    formal["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated())
    results["formal_random_b1"] = formal

    payload = {
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "triton_version": __import__("triton").__version__,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        },
        "results": results,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
