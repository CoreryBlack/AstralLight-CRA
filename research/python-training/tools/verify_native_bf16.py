"""Compare final native-BF16 CRA behavior with FP32 on the same batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from cra_training.config import Profile, config_for
from cra_training.model import Backend, ThreeArmDecoder, causal_loss, causal_targets

DEVICE = torch.device("cuda")


def run(model, tokens, segments, labels, bf16):
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else _null():
            logits, ledger = model(
                tokens, segments, backend=Backend("fp32"), record_pairs=True
            )
            loss = causal_loss(logits, labels)
    return logits.detach(), float(loss.detach()), ledger


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *_exc):
        return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for batch in (4, 8):
        config = config_for("C0", Profile.PARAM_MATCHED)
        model = ThreeArmDecoder(config, "C0")
        model.initialize(seed=99)
        model = model.to(DEVICE)
        generator = torch.Generator(device="cpu").manual_seed(100)
        tokens = torch.randint(
            0, config.vocab, (batch, 1024), generator=generator
        ).to(DEVICE)
        segments = torch.zeros_like(tokens)
        labels = causal_targets(tokens.cpu(), segments.cpu()).to(DEVICE)
        fp32 = run(model, tokens, segments, labels, False)
        bf16 = run(model, tokens, segments, labels, True)
        mismatch = 0
        reads = 0
        for sample_a, sample_b in zip(fp32[2], bf16[2]):
            for read_a, read_b in zip(sample_a, sample_b):
                reads += 1
                if [list(pair) for pair in read_a] != [list(pair) for pair in read_b]:
                    mismatch += 1
        results.append(
            {
                "arm": "C0",
                "batch": batch,
                "context": 1024,
                "logits_max_abs_delta": float((fp32[0] - bf16[0]).abs().max()),
                "loss_fp32": fp32[1],
                "loss_bf16": bf16[1],
                "loss_abs_delta": abs(fp32[1] - bf16[1]),
                "pair_reads": reads,
                "pair_read_mismatches": mismatch,
                "pair_match_rate": (reads - mismatch) / reads,
                "tensor_core_counters": "NOT_AVAILABLE (no Nsight Compute permission)",
            }
        )
    payload = {
        "environment": {
            "device": torch.cuda.get_device_name(0),
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
        },
        "results": results,
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
