"""Context-length scaling of BF16 selection drift (CPU controlled proxy)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from cra_training.config import ModelConfig
from cra_training.model import ThreeArmDecoder, causal_targets
from analyze_bf16_drift_cpu import compare_pairs, config, run


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = replace(config(), context=1024)
    model = ThreeArmDecoder(cfg, "C0")
    model.initialize(seed=2026)
    results = []
    for length in (128, 256, 512, 1024):
        generator = torch.Generator().manual_seed(11 + length)
        tokens = torch.randint(0, cfg.vocab, (1, length), generator=generator)
        segments = torch.zeros_like(tokens)
        labels = causal_targets(tokens, segments)
        fp32 = run(
            model,
            tokens,
            segments,
            policy="fp32",
            quant_mode="none",
            autocast=False,
            record_margin=False,
        )
        quant = run(
            model,
            tokens,
            segments,
            policy="fp32",
            quant_mode="bf16",
            autocast=False,
            record_margin=False,
        )
        comparison = compare_pairs(fp32[1], quant[1], rows=length)
        results.append(
            {
                "context": length,
                "pair_exact_rate": comparison["exact_rate"],
                "same_set_different_order_rate": comparison["same_set_rate"],
                "different_set_rate": comparison["different_set_rate"],
                "by_block_exact_rate": comparison["by_block_exact_rate"],
            }
        )
    payload = {
        "device": "cpu",
        "config": cfg.to_json(),
        "variant": "fp32 continuous with only endpoint selection scores quantized to BF16",
        "results": results,
        "note": "CPU proxy; GPU T=1024 exact decomposition blocked by credential failure.",
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
